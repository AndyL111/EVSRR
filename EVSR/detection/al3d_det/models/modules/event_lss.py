import torch
import torch.nn as nn
from .lss_ops import gen_dx_bx, cumsum_trick, QuickCumsum


class ContextNet(nn.Module):
    """Lift context; depth is supplied by joint admission/recovery, not predicted again."""

    def __init__(self, in_channels, mid_channels, context_channels):
        super().__init__()
        self.reduce_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
        )
        self.context_conv = nn.Conv2d(mid_channels, context_channels, kernel_size=1, padding=0)

    def forward(self, x):
        return self.context_conv(self.reduce_conv(x))


class EventLSS(nn.Module):
    def __init__(self, model_cfg, input_channels, output_channels):
        super(EventLSS, self).__init__()
        self.model_cfg = model_cfg

        self.xbound = self.model_cfg.XBOUND
        self.ybound = self.model_cfg.YBOUND
        self.zbound = self.model_cfg.ZBOUND
        self.dbound = self.model_cfg.DBOUND

        dx, bx, nx = gen_dx_bx(self.xbound, self.ybound, self.zbound)
        self.dx = nn.Parameter(dx, requires_grad=False)
        self.bx = nn.Parameter(bx, requires_grad=False)
        self.nx = nn.Parameter(nx, requires_grad=False)

        self.downsample = float(self.model_cfg.get('DOWNSAMPLE', 4.0))
        self.default_image_scale = float(self.model_cfg.get('IMAGE_SCALE', 1.0))

        self.camC = 64
        self.frustum = None
        self._frustum_cache_scale = None
        self.D = int((self.dbound[1] - self.dbound[0]) / self.dbound[2])

        self.context_net = ContextNet(
            in_channels=input_channels,
            mid_channels=64,
            context_channels=self.camC,
        )

        self.bevencode = nn.Sequential(
            nn.Conv2d(self.camC, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, output_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(output_channels),
            nn.ReLU(inplace=True)
        )
        self.use_quickcumsum = True

    @staticmethod
    def _to_float(value, default=1.0):
        if value is None:
            return float(default)

        if isinstance(value, torch.Tensor):
            if value.numel() == 0:
                return float(default)
            return float(value.reshape(-1)[0].detach().cpu().item())

        if isinstance(value, (list, tuple)):
            if len(value) == 0:
                return float(default)
            return EventLSS._to_float(value[0], default)

        if hasattr(value, 'reshape'):
            try:
                flat = value.reshape(-1)
                if getattr(flat, 'size', 0) > 0:
                    return float(flat[0])
            except Exception:
                pass

        try:
            return float(value)
        except (TypeError, ValueError):
            return float(default)

    def create_frustum(self, feature_shape, coord_scale):
        ogfH, ogfW = feature_shape
        ds = torch.arange(*self.dbound, dtype=torch.float).view(-1, 1, 1).expand(-1, ogfH, ogfW)
        D, _, _ = ds.shape
        xs = torch.linspace(0, ogfW - 1, ogfW, dtype=torch.float).view(1, 1, ogfW).expand(D, ogfH, ogfW)
        ys = torch.linspace(0, ogfH - 1, ogfH, dtype=torch.float).view(1, ogfH, 1).expand(D, ogfH, ogfW)

        xs = xs * coord_scale
        ys = ys * coord_scale

        return torch.stack((xs, ys, ds), -1)

    def get_geometry(self, rots, trans, intrins, post_rots, post_trans, feature_shape, coord_scale):
        need_refresh = (
            self.frustum is None
            or self.frustum.shape[1] != feature_shape[0]
            or self.frustum.shape[2] != feature_shape[1]
            or self._frustum_cache_scale is None
            or abs(self._frustum_cache_scale - float(coord_scale)) > 1e-6
        )
        if need_refresh:
            self.frustum = self.create_frustum(feature_shape, coord_scale).to(rots.device)
            self._frustum_cache_scale = float(coord_scale)

        frustum = self.frustum.to(rots.device)
        B, N, _ = trans.shape

        points = frustum.unsqueeze(0).unsqueeze(0).expand(B, N, -1, -1, -1, -1)
        points = points - post_trans.view(B, N, 1, 1, 1, 3)
        points = torch.inverse(post_rots).view(B, N, 1, 1, 1, 3, 3).matmul(points.unsqueeze(-1))

        points = torch.cat((
            points[:, :, :, :, :, :2] * points[:, :, :, :, :, 2:3],
            points[:, :, :, :, :, 2:3]
        ), 5)

        k_mat = intrins[..., :3] if intrins.shape[-1] == 4 else intrins
        combine = rots.matmul(torch.inverse(k_mat))
        points = combine.view(B, N, 1, 1, 1, 3, 3).matmul(points).squeeze(-1)
        points += trans.view(B, N, 1, 1, 1, 3)

        return points

    def voxel_pooling(self, geom_feats, x):
        B, N, D, H, W, C = x.shape
        Nprime = B * N * D * H * W
        x = x.reshape(Nprime, C)

        # Half-open physical cells: floor, not truncation toward zero below xmin/ymin/zmin.
        geom_feats = torch.floor((geom_feats - (self.bx - self.dx / 2.0)) / self.dx).long()
        geom_feats = geom_feats.view(Nprime, 3)
        batch_ix = torch.cat([
            torch.full([Nprime // B, 1], ix, device=x.device, dtype=torch.long)
            for ix in range(B)
        ])
        geom_feats = torch.cat((geom_feats, batch_ix), 1)

        kept = (
            (geom_feats[:, 0] >= 0) & (geom_feats[:, 0] < self.nx[0])
            & (geom_feats[:, 1] >= 0) & (geom_feats[:, 1] < self.nx[1])
            & (geom_feats[:, 2] >= 0) & (geom_feats[:, 2] < self.nx[2])
        )
        x = x[kept]
        geom_feats = geom_feats[kept]

        ranks = (
            geom_feats[:, 0] * (self.nx[1] * self.nx[2] * B)
            + geom_feats[:, 1] * (self.nx[2] * B)
            + geom_feats[:, 2] * B
            + geom_feats[:, 3]
        )
        sorts = ranks.argsort()
        x, geom_feats, ranks = x[sorts], geom_feats[sorts], ranks[sorts]

        if not self.use_quickcumsum:
            x, geom_feats = cumsum_trick(x, geom_feats, ranks)
        else:
            x, geom_feats = QuickCumsum.apply(x, geom_feats, ranks)

        final = x.new_zeros((B, C, self.nx[2], self.nx[0], self.nx[1]))
        final[geom_feats[:, 3], :, geom_feats[:, 2], geom_feats[:, 0], geom_feats[:, 1]] = x

        final = torch.cat(final.unbind(dim=2), 1)
        # Pooling above is [B,C*Z,X,Y]; every 2D consumer uses [B,C*Z,Y,X].
        return final.transpose(-2, -1).contiguous()

    def forward(
        self,
        batch_dict,
        x_feat,
        depth_distribution,
    ):
        rots = batch_dict['camera2ego_rots']
        trans = batch_dict['camera2ego_trans']
        intrins = batch_dict['camera_intrinsics']

        x_context = self.context_net(x_feat)
        depth = depth_distribution

        B, C, H, W = x_context.shape
        N = 1

        if len(rots.shape) == 3:
            rots = rots.unsqueeze(1)
            trans = trans.unsqueeze(1)
            intrins = intrins.unsqueeze(1)

        post_rots = batch_dict.get('img_aug_matrix', None)
        post_trans = batch_dict.get('img_aug_trans', None)

        if post_rots is None or post_trans is None:
            post_rots = torch.eye(3, device=rots.device, dtype=rots.dtype).view(1, 1, 3, 3).repeat(B, N, 1, 1)
            post_trans = torch.zeros((B, N, 3), device=rots.device, dtype=rots.dtype)
        else:
            if len(post_rots.shape) == 3:
                post_rots = post_rots.unsqueeze(1)
            if len(post_trans.shape) == 2:
                post_trans = post_trans.unsqueeze(1)

        image_scale = self._to_float(batch_dict.get('image_scale', self.default_image_scale), self.default_image_scale)
        if image_scale <= 0:
            image_scale = self.default_image_scale if self.default_image_scale > 0 else 1.0

        coord_scale = float(self.downsample) / float(image_scale)

        geom = self.get_geometry(
            rots, trans, intrins, post_rots, post_trans,
            (H, W), coord_scale=coord_scale
        )

        x_lifted = depth.unsqueeze(1) * x_context.unsqueeze(2)
        x_lifted = x_lifted.view(B, N, C, self.D, H, W)
        x_lifted = x_lifted.permute(0, 1, 3, 4, 5, 2)

        bev_feat = self.voxel_pooling(geom, x_lifted)
        bev_feat = self.bevencode(bev_feat)

        return bev_feat
