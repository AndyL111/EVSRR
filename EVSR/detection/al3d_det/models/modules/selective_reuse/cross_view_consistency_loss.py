import torch
import torch.nn as nn

import torch.nn.functional as F
from .reliable_anchor_recovery_loss import masked_mean


class CrossViewConsistencyLoss(nn.Module):
    """KL(left || sampled right) and expected-depth L1 stereo supervision."""

    def __init__(self, dbound, detach_right_target=False):
        super().__init__()
        self.dbound = [float(x) for x in dbound]
        self.detach_right_target = bool(detach_right_target)

    def forward(self, rec_l, rec_r, depth_feat, m_instance, baseline_fx=None, calibration=None):
        sem_l = self.normalize(rec_l["s_rec"])
        sem_r = self.normalize(rec_r["s_rec"])
        dep_l_dist = self.normalize(rec_l["d_rec"])
        dep_r_dist = self.normalize(rec_r["d_rec"])
        if sem_l.shape != sem_r.shape or dep_l_dist.shape != dep_r_dist.shape:
            raise ValueError("left/right recovery distributions must have identical shapes")
        depth_l = self.expected_depth(dep_l_dist)
        depth_r = self.expected_depth(dep_r_dist)
        if depth_feat.dim() == 4:
            depth_feat = depth_feat[:, 0]
        if depth_feat.shape != depth_l.shape:
            raise ValueError(f"Dfeat must match recovery plane: {depth_feat.shape} vs {depth_l.shape}")

        # Rectified stereo: reconstruct a LEFT point with left Dfeat and pull
        # the corresponding right prediction at u_R=u_L-f_x*b/Z, v_R=v_L.
        # The rectified cameras share their optical-depth axis, so sampled Z_R
        # and Z_L have the same depth definition (no scene-motion correction).
        batch, height, width = depth_l.shape
        yy, xx = torch.meshgrid(
            torch.arange(height, device=depth_l.device, dtype=depth_l.dtype),
            torch.arange(width, device=depth_l.device, dtype=depth_l.dtype), indexing="ij"
        )
        depth_valid = torch.isfinite(depth_feat) & (depth_feat >= self.dbound[0]) & (depth_feat < self.dbound[1])
        projection_depth = torch.where(depth_valid, depth_feat, torch.ones_like(depth_feat))
        if calibration is None:
            if baseline_fx is None:
                raise ValueError('stereo calibration is required')
            # Explicit legacy/unit-operator API; revised model always supplies calibration.
            baseline_fx = torch.as_tensor(baseline_fx, device=depth_l.device, dtype=depth_l.dtype).reshape(-1, 1, 1)
            right_x = xx.unsqueeze(0) - baseline_fx / projection_depth
            right_y = yy.unsqueeze(0).expand(batch, -1, -1)
            source_valid = depth_valid & torch.isfinite(baseline_fx) & (baseline_fx > 0)
        else:
            kl, kr, rotation, translation = [calibration[k].to(depth_l) for k in ('K_left','K_right','R','t')]
            pixels = torch.stack((xx, yy, torch.ones_like(xx)), dim=0).reshape(1,3,-1).expand(batch,-1,-1)
            points_left = torch.bmm(torch.inverse(kl),pixels) * projection_depth.reshape(batch,1,-1)
            points_right = torch.bmm(rotation,points_left) + translation.reshape(batch,3,1)
            projected = torch.bmm(kr,points_right)
            z_right = points_right[:,2].reshape(batch,height,width)
            safe_z = torch.where(z_right > 0,z_right,torch.ones_like(z_right))
            right_x = projected[:,0].reshape(batch,height,width) / safe_z
            right_y = projected[:,1].reshape(batch,height,width) / safe_z
            source_valid = depth_valid & torch.isfinite(points_right).all(dim=1).reshape(batch,height,width) & (z_right > 0)
        m_proj = source_valid & (right_x >= 0) & (right_x <= width - 1) & (right_y >= 0) & (right_y <= height - 1)
        grid = torch.stack((2 * right_x / max(width - 1, 1) - 1,
                            2 * right_y / max(height - 1, 1) - 1), dim=-1)
        grid = torch.where(m_proj.unsqueeze(-1), grid, torch.full_like(grid, 2))
        sem_r_to_l = F.grid_sample(sem_r, grid, mode="bilinear", padding_mode="zeros", align_corners=True)
        depth_r_to_l = F.grid_sample(depth_r.unsqueeze(1), grid, mode="bilinear",
                                    padding_mode="zeros", align_corners=True)[:, 0]
        if calibration is not None:
            # Compare optical depths in the LEFT camera coordinate system.
            ray_x=torch.where(m_proj,right_x,torch.zeros_like(right_x))
            ray_y=torch.where(m_proj,right_y,torch.zeros_like(right_y))
            right_rays = torch.stack((ray_x,ray_y,torch.ones_like(right_x)),dim=1).reshape(batch,3,-1)
            sampled_points_right = torch.bmm(torch.inverse(kr),right_rays) * depth_r_to_l.reshape(batch,1,-1)
            sampled_points_left = torch.bmm(rotation.transpose(1,2), sampled_points_right - translation.reshape(batch,3,1))
            depth_r_to_l = sampled_points_left[:,2].reshape(batch,height,width)
            m_proj = m_proj & torch.isfinite(depth_r_to_l) & (depth_r_to_l > 0)

        mask = self.prepare_mask(m_instance) & m_proj

        if self.detach_right_target:
            sem_r_to_l = sem_r_to_l.detach()
            depth_r_to_l = depth_r_to_l.detach()
        sem_kl = (
            sem_l
            * (torch.log(sem_l.clamp_min(1e-6)) - torch.log(sem_r_to_l.clamp_min(1e-6)))
        ).sum(dim=1)
        depth_l1 = (depth_l - depth_r_to_l).abs()
        loss_sem = masked_mean(sem_kl, mask)
        loss_depth = masked_mean(depth_l1, mask)
        return {
            "loss_cross_view_consistency": loss_sem + loss_depth,
            "loss_sem_st": loss_sem,
            "loss_dep_st": loss_depth,
            "cross_view_valid_count": mask.float().sum().detach(),
            "cross_view_valid_ratio": mask.float().mean().detach(),
            "m_proj": m_proj.unsqueeze(1),
            "stereo_mask": mask.unsqueeze(1),
            "expected_depth_l": depth_l,
            "expected_depth_r_to_l": depth_r_to_l,
            "sem_r_to_l": sem_r_to_l,
        }

    def expected_depth(self, distribution):
        start, _, step = self.dbound
        bins = start + torch.arange(
            distribution.shape[1], device=distribution.device, dtype=distribution.dtype
        ) * step
        return (distribution * bins.view(1, -1, 1, 1)).sum(dim=1)

    @staticmethod
    def normalize(value):
        value = value.clamp_min(0)
        return value / value.sum(dim=1, keepdim=True).clamp_min(1e-6)

    @staticmethod
    def prepare_mask(mask):
        if mask.dim() == 4:
            mask = mask[:, 0]
        if mask.dim() != 3:
            raise ValueError(f"m_instance must be [B,1,H,W] or [B,H,W], got {mask.shape}")
        return mask.bool()
