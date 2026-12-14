import torch
import torch.nn as nn
import torch.nn.functional as F


class EventVerifiedCorrespondence(nn.Module):
    def __init__(self, eps=3.0, align_corners=True):
        super().__init__()
        self.eps = float(eps)
        self.align_corners = bool(align_corners)

    def forward(self, flow_fwd, flow_bwd, precomputed_mask=None):
        original_shape = flow_fwd.shape
        flow_fwd, flow_bwd, precomputed_mask, has_time = self.flatten_time(flow_fwd, flow_bwd, precomputed_mask)
        self.check_flow(flow_fwd, flow_bwd)

        finite_fwd = torch.isfinite(flow_fwd).all(dim=1)
        coords0 = self.make_pixel_grid(flow_fwd)
        coords_t = coords0 + torch.where(torch.isfinite(flow_fwd), flow_fwd, torch.zeros_like(flow_fwd))
        sample_grid = self.normalize_grid(coords_t)
        sampled_bwd = F.grid_sample(
            flow_bwd,
            sample_grid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=self.align_corners
        )

        residual_vec = flow_fwd + sampled_bwd
        residual_sq = torch.sum(residual_vec * residual_vec, dim=1)
        residual = torch.sqrt(torch.clamp(residual_sq, min=0.0))
        in_bounds = self.check_in_bounds(coords_t)

        m_cons = (residual < self.eps) & in_bounds & finite_fwd & torch.isfinite(sampled_bwd).all(dim=1)

        if precomputed_mask is not None:
            m_cons = m_cons & self.prepare_mask(precomputed_mask, m_cons.shape)

        out = {
            "coords_t": coords_t,
            "m_cons": m_cons,
            "cycle_residual": residual,
            "sampled_flow_bwd": sampled_bwd,
            "in_bounds": in_bounds
        }
        if has_time:
            out = self.unflatten_time(out, original_shape)
        return out

    def flatten_time(self, flow_fwd, flow_bwd, precomputed_mask):
        if flow_fwd.dim() == 5:
            b, t, c, h, w = flow_fwd.shape
            flow_fwd = flow_fwd.reshape(b * t, c, h, w)
            flow_bwd = flow_bwd.reshape(b * t, c, h, w)
            if precomputed_mask is not None:
                if precomputed_mask.dim() == 5:
                    precomputed_mask = precomputed_mask.reshape(b * t, precomputed_mask.shape[2], h, w)
                elif precomputed_mask.dim() == 4:
                    precomputed_mask = precomputed_mask.reshape(b * t, h, w)
            return flow_fwd, flow_bwd, precomputed_mask, True
        return flow_fwd, flow_bwd, precomputed_mask, False

    def unflatten_time(self, out, original_shape):
        b, t, _, h, w = original_shape
        reshaped = {}
        for key, value in out.items():
            if value.dim() == 4:
                reshaped[key] = value.reshape(b, t, value.shape[1], h, w)
            elif value.dim() == 3:
                reshaped[key] = value.reshape(b, t, h, w)
            else:
                reshaped[key] = value
        return reshaped

    def check_flow(self, flow_fwd, flow_bwd):
        if flow_fwd.dim() != 4 or flow_bwd.dim() != 4:
            raise ValueError(f"flow_fwd and flow_bwd must be 4D after flatten, got {flow_fwd.shape} and {flow_bwd.shape}")
        if flow_fwd.shape != flow_bwd.shape:
            raise ValueError(f"flow_fwd and flow_bwd shape mismatch: {flow_fwd.shape} vs {flow_bwd.shape}")
        if flow_fwd.shape[1] != 2:
            raise ValueError(f"flow channel must be 2, got {flow_fwd.shape[1]}")

    def make_pixel_grid(self, flow):
        b, _, h, w = flow.shape
        y, x = torch.meshgrid(
            torch.arange(h, device=flow.device, dtype=flow.dtype),
            torch.arange(w, device=flow.device, dtype=flow.dtype),
            indexing="ij"
        )
        grid = torch.stack((x, y), dim=0).unsqueeze(0).expand(b, -1, -1, -1)
        return grid

    def normalize_grid(self, coords):
        _, _, h, w = coords.shape
        x = 2.0 * coords[:, 0] / max(w - 1, 1) - 1.0
        y = 2.0 * coords[:, 1] / max(h - 1, 1) - 1.0
        return torch.stack((x, y), dim=-1)

    def check_in_bounds(self, coords):
        _, _, h, w = coords.shape
        x = coords[:, 0]
        y = coords[:, 1]
        return (x >= 0) & (x <= w - 1) & (y >= 0) & (y <= h - 1)

    def prepare_mask(self, mask, shape):
        if mask.dim() == 4:
            if mask.shape[1] == 1:
                mask = mask[:, 0]
            else:
                raise ValueError(f"precomputed_mask with 4D shape must have channel 1, got {mask.shape}")
        if mask.dim() != 3:
            raise ValueError(f"precomputed_mask must be 3D or 4D, got {mask.shape}")
        if tuple(mask.shape) != tuple(shape):
            raise ValueError(f"precomputed_mask shape must be {shape}, got {mask.shape}")
        return mask.bool()
