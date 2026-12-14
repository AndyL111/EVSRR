import torch
import torch.nn as nn
import torch.nn.functional as F

from .forward_splat import depth_forward_splat


class GatedGeometryPrior(nn.Module):
    """DepthSplat -> Z-buffer -> MinPool geometry prior from the paper."""

    def __init__(self, dbound, coverage_thresh=0.2, lambda_geo=1.0, dmax=None, local_sigma=1.0,
                 verify_geometry=True, local_radius=3, truncate=False):
        super().__init__()
        self.verify_geometry = bool(verify_geometry)
        self.dbound = [float(x) for x in dbound]
        self.coverage_thresh = float(coverage_thresh)
        self.lambda_geo = float(lambda_geo)
        self.dmax = float(self.dbound[1] if dmax is None else dmax)
        self.local_sigma = float(local_sigma)
        self.local_radius = int(local_radius)
        self.truncate = bool(truncate)
        if self.local_sigma <= 0 or self.local_radius < 0:
            raise ValueError('geometry sigma must be positive and radius nonnegative')

    def forward(self, depth_t0, depth_valid_t0, flow_fwd, m_cons, depth_logits, verify_geometry=None):
        verify_geometry = self.verify_geometry if verify_geometry is None else bool(verify_geometry)
        if depth_t0.dim() == 4 and depth_t0.shape[1] == 1:
            depth_t0 = depth_t0[:, 0]
        if depth_valid_t0.dim() == 4 and depth_valid_t0.shape[1] == 1:
            depth_valid_t0 = depth_valid_t0[:, 0]
        if m_cons.dim() == 4 and m_cons.shape[1] == 1:
            m_cons = m_cons[:, 0]
        if depth_t0.dim() != 3 or depth_valid_t0.shape != depth_t0.shape or m_cons.shape != depth_t0.shape:
            raise ValueError("depth_t0, depth_valid_t0 and m_cons must be matching [B,H,W] tensors")
        if depth_logits.dim() != 4 or depth_logits.shape[0] != depth_t0.shape[0]:
            raise ValueError(f"depth_logits must be [B,D,h,w], got {depth_logits.shape}")

        source_valid = depth_valid_t0.bool()
        if verify_geometry:
            source_valid = source_valid & m_cons.bool()
        depth_raw, valid_raw = depth_forward_splat(
            depth_t0, flow_fwd, source_valid, self.dbound[0], self.dmax
        )
        depth_feat, coverage = self.min_pool(depth_raw, valid_raw, depth_logits.shape[-2:])
        start, end, _ = self.dbound
        depth_support = (coverage > 0) & (depth_feat >= start) & (depth_feat < end)
        m_gate = depth_support & (coverage >= self.coverage_thresh) if verify_geometry else depth_support
        target_bin = self.depth_to_bin(depth_feat, depth_logits.shape[1])
        template = self.make_local_depth_template(target_bin, depth_logits.shape[1], depth_logits.dtype)
        depth_logits_prior = depth_logits + self.lambda_geo * m_gate.unsqueeze(1).to(depth_logits.dtype) * template
        depth_prior = torch.softmax(depth_logits_prior, dim=1)
        return {
            "depth_prior": depth_prior,
            "depth_logits_prior": depth_logits_prior,
            "m_gate": m_gate.unsqueeze(1),
            "depth_feat": depth_feat,
            "coverage": coverage,
            "target_bin": target_bin,
            "depth_raw": depth_raw,
            "valid_raw": valid_raw,
        }

    def min_pool(self, depth_raw, valid_raw, target_shape):
        source_h, source_w = depth_raw.shape[-2:]
        target_h, target_w = tuple(target_shape)
        if source_h % target_h != 0 or source_w % target_w != 0:
            raise ValueError(
                f"DepthSplat plane {(source_h, source_w)} must be exactly divisible by feature plane "
                f"{(target_h, target_w)}"
            )
        kernel = (source_h // target_h, source_w // target_w)
        valid = valid_raw.unsqueeze(1).to(depth_raw.dtype)
        depth = torch.where(valid_raw, depth_raw, torch.full_like(depth_raw, self.dmax)).unsqueeze(1)
        depth_feat = -F.max_pool2d(-depth, kernel_size=kernel, stride=kernel)[:, 0]
        coverage = F.avg_pool2d(valid, kernel_size=kernel, stride=kernel)[:, 0]
        depth_feat = torch.where(coverage > 0, depth_feat, torch.full_like(depth_feat, self.dmax))
        return depth_feat, coverage

    def depth_to_bin(self, depth, num_bins):
        # Nearest sample in arange(start,end,step); reused by Eq.(25) supervision.
        start, end, step = self.dbound
        idx = torch.round((depth - start) / step).long().clamp(0, num_bins - 1)
        return torch.where((depth >= start) & (depth < end), idx, torch.zeros_like(idx))

    def make_local_depth_template(self, target_bin, num_bins, dtype):
        # Eq.(18) logit template: separate from the truncated/normalized Eq.(25) target.
        bins = torch.arange(num_bins, device=target_bin.device, dtype=dtype).view(1, num_bins, 1, 1)
        sigma = max(self.local_sigma, 1e-6)
        distance = bins - target_bin.unsqueeze(1).to(dtype)
        template = torch.exp(-0.5 * (distance / sigma) ** 2)
        if self.truncate:
            template = template * (distance.abs() <= self.local_radius).to(dtype)
        return template
