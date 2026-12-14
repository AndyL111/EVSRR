import torch
import torch.nn as nn
import torch.nn.functional as F

from .forward_splat import bilinear_forward_splat


class HistoricalSemanticPainting(nn.Module):
    """Eq. (10)--(14): separate propagation, soft painting, shared 4x4 pooling."""

    def __init__(self, num_classes, semantic_reliability_threshold, use_reliability=True):
        super().__init__()
        self.use_reliability = bool(use_reliability)
        self.num_classes = int(num_classes)
        self.semantic_reliability_threshold = float(semantic_reliability_threshold)

    def forward(self, semantic_t0, flow_fwd, m_cons, use_reliability=None):
        use_reliability = self.use_reliability if use_reliability is None else bool(use_reliability)
        if m_cons.dim() == 4 and m_cons.shape[1] == 1:
            m_cons = m_cons[:, 0]

        # Channel-wise independent Splat(S,F) and Splat(M_cons,F), in one
        # traversal of the identical spatial weights. M_cons=0 sources remain
        # in the denominator and are NOT removed from the semantic numerator.
        source = torch.cat((semantic_t0, m_cons.unsqueeze(1).to(semantic_t0.dtype)), dim=1)
        spatial_valid = torch.ones_like(m_cons, dtype=torch.bool)
        propagated, weight = bilinear_forward_splat(source, flow_fwd, spatial_valid, normalize=True)
        s_raw = propagated[:, :self.num_classes]
        reliability = propagated[:, self.num_classes:]
        uniform = torch.full_like(s_raw, 1.0 / self.num_classes)
        if use_reliability:
            s_paint = reliability * s_raw + (1.0 - reliability) * uniform
        else:
            s_paint = torch.where(weight > 0, s_raw, uniform)

        semantic_prior = F.avg_pool2d(s_paint, kernel_size=4, stride=4)
        reliability_feat = F.avg_pool2d(reliability, kernel_size=4, stride=4)
        semantic_gate = reliability_feat >= self.semantic_reliability_threshold
        if not use_reliability:
            semantic_gate = torch.ones_like(semantic_gate)

        return {
            "semantic_prior_tn": semantic_prior,
            "semantic_raw_tn": s_raw,
            "semantic_paint_tn": s_paint,
            "semantic_reliability": reliability,
            "semantic_reliability_feat": reliability_feat,
            "m_sem": semantic_gate,
            "splat_weight": weight,
        }
