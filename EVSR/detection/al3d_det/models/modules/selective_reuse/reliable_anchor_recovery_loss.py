import torch
import torch.nn as nn
import torch.nn.functional as F


def masked_mean(value, mask):
    mask = mask.to(value.dtype)
    return (value * mask).sum() / mask.sum().clamp_min(1)


class ReliableAnchorRecoveryLoss(nn.Module):
    def __init__(self, depth_sigma, depth_radius):
        super().__init__()
        self.depth_sigma = float(depth_sigma)
        self.depth_radius = int(depth_radius)

    def forward(self, recovery, semantic_prior, target_bin, m_instance):
        """Shared joint-anchor supervision for both admission strategies."""
        sem_logits = recovery["sem_logits"]
        depth_logits = recovery["depth_logits"]
        mask = self.prepare_mask(m_instance, sem_logits.shape[-2:])
        semantic_prior = self.prepare_distribution(semantic_prior, sem_logits.shape[-2:]).detach()
        # Eq. (25): b is the bin of propagated D_feat, computed by the geometry
        # module. Neither D_prior nor current predictions define this target.
        depth_target = self.local_depth_target(target_bin, depth_logits.shape[1], depth_logits.dtype)
        sem_map = -(semantic_prior * F.log_softmax(sem_logits, dim=1)).sum(dim=1)
        depth_map = -(depth_target * F.log_softmax(depth_logits, dim=1)).sum(dim=1)
        loss_sem = masked_mean(sem_map, mask)
        loss_depth = masked_mean(depth_map, mask)
        return {
            "loss_reliable_anchor": loss_sem + loss_depth,
            "loss_sem_rec": loss_sem,
            "loss_dep_rec": loss_depth,
            "reliable_anchor_count": mask.float().sum().detach(),
            "reliable_anchor_ratio": mask.float().mean().detach(),
            "semantic_anchor_count": mask.float().sum().detach(),
            "depth_anchor_count": mask.float().sum().detach(),
        }

    def local_depth_target(self, target_bin, num_bins, dtype):
        bins = torch.arange(num_bins, device=target_bin.device, dtype=dtype).view(1, -1, 1, 1)
        distance = bins - target_bin.detach().unsqueeze(1).to(dtype)
        target = torch.exp(-0.5 * (distance / self.depth_sigma) ** 2)
        target = target * (distance.abs() <= self.depth_radius).to(dtype)
        return (target / target.sum(dim=1, keepdim=True)).detach()

    @staticmethod
    def prepare_distribution(value, shape):
        if value.shape[-2:] != shape:
            value = F.interpolate(value, size=shape, mode="bilinear", align_corners=False)
        value = value.clamp_min(0)
        return value / value.sum(dim=1, keepdim=True).clamp_min(1e-6)

    @staticmethod
    def prepare_mask(value, shape):
        if value.dim() == 4:
            value = value[:, 0]
        if value.shape[-2:] != shape:
            value = F.interpolate(value.float().unsqueeze(1), size=shape, mode="nearest")[:, 0]
        return value.bool()
