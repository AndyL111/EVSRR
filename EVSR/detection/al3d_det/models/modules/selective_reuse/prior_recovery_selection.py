import torch
import torch.nn as nn
import torch.nn.functional as F


class PriorRecoverySelection(nn.Module):
    """Joint admission by default; independent modality admission for ablation."""

    def __init__(self, foreground_classes=(1, 2), admission_mode="joint"):
        super().__init__()
        if admission_mode not in ("joint", "independent", "direct", "event_only"):
            raise ValueError("unknown admission mode: " + str(admission_mode))
        self.admission_mode = admission_mode
        self.foreground_classes = tuple(int(x) for x in foreground_classes)

    def forward(self, semantic_prior, recovery, depth_prior, m_gate, m_sem, depth_support=None,
                semantic_selection_prior=None, depth_selection_prior=None,
                semantic_selection_mask=None, depth_selection_mask=None):
        semantic_recovery = recovery["s_rec"]
        depth_recovery = recovery["d_rec"]
        target_shape = semantic_recovery.shape[-2:]
        semantic_prior = self.resize_distribution(semantic_prior, target_shape)
        depth_prior = self.resize_distribution(depth_prior, depth_recovery.shape[-2:])
        m_gate = self.resize_mask(m_gate, target_shape)
        m_sem = self.resize_mask(m_sem, target_shape)
        m_adm = m_gate & m_sem
        if self.admission_mode == "independent":
            semantic_admission, depth_admission = m_sem, m_gate
        elif self.admission_mode == "direct":
            semantic_admission = torch.ones_like(m_sem)
            depth_admission = torch.ones_like(m_gate)
        else:
            semantic_admission = depth_admission = m_adm
        # Selection overrides never alter the genuine reliability or targets.
        if semantic_selection_mask is not None:
            semantic_admission = self.resize_mask(semantic_selection_mask, target_shape)
        if depth_selection_mask is not None:
            depth_admission = self.resize_mask(depth_selection_mask, target_shape)
        selected_semantic = semantic_prior if semantic_selection_prior is None else self.resize_distribution(
            semantic_selection_prior, target_shape)
        selected_depth = depth_prior if depth_selection_prior is None else self.resize_distribution(
            depth_selection_prior, target_shape)
        labels = semantic_prior.argmax(dim=1, keepdim=True)
        foreground = torch.zeros_like(m_adm)
        for class_index in self.foreground_classes:
            foreground |= labels == class_index
        m_instance = m_adm & foreground
        if depth_support is not None:
            # No pseudo depth target may be invented at an empty splat cell.
            m_instance = m_instance & self.resize_mask(depth_support, target_shape)
        # Controlled ablation: only final prior selection differs by mode.
        # Both recovery tasks retain the same joint reliable foreground mask.
        m_sem_sup = m_dep_sup = m_instance
        if depth_recovery.shape[-2:] != target_shape:
            raise ValueError("semantic and depth recovery must share one feature plane")
        return {
            "s_prior": semantic_prior,
            "d_prior": depth_prior,
            "s_rec": semantic_recovery,
            "d_rec": depth_recovery,
            "s_final": self.normalize(torch.where(semantic_admission, selected_semantic, semantic_recovery)),
            "d_final": self.normalize(torch.where(depth_admission, selected_depth, depth_recovery)),
            "m_adm": m_adm,
            "semantic_admission": semantic_admission,
            "depth_admission": depth_admission,
            "foreground": foreground,
            "m_sem_sup": m_sem_sup,
            "m_dep_sup": m_dep_sup,
            # Keep the joint, depth-supported mask for stereo in every mode.
            "m_instance": m_instance,
        }

    @staticmethod
    def resize_distribution(value, target_shape):
        if value.shape[-2:] != target_shape:
            value = F.interpolate(value, size=target_shape, mode="bilinear", align_corners=False)
        return PriorRecoverySelection.normalize(value)

    @staticmethod
    def resize_mask(value, target_shape):
        if value.dim() == 3:
            value = value.unsqueeze(1)
        if value.dim() != 4 or value.shape[1] != 1:
            raise ValueError(f"selection mask must be [B,1,H,W], got {value.shape}")
        if value.shape[-2:] != target_shape:
            value = F.interpolate(value.float(), size=target_shape, mode="nearest")
        return value.bool()

    @staticmethod
    def normalize(value):
        value = value.clamp_min(0)
        return value / value.sum(dim=1, keepdim=True).clamp_min(1e-6)
