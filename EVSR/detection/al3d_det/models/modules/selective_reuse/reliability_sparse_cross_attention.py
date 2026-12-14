import torch
import torch.nn as nn
import torch.nn.functional as F


class ReliabilitySparseCrossAttention(nn.Module):
    """Eq.(37)--(42): local single-head cross-attention followed by residual gates."""

    def __init__(self, event_channels, image_channels, hidden_channels=16, num_heads=1,
                 local_window=3, tau_act=0.05, alpha=5.0, delta=1e-6):
        super().__init__()
        if int(num_heads) != 1 or int(local_window) != 3:
            raise ValueError("R-SCMA requires one head and a 3x3 neighborhood")
        self.event_channels = int(event_channels)
        self.image_channels = int(image_channels)
        self.hidden_channels = int(hidden_channels)
        self.num_heads = int(num_heads)
        self.local_window = int(local_window)
        self.scale = self.hidden_channels ** -0.5
        self.tau_act = float(tau_act)
        self.alpha = float(alpha)
        self.delta = float(delta)
        self.query_proj = nn.Conv2d(self.event_channels, self.hidden_channels, 1, bias=True)
        self.key_proj = nn.Conv2d(self.image_channels, self.hidden_channels, 1, bias=True)
        self.value_proj = nn.Conv2d(self.image_channels, self.hidden_channels, 1, bias=True)
        self.output_proj = nn.Conv2d(self.hidden_channels, self.event_channels, 1, bias=True)

    def forward(self, event_bev, image_bev, propagated_event_bev):
        m_act = event_bev.abs().sum(dim=1, keepdim=True) > self.tau_act
        event_norm = event_bev / (torch.linalg.vector_norm(event_bev, dim=1, keepdim=True) + self.delta)
        propagated_norm = propagated_event_bev / (
            torch.linalg.vector_norm(propagated_event_bev, dim=1, keepdim=True) + self.delta
        )
        r_align = (event_norm - propagated_norm).abs().mean(dim=1, keepdim=True)
        w_rel = torch.exp(-self.alpha * r_align)
        batch, _, height, width = event_bev.shape
        query = self.query_proj(event_bev).reshape(batch, self.hidden_channels, 1, height * width)
        keys = F.unfold(self.key_proj(image_bev), kernel_size=3, padding=1).reshape(
            batch, self.hidden_channels, 9, height * width
        )
        values = F.unfold(self.value_proj(image_bev), kernel_size=3, padding=1).reshape(
            batch, self.hidden_channels, 9, height * width
        )
        scores = (query * keys).sum(dim=1) * self.scale
        valid = F.unfold(event_bev.new_ones((batch, 1, height, width)), kernel_size=3, padding=1) > 0
        attention = scores.masked_fill(~valid, float("-inf")).softmax(dim=1)
        attended = (attention.unsqueeze(1) * values).sum(dim=2).reshape(
            batch, self.hidden_channels, height, width
        )
        image_component = self.output_proj(attended)
        sparse_weight = m_act.to(event_bev.dtype) * w_rel
        return {
            "fused_bev": event_bev + sparse_weight * image_component,
            "img_comp": image_component, "m_act": m_act, "r_align": r_align,
            "w_rel": w_rel, "m_sparse": sparse_weight,
            "attention_weights": attention.reshape(batch, 9, height, width),
            "attention_valid": valid.reshape(batch, 9, height, width),
        }
