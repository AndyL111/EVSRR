import torch.nn as nn


class NaiveLSSPrediction(nn.Module):
    """Table 4 baseline: one LSS depth/context conv and one semantic conv.

    Context has the same channels as the event features entering the common
    lift context encoder. The common lift, pooling and BEV encoder are retained.
    """

    def __init__(self, in_channels, depth_bins, context_channels, num_sem_classes=3):
        super().__init__()
        self.depth_bins = int(depth_bins)
        self.depth_context = nn.Conv2d(in_channels, depth_bins + context_channels, 1)
        self.sem_head = nn.Conv2d(in_channels, num_sem_classes, 1)

    def forward(self, event_feat):
        prediction = self.depth_context(event_feat)
        depth_logits = prediction[:, :self.depth_bins]
        sem_logits = self.sem_head(event_feat)
        return {
            "sem_logits": sem_logits, "depth_logits": depth_logits,
            "s_rec": sem_logits.softmax(dim=1), "d_rec": depth_logits.softmax(dim=1),
            "context": prediction[:, self.depth_bins:],
        }
