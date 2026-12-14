import torch.nn as nn


class EventRecoveryHead(nn.Module):
    """Dense recovery on [B,C,60,80]; auxiliary supervision is applied separately."""

    def __init__(self, in_channels, hidden_channels=64, num_sem_classes=3,
                 depth_bins=59, num_convs=2, dropout=0.0):
        super().__init__()
        layers = []
        cur_channels = in_channels
        for _ in range(num_convs):
            layers.extend([
                nn.Conv2d(cur_channels, hidden_channels, 3, padding=1, bias=False),
                nn.BatchNorm2d(hidden_channels),
                nn.ReLU(inplace=True),
            ])
            if dropout > 0:
                layers.append(nn.Dropout2d(dropout))
            cur_channels = hidden_channels
        self.shared_conv = nn.Sequential(*layers)
        self.sem_head = nn.Conv2d(hidden_channels, num_sem_classes, 1)
        self.depth_head = nn.Conv2d(hidden_channels, depth_bins, 1)

    def forward(self, event_feat):
        rec_feat = self.shared_conv(event_feat)
        sem_logits = self.sem_head(rec_feat)
        depth_logits = self.depth_head(rec_feat)
        return {
            "recovery_feat": rec_feat,
            "sem_logits": sem_logits,
            "depth_logits": depth_logits,
            "s_rec": sem_logits.softmax(dim=1),
            "d_rec": depth_logits.softmax(dim=1),
        }
