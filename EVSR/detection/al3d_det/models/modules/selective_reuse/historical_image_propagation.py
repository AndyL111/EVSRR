import torch.nn as nn
import torch.nn.functional as F

from .forward_splat import bilinear_forward_splat


class HistoricalImagePropagation(nn.Module):
    """Splat only correspondence-consistent RGB sources; leave holes zero."""

    def forward(self, history_image, flow_fwd, m_cons):
        target_h, target_w = history_image.shape[-2:]
        source_h, source_w = flow_fwd.shape[-2:]
        valid = m_cons
        if (source_h, source_w) != (target_h, target_w):
            flow_fwd = F.interpolate(flow_fwd, size=(target_h, target_w), mode="bilinear", align_corners=False)
            flow_fwd = flow_fwd * flow_fwd.new_tensor(
                [target_w / source_w, target_h / source_h]
            ).view(1, 2, 1, 1)
            if valid.dim() == 3:
                valid = valid.unsqueeze(1)
            valid = F.interpolate(valid.to(flow_fwd.dtype), size=(target_h, target_w), mode="nearest")
        # The source mask excludes inconsistent pixels from BOTH the RGB
        # numerator and the incoming-weight denominator. It is not a BEV mask.
        aligned, weight = bilinear_forward_splat(history_image, flow_fwd, valid, normalize=True)
        # Uncovered pixels are zero; collisions are divided by incoming weight.
        return {"aligned_image": aligned, "alignment_mask": weight > 0}
