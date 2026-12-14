import torch


def _check_inputs(value, flow, valid):
    if value.dim() != 4:
        raise ValueError(f"value must be [B,C,H,W], got {value.shape}")
    if flow.dim() != 4 or flow.shape[1] != 2:
        raise ValueError(f"flow must be [B,2,H,W], got {flow.shape}")
    if value.shape[0] != flow.shape[0] or value.shape[-2:] != flow.shape[-2:]:
        raise ValueError(f"value/flow shape mismatch: {value.shape} vs {flow.shape}")
    if valid.dim() == 4 and valid.shape[1] == 1:
        valid = valid[:, 0]
    if valid.shape != flow.shape[:1] + flow.shape[-2:]:
        raise ValueError(f"valid must be [B,H,W], got {valid.shape}")
    return valid.bool() & torch.isfinite(flow).all(dim=1)


def _pixel_coordinates(flow):
    batch, _, height, width = flow.shape
    yy, xx = torch.meshgrid(
        torch.arange(height, device=flow.device, dtype=flow.dtype),
        torch.arange(width, device=flow.device, dtype=flow.dtype),
        indexing="ij",
    )
    safe_flow = torch.where(torch.isfinite(flow), flow, torch.zeros_like(flow))
    x = xx.unsqueeze(0).expand(batch, -1, -1) + safe_flow[:, 0]
    y = yy.unsqueeze(0).expand(batch, -1, -1) + safe_flow[:, 1]
    return x, y


def bilinear_forward_splat(value, flow, valid, normalize):
    """Forward-splat source pixels with bilinear weights.

    ``normalize=True`` is used for semantic/image features. ``False`` is used
    for event tensors so that event mass is additive rather than averaged.
    """
    valid = _check_inputs(value, flow, valid)
    batch, channels, height, width = value.shape
    x, y = _pixel_coordinates(flow)
    x0 = torch.floor(x)
    y0 = torch.floor(y)
    x1 = x0 + 1
    y1 = y0 + 1

    output = value.new_zeros(channels, batch * height * width)
    weight_sum = value.new_zeros(1, batch * height * width)
    batch_offset = torch.arange(batch, device=value.device).view(batch, 1, 1) * height * width

    for xi, yi, weight in (
        (x0, y0, (x1 - x) * (y1 - y)),
        (x1, y0, (x - x0) * (y1 - y)),
        (x0, y1, (x1 - x) * (y - y0)),
        (x1, y1, (x - x0) * (y - y0)),
    ):
        inside = valid & (xi >= 0) & (xi < width) & (yi >= 0) & (yi < height)
        weight = weight * inside.to(weight.dtype)
        linear = (yi.clamp(0, height - 1).long() * width + xi.clamp(0, width - 1).long())
        linear = linear + batch_offset
        flat_index = linear.reshape(1, -1)
        flat_weight = weight.reshape(1, -1)
        weighted = (value * weight.unsqueeze(1)).permute(1, 0, 2, 3).reshape(channels, -1)
        output.scatter_add_(1, flat_index.expand(channels, -1), weighted)
        weight_sum.scatter_add_(1, flat_index, flat_weight)

    output = output.view(channels, batch, height, width).permute(1, 0, 2, 3).contiguous()
    weight_sum = weight_sum.view(batch, 1, height, width)
    if normalize:
        # Normalize by all participating spatial weights, including tiny positive
        # masses. Empty destinations remain zero without dividing by zero.
        denominator = torch.where(weight_sum > 0, weight_sum, torch.ones_like(weight_sum))
        output = output / denominator
    return output, weight_sum


def depth_forward_splat(depth, flow, valid, dmin, dmax):
    """Nearest-pixel forward DepthSplat with a scatter-min Z-buffer."""
    try:
        from torch_scatter import scatter_min
    except ImportError as exc:
        raise ImportError("DepthSplat requires the existing torch_scatter dependency") from exc

    if depth.dim() == 4 and depth.shape[1] == 1:
        depth = depth[:, 0]
    valid = _check_inputs(depth.unsqueeze(1), flow, valid)
    batch, height, width = depth.shape
    x, y = _pixel_coordinates(flow)
    xi = torch.round(x).long()
    yi = torch.round(y).long()
    inside = (xi >= 0) & (xi < width) & (yi >= 0) & (yi < height)
    keep = valid & inside & torch.isfinite(depth) & (depth >= dmin) & (depth < dmax)

    offset = torch.arange(batch, device=depth.device).view(batch, 1, 1) * height * width
    linear = yi.clamp(0, height - 1) * width + xi.clamp(0, width - 1) + offset
    source = torch.where(keep, depth, torch.full_like(depth, float(dmax))).reshape(-1)
    index = linear.reshape(-1)
    output = torch.full(
        (batch * height * width,), float(dmax), device=depth.device, dtype=depth.dtype
    )
    splatted, _ = scatter_min(source, index, dim=0, out=output)
    splatted = splatted.reshape(batch, height, width)
    target_valid = torch.isfinite(splatted) & (splatted < float(dmax))
    splatted = torch.where(target_valid, splatted, torch.full_like(splatted, float(dmax)))
    return splatted, target_valid
