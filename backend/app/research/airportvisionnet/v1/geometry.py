"""Box geometry, distributional distances, and overlap.

Distances are recovered as the expected bin index of a categorical
distribution. The reference point is the feature-cell center plus a half-cell
offset, so a box whose center misses every cell center is still representable.
Targets outside ``[0, reg_max]`` are not clamped by these functions.
"""

from __future__ import annotations

import math

import torch


def level_centers(stride: int, height: int, width: int, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    if stride <= 0 or height % stride or width % stride:
        raise ValueError("Feature stride must divide the image size.")
    rows = height // stride
    cols = width // stride
    if dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        raise ValueError("Grid coordinates are generated in FP32 from a floating dtype.")
    # Feature maps may be FP16 or BF16. Cell coordinates stay FP32 so a half-pixel
    # offset is not quantized onto the low-precision grid.
    ys = (torch.arange(rows, device=device, dtype=torch.float32) + 0.5) * stride
    xs = (torch.arange(cols, device=device, dtype=torch.float32) + 0.5) * stride
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    return grid_y, grid_x


def expected_bins(logits: torch.Tensor, reg_max: int) -> torch.Tensor:
    """``logits`` is ``(N, 4, reg_max + 1)`` or ``(B, 4 * bins, H, W)``. Returns bin expectations."""
    logits = logits.float()
    bins = reg_max + 1
    if logits.shape[-3] == 4 * bins and logits.ndim == 4:
        batch, _, height, width = logits.shape
        reshaped = logits.view(batch, 4, bins, height, width)
        prob = reshaped.softmax(dim=2)
        index = torch.arange(bins, device=logits.device, dtype=torch.float32).view(1, 1, bins, 1, 1)
        return (prob * index).sum(dim=2)
    if logits.ndim != 3 or logits.shape[-1] != bins or logits.shape[-2] != 4:
        raise ValueError(f"Distance logits have shape {tuple(logits.shape)}, expected bins {bins}.")
    prob = logits.softmax(dim=-1)
    index = torch.arange(bins, device=logits.device, dtype=torch.float32)
    return (prob * index).sum(dim=-1)


def level_boxes(
    distance_logits: torch.Tensor,
    offset_logits: torch.Tensor,
    stride: int,
    reg_max: int,
    unit_scale: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Decode one level to xyxy boxes, bounded offsets, and expected bin distances.

    Boxes have shape ``(B, 4, H, W)`` in pixel coordinates of the network input.
    ``unit_scale`` 1 keeps v1.0 stride units. A reference-frame model passes
    ``canvas / reference`` so one bin is one reference-canvas stride.
    The sub-cell offset stays in current-canvas stride fractions. It is not scaled.
    """
    if unit_scale <= 0:
        raise ValueError("Distance unit scale must be positive.")
    distance_logits = distance_logits.float()
    offset_logits = offset_logits.float()
    batch, _, height, width = distance_logits.shape
    image_h = height * stride
    image_w = width * stride
    distances = expected_bins(distance_logits, reg_max)
    offset = torch.tanh(offset_logits) * 0.5
    grid_y, grid_x = level_centers(stride, image_h, image_w, distance_logits.device, distance_logits.dtype)
    ref_x = grid_x.unsqueeze(0) + offset[:, 0] * stride
    ref_y = grid_y.unsqueeze(0) + offset[:, 1] * stride
    span = float(stride) * float(unit_scale)
    x1 = ref_x - distances[:, 0] * span
    y1 = ref_y - distances[:, 1] * span
    x2 = ref_x + distances[:, 2] * span
    y2 = ref_y + distances[:, 3] * span
    boxes = torch.stack((x1, y1, x2, y2), dim=1)
    if boxes.shape[0] != batch:
        raise RuntimeError("Decoded batch does not match the logits.")
    return boxes, offset, distances


def flat_boxes(boxes: torch.Tensor) -> torch.Tensor:
    """``(B, 4, H, W)`` or ``(4, H, W)`` to ``(N, 4)``."""
    if boxes.ndim == 3:
        return boxes.permute(1, 2, 0).reshape(-1, 4)
    if boxes.ndim == 4:
        return boxes.permute(0, 2, 3, 1).reshape(-1, 4)
    raise ValueError("Boxes must be level maps.")


def box_iou(first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
    """Pairwise IoU. ``first`` is ``(N, 4)`` and ``second`` is ``(M, 4)``."""
    first = first.float()
    second = second.float()
    if first.numel() == 0 or second.numel() == 0:
        return first.new_zeros((first.shape[0], second.shape[0]))
    lt = torch.maximum(first[:, None, :2], second[None, :, :2])
    rb = torch.minimum(first[:, None, 2:], second[None, :, 2:])
    inter = (rb - lt).clamp(min=0).prod(dim=-1)
    area_first = (first[:, 2] - first[:, 0]).clamp(min=0) * (first[:, 3] - first[:, 1]).clamp(min=0)
    area_second = (second[:, 2] - second[:, 0]).clamp(min=0) * (second[:, 3] - second[:, 1]).clamp(min=0)
    union = area_first[:, None] + area_second[None, :] - inter
    return inter / union.clamp(min=1e-6)


def giou_loss(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Per-box generalized IoU loss. Both arguments are ``(N, 4)``."""
    prediction = prediction.float()
    target = target.float()
    if prediction.numel() == 0:
        return prediction.new_zeros((0,))
    lt = torch.maximum(prediction[:, :2], target[:, :2])
    rb = torch.minimum(prediction[:, 2:], target[:, 2:])
    inter = (rb - lt).clamp(min=0).prod(dim=-1)
    area_p = (prediction[:, 2] - prediction[:, 0]).clamp(min=0) * (prediction[:, 3] - prediction[:, 1]).clamp(min=0)
    area_t = (target[:, 2] - target[:, 0]).clamp(min=0) * (target[:, 3] - target[:, 1]).clamp(min=0)
    union = area_p + area_t - inter
    iou = inter / union.clamp(min=1e-6)
    enclose_lt = torch.minimum(prediction[:, :2], target[:, :2])
    enclose_rb = torch.maximum(prediction[:, 2:], target[:, 2:])
    enclose = (enclose_rb - enclose_lt).clamp(min=0).prod(dim=-1)
    return 1.0 - (iou - (enclose - union) / enclose.clamp(min=1e-6))


def ciou_loss(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Complete IoU loss. Center distance is inside the enclosing box.

    The aspect-ratio weight is detached. A zero-area side is clamped away from
    the arctangent so an empty prediction stays finite.
    """
    prediction = prediction.float()
    target = target.float()
    if prediction.numel() == 0:
        return prediction.new_zeros((0,))
    lt = torch.maximum(prediction[:, :2], target[:, :2])
    rb = torch.minimum(prediction[:, 2:], target[:, 2:])
    inter = (rb - lt).clamp(min=0).prod(dim=-1)
    area_p = (prediction[:, 2] - prediction[:, 0]).clamp(min=0) * (prediction[:, 3] - prediction[:, 1]).clamp(min=0)
    area_t = (target[:, 2] - target[:, 0]).clamp(min=0) * (target[:, 3] - target[:, 1]).clamp(min=0)
    union = area_p + area_t - inter
    iou = inter / union.clamp(min=1e-6)
    enclose_lt = torch.minimum(prediction[:, :2], target[:, :2])
    enclose_rb = torch.maximum(prediction[:, 2:], target[:, 2:])
    c2 = ((enclose_rb - enclose_lt) ** 2).sum(dim=-1).clamp(min=1.0e-6)
    center_p = (prediction[:, :2] + prediction[:, 2:]) * 0.5
    center_t = (target[:, :2] + target[:, 2:]) * 0.5
    rho2 = ((center_p - center_t) ** 2).sum(dim=-1)
    width_p = (prediction[:, 2] - prediction[:, 0]).clamp(min=1.0e-6)
    height_p = (prediction[:, 3] - prediction[:, 1]).clamp(min=1.0e-6)
    width_t = (target[:, 2] - target[:, 0]).clamp(min=1.0e-6)
    height_t = (target[:, 3] - target[:, 1]).clamp(min=1.0e-6)
    aspect = (4.0 / (math.pi ** 2)) * (torch.atan(width_t / height_t) - torch.atan(width_p / height_p)) ** 2
    alpha = (aspect / (1.0 - iou + aspect).clamp(min=1.0e-6)).detach()
    return 1.0 - iou + rho2 / c2 + alpha * aspect


def sides_from_reference(
    box: torch.Tensor,
    ref_x: torch.Tensor,
    ref_y: torch.Tensor,
    stride: int,
    unit_scale: float = 1.0,
) -> torch.Tensor:
    """Left, top, right, bottom distances in bin units. Does not clamp.

    ``unit_scale`` matches ``level_boxes``. The reference point is in current
    canvas pixels. Dividing by ``stride * unit_scale`` yields reference stride
    units when ``unit_scale`` is ``canvas / reference``.
    """
    if unit_scale <= 0:
        raise ValueError("Distance unit scale must be positive.")
    box = box.float()
    ref_x = ref_x.float()
    ref_y = ref_y.float()
    span = float(stride) * float(unit_scale)
    x1, y1, x2, y2 = box.unbind(-1)
    return torch.stack(((ref_x - x1) / span, (ref_y - y1) / span, (x2 - ref_x) / span, (y2 - ref_y) / span), dim=-1)


def representable(sides: torch.Tensor, reg_max: int) -> bool:
    """True when every side lies in ``[0, reg_max]`` without clamping."""
    return bool(torch.isfinite(sides).all() and float(sides.min()) >= -1e-4 and float(sides.max()) <= reg_max + 1e-4)


def sides_representable(sides: torch.Tensor, reg_max: int) -> torch.Tensor:
    """Per-row representability. ``sides`` is ``(..., 4)`` and the result has the leading shape."""
    finite = torch.isfinite(sides).all(dim=-1)
    return finite & (sides >= -1.0e-4).all(dim=-1) & (sides <= reg_max + 1.0e-4).all(dim=-1)


def centered_scale_iou(scale: float) -> float:
    """IoU of a box with the copy scaled about its center.

    A regression head that emits the same stride-unit distances after the
    canvas grows by ``1 / scale`` decodes to this overlap when the center is
    unchanged. ``scale`` of 640/960 is 4/9, which is below the AP50 threshold.
    """
    if scale <= 0:
        raise ValueError("Scale must be positive.")
    half = 50.0 * float(scale)
    prediction = torch.tensor([[50.0 - half, 50.0 - half, 50.0 + half, 50.0 + half]])
    target = torch.tensor([[0.0, 0.0, 100.0, 100.0]])
    return float(aligned_iou(prediction, target)[0])


def aligned_iou(first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
    """IoU of paired boxes. Both arguments are ``(N, 4)`` in FP32."""
    first = first.float()
    second = second.float()
    if first.numel() == 0:
        return first.new_zeros((0,))
    lt = torch.maximum(first[:, :2], second[:, :2])
    rb = torch.minimum(first[:, 2:], second[:, 2:])
    inter = (rb - lt).clamp(min=0).prod(dim=-1)
    area_first = (first[:, 2] - first[:, 0]).clamp(min=0) * (first[:, 3] - first[:, 1]).clamp(min=0)
    area_second = (second[:, 2] - second[:, 0]).clamp(min=0) * (second[:, 3] - second[:, 1]).clamp(min=0)
    return inter / (area_first + area_second - inter).clamp(min=1e-6)
