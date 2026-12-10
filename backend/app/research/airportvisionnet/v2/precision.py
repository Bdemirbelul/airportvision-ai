"""Coordinate, Gaussian, and geometry-loss checks for the v0.2 decoder.

These functions describe the mathematics of the current decoder. They do not
change the forward. Sigma is a fraction of the network input, matching
``attention_target_nll``. Box centers use the same edge coordinate as the
annotation converter: 0 is the left or top edge of the image.
"""

from __future__ import annotations

import torch

from app.research.airportvisionnet.loss import giou_loss
from app.research.airportvisionnet.v2.boxes import cxcywh_to_xyxy, xyxy_to_cxcywh


def round_trip(boxes: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """Pixel xyxy to normalized cxcywh and back, without the loss clamp."""
    if height <= 0 or width <= 0:
        raise ValueError("Image size must be positive.")
    return cxcywh_to_xyxy(xyxy_to_cxcywh(boxes, height, width), height, width)


def cell_center_px(index: int, cells: int, image_size: int) -> float:
    """Pixel coordinate of attention cell ``index`` on one axis.

    ``token_coordinates`` uses ``(index + 0.5) / cells``. Multiplying by the
    image size puts that center on the same edge coordinate as a box center.
    """
    if cells <= 0 or image_size <= 0:
        raise ValueError("Cell count and image size must be positive.")
    if index < 0 or index >= cells:
        raise ValueError("Cell index is outside the grid.")
    return (index + 0.5) / cells * image_size


def gaussian_target(coordinates: torch.Tensor, centers: torch.Tensor, sigma: float) -> torch.Tensor:
    """Normalized discrete Gaussian, the same target as ``attention_target_nll``.

    Returns ``(queries, tokens)``. Each row sums to one.
    """
    if sigma <= 0:
        raise ValueError("Attention sigma must be positive.")
    if coordinates.ndim != 2 or centers.ndim != 2 or coordinates.shape[-1] != 2 or centers.shape[-1] != 2:
        raise ValueError("Gaussian target expects (tokens, 2) coordinates and (queries, 2) centers.")
    delta = coordinates.unsqueeze(0) - centers.unsqueeze(1)
    log_target = -0.5 * delta.square().sum(-1) / (sigma * sigma)
    log_target = log_target - torch.logsumexp(log_target, dim=-1, keepdim=True)
    return log_target.exp()


def lattice_bias_px(
    centers: torch.Tensor,
    coordinates: torch.Tensor,
    sigma: float,
    image_size: int,
) -> torch.Tensor:
    """Source-pixel distance between a center and the discrete Gaussian mean.

    This is the center error of a perfect attention match to the current
    target. It is a property of the token lattice and sigma, not of a trained
    model. ``image_size`` is the network input, which is the source size when
    the 640 load is 1:1.
    """
    if image_size <= 0:
        raise ValueError("Image size must be positive.")
    target = gaussian_target(coordinates, centers, sigma)
    expectation = torch.matmul(target, coordinates)
    return (expectation - centers).norm(dim=-1) * image_size


def normalized_area(width_px: float, height_px: float, image_size: int) -> float:
    """Box area in the normalized coordinates used by the training GIoU."""
    if image_size <= 0:
        raise ValueError("Image size must be positive.")
    return (width_px / image_size) * (height_px / image_size)


def huber(value: torch.Tensor, delta: float) -> torch.Tensor:
    """Huber residual. Quadratic inside ``delta``, then linear so the gradient stays bounded."""
    if delta <= 0:
        raise ValueError("Huber delta must be positive.")
    magnitude = value.abs()
    quadratic = 0.5 * value.square()
    linear = delta * (magnitude - 0.5 * delta)
    return torch.where(magnitude <= delta, quadratic, linear)


def relative_center_huber(
    prediction: torch.Tensor,
    target: torch.Tensor,
    epsilon_x: float,
    epsilon_y: float,
    delta: float = 1.0,
) -> torch.Tensor:
    """Size-relative center error, one value per box.

    ``epsilon_x`` and ``epsilon_y`` are the smallest denominators, in the same
    units as the boxes. One image pixel is the floor used in training, so a
    half-pixel annotation cannot divide the residual by less than a pixel.
    ``delta`` is 1: the quadratic region ends when the error reaches the
    floored object width or height, and the gradient then stays at unit slope.
    """
    if epsilon_x <= 0 or epsilon_y <= 0:
        raise ValueError("Relative center floors must be positive.")
    if prediction.shape != target.shape or prediction.shape[-1] != 4:
        raise ValueError("Relative center loss expects matching (..., 4) boxes.")
    dx = (prediction[..., 0] - target[..., 0]) / target[..., 2].clamp(min=epsilon_x)
    dy = (prediction[..., 1] - target[..., 1]) / target[..., 3].clamp(min=epsilon_y)
    return huber(dx, delta) + huber(dy, delta)


def ramp_weight(step: int, warmup_end: int, ramp_steps: int, target: float) -> float:
    """Linear ramp from 0 at ``warmup_end`` to ``target`` after ``ramp_steps``."""
    if warmup_end < 0 or ramp_steps <= 0 or target < 0:
        raise ValueError("The ramp needs a non-negative warmup, a positive length, and a non-negative target.")
    if step < warmup_end:
        return 0.0
    progress = min(max((step - warmup_end) / ramp_steps, 0.0), 1.0)
    return float(target) * progress


def attention_power(weights: torch.Tensor, power: float) -> torch.Tensor:
    """Renormalized attention power. ``power`` 1 leaves a normalized map unchanged.

    This is ``softmax(power * log w)`` on probabilities that already sum to one.
    It is not a temperature on the pre-softmax logits.
    """
    if power <= 0:
        raise ValueError("Attention power must be positive.")
    if weights.ndim < 1:
        raise ValueError("Attention power expects a distribution over the last dimension.")
    sharpened = weights.clamp(min=1.0e-12).pow(power)
    return sharpened / sharpened.sum(dim=-1, keepdim=True).clamp(min=1.0e-12)


def attention_expectation(weights: torch.Tensor, coordinates: torch.Tensor) -> torch.Tensor:
    """Expected token coordinate. ``weights`` is ``(..., tokens)``."""
    if coordinates.ndim != 2 or coordinates.shape[-1] != 2:
        raise ValueError("Coordinates are (tokens, 2).")
    if weights.shape[-1] != coordinates.shape[0]:
        raise ValueError("Weights and coordinates describe different tokens.")
    return torch.matmul(weights, coordinates)


def mode_local_expectation(
    weights: torch.Tensor,
    coordinates: torch.Tensor,
    sigma_px: float,
    image_size: int,
) -> torch.Tensor:
    """Expectation inside a Gaussian window centered on the attention mode.

    The mode index is a discrete selection. Gradients flow through the weights
    and not through which token was chosen. ``sigma_px`` is in source pixels
    on a 1:1 load.
    """
    if sigma_px <= 0 or image_size <= 0:
        raise ValueError("The local window needs a positive width and image size.")
    if weights.ndim != 2:
        raise ValueError("Local expectation expects (queries, tokens).")
    peak = weights.argmax(dim=-1)
    mode = coordinates[peak]
    delta = coordinates.unsqueeze(0) - mode.unsqueeze(1)
    sigma = sigma_px / image_size
    window = torch.exp(-0.5 * delta.square().sum(-1) / (sigma * sigma))
    local = weights * window
    local = local / local.sum(dim=-1, keepdim=True).clamp(min=1.0e-12)
    return torch.matmul(local, coordinates)


def perfect_box_giou(width_px: float, height_px: float, image_size: int) -> float:
    """GIoU loss of a box matched to itself, in normalized coordinates.

    The shared GIoU divides by a union clamped at 1e-6. A perfect box whose
    normalized area is below that clamp cannot score zero.
    """
    if width_px < 0 or height_px < 0:
        raise ValueError("Box extent cannot be negative.")
    box = torch.tensor([[0.25, 0.25, width_px / image_size, height_px / image_size]])
    pixels = cxcywh_to_xyxy(box, 1, 1)
    return float(giou_loss(pixels, pixels)[0])
