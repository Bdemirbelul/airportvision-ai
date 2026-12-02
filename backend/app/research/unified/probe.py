"""Readiness probe for masked detection and segmentation losses.

This module is not AirportVisionNet and it does not load YOLO weights.
"""

from __future__ import annotations

import torch
from torch import nn


def masked_task_loss(detection: torch.Tensor, segmentation: torch.Tensor, detection_mask: torch.Tensor, segmentation_mask: torch.Tensor) -> torch.Tensor:
    """L = 1 * m_det * L_det + 1 * m_seg * L_seg.

    A missing task contributes nothing. It is not a zero-target negative.
    """
    return detection_mask.to(detection.dtype) * detection + segmentation_mask.to(segmentation.dtype) * segmentation


class ReadinessProbe(nn.Module):
    """A two-layer convolution used only to prove that a masked loss backpropagates."""

    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Conv2d(3, 4, kernel_size=3, padding=1)
        self.score = nn.Conv2d(4, 1, kernel_size=1)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.score(torch.relu(self.features(images))).mean()
