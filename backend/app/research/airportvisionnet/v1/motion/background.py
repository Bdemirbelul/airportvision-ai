"""Background models.

A running average and an exponential moving average both update from the
current grayscale frame. Pixels marked as foreground use a separate, smaller
step so a parked aircraft is not absorbed into the background. ``reset``
drops the estimate after a lighting change or a scene cut.
"""

from __future__ import annotations

import torch

from app.research.airportvisionnet.v1.imaging.color import rgb_to_gray


class ExponentialBackground:
    def __init__(self, alpha: float = 0.05, foreground_alpha: float = 0.0) -> None:
        if not 0 <= foreground_alpha <= alpha <= 1:
            raise ValueError("Foreground absorption must be slower than the background update, and both lie in [0, 1].")
        self.alpha = alpha
        self.foreground_alpha = foreground_alpha
        self.background: torch.Tensor | None = None
        self.updates = 0

    def reset(self) -> None:
        self.background = None
        self.updates = 0

    def update(self, frame: torch.Tensor, foreground: torch.Tensor | None = None) -> torch.Tensor:
        gray = rgb_to_gray(frame)
        if self.background is None or self.background.shape != gray.shape:
            self.background = gray.clone()
            self.updates = 1
            return self.background
        rate = torch.full_like(gray, self.alpha)
        if foreground is not None:
            rate = torch.where(foreground.bool(), torch.full_like(gray, self.foreground_alpha), rate)
        self.background = (1.0 - rate) * self.background + rate * gray
        self.updates += 1
        return self.background

    def foreground_mask(self, frame: torch.Tensor, threshold: float = 0.05) -> torch.Tensor:
        if self.background is None:
            raise RuntimeError("The background has not been initialized.")
        return (rgb_to_gray(frame) - self.background).abs() > threshold


class RunningAverageBackground:
    """Uniform average of frames seen since the last reset, with foreground held out."""

    def __init__(self) -> None:
        self.background: torch.Tensor | None = None
        self.count: torch.Tensor | None = None
        self.updates = 0

    def reset(self) -> None:
        self.background = None
        self.count = None
        self.updates = 0

    def update(self, frame: torch.Tensor, foreground: torch.Tensor | None = None) -> torch.Tensor:
        gray = rgb_to_gray(frame)
        if self.background is None or self.background.shape != gray.shape:
            self.background = gray.clone()
            self.count = torch.ones_like(gray)
            self.updates = 1
            return self.background
        assert self.count is not None
        use = torch.ones_like(gray, dtype=torch.bool) if foreground is None else ~foreground.bool()
        self.count = self.count + use.to(gray.dtype)
        self.background = torch.where(use, self.background + (gray - self.background) / self.count, self.background)
        self.updates += 1
        return self.background
