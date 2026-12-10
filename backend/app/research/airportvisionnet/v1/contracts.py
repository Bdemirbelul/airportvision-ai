"""Protocols for modules that sit beside the RGB detector.

Implementations live in ``imaging``, ``motion``, ``temporal``, ``tracking``,
and ``scene``. ``unavailable`` still raises. The detector does not call these
protocols, and none of them invent neural detections. A stationary aircraft
remains representable from a single RGB frame.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import torch


class NotInThisPackage(RuntimeError):
    """A future image-processing or temporal module was called from v1."""


def unavailable(name: str) -> None:
    raise NotInThisPackage(f"{name} is specified as a contract only. v1 does not compute it.")


@runtime_checkable
class MotionFrontend(Protocol):
    """Grayscale conversion, frame difference, morphology, and optical flow."""

    def motion_mask(self, frames: torch.Tensor) -> torch.Tensor:
        """Spatial mask aligned with the current frame. Not a detection list."""


@runtime_checkable
class TemporalFusion(Protocol):
    """Fuse a feature pyramid with an optional previous pyramid."""

    def fuse(self, current: tuple[torch.Tensor, ...], previous: tuple[torch.Tensor, ...] | None) -> tuple[torch.Tensor, ...]:
        """Return features at the same strides. ``previous`` may be absent."""


@runtime_checkable
class Tracker(Protocol):
    def update(self, detections: list[dict[str, torch.Tensor]]) -> list[dict[str, torch.Tensor]]:
        """Associate detections across time. Identity is not invented here."""


@runtime_checkable
class Segmenter(Protocol):
    def segment(self, features: tuple[torch.Tensor, ...]) -> torch.Tensor:
        """Semantic map. Not implemented in the v1 detector."""


@runtime_checkable
class ZoneGeometry(Protocol):
    def zones(self, image_size: tuple[int, int]) -> torch.Tensor:
        """Airport-zone polygons in image coordinates."""


@runtime_checkable
class SceneIntelligence(Protocol):
    def describe(self, detections: list[dict[str, torch.Tensor]]) -> dict[str, object]:
        """Scene summary built from detections. Not computed by the detector."""
