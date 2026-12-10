"""Classical vision chain.

RGB frame, image processing, appearance and motion evidence, then optional
hooks for a caller-supplied detection list. This pipeline does not run
AirportVisionNet and does not invent boxes from randomly initialized weights.
Production inference is untouched.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from app.research.airportvisionnet.v1.motion.background import ExponentialBackground
from app.research.airportvisionnet.v1.motion.camera import CameraMotion
from app.research.airportvisionnet.v1.motion.difference import MotionHistory, frame_difference
from app.research.airportvisionnet.v1.spatial_features import SpatialEvidence, build_spatial_evidence


@dataclass
class PipelineObservation:
    evidence: SpatialEvidence
    motion_uncertain: bool
    detections: None
    background_updates: int


class VisionPipeline:
    def __init__(self, difference_threshold: float = 0.05) -> None:
        self.difference_threshold = difference_threshold
        self.background = ExponentialBackground(alpha=0.05, foreground_alpha=0.0)
        self.history = MotionHistory()
        self.previous: torch.Tensor | None = None
        self.previous_timestamp: float | None = None

    def reset(self) -> None:
        self.background.reset()
        self.history = MotionHistory()
        self.previous = None
        self.previous_timestamp = None

    def observe(
        self,
        frame: torch.Tensor,
        timestamp: float,
        *,
        camera: CameraMotion | None = None,
        coordinate_system: str = "source",
    ) -> PipelineObservation:
        uncertain = False
        if camera is not None and (camera.uncertain or not camera.accepted):
            uncertain = True
        motion = None
        if self.previous is not None and not uncertain:
            motion = frame_difference(
                frame,
                self.previous,
                timestamp=timestamp,
                previous_timestamp=self.previous_timestamp,
                threshold=self.difference_threshold,
                coordinate_system=coordinate_system,
                cleanup=False,
            )
            self.history.update(motion)
            foreground = motion.mask if motion.mask.ndim == 2 else None
            self.background.update(frame, foreground)
        else:
            self.background.update(frame, None)
            if camera is not None and uncertain:
                uncertain = True
        evidence = build_spatial_evidence(
            frame,
            previous=self.previous,
            timestamp=timestamp,
            previous_timestamp=self.previous_timestamp,
            coordinate_system=coordinate_system,
            motion=motion,
        )
        self.previous = frame.detach()
        self.previous_timestamp = timestamp
        return PipelineObservation(evidence, uncertain, None, self.background.updates)
