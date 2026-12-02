"""Module boundaries. Implementations may be swapped without changing production jobs."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from app.research.evidence import ActivityDecision, TemporalEvidence
from app.research.observation import CameraMotion, FrameObservation


@runtime_checkable
class ScenePerception(Protocol):
    """Pixels and polygons become a frame observation. This is not a trained segmenter."""

    def observe(self, frame: FrameObservation) -> FrameObservation:
        """Return regions and objects for one frame. Do not invent tracks."""


@runtime_checkable
class CameraMotionEstimator(Protocol):
    """Estimate how the image moved between two frames. An absent estimate stays absent."""

    def estimate(self, previous: FrameObservation, current: FrameObservation) -> CameraMotion:
        """Return a homography only when one was estimated. Do not assume a fixed airport camera."""


@runtime_checkable
class FlowAnalyzer(Protocol):
    """Separate camera motion from residual object motion. Residual motion is not ground speed."""

    def compensate(self, previous: tuple[float, float], current: tuple[float, float], camera: CameraMotion, dt_sec: float, width: int, height: int):
        """Return camera-compensated image velocity, or an uncompensated status."""


@runtime_checkable
class TrajectoryFeatures(Protocol):
    """Turn per-frame observations into temporal evidence. Track ids are local, not persistent."""

    def extract(self, frames: list[FrameObservation], track_id: str) -> TemporalEvidence:
        """Summarize one local track. Abstain when the series is too short."""


@runtime_checkable
class ActivityInference(Protocol):
    """Score activity hypotheses from evidence. A weak score abstains."""

    def infer(self, evidence: TemporalEvidence) -> ActivityDecision:
        """Return a hypothesis or an abstention. Do not emit knots or a runway number."""


@runtime_checkable
class ReliabilityModel(Protocol):
    """Combine calibration and motion quality. Missing inputs stay missing."""

    def assess(self, camera: CameraMotion, evidence: TemporalEvidence) -> float | None:
        """Return a reliability in 0..1, or None when a required input is absent."""
