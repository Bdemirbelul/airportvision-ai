"""Temporal evidence. Scores here are proposed formulas, not measured probabilities."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from app.schemas.common import ApiModel

CompensationStatus = Literal["compensated", "uncompensated", "invalid"]


class MotionStepEvidence(ApiModel):
    """One step from the previous observation to this timestamp."""

    timestamp_sec: float = Field(ge=0)
    dt_sec: float | None = Field(default=None, gt=0)
    status: CompensationStatus
    raw_velocity_px_s: tuple[float, float] | None = None
    compensated_velocity_px_s: tuple[float, float] | None = None
    compensated_speed_diagonals_per_sec: float | None = None
    zone_label: str | None = None
    reason: str = ""


class EvidenceTerm(ApiModel):
    """One channel supplied by the caller. A missing support value is not a zero."""

    name: str = Field(min_length=1)
    support: float | None = Field(default=None, ge=0, le=1)
    conflict: float = Field(default=0, ge=0, le=1)
    weight: float = Field(default=1, ge=0)
    required: bool = False


class Hypothesis(ApiModel):
    """A named activity hypothesis. The name is not inferred from airport geometry."""

    name: str = Field(min_length=1)
    terms: list[EvidenceTerm] = Field(min_length=1)


class HypothesisScore(ApiModel):
    name: str
    confidence: float | None = Field(default=None, ge=0, le=1)
    abstained: bool
    reason: str


class ActivityDecision(ApiModel):
    """The chosen hypothesis, or an abstention with no default activity filled in."""

    activity: str | None = None
    confidence: float | None = Field(default=None, ge=0, le=1)
    abstained: bool
    reasons: list[str] = Field(default_factory=list)
    hypotheses: list[HypothesisScore] = Field(default_factory=list)


class TemporalEvidence(ApiModel):
    """Motion, zone, and uncertainty for one local track.

    ``local_track_id`` exists only inside the series that produced this record.
    It is not a persistent identity from the annotation file.
    """

    local_track_id: str = Field(min_length=1)
    label: str = Field(min_length=1)
    steps: list[MotionStepEvidence] = Field(default_factory=list)
    motion_consistency: float | None = Field(default=None, ge=0, le=1)
    consistency_resultant: float | None = Field(default=None, ge=0, le=1)
    consistency_speed_cv: float | None = Field(default=None, ge=0)
    zone_label: str | None = None
    zone_reason: str = ""
    calibration_reliability: float | None = Field(default=None, ge=0, le=1)
    uncertainty: float | None = Field(default=None, ge=0, le=1)
    abstained: bool = True
    reasons: list[str] = Field(default_factory=list)
    hypotheses: list[Hypothesis] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
