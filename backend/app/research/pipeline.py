"""Baseline adapter and proposed evidence builder.

``run_baseline`` returns the existing ``extract_motions`` objects. It does not
reimplement them. The proposed builder writes a separate ``TemporalEvidence``
and does not change those objects or the activity-rule output.
"""

from __future__ import annotations

from dataclasses import dataclass

from app.research.evidence import ActivityDecision, MotionStepEvidence, TemporalEvidence
from app.research.formulas import (
    DEFAULT_PARAMETERS,
    FormulaParameters,
    associate_zone,
    calibration_reliability,
    compensate_motion,
    decide_activity,
    motion_consistency,
)
from app.research.observation import Box, CameraMotion, FrameObservation, ObjectObservation
from app.schemas.analysis import TrackObservation
from app.schemas.zones import ZoneRecord
from app.services.activity_features import TrackMotion, extract_motions

EVIDENCE_NOTES = (
    "Compensated velocity is image motion after the supplied homography. It is not ground speed in knots.",
    "Boxes, labels, and detector confidences are observations. They are not ground truth.",
    "local_track_id is local to this series. A null annotation group_id is not turned into a track.",
    "Uncertainty is 1 minus calibration reliability when that reliability exists. It is not a calibrated probability.",
)


def run_baseline(
    tracks: list[TrackObservation],
    zones: list[ZoneRecord],
    *,
    frame_width: int,
    frame_height: int,
    gap_sec: float = 1.0,
) -> list[TrackMotion]:
    """Existing image-plane motion features, unchanged."""

    return extract_motions(tracks, zones, frame_width=frame_width, frame_height=frame_height, gap_sec=gap_sec)


def evidence_from_frames(
    frames: list[FrameObservation],
    local_track_id: str,
    parameters: FormulaParameters = DEFAULT_PARAMETERS,
) -> TemporalEvidence:
    """Build proposed evidence for one local id. Does not call the detector or the rule classifier."""

    selected: list[tuple[FrameObservation, ObjectObservation]] = []
    for frame in frames:
        for obj in frame.objects:
            if obj.local_id == local_track_id:
                selected.append((frame, obj))
                break
    selected.sort(key=lambda item: (item[0].timestamp_sec, item[0].frame_index))
    label = selected[-1][1].label if selected else "unknown"
    steps: list[MotionStepEvidence] = []
    for index in range(1, len(selected)):
        previous_frame, previous_object = selected[index - 1]
        current_frame, current_object = selected[index]
        previous_point = _center(previous_object.box)
        current_point = _center(current_object.box)
        dt = current_frame.timestamp_sec - previous_frame.timestamp_sec
        if previous_point is None or current_point is None:
            step = MotionStepEvidence(timestamp_sec=current_frame.timestamp_sec, status="invalid", reason="no box center")
        else:
            step = compensate_motion(
                previous_point,
                current_point,
                current_frame.camera,
                dt,
                current_frame.width,
                current_frame.height,
                parameters,
            )
            step = step.model_copy(update={"timestamp_sec": current_frame.timestamp_sec})
        anchor = _bottom_center(current_object.box)
        if anchor is None:
            zone_label, zone_reason = None, "no box anchor for zone association"
        else:
            zone_label, zone_reason = associate_zone(anchor, current_frame.regions, parameters)
        steps.append(step.model_copy(update={"zone_label": zone_label, "reason": _join(step.reason, zone_reason)}))

    velocities = [step.compensated_velocity_px_s if step.status == "compensated" else None for step in steps]
    if steps and any(step.status != "compensated" for step in steps):
        consistency, resultant, cv, consistency_reason = None, None, None, "compensation unavailable for at least one step"
    else:
        consistency, resultant, cv, consistency_reason = motion_consistency(velocities, parameters)
    zone_label, zone_reason = _majority_zone(steps)
    reliability, reliability_reason = calibration_reliability(selected[-1][0].camera if selected else None, parameters)
    reasons = [reason for reason in (consistency_reason, reliability_reason) if reason]
    abstained = consistency is None
    if abstained and consistency_reason not in reasons:
        reasons.append(consistency_reason)
    return TemporalEvidence(
        local_track_id=local_track_id,
        label=label,
        steps=steps,
        motion_consistency=consistency,
        consistency_resultant=resultant,
        consistency_speed_cv=cv,
        zone_label=zone_label,
        zone_reason=zone_reason,
        calibration_reliability=reliability,
        uncertainty=None if reliability is None else 1.0 - reliability,
        abstained=abstained,
        reasons=[reason for reason in reasons if reason],
        notes=list(EVIDENCE_NOTES),
    )


def _boxes(frame: FrameObservation) -> list[tuple[float, float, float, float]]:
    boxes: list[tuple[float, float, float, float]] = []
    for obj in frame.objects:
        if obj.box is None:
            continue
        boxes.append((obj.box.x1, obj.box.y1, obj.box.x2, obj.box.y2))
    return boxes


def _center(box: Box | None) -> tuple[float, float] | None:
    if box is None:
        return None
    return (box.x1 + box.x2) / 2, (box.y1 + box.y2) / 2


def _bottom_center(box: Box | None) -> tuple[float, float] | None:
    if box is None:
        return None
    return (box.x1 + box.x2) / 2, box.y2


def _majority_zone(steps: list[MotionStepEvidence]) -> tuple[str | None, str]:
    counts: dict[str, int] = {}
    for step in steps:
        if step.zone_label:
            counts[step.zone_label] = counts.get(step.zone_label, 0) + 1
    if not counts:
        return None, "no step has a zone"
    best = max(counts.values())
    leaders = [label for label, count in counts.items() if count == best]
    if len(leaders) > 1:
        return None, "zone counts tie"
    return leaders[0], "majority of step zones"


def _join(left: str, right: str) -> str:
    return "; ".join(part for part in (left, right) if part)


@dataclass
class ResearchPipeline:
    """Production baseline plus the proposed evidence path.

    Scene perception and camera estimation are pass-throughs in this sprint:
    the caller supplies regions and a homography. This object does not invent either.
    """

    parameters: FormulaParameters = DEFAULT_PARAMETERS

    def observe(self, frame: FrameObservation) -> FrameObservation:
        return frame

    def estimate(self, previous: FrameObservation, current: FrameObservation) -> CameraMotion:
        """Use background features when both frames name a readable image. Otherwise keep the stored motion."""

        if previous.image_path and current.image_path:
            from app.research.camera_motion import estimate_from_paths

            previous_boxes = _boxes(previous)
            current_boxes = _boxes(current)
            motion = estimate_from_paths(previous.image_path, current.image_path, previous_boxes, current_boxes)
            if motion.status != "unavailable" or "could not be read" not in motion.note:
                return motion
        return current.camera

    def compensate(self, previous, current, camera, dt_sec, width, height) -> MotionStepEvidence:
        return compensate_motion(previous, current, camera, dt_sec, width, height, self.parameters)

    def extract(self, frames: list[FrameObservation], track_id: str) -> TemporalEvidence:
        return evidence_from_frames(frames, track_id, self.parameters)

    def infer(self, evidence: TemporalEvidence) -> ActivityDecision:
        return decide_activity(evidence.hypotheses, self.parameters)

    def assess(self, camera: CameraMotion, evidence: TemporalEvidence) -> float | None:
        del evidence
        value, _reason = calibration_reliability(camera, self.parameters)
        return value

