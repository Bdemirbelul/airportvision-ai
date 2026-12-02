"""Compare raw and robust trajectories on the stored MiG-29K analysis.

The clip is one development example. Scores printed here are measurements.
They are not a test accuracy, and the activity thresholds are not fitted to them.
"""

from __future__ import annotations

import json
from pathlib import Path

from app.research.formulas import compensate_motion, score_hypothesis
from app.research.robust_trajectory import ESTIMATORS, PRODUCTION_ESTIMATOR, path_diagnostics
from app.research.scene_engine import (
    SceneActivityEngine,
    activity_hypotheses,
    cameras_for_tracks,
    decide_summary,
    evaluate_against_annotations,
    transition_stability,
)
from app.research.scene_parameters import DEFAULT_SCENE_PARAMETERS
from app.research.trajectory import split_tracks
from app.schemas.analysis import StoredAnalysis
from app.schemas.zones import ZoneConfiguration

ROOT = Path(__file__).resolve().parents[1] / "data"
ANALYSIS = "d7296e71-372f-4271-8c63-fe25e380f9b3"
UPLOAD = "31130fff-9bf7-4cfd-93b4-22b57b714ce2"


def main() -> None:
    stored = StoredAnalysis.model_validate_json((ROOT / "analyses" / f"{ANALYSIS}.json").read_text(encoding="utf-8"))
    zones = ZoneConfiguration.model_validate_json((ROOT / "zones" / f"{UPLOAD}.json").read_text(encoding="utf-8"))
    annotations = json.loads((ROOT / "annotations" / "commons-mig29k.json").read_text(encoding="utf-8"))["annotations"]
    video = ROOT / "uploads" / f"{UPLOAD}.mp4"
    visible = [zone for zone in zones.zones if zone.visible]
    width = stored.job.frame_width or 0
    height = stored.job.frame_height or 0
    cameras = cameras_for_tracks(video, stored.tracks)
    prepared = [
        {
            "start_timestamp_sec": item["startTimestampSec"],
            "end_timestamp_sec": item["endTimestampSec"],
            "activity": item["activity"],
            "track_id": item.get("trackId"),
            "annotator_id": item["annotatorId"],
        }
        for item in annotations
    ]
    methods = {}
    intervals_by_method = {}
    for name in ESTIMATORS:
        summaries = split_tracks(
            stored.tracks,
            visible,
            cameras,
            frame_width=width,
            frame_height=height,
            metric_calibration=False,
            estimator=name,
        )
        engine = SceneActivityEngine(estimator=name)
        intervals, _events = engine.classify(
            stored.tracks,
            visible,
            stored.job.id,
            frame_width=width,
            frame_height=height,
            cameras=cameras,
            metric_calibration=False,
        )
        intervals_by_method[name] = intervals
        methods[name] = {
            "track_6": [_feature_row(summary) for summary in summaries if summary.track_id == "6"],
            "intervals": [_interval_row(item) for item in intervals],
            "unknown_rate": _unknown_rate(intervals),
            "transitions": transition_stability(intervals),
        }
    anchors = _anchors(stored, cameras, visible, width, height)
    evaluation = evaluate_against_annotations(intervals_by_method, prepared)
    statuses: dict[str, int] = {}
    for motion in cameras.values():
        statuses[motion.status] = statuses.get(motion.status, 0) + 1
    payload = {
        "analysis_id": stored.job.id,
        "production_estimator": PRODUCTION_ESTIMATOR,
        "thresholds": {
            "parked": DEFAULT_SCENE_PARAMETERS.parked_threshold,
            "taxi": DEFAULT_SCENE_PARAMETERS.taxi_threshold,
            "runway": DEFAULT_SCENE_PARAMETERS.runway_threshold,
        },
        "thresholds_fitted_to_this_clip": False,
        "accuracy_established": False,
        "ground_truth_note": evaluation["ground_truth_note"],
        "annotator_count": evaluation["annotator_count"],
        "annotation_count": evaluation["annotation_count"],
        "camera_motion_counts": statuses,
        "anchor_comparison": anchors,
        "methods": methods,
        "evaluation": {
            name: {
                "abstention_rate": row["abstention_rate"],
                "coverage": row["coverage"],
                "per_class": row["per_class"],
                "confusion": row["confusion"],
            }
            for name, row in evaluation["methods"].items()
        },
    }
    destination = ROOT / "research-experiments" / "robust-trajectory-sprint71.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(destination)
    print(json.dumps({
        "anchors": anchors,
        "track_6": {name: methods[name]["track_6"] for name in ESTIMATORS},
        "unknown_rate": {name: methods[name]["unknown_rate"] for name in ESTIMATORS},
        "transitions": {name: methods[name]["transitions"] for name in ESTIMATORS},
        "evaluation_note": evaluation["ground_truth_note"],
        "landing_support": {
            name: evaluation["methods"][name]["per_class"]["landing"]
            for name in ESTIMATORS
        },
    }, indent=2))


def _feature_row(summary) -> dict:
    hypotheses = {item.name: score_hypothesis(item.terms)[0] for item in activity_hypotheses(summary)}
    label, score, reasons = decide_summary(summary)
    return {
        "start_sec": round(summary.start_sec, 3),
        "end_sec": round(summary.end_sec, 3),
        "activity": label,
        "score": score,
        "hypothesis_scores": hypotheses,
        "heading_stability": summary.heading_stability,
        "raw_heading_stability": summary.raw_heading_stability,
        "heading_reliability": summary.heading_reliability,
        "smoothness": summary.smoothness,
        "median_speed_px_s": summary.median_speed_px_s,
        "acceleration_frame_widths_per_s2": summary.acceleration_frame_widths_per_s2,
        "camera_status": summary.camera_status,
        "camera_reliability": summary.camera_reliability,
        "position_noise_px": summary.position_noise_px,
        "meaningful_steps": summary.meaningful_steps,
        "continuity": summary.continuity,
        "displacement_px": summary.displacement_px,
        "estimator_reason": summary.estimator_reason,
        "decision_reasons": reasons,
    }


def _interval_row(item) -> dict:
    return {
        "track_id": item.track_id,
        "activity": item.activity,
        "start_sec": item.start_timestamp_sec,
        "end_sec": item.end_timestamp_sec,
        "evidence_score": item.evidence_score,
        "unknown_reason": item.unknown_reason,
    }


def _unknown_rate(intervals) -> dict:
    if not intervals:
        return {"intervals": 0, "interval_rate": 1.0, "time_rate": 1.0}
    unknown = [item for item in intervals if item.activity == "unknown"]
    duration = sum(max(0.0, item.end_timestamp_sec - item.start_timestamp_sec) for item in intervals)
    unknown_time = sum(max(0.0, item.end_timestamp_sec - item.start_timestamp_sec) for item in unknown)
    return {
        "intervals": len(intervals),
        "unknown_intervals": len(unknown),
        "interval_rate": len(unknown) / len(intervals),
        "time_rate": 1.0 if duration <= 0 else unknown_time / duration,
    }


def _anchors(stored, cameras, zones, width: int, height: int) -> dict:
    summaries = split_tracks(
        stored.tracks,
        zones,
        cameras,
        frame_width=width,
        frame_height=height,
        metric_calibration=False,
        estimator="raw",
    )
    chosen = next((item for item in summaries if item.track_id == "6"), None)
    if chosen is None:
        return {}
    samples = chosen.samples
    center = _compensated(samples, cameras, width, height, "center")
    bottom = _compensated(samples, cameras, width, height, "bottom")
    center_stats = path_diagnostics(center)
    bottom_stats = path_diagnostics(bottom)
    center_noise = center_stats["position_noise_px"] or 0.0
    bottom_noise = bottom_stats["position_noise_px"] or 0.0
    selected = "center" if center_noise <= bottom_noise else "bottom-center"
    return {
        "motion_anchor_used_for_velocity": "center",
        "zone_anchor": "bottom-center",
        "center": center_stats,
        "bottom_center": bottom_stats,
        "selected_motion_anchor": selected,
        "selection_reason": (
            f"The {selected} series has the smaller second-difference scale on this clip "
            f"({center_noise:.2f} px at the center, {bottom_noise:.2f} px at the bottom-center). "
            "The zone anchor stays the bottom-center. This clip does not make the bottom-center the physical contact point."
        ),
    }


def _compensated(samples, cameras, width: int, height: int, kind: str) -> list[tuple[float, float] | None]:
    rows: list[tuple[float, float] | None] = []
    for previous, current in zip(samples, samples[1:]):
        dt = current.timestamp_sec - previous.timestamp_sec
        if kind == "center":
            start = (previous.center_x, previous.center_y)
            end = (current.center_x, current.center_y)
        else:
            start = (previous.anchor_x, previous.anchor_y)
            end = (current.anchor_x, current.anchor_y)
        camera = cameras.get(current.frame_index)
        if dt <= 1e-6 or camera is None or camera.status != "estimated" or camera.homography is None:
            rows.append(None)
            continue
        motion = compensate_motion(start, end, camera, dt, width, height)
        if motion.compensated_velocity_px_s is None:
            rows.append(None)
            continue
        vx, vy = motion.compensated_velocity_px_s
        rows.append((vx * dt, vy * dt))
    return rows


if __name__ == "__main__":
    main()
