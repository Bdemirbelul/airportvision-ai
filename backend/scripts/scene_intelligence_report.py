"""Run scene intelligence on one stored analysis and write the numbers it actually produced.

This does not download video and it does not mark accuracy as established.
"""

from __future__ import annotations

import json
from pathlib import Path

from app.research.scene_engine import (
    SceneActivityEngine,
    cameras_for_tracks,
    evaluate_against_annotations,
    run_ablations,
    transition_stability,
)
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
    cameras = cameras_for_tracks(video, stored.tracks)
    engine = SceneActivityEngine()
    intervals, events = engine.classify(
        stored.tracks,
        visible,
        stored.job.id,
        frame_width=stored.job.frame_width or 0,
        frame_height=stored.job.frame_height or 0,
        cameras=cameras,
        metric_calibration=False,
    )
    ablations = run_ablations(
        stored.tracks,
        visible,
        cameras,
        analysis_id=stored.job.id,
        frame_width=stored.job.frame_width or 0,
        frame_height=stored.job.frame_height or 0,
    )
    evaluation = evaluate_against_annotations(
        ablations,
        [
            {
                "start_timestamp_sec": item["startTimestampSec"],
                "end_timestamp_sec": item["endTimestampSec"],
                "activity": item["activity"],
                "track_id": item.get("trackId"),
                "annotator_id": item["annotatorId"],
            }
            for item in annotations
        ],
    )
    statuses = {}
    for motion in cameras.values():
        statuses[motion.status] = statuses.get(motion.status, 0) + 1
    payload = {
        "analysis_id": stored.job.id,
        "upload_id": stored.job.upload_id,
        "video": str(video),
        "frame_width": stored.job.frame_width,
        "frame_height": stored.job.frame_height,
        "track_count": len({item.track_id for item in stored.tracks}),
        "camera_motion_counts": statuses,
        "accuracy_established": False,
        "ground_truth_note": evaluation["ground_truth_note"],
        "annotation_count": evaluation["annotation_count"],
        "annotator_count": evaluation["annotator_count"],
        "intervals": [
            {
                "track_id": item.track_id,
                "activity": item.activity,
                "status": item.status,
                "start_sec": item.start_timestamp_sec,
                "end_sec": item.end_timestamp_sec,
                "evidence_score": item.evidence_score,
                "reliability": item.reliability,
                "unknown_reason": item.unknown_reason,
                "camera_motion_status": item.camera_motion_status,
                "metric_speed_mps": item.metric_speed_mps,
                "motion_features": item.motion_features,
                "evidence": item.evidence[:4],
            }
            for item in intervals
        ],
        "events": [item.event_type for item in events],
        "transition_stability": transition_stability(intervals),
        "ablation_labels": {
            name: sorted({item.activity for item in rows}) for name, rows in ablations.items()
        },
        "evaluation": {
            name: {
                "abstention_rate": row["abstention_rate"],
                "coverage": row["coverage"],
                "per_class": row["per_class"],
                "confusion": row["confusion"],
                "transition_stability": row["transition_stability"],
                "accuracy_established": row["accuracy_established"],
            }
            for name, row in evaluation["methods"].items()
        },
    }
    destination = ROOT / "research-experiments" / "scene-intelligence-sprint7.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(destination)
    print(json.dumps({
        "camera_motion_counts": statuses,
        "intervals": [
            {
                "track": item["track_id"],
                "activity": item["activity"],
                "score": item["evidence_score"],
                "reason": item["unknown_reason"],
                "start": item["start_sec"],
                "end": item["end_sec"],
            }
            for item in payload["intervals"]
        ],
        "note": payload["ground_truth_note"],
        "evaluation_D": payload["evaluation"].get("D", {}).get("per_class", {}).get("landing"),
        "abstention_D": payload["evaluation"].get("D", {}).get("abstention_rate"),
        "coverage_D": payload["evaluation"].get("D", {}).get("coverage"),
    }, indent=2))


if __name__ == "__main__":
    main()
