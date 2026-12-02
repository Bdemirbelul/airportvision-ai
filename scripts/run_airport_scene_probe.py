"""Compare detectors on the stored airport upload. Does not write an analysis job."""

from __future__ import annotations

import json
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.config import get_settings  # noqa: E402
from app.services.detector import YoloAircraftDetector  # noqa: E402
from app.services.tracker import ByteTrackAircraftTracker  # noqa: E402

ANALYSIS_ID = "94916659-d587-4c81-8916-5e7ad9d2638d"
UPLOAD_ID = "644763d9-d6a3-4767-8c74-cb52f5b22496"
CONFIGS = (
    ("yolo11n.pt", 640, "off", ["aircraft"]),
    ("yolo11n.pt", 960, "off", ["aircraft"]),
    ("yolo11s.pt", 640, "off", ["aircraft"]),
    ("yolo11s.pt", 960, "off", ["aircraft"]),
    ("yolo11m.pt", 640, "off", ["aircraft"]),
    ("yolo11m.pt", 960, "off", ["aircraft"]),
    ("yolo11n.pt", 640, "2x2", ["aircraft"]),
    ("yolo11m.pt", 960, "2x2", ["aircraft"]),
    ("yolo11m.pt", 960, "off", ["aircraft", "ground_vehicle", "person"]),
)


def main() -> None:
    settings = get_settings()
    video_path = settings.upload_path / f"{UPLOAD_ID}.mp4"
    analysis_path = settings.analysis_path / f"{ANALYSIS_ID}.json"
    if not video_path.is_file():
        raise SystemExit(f"Missing upload {video_path}")
    before = analysis_path.read_bytes()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output = ROOT / "backend" / "data" / "diagnostics" / "airport-sprint-3.1" / stamp
    output.mkdir(parents=True, exist_ok=True)
    stored = json.loads(before)
    stored_counts = _stored_counts(stored)
    rows = []
    review_frames = _review_indexes(stored_counts)
    for weights, image_size, tiling, categories in CONFIGS:
        row = _run(video_path, settings.models_path, weights, image_size, tiling, categories, review_frames, output)
        rows.append(row)
        print(
            f"{row['id']}  frames>1 {row['frames_with_two_or_more']}  max {row['max_boxes']}  "
            f"tracks {row['track_count']}  {row['seconds']:.1f}s  peak {row['peak_gpu_mb']} MB",
            flush=True,
        )
    after = analysis_path.read_bytes()
    if after != before:
        raise SystemExit("The stored analysis file changed. The probe must not write it.")
    summary = {
        "analysis_id": ANALYSIS_ID,
        "upload_id": UPLOAD_ID,
        "stored_frames_with_two_or_more": sum(1 for count in stored_counts.values() if count >= 2),
        "stored_max_boxes": max(stored_counts.values(), default=0),
        "note": (
            "Box counts are detector candidates. They are not a verified count of physical aircraft. "
            "No precision or recall is reported because this video has no independent bounding-box ground truth."
        ),
        "rows": rows,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(output / "summary.json", flush=True)


def _run(video_path, models_dir, weights, image_size, tiling, categories, review_frames, output):
    import torch

    label = f"{weights.replace('.pt', '')}-{image_size}-{tiling}-{'-'.join(categories)}"
    engine = YoloAircraftDetector(
        weights=weights,
        device="auto",
        confidence=0.25,
        iou=0.45,
        image_size=image_size,
        class_names=["airplane", "aircraft", "plane"],
        models_dir=models_dir,
        categories=categories,
        tiling=tiling,
        tracker=ByteTrackAircraftTracker(),
    )
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    capture = cv2.VideoCapture(str(video_path))
    started = time.perf_counter()
    index = 0
    per_frame = []
    class_counts: Counter[str] = Counter()
    track_ids: set[str] = set()
    saved = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        observed = engine.observe(frame, index, index / 25.0)
        names = Counter(item.class_name for item in observed.detections)
        class_counts.update(names)
        track_ids.update(item.track_id for item in observed.tracks)
        per_frame.append({"frame": index, "boxes": len(observed.detections), "classes": dict(names)})
        if index in review_frames and saved < 8 and "aircraft" in categories and len(categories) == 1:
            _save_frame(output / f"{label}-frame-{index}.jpg", frame, observed.detections)
            saved += 1
        index += 1
    capture.release()
    elapsed = time.perf_counter() - started
    counts = [item["boxes"] for item in per_frame]
    peak = int(torch.cuda.max_memory_allocated() / (1024 * 1024)) if torch.cuda.is_available() else 0
    unsupported = list(engine.unsupported_categories)
    engine.reset()
    del engine
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {
        "id": label,
        "weights": weights,
        "image_size": image_size,
        "tiling": tiling,
        "categories": categories,
        "frames": index,
        "detections": int(sum(counts)),
        "frames_with_a_box": sum(1 for count in counts if count > 0),
        "frames_with_two_or_more": sum(1 for count in counts if count >= 2),
        "frames_with_three_or_more": sum(1 for count in counts if count >= 3),
        "max_boxes": max(counts, default=0),
        "class_counts": dict(class_counts),
        "unsupported_categories": unsupported,
        "track_count": len(track_ids),
        "seconds": elapsed,
        "peak_gpu_mb": peak,
        "per_frame": per_frame,
    }


def _stored_counts(stored: dict) -> dict[int, int]:
    counts: Counter[int] = Counter()
    for item in stored.get("detections", []):
        counts[int(item.get("frameIndex", item.get("frame_index")))] += 1
    return dict(counts)


def _review_indexes(counts: dict[int, int]) -> set[int]:
    singles = [frame for frame, count in sorted(counts.items()) if count == 1]
    picks = {0, 40, 80, 120, 160, 200}
    if singles:
        step = max(1, len(singles) // 4)
        picks.update(singles[::step][:4])
    return picks


def _save_frame(path: Path, frame: np.ndarray, detections) -> None:
    canvas = frame.copy()
    for item in detections:
        box = item.bbox
        cv2.rectangle(canvas, (int(box.x1), int(box.y1)), (int(box.x2), int(box.y2)), (40, 220, 255), 2)
        cv2.putText(
            canvas,
            f"{item.class_name} {item.confidence:.2f}",
            (int(box.x1), max(16, int(box.y1) - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (40, 220, 255),
            1,
            cv2.LINE_AA,
        )
    cv2.imwrite(str(path), canvas)


if __name__ == "__main__":
    main()
