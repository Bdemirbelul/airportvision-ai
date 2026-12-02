"""Time detection strategies on the airport upload. Accuracy stays unverified.

Run from the backend directory with the project virtualenv:

    .venv\\Scripts\\python.exe scripts\\measure_sprint_5_2.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np

from app.config import get_settings
from app.services.detection_quality import (
    AIRPORT_RECALL_FRAMES,
    build_recall_dataset,
    summarize_track_gaps,
)
from app.services.detector import YoloAircraftDetector

UPLOAD_ID = "2970e09d-d1f1-4f4a-939a-975ed5c290c4"
PREFIX = 30


def _read_indexes(path: Path, indexes: list[int]) -> list[np.ndarray]:
    capture = cv2.VideoCapture(str(path))
    frames: list[np.ndarray] = []
    for index in indexes:
        capture.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = capture.read()
        if not ok:
            raise RuntimeError(f"Could not read frame {index}")
        frames.append(frame)
    capture.release()
    return frames


def _run(frames: list[np.ndarray], indexes: list[int], **kwargs) -> dict[str, object]:
    settings = get_settings()
    detector = YoloAircraftDetector(
        weights=kwargs.pop("weights"),
        device="cuda",
        confidence=0.20,
        iou=0.50,
        image_size=kwargs.pop("image_size"),
        class_names=settings.class_name_list,
        models_dir=settings.models_path,
        tiling=kwargs.pop("tiling"),
        max_det=300,
        use_amp=True,
        tracking=True,
        tiling_interval=kwargs.pop("interval"),
        tile_batch=kwargs.pop("tile_batch"),
    )
    detector.load()
    per_frame: list[float] = []
    detections = 0
    small = 0
    by_track: dict[str, list[int]] = {}
    new_tracks = 0
    for frame, index in zip(frames, indexes, strict=True):
        started = time.perf_counter()
        observation = detector.observe(frame, index, index / 25.0)
        per_frame.append(time.perf_counter() - started)
        detections += len(observation.detections)
        for item in observation.detections:
            width = item.bbox.x2 - item.bbox.x1
            height = item.bbox.y2 - item.bbox.y1
            if min(width, height) < 48:
                small += 1
        for track in observation.tracks:
            by_track.setdefault(track.track_id, []).append(track.frame_index)
            if track.status == "new":
                new_tracks += 1
    ordered = sorted(per_frame)
    return {
        "seconds": round(sum(per_frame), 4),
        "firstFrameSeconds": round(per_frame[0], 4),
        "medianFrameSeconds": round(ordered[len(ordered) // 2], 4),
        "detectionCount": detections,
        "smallBoxCount": small,
        "byteTrackNewCount": new_tracks,
        "trackGaps": summarize_track_gaps(by_track),
        "tiledFrames": detector.tiled_frames,
        "accuracyStatus": "unverified",
    }


def _blend() -> dict[str, float]:
    from app.services.aerial_segmentation import blend_segmentation

    frame = np.zeros((1080, 1440, 3), dtype=np.uint8)
    labels = np.zeros((1080, 1440), dtype=np.uint8)
    confidence = np.full((1080, 1440), 128, dtype=np.uint8)
    blend_segmentation(frame.copy(), labels, confidence, 0.45)
    started = time.perf_counter()
    for _ in range(10):
        blend_segmentation(frame.copy(), labels, confidence, 0.45)
    return {"tenFullHdBlendsSeconds": round(time.perf_counter() - started, 4)}


def main() -> None:
    settings = get_settings()
    video = settings.upload_path / f"{UPLOAD_ID}.mp4"
    if not video.is_file():
        raise SystemExit(f"Airport upload not found at {video}")
    build_recall_dataset(settings, UPLOAD_ID)
    recall_indexes = [item[0] for item in AIRPORT_RECALL_FRAMES]
    recall_frames = _read_indexes(video, recall_indexes)
    prefix_indexes = list(range(PREFIX))
    prefix_frames = _read_indexes(video, prefix_indexes)
    arms = [
        ("yolo11m-960-full", "yolo11m.pt", 960, "off", 8, False),
        ("yolo11m-960-scheduled-8", "yolo11m.pt", 960, "scheduled", 8, False),
        ("yolo11m-960-scheduled-4", "yolo11m.pt", 960, "scheduled", 4, False),
        ("yolo11m-960-scheduled-8-tile-batch", "yolo11m.pt", 960, "scheduled", 8, True),
        ("yolo11n-640-full", "yolo11n.pt", 640, "off", 8, False),
    ]
    def timed(name: str, frames, indexes, spec) -> dict[str, object]:
        _name, weights, image_size, tiling, interval, tile_batch = spec
        try:
            print(f"start {name}", flush=True)
            return _run(
                frames,
                indexes,
                weights=weights,
                image_size=image_size,
                tiling=tiling,
                interval=interval,
                tile_batch=tile_batch,
            )
        except Exception as exc:
            return {"accuracyStatus": "unverified", "error": str(exc), "name": name}

    recall_results = {spec[0]: timed(spec[0], recall_frames, recall_indexes, spec) for spec in arms}
    tracking = {}
    for spec in arms[:3]:
        tracking[spec[0]] = timed(spec[0], prefix_frames, prefix_indexes, spec)
    payload = {
        "uploadId": UPLOAD_ID,
        "confidence": 0.20,
        "iou": 0.50,
        "accuracyStatus": "unverified",
        "note": (
            "Counts are detector boxes, not precision or recall. "
            "The 24-frame set is not consecutive, so track gaps are reported on frames 0-29. "
            "A ByteTrack new status is not an identity switch."
        ),
        "recallFrames": recall_results,
        "consecutivePrefixTracks": tracking,
        "overlay": _blend(),
        "selectedInterval": 8,
        "tileBatch": False,
    }
    docs = Path(__file__).resolve().parents[1] / "docs" / "sprint-5-2-strategies.json"
    docs.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    selection = settings.evaluation_path / "recall-strategy-selection.json"
    selection.parent.mkdir(parents=True, exist_ok=True)
    selection.write_text(
        json.dumps(
            {
                "accuracyStatus": "unverified",
                "tunedOn": "validation",
                "selectedInterval": 8,
                "tileBatch": False,
                "reason": "No approved validation labels. Interval 8 remains the fallback.",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(docs)


if __name__ == "__main__":
    main()
