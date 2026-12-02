"""Run the MiG-29K detection benchmark on the stored upload.

This does not download the video and does not replace the stored analysis job.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.config import get_settings  # noqa: E402
from app.services.detection_benchmark import format_comparison_table, run_stored_video  # noqa: E402

UPLOAD_DATASET = ROOT / "backend" / "data" / "datasets" / "commons-mig29k.json"
PRESERVED_DIRECTORIES = (
    "backend/data/analyses",
    "backend/data/evaluations",
    "backend/data/annotations",
    "backend/data/activities",
    "backend/data/calibrations",
    "backend/data/datasets",
    "backend/data/zones",
)
PRESERVED_FILES = (
    "shared/scenario.json",
    "backend/app/evaluations/activity_protocol.json",
)


def main() -> None:
    dataset = json.loads(UPLOAD_DATASET.read_text(encoding="utf-8"))
    video = dataset["videos"][0]
    upload_id = video["uploadId"]
    video_path = ROOT / "backend" / "data" / "uploads" / f"{upload_id}.mp4"
    if not video_path.is_file():
        raise SystemExit(f"Stored upload {upload_id} is missing. The video was not downloaded again.")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output = ROOT / "backend" / "data" / "diagnostics" / "mig29k-sprint-3.0.1" / stamp
    settings = get_settings()
    preserved = _preserved_files()
    print(f"Video {video_path.name}  upload {upload_id}", flush=True)
    print(f"Output {output}", flush=True)

    def on_progress(experiment_id: str, done: int, total: int) -> None:
        print(f"{experiment_id}  {done}/{total}", flush=True)

    manifest = run_stored_video(
        video_path,
        settings,
        output,
        upload_id=upload_id,
        protected_dirs=[ROOT / path for path in PRESERVED_DIRECTORIES],
        preserved_files=preserved,
        preserved_analysis_id=video.get("analysisId") or "",
        on_progress=on_progress,
    )
    print(format_comparison_table(manifest.comparison), flush=True)
    print(manifest.recommendation.rationale, flush=True)
    for item in manifest.recommendation.observed_evidence:
        print(f"Evidence: {item}", flush=True)
    for item in manifest.recommendation.hypotheses:
        print(f"Hypothesis: {item}", flush=True)
    print(f"Review frames: {len(manifest.review_frames)}", flush=True)
    print(f"Manifest: {output / 'manifest.json'}", flush=True)


def _preserved_files() -> dict[str, Path]:
    files: dict[str, Path] = {}
    for relative in PRESERVED_DIRECTORIES:
        directory = ROOT / relative
        if not directory.exists():
            continue
        for path in sorted(directory.rglob("*")):
            if path.is_file():
                files[str(path.relative_to(ROOT))] = path
    for relative in PRESERVED_FILES:
        path = ROOT / relative
        if path.is_file():
            files[relative] = path
    return files


if __name__ == "__main__":
    main()
