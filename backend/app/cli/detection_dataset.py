"""Inspect, extract, validate, split, and export an aircraft detection dataset.

Run from the backend directory:

    python -m app.cli.detection_dataset inspect --id <dataset-id>

This command does not train a model and does not download a dataset.
"""

from __future__ import annotations

import argparse
import sys

from app.config import get_settings
from app.schemas.detection_dataset import DetectionDatasetError
from app.services.detection_dataset import (
    ExtractRequest,
    export_dataset,
    extract_frames,
    format_export,
    format_extraction,
    format_split,
    format_validation,
    inspect_text,
    split_dataset,
    validate_dataset,
)


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        settings = get_settings()
        if args.command == "inspect":
            print(inspect_text(settings, args.id), end="")
        elif args.command == "extract":
            result = extract_frames(settings, _extract_request(args))
            print(format_extraction(result), end="")
        elif args.command == "validate":
            report = validate_dataset(settings, args.id, require_labels=args.require_labels)
            stream = sys.stdout if report.ok else sys.stderr
            print(format_validation(report), end="", file=stream)
            return 0 if report.ok else 1
        elif args.command == "split":
            print(format_split(split_dataset(settings, args.id, args.seed)), end="")
        elif args.command == "export":
            print(format_export(export_dataset(settings, args.id, args.version)), end="")
        else:
            parser.error(f"Unknown command {args.command}")
    except DetectionDatasetError as exc:
        print(exc.message, file=sys.stderr)
        return 1
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="detection-dataset",
        description="Prepare aircraft frames and YOLO labels. Class 0 is aircraft. No training is run.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    inspect = commands.add_parser("inspect", help="Describe a detection dataset, or a registered activity dataset.")
    inspect.add_argument("--id", required=True, help="Detection dataset id, or an existing activity dataset id.")

    extract = commands.add_parser("extract", help="Sample frames from a stored upload. Does not write boxes.")
    extract.add_argument("--id", required=True, help="Detection dataset id to create or extend.")
    extract.add_argument("--name", default=None, help="Display name used when the detection dataset is created.")
    extract.add_argument("--frame-stride", type=int, default=None, help="Keep every Nth frame, starting at frame 0.")
    extract.add_argument(
        "--interval-sec",
        type=float,
        default=None,
        help="Approximate seconds between kept frames. Converted with the video frame rate.",
    )
    extract.add_argument("--video-dataset", default=None, help="Activity dataset id that already records provenance.")
    extract.add_argument("--video-id", default=None, help="Video id inside that activity dataset, or a source id.")
    extract.add_argument("--upload-id", default=None, help="Stored upload UUID when the video is not registered.")
    extract.add_argument("--provenance", default=None)
    extract.add_argument("--license", default=None)
    extract.add_argument("--session-id", default=None, help="Recording session. Default camera group when no group is set.")
    extract.add_argument(
        "--camera-group",
        default=None,
        help="Split group. Defaults to the recording session. Frames in one group stay in one split.",
    )
    extract.add_argument("--source-url", default=None)

    validate = commands.add_parser("validate", help="Check images, YOLO labels, negatives, and duplicates.")
    validate.add_argument("--id", required=True)
    validate.add_argument(
        "--require-labels",
        action="store_true",
        help="Treat a missing label file as an error. An empty file remains a valid negative.",
    )

    split = commands.add_parser("split", help="Assign whole camera groups to train, val, and test.")
    split.add_argument("--id", required=True)
    split.add_argument("--seed", type=int, required=True, help="Seed for the group shuffle. The ratios are 70/15/15.")

    export = commands.add_parser("export", help="Write an Ultralytics directory and data.yaml for one version.")
    export.add_argument("--id", required=True)
    export.add_argument("--version", required=True, help="Lowercase version slug, for example v1.")
    return parser


def _extract_request(args: argparse.Namespace) -> ExtractRequest:
    return ExtractRequest(
        dataset_id=args.id,
        dataset_name=args.name,
        frame_stride=args.frame_stride,
        interval_sec=args.interval_sec,
        video_dataset_id=args.video_dataset,
        video_id=args.video_id,
        upload_id=args.upload_id,
        provenance=args.provenance,
        license=args.license,
        session_id=args.session_id,
        camera_group=args.camera_group,
        source_url=args.source_url,
    )


if __name__ == "__main__":
    raise SystemExit(main())
