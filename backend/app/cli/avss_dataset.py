"""Inspect a local AVSS directory and convert airplane masks into provisional boxes.

Run from the backend directory:

    python -m app.cli.avss_dataset inspect --root <avss-directory>
    python -m app.cli.avss_dataset import --root <avss-directory> --id <new-id> --mapping <file> --frame-stride 15

This command does not download AVSS and does not train a model.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from app.config import get_settings
from app.schemas.detection_dataset import DetectionDatasetError
from app.services.avss_import import format_import, format_inspection, import_avss, inspect_avss


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "inspect":
            inspection = inspect_avss(Path(args.root), image_dir=args.image_dir, mask_dir=args.mask_dir)
            print(format_inspection(inspection), end="")
        elif args.command == "import":
            result = import_avss(
                get_settings(),
                root=Path(args.root),
                dataset_id=args.id,
                dataset_name=args.name,
                mapping_path=Path(args.mapping),
                frame_stride=args.frame_stride,
                min_area=args.min_area,
                near_duplicate_distance=None if args.no_near_duplicate else args.near_duplicate_distance,
                image_dir=args.image_dir,
                mask_dir=args.mask_dir,
                include_empty=args.include_empty,
                fps=args.fps,
            )
            print(format_import(result), end="")
        else:
            parser.error(f"Unknown command {args.command}")
    except DetectionDatasetError as exc:
        print(exc.message, file=sys.stderr)
        return 1
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="avss-dataset",
        description="Inspect a local AVSS directory and convert airplane masks to provisional YOLO boxes.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    inspect = commands.add_parser("inspect", help="Report folders, pairs, and mask values. Does not assign a class.")
    _add_root(inspect)
    import_command = commands.add_parser("import", help="Copy sampled frames and write provisional aircraft boxes.")
    _add_root(import_command)
    import_command.add_argument("--id", required=True, help="New detection dataset id. aircraft-v1 is refused.")
    import_command.add_argument("--name", default=None)
    import_command.add_argument("--mapping", required=True, help="Verified class-mapping JSON. Class ids are not guessed.")
    import_command.add_argument("--frame-stride", type=int, required=True, help="Keep every Nth frame in each video.")
    import_command.add_argument("--min-area", type=int, default=32, help="Ignore airplane components smaller than this many pixels.")
    import_command.add_argument(
        "--near-duplicate-distance",
        type=int,
        default=4,
        help="Skip a frame when its difference hash is at most this far from a recent kept frame.",
    )
    import_command.add_argument("--no-near-duplicate", action="store_true")
    import_command.add_argument("--include-empty", action="store_true", help="Keep frames whose mask has no airplane pixels.")
    import_command.add_argument("--fps", type=float, default=None, help="Frame rate only when the local files state one.")
    return parser


def _add_root(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--root", required=True, help="Local AVSS directory. Nothing is downloaded.")
    parser.add_argument("--image-dir", default=None, help="Image folder relative to the root when pairing is ambiguous.")
    parser.add_argument("--mask-dir", default=None, help="Mask folder relative to the root when pairing is ambiguous.")


if __name__ == "__main__":
    raise SystemExit(main())
