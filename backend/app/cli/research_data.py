"""Inspect local LabelMe folders and write a future segmentation index.

Run from the backend directory:

    python -m app.cli.research_data inspect-labelme --root <folder>
    python -m app.cli.research_data segmentation-index --root <folder> --output <file.jsonl>

The commands do not train a model, do not write YOLO labels, and do not modify the source JSON.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from app.research.labelme import format_inspection, inspect_labelme, write_segmentation_index


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    roots = [Path(path) for path in args.root]
    missing = [str(path) for path in roots if not path.is_dir()]
    if missing:
        print("Folder not found: " + ", ".join(missing), file=sys.stderr)
        return 2
    if args.command == "inspect-labelme":
        print(format_inspection(inspect_labelme(roots)), end="")
        return 0
    counts = write_segmentation_index(roots, Path(args.output))
    print(
        f"Wrote {counts['frames']} frames and {counts['polygons']} polygons to {args.output}. "
        "suitable_for_training is false."
    )
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Inspect LabelMe polygon annotations without training.")
    sub = parser.add_subparsers(dest="command", required=True)
    inspect = sub.add_parser("inspect-labelme")
    inspect.add_argument("--root", action="append", required=True)
    index = sub.add_parser("segmentation-index")
    index.add_argument("--root", action="append", required=True)
    index.add_argument("--output", required=True)
    return parser


if __name__ == "__main__":
    raise SystemExit(main())
