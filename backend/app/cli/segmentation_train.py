"""Run a segmentation experiment. This refuses a blocked AVSS dataset.

    python -m app.cli.segmentation_train --config app/research/segmentation/configs/avseg.json --smoke --output data/smoke
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from app.research.segmentation.errors import SegmentationDataError
from app.research.segmentation.experiment import TrainConfig, gpu_preflight, gpu_status, train_experiment


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train a segmentation experiment or run a synthetic smoke test.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--dataset")
    parser.add_argument(
        "--resume",
        nargs="?",
        const="__LAST__",
        default=None,
        help="Resume from OUTPUT/last.pt, or from an explicit checkpoint path. The saved optimizer and learning-rate schedule are restored.",
    )
    args = parser.parse_args(argv)
    config = TrainConfig.from_json(Path(args.config))
    if args.dataset:
        config.dataset = args.dataset
    if args.preflight:
        report = gpu_preflight(batch_size=config.batch_size, num_classes=config.num_classes)
        report["gpu"] = gpu_status()
        Path(args.output).mkdir(parents=True, exist_ok=True)
        (Path(args.output) / "preflight.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(
            f"Preflight {report['status']}. device={report.get('deviceName')} "
            f"avssTraining={report['avssTraining']} measuredAccuracy={report['measuredAccuracy']}."
        )
        return 0
    resume = None
    if args.resume is not None:
        resume = Path(args.output) / "last.pt" if args.resume == "__LAST__" else Path(args.resume)
    try:
        report = train_experiment(config, Path(args.output), smoke=args.smoke, resume=resume)
    except SegmentationDataError as exc:
        print(exc.message, file=sys.stderr)
        return 3
    report["gpu"] = gpu_status()
    Path(args.output).mkdir(parents=True, exist_ok=True)
    (Path(args.output) / "train-report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"{report['experiment']} source={report['source']} device={report['device']} "
        f"amp={report['ampEnabled']} measuredAccuracy={report['measuredAccuracy']}."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
