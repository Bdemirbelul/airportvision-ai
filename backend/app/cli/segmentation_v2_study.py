"""Run the predeclared AeroScapes v2 loss comparison, then the selected training run.

Ablations score validation only. The test split is read once, after best.pt for the
chosen variant has been selected on validation mIoU.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

from app.research.segmentation.class_balance import write_training_statistics
from app.research.segmentation.errors import SegmentationDataError
from app.research.segmentation.experiment import TrainConfig, load_resumable_checkpoint, train_experiment

RARE_CLASSES = ("person", "bike", "car", "drone", "boat", "animal", "obstacle")
PROTOCOL = Path("app/research/segmentation/configs/aeroscapes-avseg-v2-protocol.json")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the AeroScapes v2 loss comparison, then the selected 30-epoch training.")
    parser.add_argument(
        "--resume-final",
        action="store_true",
        help="Resume the selected 30-epoch run from its last checkpoint. Ablations are not repeated.",
    )
    args = parser.parse_args(argv)
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    dataset = Path("data/segmentation-datasets/aeroscapes-seg-0.1.0")
    study = Path("data/research-experiments/aeroscapes-avseg-v2-study")
    if args.resume_final:
        return _resume_final(protocol, dataset, study)
    study.mkdir(parents=True, exist_ok=True)
    stats_path = study / "class-statistics.json"
    if not stats_path.is_file():
        print("Counting training-split class pixels.", flush=True)
        write_training_statistics(
            dataset,
            stats_path,
            image_size=int(protocol["imageSize"]),
            num_classes=12,
            ignore_index=255,
        )
    names = json.loads((dataset / "dataset.json").read_text(encoding="utf-8"))["classNames"]
    rare_index = [names.index(name) for name in RARE_CLASSES]
    rows = []
    for variant in protocol["variants"]:
        output = study / str(variant["id"])
        print(f"Ablation {variant['id']}", flush=True)
        config = _config(protocol, variant, dataset, stats_path, epochs=int(protocol["ablationEpochs"]), patience=int(protocol["ablationPatience"]), score_test=False)
        report = train_experiment(config, output, smoke=False)
        if report.get("measuredAccuracy") is not None:
            raise RuntimeError("An ablation scored the test split.")
        history = json.loads((output / "training-history.json").read_text(encoding="utf-8"))
        best = history["epochs"][history["bestEpoch"]]
        class_iou = best["valClassIou"]
        rare_values = [0.0 if class_iou[index] is None else float(class_iou[index]) for index in rare_index]
        rows.append(
            {
                "id": variant["id"],
                "dice": variant["dice"],
                "classWeighted": variant["classWeighted"],
                "balancedSampling": variant["balancedSampling"],
                "boundaryLoss": variant["boundaryLoss"],
                "bestEpoch": history["bestEpoch"],
                "bestValMiou": best["valMiou"],
                "bestValDice": best["valDice"],
                "bestValPixelAccuracy": best["valPixelAccuracy"],
                "rareValIou": sum(rare_values) / len(rare_values),
                "valClassIou": class_iou,
                "parameterCount": report["parameterCount"],
                "testScored": False,
            }
        )
        torch.cuda.empty_cache()
    chosen = _select(rows)
    selection = {"rule": protocol["selectionRule"], "variants": rows, "chosen": chosen["id"], "testScored": False}
    (study / "selection.json").write_text(json.dumps(selection, indent=2) + "\n", encoding="utf-8")
    print(f"Selected {chosen['id']} by validation mIoU {chosen['bestValMiou']}.", flush=True)
    final_variant = next(variant for variant in protocol["variants"] if variant["id"] == chosen["id"])
    final_output = Path("data/research-experiments/aeroscapes-avseg-v2")
    final = _config(protocol, final_variant, dataset, stats_path, epochs=30, patience=7, score_test=True)
    report = train_experiment(final, final_output, smoke=False)
    (study / "final-report.json").write_text(json.dumps({"chosen": chosen, "report": report}, indent=2) + "\n", encoding="utf-8")
    print(
        f"Final source={report['source']} device={report['device']} parameters={report['parameterCount']} "
        f"testMiou={report['testMiou']}.",
        flush=True,
    )
    return 0


def _config(protocol: dict, variant: dict, dataset: Path, stats_path: Path, *, epochs: int, patience: int, score_test: bool) -> TrainConfig:
    return TrainConfig(
        experiment="avseg-v2",
        dataset=str(dataset.resolve()),
        seed=int(protocol["seed"]),
        epochs=epochs,
        patience=patience,
        batch_size=4,
        learning_rate=float(protocol["learningRate"]),
        weight_decay=float(protocol["weightDecay"]),
        optimizer_name=str(protocol["optimizer"]),
        image_size=int(protocol["imageSize"]),
        amp=bool(protocol["amp"]),
        ignore_index=255,
        num_classes=12,
        pretrained=False,
        dice=bool(variant["dice"]),
        class_weighted=bool(variant["classWeighted"]),
        balanced_sampling=bool(variant["balancedSampling"]),
        boundary_loss=bool(variant["boundaryLoss"]),
        score_test=score_test,
        class_statistics=str(stats_path.resolve()) if variant["classWeighted"] or variant["balancedSampling"] else None,
    )


def _resume_final(protocol: dict, dataset: Path, study: Path) -> int:
    selection_path = study / "selection.json"
    if not selection_path.is_file():
        print("selection.json is missing, so the final variant is unknown.", file=sys.stderr)
        return 3
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    chosen_id = str(selection["chosen"])
    variant = next(item for item in protocol["variants"] if item["id"] == chosen_id)
    chosen = next(row for row in selection["variants"] if row["id"] == chosen_id)
    final_output = Path("data/research-experiments/aeroscapes-avseg-v2")
    checkpoint = final_output / "last.pt"
    try:
        payload = load_resumable_checkpoint(checkpoint)
    except SegmentationDataError as exc:
        print(exc.message, file=sys.stderr)
        return 3
    config = _config(protocol, variant, dataset, study / "class-statistics.json", epochs=30, patience=7, score_test=True)
    print(
        f"Resuming {chosen_id} from {checkpoint} after epoch {payload['completedEpoch']}/{payload['config']['epochs']}. "
        f"Next epoch is {int(payload['nextEpoch']) + 1}.",
        flush=True,
    )
    try:
        report = train_experiment(config, final_output, smoke=False, resume=checkpoint)
    except SegmentationDataError as exc:
        print(exc.message, file=sys.stderr)
        return 3
    (study / "final-report.json").write_text(json.dumps({"chosen": chosen, "report": report}, indent=2) + "\n", encoding="utf-8")
    print(
        f"Final source={report['source']} device={report['device']} parameters={report['parameterCount']} "
        f"testMiou={report['testMiou']}.",
        flush=True,
    )
    return 0


def _select(rows: list[dict]) -> dict:
    ranked = sorted(rows, key=lambda row: float(row["bestValMiou"]), reverse=True)
    best = ranked[0]
    tied = [row for row in ranked if float(best["bestValMiou"]) - float(row["bestValMiou"]) < 0.005]
    if len(tied) > 1:
        return max(tied, key=lambda row: float(row["rareValIou"]))
    return best


if __name__ == "__main__":
    raise SystemExit(main())
