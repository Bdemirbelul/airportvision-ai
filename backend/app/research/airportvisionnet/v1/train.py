"""Training entry.

Unauthorized calls raise before a dataset, model, optimizer, or worker exists.
``--plan`` prints the run plan and does not require authorization.
Authorization without ``--execute`` prints the same plan and does not enter
the loop. ``--execute`` calls ``execute_training``. This task does not pass
``--execute``.
"""

from __future__ import annotations

import argparse
import json
import sys

from app.research.airportvisionnet.v1.data_contract import from_unified_record
from app.research.airportvisionnet.v1.resources import estimate_training_memory
from app.research.airportvisionnet.v1.safety import require_training_authorization
from app.research.airportvisionnet.v1.stages import STAGE_OBJECTIVES, stage_support
from app.research.airportvisionnet.v1.trainer import TrainConfig, TrainFactories, execute_training

RGB_PARAMETERS = {"base": 14_358_116, "large": 23_449_904, "xl": 40_880_624}
COMPLETE_PARAMETERS = {"base": 14_955_189, "large": 24_168_385, "xl": 41_740_993}


def build_run_plan(args: argparse.Namespace, *, authorized: bool) -> dict[str, object]:
    profile = str(args.profile)
    accumulation = int(args.accumulation)
    batch_size = int(args.batch_size)
    support: dict[str, object] = {
        "available": None,
        "requirement": STAGE_OBJECTIVES[str(args.stage)],
        "reason": "No manifest was supplied, so annotation coverage was not inspected and the corpus was not opened.",
    }
    manifest_reference = args.manifest
    if args.manifest:
        import json as json_module
        from pathlib import Path

        payload = json_module.loads(Path(args.manifest).read_text(encoding="utf-8"))
        records = [from_unified_record(row) for row in payload["samples"]]
        support = stage_support(records, str(args.stage))
    memory = estimate_training_memory(profile, batch_size, int(args.resolution), amp=args.amp != "off")
    return {
        "profile": profile,
        "rgb_parameters": RGB_PARAMETERS[profile],
        "complete_parameters": COMPLETE_PARAMETERS[profile],
        "stage": args.stage,
        "objective": STAGE_OBJECTIVES[str(args.stage)],
        "required_tasks": support,
        "manifest": manifest_reference,
        "resolution": int(args.resolution),
        "batch_size": batch_size,
        "gradient_accumulation": accumulation,
        "effective_batch_size": batch_size * accumulation,
        "optimizer": {"name": "adamw", "learning_rate": float(args.learning_rate), "weight_decay": float(args.weight_decay)},
        "max_updates": int(args.max_updates),
        "checkpoint_policy": "atomic registry files; initialized until an authorized run records optimizer updates; trained labels require that evidence",
        "validation_policy": f"every {int(args.validate_every)} updates; no airport evaluation is launched by the plan",
        "output_dir": args.output_dir,
        "checkpoint_interval": int(getattr(args, "checkpoint_every", 0)),
        "memory_estimate": memory,
        "authorization": authorized,
        "execute": False,
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="airportvisionnet-v1-train")
    parser.add_argument("--authorize-training", action="store_true")
    parser.add_argument("--plan", action="store_true", help="Print the run plan. Does not train.")
    parser.add_argument("--execute", action="store_true", help="Enter the training loop. Requires authorization and a manifest.")
    parser.add_argument("--stage", default="A", choices=("A", "B", "C", "D", "E", "F"))
    parser.add_argument("--profile", default="base", choices=("base", "large", "xl"))
    parser.add_argument("--resolution", type=int, default=640)
    parser.add_argument("--manifest", default=None)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--accumulation", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-updates", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=1.0e-4)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--seed", type=int, default=4101)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--amp", default="off", choices=("off", "fp16", "bf16"))
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--output-dir", default="runs/airportvisionnet-v1")
    parser.add_argument("--validate-every", type=int, default=0)
    parser.add_argument("--checkpoint-every", type=int, default=0)
    parser.add_argument("--early-stop-patience", type=int, default=5)
    parser.add_argument("--early-stop-min-delta", type=float, default=0.0)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--init-checkpoint", default=None)
    parser.add_argument("--preflight", action="store_true", help="Check a manifest and the device plan. Does not train.")
    return parser


def config_from_args(args: argparse.Namespace) -> TrainConfig:
    return TrainConfig(
        profile=args.profile,
        resolution=int(args.resolution),
        stage=args.stage,
        manifest=args.manifest,
        batch_size=int(args.batch_size),
        accumulation=int(args.accumulation),
        epochs=int(args.epochs),
        max_updates=int(args.max_updates),
        learning_rate=float(args.learning_rate),
        weight_decay=float(args.weight_decay),
        warmup_steps=int(args.warmup_steps),
        seed=int(args.seed),
        device=args.device,
        amp=args.amp,
        workers=int(args.workers),
        output_dir=args.output_dir,
        validate_every=int(args.validate_every),
        checkpoint_every=int(args.checkpoint_every),
        early_stop_patience=int(getattr(args, "early_stop_patience", 5)),
        early_stop_min_delta=float(getattr(args, "early_stop_min_delta", 0.0)),
        log_metrics=True,
        resume_checkpoint=args.resume,
        init_checkpoint=args.init_checkpoint,
    )


def main(argv: list[str] | None = None, *, factories: TrainFactories | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.preflight:
        if args.execute:
            raise RuntimeError("Preflight does not start training. Remove --execute.")
        if not args.manifest:
            raise RuntimeError("Preflight needs the manifest path to check. The airport corpus is not opened by default.")
        from app.research.airportvisionnet.v1.preflight import run_preflight

        report = run_preflight(args.manifest, args.stage, device=args.device, amp=args.amp, output_dir=args.output_dir, profile=args.profile)
        sys.stdout.write(json.dumps(report) + "\n")
        return 0
    if args.plan and not args.execute:
        sys.stdout.write(json.dumps(build_run_plan(args, authorized=False)) + "\n")
        return 0
    require_training_authorization(authorized=args.authorize_training)
    if not args.execute:
        plan = build_run_plan(args, authorized=True)
        sys.stdout.write(json.dumps(plan) + "\n")
        sys.stderr.write("Authorization accepted. The run plan was written. --execute was not set, so the training loop did not start.\n")
        return 0
    execute_training(config_from_args(args), authorized=True, factories=factories if factories is not None else _real_factories())
    return 0


def _real_factories() -> TrainFactories:
    """Factories for an authorized ``--execute`` run. The synthetic tests do not call this."""
    state: dict[str, object] = {"stage": "A", "config": None}

    def open_dataset(config: TrainConfig):
        from app.research.airportvisionnet.v1.dataset import AirportVisionDataset

        state["stage"] = config.stage
        state["config"] = config
        if not config.manifest:
            raise RuntimeError("No manifest path.")
        from app.research.airportvisionnet.v1.sampling import AugmentPolicy

        return AirportVisionDataset(
            config.manifest,
            "train",
            resolution=config.resolution,
            purpose="train",
            augment_policy=AugmentPolicy(),
            seed=config.seed,
            preserve_sequences=config.stage == "E",
        )

    def build_model(config: TrainConfig):
        from app.research.airportvisionnet.v1.execution import build_stage_model
        from app.research.airportvisionnet.v1.registry import build

        state["stage"] = config.stage
        state["config"] = config
        return build_stage_model(config.stage, build(config.profile))

    def build_optimizer(model, config: TrainConfig):
        from app.research.airportvisionnet.v1.trainer import default_optimizer

        return default_optimizer(model, config)

    def build_loader(dataset, config: TrainConfig):
        from app.research.airportvisionnet.v1.dataset import build_loader as make_loader

        mode = "sequence" if config.stage == "E" else "epoch"
        return make_loader(dataset, batch_size=config.batch_size, workers=config.workers, sampler=mode, seed=config.seed)

    def loss_fn(model, batch):
        from app.research.airportvisionnet.v1.execution import compute_batch_loss

        return compute_batch_loss(model, batch, str(state["stage"]))

    def checkpoint_fn(payload: dict[str, object]) -> None:
        from app.research.airportvisionnet.v1.checkpoints import capture_rng_state, save_research_checkpoint, write_reference

        config = state["config"]
        if not isinstance(config, TrainConfig):
            raise RuntimeError("The checkpoint callback ran before the training configuration existed.")
        updates = int(payload["updates"])
        evidence = {"authorized": True, "optimizer_updates": updates}
        model = payload["model"]
        optimizer = payload.get("optimizer")
        scaler = payload.get("scaler")
        from app.research.airportvisionnet.v1.fingerprint import content_fingerprint

        manifest_payload = __import__("json").loads(__import__("pathlib").Path(str(config.manifest)).read_text(encoding="utf-8"))
        destination = __import__("pathlib").Path(config.output_dir) / f"update-{updates}.pt"
        save_research_checkpoint(
            destination,
            model.state_dict(),
            readiness="trained-unvalidated",
            profile=config.profile,
            stage=config.stage,
            config={"resolution": config.resolution, "amp": config.amp, "name": config.profile},
            dataset_fingerprint=content_fingerprint(manifest_payload),
            class_mapping_version="airportvision-ontology-0.5.0",
            git_commit=_git_commit(),
            epoch=int(payload["epoch"]),
            updates=updates,
            rng_state=capture_rng_state(),
            optimizer_state=optimizer.state_dict() if hasattr(optimizer, "state_dict") else None,
            scheduler_state={"steps": updates, "policy": "warmup-cosine"},
            amp_state=scaler.state_dict() if hasattr(scaler, "state_dict") else None,
            evidence=evidence,
            boundary=str(payload.get("boundary") or "update"),
            epochs_completed=int(payload.get("epochs_completed") or 0),
            sampler_state={
                "policy": "epoch-seeded-shuffle",
                "seed": config.seed,
                "epoch": int(payload.get("epochs_completed") or 0),
                "cursor": int(payload.get("cursor") or 0),
                "augment_seed": config.seed,
                "augment_epoch": int(payload.get("epoch") or 0),
            },
            early_stop=payload.get("early_stop") if isinstance(payload.get("early_stop"), dict) else None,
        )
        write_reference(config.output_dir, "last", destination, "trained-unvalidated", evidence)

    def validate_fn(model, payload: dict[str, object]) -> None:
        from pathlib import Path

        from app.research.airportvisionnet.v1.dataset import AirportVisionDataset, build_loader
        from app.research.airportvisionnet.v1.validation import decode_batch, run_loader_validation, select_best

        config = state["config"]
        if not isinstance(config, TrainConfig) or config.validate_every <= 0:
            return
        dataset = AirportVisionDataset(str(config.manifest), "val", resolution=config.resolution, purpose="evaluate")
        loader = build_loader(dataset, batch_size=config.batch_size, workers=0, sampler="none")
        destination = Path(config.output_dir) / f"val-{int(payload['updates'])}.json"
        report = run_loader_validation(model, loader, stage=config.stage, predict=decode_batch, report_path=destination)
        report["updates"] = int(payload["updates"])
        report["samples"] = len(dataset)
        sensitivity = _sensitivity(report.get("predictions"), report.get("truths"))
        report["sensitivity_ap50"] = None if sensitivity is None else sensitivity.get("ap50")
        report["sensitivity_excluded"] = None if sensitivity is None else sensitivity.get("excluded")
        print(
            f"val update {payload['updates']} ap50 {report['value']} ap50_95 {_nested(report, 'ap50_95')} "
            f"fp_per_image {_nested(report, 'false_positives_per_image')} sensitivity_ap50 {report['sensitivity_ap50']}",
            flush=True,
        )
        destination.write_text(
            json.dumps(
                {
                    "split": "val",
                    "metric": report.get("metric"),
                    "value": report.get("value"),
                    "sensitivity_ap50": report["sensitivity_ap50"],
                    "sensitivity_excluded": report["sensitivity_excluded"],
                    "scores": _score_blob(report),
                    "updates": int(payload["updates"]),
                }
            ),
            encoding="utf-8",
        )
        best = state.get("best_metric")
        candidate = report["value"] if isinstance(report["value"], float) else None
        if select_best(best if isinstance(best, float) else None, candidate):
            state["best_metric"] = candidate
            state["best_update"] = int(payload["updates"])
            (Path(config.output_dir) / "best.json").write_text(
                json.dumps({"metric": "ap50", "value": candidate, "update": int(payload["updates"]), "split": "val"}),
                encoding="utf-8",
            )
        return candidate

    return TrainFactories(open_dataset, build_model, build_optimizer, build_loader, loss_fn, checkpoint_fn, validate_fn)


def _nested(report: dict, key: str):
    reports = report.get("reports")
    if not isinstance(reports, list) or not reports:
        return None
    scores = reports[0].get("scores") if isinstance(reports[0], dict) else None
    if not isinstance(scores, dict):
        return None
    return scores.get(key)


def _score_blob(report: dict) -> dict | None:
    scores = _nested_scores(report)
    if scores is None:
        return None
    return {
        "ap50": scores.get("ap50"),
        "ap50_95": scores.get("ap50_95"),
        "per_class": scores.get("per_class"),
        "per_source": scores.get("per_source"),
        "sizes": scores.get("sizes"),
        "false_positives_per_image": scores.get("false_positives_per_image"),
        "precision_at_recall_50": scores.get("precision_at_recall_50"),
        "precision_recall": scores.get("precision_recall"),
        "confidence_floor": scores.get("confidence_floor"),
    }


def _nested_scores(report: dict) -> dict | None:
    reports = report.get("reports")
    if not isinstance(reports, list) or not reports or not isinstance(reports[0], dict):
        return None
    scores = reports[0].get("scores")
    return scores if isinstance(scores, dict) else None


def _flagged_val_hashes() -> set[str]:
    from pathlib import Path

    path = Path(__file__).resolve().parents[5] / "docs" / "research" / "airportvisionnet-v1.0-flagged-val-sha256.json"
    if not path.is_file():
        return set()
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {str(item) for item in payload.get("sha256", [])}


def _sensitivity(predictions: object, truths: object) -> dict[str, object] | None:
    """AP50 on the official val predictions after dropping the flagged 8x8 twins.

    The primary metric is unchanged. This is an extra column.
    """
    if not isinstance(predictions, list) or not isinstance(truths, list):
        return None
    flagged = _flagged_val_hashes()
    if not flagged:
        return None
    from app.research.airportvisionnet.v1.evaluation import detection_scores

    kept_predictions = []
    kept_truths = []
    excluded = 0
    for prediction, truth in zip(predictions, truths, strict=False):
        image_hash = truth.get("image_hash") if isinstance(truth, dict) else None
        if image_hash in flagged:
            excluded += 1
            continue
        kept_predictions.append(prediction)
        kept_truths.append(truth)
    if not kept_truths:
        return {"ap50": None, "excluded": excluded}
    scores = detection_scores(kept_predictions, kept_truths)
    return {"ap50": scores.get("ap50"), "excluded": excluded, "ap50_95": scores.get("ap50_95")}


def _git_commit() -> str:
    import subprocess

    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


if __name__ == "__main__":
    raise SystemExit(main())
