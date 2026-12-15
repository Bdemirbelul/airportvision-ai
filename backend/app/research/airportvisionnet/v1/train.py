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
from app.research.airportvisionnet.v1.trainer import TrainConfig, TrainFactories, execute_training, resolved_schedule_steps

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
    if str(getattr(args, "variant", "18")) == "core3":
        from app.research.airportvisionnet.v1.core3 import CORE3_PARAMETERS

        support = {
            "available": "core3-detection",
            "requirement": "aircraft, person, and truck with class-specific supervision",
            "reason": "The three-class manifest is read by Core3Dataset. The 18-class contract is not applied.",
        }
        rgb_parameters = CORE3_PARAMETERS
    else:
        rgb_parameters = RGB_PARAMETERS[profile] + (528 if str(getattr(args, "distance_frame", "stride")) == "reference" else 0)
    if args.manifest and str(getattr(args, "variant", "18")) != "core3":
        import json as json_module
        from pathlib import Path

        payload = json_module.loads(Path(args.manifest).read_text(encoding="utf-8"))
        records = [from_unified_record(row) for row in payload["samples"]]
        support = stage_support(records, str(args.stage))
    memory = estimate_training_memory(profile, batch_size, int(args.resolution), amp=args.amp != "off")
    return {
        "profile": profile,
        "variant": str(getattr(args, "variant", "18")),
        "rgb_parameters": rgb_parameters,
        "complete_parameters": rgb_parameters if str(getattr(args, "variant", "18")) == "core3" else COMPLETE_PARAMETERS[profile],
        "stage": args.stage,
        "objective": STAGE_OBJECTIVES[str(args.stage)],
        "required_tasks": support,
        "manifest": manifest_reference,
        "resolution": int(args.resolution),
        "batch_size": batch_size,
        "gradient_accumulation": accumulation,
        "effective_batch_size": batch_size * accumulation,
        "optimizer": {
            "name": "adamw",
            "learning_rate": float(args.learning_rate),
            "weight_decay": float(args.weight_decay),
            "warmup_steps": int(getattr(args, "warmup_steps", 100)),
            "min_lr_ratio": float(getattr(args, "min_lr_ratio", 0.01)),
            "floor_learning_rate": float(args.learning_rate) * float(getattr(args, "min_lr_ratio", 0.01)),
        },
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
    parser.add_argument("--score-init", action="store_true", help="Score the init checkpoint once and exit. Does not train.")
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
    parser.add_argument("--min-lr-ratio", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=4101)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--amp", default="off", choices=("off", "fp16", "bf16"))
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--output-dir", default="runs/airportvisionnet-v1")
    parser.add_argument("--validate-every", type=int, default=0)
    parser.add_argument("--checkpoint-every", type=int, default=0)
    parser.add_argument("--recovery-every", type=int, default=0)
    parser.add_argument("--early-stop-patience", type=int, default=5)
    parser.add_argument("--early-stop-min-delta", type=float, default=0.0)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--init-checkpoint", default=None)
    parser.add_argument("--background-strategy", default="quality_focal")
    parser.add_argument("--hard-negative-ratio", type=int, default=3)
    parser.add_argument("--class-balance", default="none", choices=("none", "inverse_sqrt"))
    parser.add_argument("--sampler-policy", default="uniform", choices=("uniform", "class_balanced", "sequence_capped", "source_balanced"))
    parser.add_argument("--learning-mode", default="historical", choices=("historical", "v1.5"))
    parser.add_argument("--variant", default="18", choices=("18", "core3"))
    parser.add_argument("--small-object-focus", type=float, default=0.0)
    parser.add_argument("--allow-resolution-change", action="store_true")
    parser.add_argument("--resolution-schedule", default=None, choices=("reference-cost",))
    parser.add_argument("--decay-policy", default="uniform", choices=("uniform", "matrix"))
    parser.add_argument("--distance-frame", default="stride", choices=("stride", "reference"))
    parser.add_argument("--schedule-steps", type=int, default=0, help="Cosine length. 0 uses --max-updates. A Base control passes 8000.")
    parser.add_argument("--nonfinite-limit", type=int, default=0, help="Stop after this many consecutive discarded windows. 0 retries without a stop.")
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
        min_lr_ratio=float(args.min_lr_ratio),
        seed=int(args.seed),
        device=args.device,
        amp=args.amp,
        workers=int(args.workers),
        output_dir=args.output_dir,
        validate_every=int(args.validate_every),
        checkpoint_every=int(args.checkpoint_every),
        recovery_every=int(args.recovery_every),
        early_stop_patience=int(getattr(args, "early_stop_patience", 5)),
        early_stop_min_delta=float(getattr(args, "early_stop_min_delta", 0.0)),
        log_metrics=True,
        resume_checkpoint=args.resume,
        init_checkpoint=args.init_checkpoint,
        background_strategy=str(args.background_strategy),
        hard_negative_ratio=int(args.hard_negative_ratio),
        class_balance=str(args.class_balance),
        sampler_policy=str(args.sampler_policy),
        small_object_focus=float(args.small_object_focus),
        allow_resolution_change=bool(args.allow_resolution_change),
        resolution_schedule=getattr(args, "resolution_schedule", None),
        decay_policy=str(getattr(args, "decay_policy", "uniform")),
        distance_frame=str(getattr(args, "distance_frame", "stride")),
        schedule_steps=int(getattr(args, "schedule_steps", 0)),
        nonfinite_limit=int(getattr(args, "nonfinite_limit", 0)),
        learning_mode=str(getattr(args, "learning_mode", "historical")),
        variant=str(getattr(args, "variant", "18")),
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
    if args.score_init:
        if args.execute:
            raise RuntimeError("score-init does not start training. Remove --execute.")
        require_training_authorization(authorized=args.authorize_training)
        _score_init(config_from_args(args))
        return 0
    require_training_authorization(authorized=args.authorize_training)
    if not args.execute:
        plan = build_run_plan(args, authorized=True)
        sys.stdout.write(json.dumps(plan) + "\n")
        sys.stderr.write("Authorization accepted. The run plan was written. --execute was not set, so the training loop did not start.\n")
        return 0
    execute_training(config_from_args(args), authorized=True, factories=factories if factories is not None else _real_factories())
    return 0


def _score_init(config: TrainConfig) -> None:
    """Official validation of a warm-start checkpoint. No optimizer is constructed."""
    if not config.init_checkpoint:
        raise RuntimeError("score-init needs --init-checkpoint.")
    if config.resume_checkpoint:
        raise RuntimeError("score-init is a warm start, not an exact resume.")
    from pathlib import Path

    Path(config.output_dir).mkdir(parents=True, exist_ok=True)
    factories = _real_factories()
    factories.open_dataset(config)
    model = factories.build_model(config)
    if config.device != "cpu":
        model = model.to(config.device)
    from app.research.airportvisionnet.v1.trainer import _resume

    _resume(model, None, None, config)
    if factories.validate_fn is None:
        raise RuntimeError("The validation callback is missing.")
    if config.validate_every <= 0:
        config.validate_every = 1
    factories.validate_fn(model, {"updates": 0})


def _real_factories() -> TrainFactories:
    """Factories for an authorized ``--execute`` run. The synthetic tests do not call this."""
    state: dict[str, object] = {"stage": "A", "config": None}

    def open_dataset(config: TrainConfig):
        from app.research.airportvisionnet.v1.dataset import AirportVisionDataset

        state["stage"] = config.stage
        state["config"] = config
        if not config.manifest:
            raise RuntimeError("No manifest path.")
        if config.variant == "core3":
            from app.research.airportvisionnet.v1.core3_dataset import Core3Dataset
            from app.research.airportvisionnet.v1.core3_v11 import repeat_for

            dataset = Core3Dataset(config.manifest, "train", resolution=config.resolution)
            dataset.sample_repeats = [repeat_for(row) for row in dataset.rows]
            return dataset
        from app.research.airportvisionnet.v1.learning import balance_from_rows
        from app.research.airportvisionnet.v1.sampling import AugmentPolicy

        dataset = AirportVisionDataset(
            config.manifest,
            "train",
            resolution=config.resolution,
            purpose="train",
            augment_policy=AugmentPolicy(
                small_object_probability=config.small_object_focus,
                canvas_size=config.resolution,
            ),
            seed=config.seed,
            preserve_sequences=config.stage == "E",
        )
        if config.class_balance != "none" or config.sampler_policy in {"class_balanced", "sequence_capped", "source_balanced"}:
            balance = balance_from_rows(dataset.rows)
            state["class_counts"] = balance["counts"]
            dataset.class_counts = balance["counts"]
            dataset.class_weights = balance["weights"]
            if config.sampler_policy == "class_balanced":
                dataset.sample_repeats = balance["repeats"]
            elif config.sampler_policy in {"sequence_capped", "source_balanced"}:
                from app.research.airportvisionnet.v1.learning import sequence_capped_repeats, source_balanced_repeats
                from app.research.airportvisionnet.vocabulary import CANONICAL_TO_DETECTION, SOURCE_SUPERVISED_DETECTION

                sequence_ids = [str(row.get("sequence_id") or row.get("image") or index) for index, (row, _contract) in enumerate(dataset.rows)]
                sources = []
                per_image = []
                width = len(balance["counts"])
                for row, contract in dataset.rows:
                    counts = [0 for _ in range(width)]
                    source = str(getattr(contract, "source", None) or row.get("source") or "")
                    sources.append(source)
                    allowed = SOURCE_SUPERVISED_DETECTION.get(source, frozenset())
                    if (getattr(contract, "detection", None) or row.get("detection_supervision")) == "available":
                        for box in row.get("detection_boxes") or []:
                            if not isinstance(box, dict):
                                continue
                            class_id = box.get("classId")
                            if class_id is None or int(class_id) not in allowed or int(class_id) not in CANONICAL_TO_DETECTION:
                                continue
                            counts[CANONICAL_TO_DETECTION[int(class_id)]] += 1
                    per_image.append(counts)
                if config.sampler_policy == "source_balanced":
                    dataset.sample_repeats = source_balanced_repeats(per_image, balance["counts"], sequence_ids, sources)
                else:
                    dataset.sample_repeats = sequence_capped_repeats(per_image, balance["counts"], sequence_ids)
        return dataset

    def build_model(config: TrainConfig):
        from app.research.airportvisionnet.v1.execution import build_stage_model
        from app.research.airportvisionnet.v1.model import AirportVisionNetV1
        from app.research.airportvisionnet.v1.registry import build, v11_config

        state["stage"] = config.stage
        state["config"] = config
        if config.variant == "core3" and config.learning_mode != "v1.5":
            raise ValueError("The three-class detector is the v1.5 Large head. Other learning modes stay at 18 classes.")
        overrides: dict[str, object] = {
            "background_strategy": config.background_strategy,
            "hard_negative_ratio": config.hard_negative_ratio,
        }
        if config.class_balance == "inverse_sqrt":
            from app.research.airportvisionnet.v1.learning import balance_from_rows, positive_class_weights

            counts = state.get("class_counts")
            if not isinstance(counts, list):
                if not config.manifest:
                    raise RuntimeError("Inverse-square-root class balance needs the training manifest.")
                import json as json_module
                from pathlib import Path

                from app.research.airportvisionnet.v1.data_contract import from_unified_record

                payload = json_module.loads(Path(config.manifest).read_text(encoding="utf-8"))
                rows = [(row, from_unified_record(row)) for row in payload["samples"] if from_unified_record(row).split == "train"]
                counts = balance_from_rows(rows)["counts"]
            overrides["positive_class_weights"] = positive_class_weights(counts)
        if config.learning_mode == "v1.5" and config.variant == "core3":
            from app.research.airportvisionnet.v1.core3 import core3_config

            if config.profile != "large":
                raise ValueError("The three-class candidate is Large only.")
            detector = AirportVisionNetV1(core3_config())
        elif config.learning_mode == "v1.5":
            from app.research.airportvisionnet.v1.learning_core import v15_large_config

            if config.profile != "large":
                raise ValueError("The v1.5 candidate is Large only.")
            if config.variant != "18":
                raise ValueError("v1.5 without --variant core3 stays the 18-class detector.")
            detector = AirportVisionNetV1(v15_large_config())
        elif config.distance_frame == "reference":
            detector = AirportVisionNetV1(v11_config(config.profile, **overrides))
        elif config.distance_frame == "stride":
            detector = build(config.profile, **overrides)
        else:
            raise ValueError(f"Unknown distance frame {config.distance_frame!r}.")
        return build_stage_model(config.stage, detector)

    def build_optimizer(model, config: TrainConfig):
        from app.research.airportvisionnet.v1.trainer import default_optimizer

        return default_optimizer(model, config)

    def build_loader(dataset, config: TrainConfig):
        from app.research.airportvisionnet.v1.dataset import build_loader as make_loader

        if config.stage == "E":
            mode = "sequence"
        elif config.sampler_policy == "class_balanced":
            mode = "class_balanced"
        elif config.sampler_policy in {"sequence_capped", "source_balanced"}:
            mode = config.sampler_policy
        else:
            mode = "epoch"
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
        recovery = bool(payload.get("recovery"))
        destination = __import__("pathlib").Path(config.output_dir) / ("recovery.pt" if recovery else f"update-{updates}.pt")
        save_research_checkpoint(
            destination,
            model.state_dict(),
            readiness="trained-unvalidated",
            profile=config.profile,
            stage=config.stage,
            config={
                "resolution": config.resolution,
                "amp": config.amp,
                "name": config.profile,
                "learning_rate": config.learning_rate,
                "min_lr_ratio": config.min_lr_ratio,
                "warmup_steps": config.warmup_steps,
                "max_updates": config.max_updates,
                "background_strategy": config.background_strategy,
                "hard_negative_ratio": config.hard_negative_ratio,
                "class_balance": config.class_balance,
                "sampler_policy": config.sampler_policy,
                "resolution_schedule": config.resolution_schedule,
                "decay_policy": config.decay_policy,
                "distance_frame": config.distance_frame,
                "schedule_steps": resolved_schedule_steps(config),
                "seed": config.seed,
            },
            dataset_fingerprint=content_fingerprint(manifest_payload),
            class_mapping_version="airportvision-ontology-0.5.0",
            git_commit=_git_commit(),
            epoch=int(payload["epoch"]),
            updates=updates,
            rng_state=capture_rng_state(),
            optimizer_state=optimizer.state_dict() if hasattr(optimizer, "state_dict") else None,
            scheduler_state={
                "steps": updates,
                "policy": "warmup-cosine",
                "learning_rate": config.learning_rate,
                "min_lr_ratio": config.min_lr_ratio,
                "warmup_steps": config.warmup_steps,
                "total_steps": resolved_schedule_steps(config),
            },
            amp_state=scaler.state_dict() if hasattr(scaler, "state_dict") else None,
            evidence=evidence,
            boundary=str(payload.get("boundary") or "update"),
            epochs_completed=int(payload.get("epochs_completed") or 0),
            sampler_state={
                "policy": "class-balanced-repeats" if config.sampler_policy == "class_balanced" else "epoch-seeded-shuffle",
                "seed": config.seed,
                "epoch": int(payload.get("epochs_completed") or 0),
                "cursor": int(payload.get("cursor") or 0),
                "augment_seed": config.seed,
                "augment_epoch": int(payload.get("epoch") or 0),
            },
            early_stop=payload.get("early_stop") if isinstance(payload.get("early_stop"), dict) else None,
            allow_existing=recovery,
        )
        if not recovery:
            write_reference(config.output_dir, "last", destination, "trained-unvalidated", evidence)

    def validate_fn(model, payload: dict[str, object]) -> None:
        from pathlib import Path

        from app.research.airportvisionnet.v1.dataset import AirportVisionDataset, build_loader
        from app.research.airportvisionnet.v1.validation import decode_batch, run_loader_validation, select_best

        config = state["config"]
        if not isinstance(config, TrainConfig) or config.validate_every <= 0:
            return
        def score_canvas(resolution: int, report_name: str, cache_name: str) -> dict[str, object]:
            dataset = AirportVisionDataset(str(config.manifest), "val", resolution=resolution, purpose="evaluate")
            destination = Path(config.output_dir) / report_name
            cache_path = Path(config.output_dir) / cache_name
            fingerprint = _prediction_fingerprint(config, dataset, int(payload["updates"]), resolution)
            print(f"val checkpoint sha256 {fingerprint['checkpoint_sha256']} canvas {resolution}", flush=True)
            cached = _load_prediction_cache(cache_path, fingerprint)
            timings: dict[str, float] = {"forward_s": 0.0, "decode_s": 0.0, "images": 0}
            if cached is None:
                loader = build_loader(dataset, batch_size=config.batch_size, workers=0, sampler="none")
                report = run_loader_validation(
                    model,
                    loader,
                    stage=config.stage,
                    predict=decode_batch,
                    report_path=destination,
                    timings=timings,
                    cache_path=cache_path,
                    cache_fingerprint=fingerprint,
                )
            else:
                print(f"val predictions loaded {cache_path}", flush=True)
                from app.research.airportvisionnet.v1.validation import run_validation

                report = run_validation(
                    model,
                    [{"predictions": cached["predictions"], "truths": cached["truths"]}],
                    stage=config.stage,
                )
                report["predictions"] = cached["predictions"]
                report["truths"] = cached["truths"]
            report["updates"] = int(payload["updates"])
            report["samples"] = len(dataset)
            report["resolution"] = int(resolution)
            sensitivity = _sensitivity(report.get("predictions"), report.get("truths"))
            report["sensitivity_ap50"] = None if sensitivity is None else sensitivity.get("ap50")
            report["sensitivity_excluded"] = None if sensitivity is None else sensitivity.get("excluded")
            print(
                f"val update {payload['updates']} canvas {resolution} ap50 {report['value']} ap50_95 {_nested(report, 'ap50_95')} "
                f"fp_per_image {_nested(report, 'false_positives_per_image')} sensitivity_ap50 {report['sensitivity_ap50']}",
                flush=True,
            )
            destination.write_text(
                json.dumps(
                    {
                        "split": "val",
                        "resolution": int(resolution),
                        "metric": report.get("metric"),
                        "value": report.get("value"),
                        "sensitivity_ap50": report["sensitivity_ap50"],
                        "sensitivity_excluded": report["sensitivity_excluded"],
                        "scores": _score_blob(report),
                        "updates": int(payload["updates"]),
                        "inference_s": report.get("inference_s"),
                        "score_s": report.get("score_s"),
                        "forward_s": timings.get("forward_s"),
                        "decode_s": timings.get("decode_s"),
                        "candidate_diagnostic": "separate from ranked AP; see summarize_stage_recall",
                    }
                ),
                encoding="utf-8",
            )
            return report

        updates = int(payload["updates"])
        report = score_canvas(int(config.resolution), f"val-{updates}.json", f"predictions-{updates}.pt")
        best_path = Path(config.output_dir) / "best.json"
        if state.get("best_metric") is None and best_path.is_file():
            stored = json.loads(best_path.read_text(encoding="utf-8"))
            if isinstance(stored.get("value"), float):
                state["best_metric"] = stored["value"]
                state["best_update"] = stored.get("update")
        best = state.get("best_metric")
        candidate = report["value"] if isinstance(report["value"], float) else None
        if select_best(best if isinstance(best, float) else None, candidate):
            state["best_metric"] = candidate
            state["best_update"] = int(payload["updates"])
            (Path(config.output_dir) / "best.json").write_text(
                json.dumps({"metric": "ap50", "value": candidate, "update": int(payload["updates"]), "split": "val", "resolution": int(config.resolution)}),
                encoding="utf-8",
            )
        if config.resolution_schedule == "reference-cost" and int(config.resolution) != 960:
            score_canvas(960, f"val-{updates}-960.json", f"predictions-{updates}-960.pt")
        return candidate

    return TrainFactories(open_dataset, build_model, build_optimizer, build_loader, loss_fn, checkpoint_fn, validate_fn)


def _prediction_fingerprint(config: TrainConfig, dataset, updates: int, resolution: int | None = None) -> dict[str, object]:
    import hashlib
    from pathlib import Path

    checkpoint = Path(config.output_dir) / f"update-{updates}.pt"
    digest = None
    if checkpoint.is_file():
        digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    fingerprint = {
        "checkpoint_sha256": digest,
        "manifest_fingerprint": getattr(dataset, "fingerprint", None),
        "resolution": int(config.resolution if resolution is None else resolution),
        "decode": "evaluation",
        "updates": updates,
    }
    if config.distance_frame != "stride":
        fingerprint["distance_frame"] = config.distance_frame
    return fingerprint


def _load_prediction_cache(path, fingerprint: dict[str, object]):
    from pathlib import Path

    import torch

    cache = Path(path)
    if not cache.is_file():
        return None
    payload = torch.load(cache, map_location="cpu", weights_only=False)
    if payload.get("fingerprint") != fingerprint:
        return None
    return payload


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
        "precision_at_recall_50_micro": scores.get("precision_at_recall_50_micro"),
        "per_class_ap50_95": scores.get("per_class_ap50_95"),
        "false_positives_per_image_at_score": scores.get("false_positives_per_image_at_score"),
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
