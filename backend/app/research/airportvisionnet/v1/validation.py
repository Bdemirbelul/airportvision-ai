"""Validation callback used by a future authorized run.

The callback evaluates the validation split only. It does not open the test
split. Interval zero leaves it uncalled. These helpers are tested with
synthetic boxes, not airport images.
"""

from __future__ import annotations

from app.research.airportvisionnet.v1.evaluation import detection_scores, segmentation_scores


def detection_report(predictions: list[dict], truths: list[dict]) -> dict[str, object]:
    """Coverage-aware detection scores. Missing supervision stays out of the AP."""
    scores = detection_scores(predictions, truths)
    return {"task": "detection", "metric": "ap50", "value": scores.get("ap50"), "scores": scores, "split": "val"}


def segmentation_report(prediction, target, num_classes: int) -> dict[str, object]:
    scores = segmentation_scores(prediction, target, num_classes)
    return {"task": "segmentation", "metric": "mean_iou", "value": scores.get("mean_iou"), "scores": scores, "split": "val"}


def select_best(current: float | None, candidate: float | None) -> bool:
    """True when the candidate should replace the best checkpoint. Higher is better."""
    if candidate is None:
        return False
    if current is None:
        return True
    return float(candidate) > float(current)


def decode_batch(model, batch: dict) -> dict[str, object]:
    """Run one validation batch and return source-image boxes when a letterbox is present.

    Predictions and truths are inverted with the same frame. Campaigns A, B1,
    and B3 scored both sides in the letterboxed canvas because this callback
    omitted the frame. Those published numbers stay canvas-space.
    """
    import torch

    from app.research.airportvisionnet.v1.decode import decode_detections, evaluation_decode_config

    import time

    images = batch["images"]
    if not isinstance(images, torch.Tensor):
        raise TypeError("A validation batch needs an image tensor.")
    parameter = next(model.parameters(), None)
    if parameter is not None and images.device != parameter.device:
        images = images.to(parameter.device)
    started = time.perf_counter()
    if images.is_cuda:
        torch.cuda.synchronize()
    segmentation_logits = None
    if hasattr(model, "forward_tasks"):
        task_outputs = model.forward_tasks(images)
        outputs = task_outputs["detections"]
        segmentation = task_outputs.get("segmentation")
        if isinstance(segmentation, dict):
            segmentation_logits = segmentation.get("logits")
    else:
        outputs = model(images)
    if images.is_cuda:
        torch.cuda.synchronize()
    forward_s = time.perf_counter() - started
    started = time.perf_counter()
    reg_max = int(getattr(getattr(model, "config", None), "reg_max", 32))
    letterboxes = batch.get("letterboxes") if isinstance(batch, dict) else None
    frames = letterboxes if isinstance(letterboxes, list) else None
    decoded = decode_detections(
        outputs,
        image_size=(int(images.shape[-2]), int(images.shape[-1])),
        reg_max=reg_max,
        letterbox=None,
        letterboxes=frames,
        config=evaluation_decode_config(),
    )
    if images.is_cuda:
        torch.cuda.synchronize()
    decode_s = time.perf_counter() - started
    timings = batch.get("_timings") if isinstance(batch, dict) else None
    if isinstance(timings, dict):
        timings["forward_s"] = float(timings.get("forward_s") or 0.0) + forward_s
        timings["decode_s"] = float(timings.get("decode_s") or 0.0) + decode_s
        timings["images"] = int(timings.get("images") or 0) + int(images.shape[0])
    predictions = []
    truths = []
    labels = list(batch.get("labels") or [])
    boxes = list(batch.get("boxes") or [])
    sources = list(batch.get("sources") or [])
    hashes = list(batch.get("hashes") or [])
    availability = list(batch.get("availability") or [])
    ignored = list(batch.get("ignore_boxes") or [])
    for index, image in enumerate(decoded):
        predictions.append(
            {
                "labels": [str(int(value)) for value in image["labels"].tolist()],
                "scores": [float(value) for value in image["scores"].tolist()],
                "boxes": image["boxes"].detach().cpu() if hasattr(image["boxes"], "detach") else image["boxes"],
            }
        )
        flag = availability[index] if index < len(availability) else None
        present = True if flag is None else bool(getattr(flag, "detection", False))
        truth_labels = labels[index] if index < len(labels) else []
        frame = frames[index] if frames is not None and index < len(frames) else None
        truth_boxes = boxes[index] if index < len(boxes) else []
        ignore_boxes = ignored[index] if index < len(ignored) else None
        if frame is not None:
            truth_boxes = _invert_optional(truth_boxes, frame)
            ignore_boxes = _invert_optional(ignore_boxes, frame)
        truths.append(
            {
                "labels": [str(int(value)) for value in truth_labels.tolist()] if hasattr(truth_labels, "tolist") else [],
                "boxes": truth_boxes,
                "source": sources[index] if index < len(sources) else "unknown",
                "image_hash": hashes[index] if index < len(hashes) else None,
                "supervision": "available" if present else "missing",
                "ignore": _ignore_regions(ignore_boxes),
            }
        )
    report: dict[str, object] = {"predictions": predictions, "truths": truths}
    masks = list(batch.get("masks") or [])
    if masks and masks[0] is not None and segmentation_logits is not None:
        report["segmentation_prediction"] = segmentation_logits
        report["segmentation_target"] = masks[0]
        report["num_classes"] = 5
    return report


def _invert_optional(value: object, frame: object) -> object:
    import torch

    from app.research.airportvisionnet.v1.preprocessing import invert_letterbox

    if not isinstance(value, torch.Tensor) or value.numel() == 0:
        return value
    boxes = value.detach().float()
    if boxes.ndim == 1 and int(boxes.numel()) == 4:
        boxes = boxes.reshape(1, 4)
    if boxes.ndim != 2 or int(boxes.shape[-1]) != 4:
        return value
    return invert_letterbox(boxes, frame)  # type: ignore[arg-type]


def _ignore_regions(value: object) -> list:
    """One xyxy row per ignore box. A stacked tensor is split so each region is a 4-vector."""
    import torch

    if value is None:
        return []
    if isinstance(value, torch.Tensor):
        if value.ndim == 2:
            return [value[row].detach().cpu() for row in range(int(value.shape[0]))]
        if value.ndim == 1 and int(value.numel()) == 4:
            return [value.detach().cpu()]
        return []
    if isinstance(value, list):
        return value
    return []


def run_loader_validation(model, batches, *, stage: str, predict, report_path=None, timings=None, cache_path=None, cache_fingerprint=None) -> dict[str, object]:
    """Evaluate a loader under eval and inference mode, then restore training mode.

    ``predict`` receives the model and one batch. Tests pass a stub. The
    authorized factory passes ``decode_batch``. This function does not choose
    the split; the caller must pass validation batches only.
    """
    import json
    from pathlib import Path

    was_training = bool(model.training)
    model.eval()
    collected: list[dict] = []
    try:
        import torch

        import time

        total = len(batches) if hasattr(batches, "__len__") else None
        inference_started = time.perf_counter()
        with torch.inference_mode():
            for index, batch in enumerate(batches):
                if isinstance(timings, dict) and isinstance(batch, dict):
                    batch["_timings"] = timings
                step_started = time.perf_counter()
                collected.append(predict(model, batch))
                if total is not None and (index == 0 or (index + 1) % 50 == 0 or index + 1 == total):
                    elapsed = time.perf_counter() - inference_started
                    rate = (index + 1) / elapsed if elapsed else 0.0
                    print(
                        f"val inference {index + 1}/{total} step {time.perf_counter() - step_started:.3f}s "
                        f"rate {rate:.2f} img/s forward {None if not isinstance(timings, dict) else round(float(timings.get('forward_s') or 0.0), 2)} "
                        f"decode {None if not isinstance(timings, dict) else round(float(timings.get('decode_s') or 0.0), 2)}",
                        flush=True,
                    )
        pooled: dict[str, object] = {"predictions": [], "truths": []}
        for item in collected:
            pooled["predictions"].extend(item.get("predictions") or [])
            pooled["truths"].extend(item.get("truths") or [])
            if "segmentation_prediction" in item and "segmentation_prediction" not in pooled:
                pooled["segmentation_prediction"] = item["segmentation_prediction"]
                pooled["segmentation_target"] = item["segmentation_target"]
                pooled["num_classes"] = item["num_classes"]
        if cache_path is not None and cache_fingerprint is not None:
            Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {"fingerprint": cache_fingerprint, "predictions": pooled["predictions"], "truths": pooled["truths"]},
                cache_path,
            )
            print(f"val predictions cached {cache_path}", flush=True)
        score_started = time.perf_counter()
        report = run_validation(model, [pooled], stage=stage)
        report["score_s"] = time.perf_counter() - score_started
        report["inference_s"] = score_started - inference_started
        report["predictions"] = pooled["predictions"]
        report["truths"] = pooled["truths"]
    finally:
        model.train(was_training)
    if report_path is not None:
        path = Path(report_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    "split": report["split"],
                    "stage": report["stage"],
                    "metric": report["metric"],
                    "value": report["value"],
                    "mode_restored": was_training,
                }
            ),
            encoding="utf-8",
        )
        report["report_path"] = str(path)
    return report


def run_validation(model, batches: list[dict], *, stage: str) -> dict[str, object]:
    """Evaluate mock batches and restore the model's previous train/eval mode.

    ``batches`` already contain predictions and truths. This function does not
    read images and does not run the network.
    """
    was_training = bool(model.training)
    model.eval()
    try:
        reports = []
        for batch in batches:
            if stage in {"A", "C", "D", "F"} and "predictions" in batch and "truths" in batch:
                reports.append(detection_report(batch["predictions"], batch["truths"]))
            if stage in {"B", "C", "F"} and "segmentation_prediction" in batch:
                reports.append(
                    segmentation_report(batch["segmentation_prediction"], batch["segmentation_target"], int(batch["num_classes"]))
                )
        primary = next((report for report in reports if report["metric"] == "ap50"), reports[0] if reports else None)
        return {
            "split": "val",
            "stage": stage,
            "reports": reports,
            "metric": None if primary is None else primary["metric"],
            "value": None if primary is None else primary["value"],
            "mode_restored": was_training,
        }
    finally:
        model.train(was_training)
