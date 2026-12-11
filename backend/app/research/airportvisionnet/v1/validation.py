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
    """Run one validation batch and return canvas-space boxes.

    The decoder is not given a letterbox, so it does not invert coordinates a
    second time. Truth boxes stay in the same canvas frame as the predictions.
    """
    import torch

    from app.research.airportvisionnet.v1.decode import decode_detections, evaluation_decode_config

    images = batch["images"]
    if not isinstance(images, torch.Tensor):
        raise TypeError("A validation batch needs an image tensor.")
    parameter = next(model.parameters(), None)
    if parameter is not None and images.device != parameter.device:
        images = images.to(parameter.device)
    segmentation_logits = None
    if hasattr(model, "forward_tasks"):
        task_outputs = model.forward_tasks(images)
        outputs = task_outputs["detections"]
        segmentation = task_outputs.get("segmentation")
        if isinstance(segmentation, dict):
            segmentation_logits = segmentation.get("logits")
    else:
        outputs = model(images)
    reg_max = int(getattr(getattr(model, "config", None), "reg_max", 32))
    decoded = decode_detections(
        outputs,
        image_size=(int(images.shape[-2]), int(images.shape[-1])),
        reg_max=reg_max,
        letterbox=None,
        config=evaluation_decode_config(),
    )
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
        truths.append(
            {
                "labels": [str(int(value)) for value in truth_labels.tolist()] if hasattr(truth_labels, "tolist") else [],
                "boxes": boxes[index] if index < len(boxes) else [],
                "source": sources[index] if index < len(sources) else "unknown",
                "image_hash": hashes[index] if index < len(hashes) else None,
                "supervision": "available" if present else "missing",
                "ignore": _ignore_regions(ignored[index] if index < len(ignored) else None),
            }
        )
    report: dict[str, object] = {"predictions": predictions, "truths": truths}
    masks = list(batch.get("masks") or [])
    if masks and masks[0] is not None and segmentation_logits is not None:
        report["segmentation_prediction"] = segmentation_logits
        report["segmentation_target"] = masks[0]
        report["num_classes"] = 5
    return report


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


def run_loader_validation(model, batches, *, stage: str, predict, report_path=None) -> dict[str, object]:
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

        with torch.inference_mode():
            for batch in batches:
                collected.append(predict(model, batch))
        pooled: dict[str, object] = {"predictions": [], "truths": []}
        for item in collected:
            pooled["predictions"].extend(item.get("predictions") or [])
            pooled["truths"].extend(item.get("truths") or [])
            if "segmentation_prediction" in item and "segmentation_prediction" not in pooled:
                pooled["segmentation_prediction"] = item["segmentation_prediction"]
                pooled["segmentation_target"] = item["segmentation_target"]
                pooled["num_classes"] = item["num_classes"]
        report = run_validation(model, [pooled], stage=stage)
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
