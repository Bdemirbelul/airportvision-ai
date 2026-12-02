"""Score activity labels. Real-video accuracy stays unset until a validation set exists."""

from __future__ import annotations

CLASSES = ("parked", "taxiing", "takeoff", "landing", "unknown")
MINIMUM_VALIDATION_LABELS = 20


def score_labels(rows: list[dict], *, split: str) -> dict:
    """rows use keys track_id, predicted, truth, start_error_sec."""
    matrix = {truth: {predicted: 0 for predicted in CLASSES} for truth in CLASSES}
    for row in rows:
        truth = row["truth"] if row["truth"] in CLASSES else "unknown"
        predicted = row["predicted"] if row["predicted"] in CLASSES else "unknown"
        matrix[truth][predicted] += 1
    per_class = {}
    for name in CLASSES:
        support = sum(matrix[name].values())
        predicted_count = sum(matrix[truth][name] for truth in CLASSES)
        hit = matrix[name][name]
        precision = hit / predicted_count if predicted_count else None
        recall = hit / support if support else None
        f1 = None
        if precision is not None and recall is not None and precision + recall > 0:
            f1 = 2 * precision * recall / (precision + recall)
        per_class[name] = {
            "support": support,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }
    total = len(rows)
    abstentions = sum(1 for row in rows if row["predicted"] == "unknown")
    timing = [row["start_error_sec"] for row in rows if row.get("start_error_sec") is not None and row["predicted"] == row["truth"] and row["truth"] != "unknown"]
    validation_rows = [row for row in rows if row.get("origin") == "validation"]
    established = (
        split == "validation"
        and len(validation_rows) >= MINIMUM_VALIDATION_LABELS
        and all(row.get("real_video") is True and row.get("independent_label") is True for row in validation_rows)
    )
    return {
        "split": split,
        "count": total,
        "confusion": matrix,
        "per_class": per_class,
        "abstention_rate": (abstentions / total) if total else None,
        "median_start_error_sec": _median(timing),
        "accuracy_established": established,
    }


def _median(values: list[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[len(ordered) // 2]


def development_examples() -> list[dict]:
    """Constructed examples for the rule checks. They are not a real validation set."""
    return [
        {"track_id": "dev-parked", "predicted": "parked", "truth": "parked", "start_error_sec": 0.0, "origin": "development"},
        {"track_id": "dev-taxi", "predicted": "taxiing", "truth": "taxiing", "start_error_sec": 0.25, "origin": "development"},
        {"track_id": "dev-short", "predicted": "unknown", "truth": "unknown", "start_error_sec": None, "origin": "development"},
    ]
