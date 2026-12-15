"""Compare provisional boxes. Nothing here marks a box verified."""

from __future__ import annotations

BLOCKED_SOURCE_DIRS = frozenset({"nagano-real1-v2", "airplane-turnaround-9740", "nasa-aeroconf"})
PROPAGATION_LICENSES = frozenset({"CC BY 4.0", "MIT", "CC0-1.0", "Apache-2.0"})


def box_iou(left: dict[str, float], right: dict[str, float]) -> float:
    def edges(box: dict[str, float]) -> tuple[float, float, float, float]:
        return (
            box["cx"] - box["width"] / 2,
            box["cy"] - box["height"] / 2,
            box["cx"] + box["width"] / 2,
            box["cy"] + box["height"] / 2,
        )

    ax0, ay0, ax1, ay1 = edges(left)
    bx0, by0, bx1, by1 = edges(right)
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    intersection = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    union = left["width"] * left["height"] + right["width"] * right["height"] - intersection
    if union <= 0:
        return 0.0
    return intersection / union


def touches(left: dict[str, float], right: dict[str, float], pad: float = 0.02) -> bool:
    inflated = {
        "cx": left["cx"],
        "cy": left["cy"],
        "width": min(1.0, left["width"] + pad),
        "height": min(1.0, left["height"] + pad),
    }
    return box_iou(inflated, right) > 0


def compare_detections(detections: list[dict[str, object]], *, iou_gate: float = 0.5) -> list[dict[str, object]]:
    """Merge boxes from independent models. Agreement is not verification."""
    used: set[int] = set()
    merged: list[dict[str, object]] = []
    for index, seed in enumerate(detections):
        if index in used:
            continue
        group_ids = [index]
        for other_index, other in enumerate(detections):
            if other_index == index or other_index in used:
                continue
            if other["className"] == seed["className"] and box_iou(seed, other) >= iou_gate:  # type: ignore[arg-type]
                group_ids.append(other_index)
        used.update(group_ids)
        group = [detections[item] for item in group_ids]
        conflict = any(
            other_index not in group_ids
            and other["className"] != seed["className"]
            and box_iou(seed, other) >= iou_gate  # type: ignore[arg-type]
            for other_index, other in enumerate(detections)
        )
        models = sorted({str(item["model"]) for item in group})
        agreement = "conflict" if conflict else ("multi-model" if len(models) > 1 else "single-model")
        merged.append(
            {
                "className": seed["className"],
                "cx": sum(float(item["cx"]) for item in group) / len(group),
                "cy": sum(float(item["cy"]) for item in group) / len(group),
                "width": sum(float(item["width"]) for item in group) / len(group),
                "height": sum(float(item["height"]) for item in group) / len(group),
                "score": max(float(item["score"]) for item in group),
                "models": models,
                "agreement": agreement,
                "origin": "detector",
                "verified": False,
                "propagated": False,
            }
        )
    return merged


def license_allows_propagation(license_name: str) -> bool:
    return license_name in PROPAGATION_LICENSES


def path_is_blocked(path: str) -> bool:
    parts = set(path.replace("\\", "/").split("/"))
    return bool(parts & BLOCKED_SOURCE_DIRS)


def diverse_indexes(count: int, limit: int) -> list[int]:
    if count <= 0 or limit <= 0:
        return []
    if count <= limit or limit == 1:
        return [count // 2] if limit == 1 else list(range(count))
    return [round(index * (count - 1) / (limit - 1)) for index in range(limit)]
