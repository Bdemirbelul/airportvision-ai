"""Map requested groups to class names the loaded model actually has.

The names below are COCO names. They are not airport-specific labels.
A group is omitted when the model has none of its names.
"""

from __future__ import annotations

from dataclasses import dataclass

CategoryName = str

CATEGORY_CLASSES: dict[str, tuple[str, ...]] = {
    "aircraft": ("airplane", "aircraft", "plane"),
    "ground_vehicle": ("car", "truck", "bus"),
    "person": ("person",),
}

CATEGORY_ORDER = ("aircraft", "ground_vehicle", "person")


@dataclass(frozen=True)
class ResolvedClasses:
    names: tuple[str, ...]
    unsupported: tuple[str, ...]
    provenance: str = "coco-class-name"


def names_for_categories(categories: list[str]) -> ResolvedClasses:
    unknown = [name for name in categories if name not in CATEGORY_CLASSES]
    if unknown:
        raise ValueError(f"Unsupported detection category: {', '.join(unknown)}")
    names: list[str] = []
    for category in CATEGORY_ORDER:
        if category in categories:
            names.extend(CATEGORY_CLASSES[category])
    return ResolvedClasses(names=tuple(names), unsupported=())


def category_for_class(class_name: str) -> str:
    lowered = class_name.strip().lower()
    for category, names in CATEGORY_CLASSES.items():
        if lowered in names:
            return category
    return "other"


def classes_missing_from_model(categories: list[str], model_names: dict[int, str]) -> list[str]:
    present = {name.strip().lower() for name in model_names.values()}
    missing: list[str] = []
    for category in categories:
        wanted = CATEGORY_CLASSES.get(category, ())
        if wanted and not any(name in present for name in wanted):
            missing.append(category)
    return missing
