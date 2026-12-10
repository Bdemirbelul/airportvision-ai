"""Partial-label supervision facts. This module does not change the loss.

An unannotated class on a partially labeled image is unknown, not a verified
negative. Quarantine boxes stay unsupervised. Related names below are not
treated as mutually exclusive: the repository has no ontology that says so.
"""

from __future__ import annotations

from app.research.airportvisionnet.vocabulary import DETECTION_CLASSES, SOURCE_SUPERVISED_DETECTION

RELATED_NOT_PROVEN_EXCLUSIVE = (
    ("jet-bridge", "connected-boarding-bridge"),
    ("tug", "connected-pushback-tug"),
    ("catering-truck", "connected-catering-truck"),
)


def class_names() -> list[str]:
    return [name for _class_id, name in DETECTION_CLASSES]


def supervision_matrix() -> dict[str, dict[str, str]]:
    """Each source/class cell is verified-foreground, unknown, or absent-from-vocabulary."""
    names = class_names()
    matrix: dict[str, dict[str, str]] = {}
    for source, allowed in SOURCE_SUPERVISED_DETECTION.items():
        matrix[source] = {}
        for class_id, name in DETECTION_CLASSES:
            matrix[source][name] = "verified-foreground" if class_id in allowed else "unknown"
        if set(matrix[source]) != set(names):
            raise RuntimeError("The supervision matrix dropped a detector class.")
    return matrix


def unknown_classes(source: str) -> list[str]:
    row = supervision_matrix()[source]
    return [name for name, state in row.items() if state == "unknown"]


def verified_classes(source: str) -> list[str]:
    row = supervision_matrix()[source]
    return [name for name, state in row.items() if state == "verified-foreground"]


def query_level_candidate_negatives(class_name: str) -> list[str]:
    """Wrong labels for one matched object. Not an image-level absence.

    Prepared for a future alignment probe. This function does not enter the
    loss. A class outside the object's source stays unknown at image level.
    Related names that are not proven exclusive stay out of this set.
    """
    names = class_names()
    if class_name not in names:
        raise KeyError(class_name)
    protected = {class_name}
    for left, right in RELATED_NOT_PROVEN_EXCLUSIVE:
        if class_name == left:
            protected.add(right)
        elif class_name == right:
            protected.add(left)
    return [name for name in names if name not in protected]
