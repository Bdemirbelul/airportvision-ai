"""Classes the implemented network can supervise.

Person is omitted. Worker is its own class. Ground-support-equipment is omitted.
"""

from __future__ import annotations

DETECTION_CLASSES: tuple[tuple[int, str], ...] = (
    (0, "aircraft"),
    (5, "tug"),
    (19, "connected-boarding-bridge"),
    (20, "cargo-loading-equipment"),
    (21, "connected-catering-truck"),
    (22, "connected-pushback-tug"),
    (23, "worker"),
    (24, "safety-vest"),
    (25, "cone"),
    (26, "baggage-truck"),
    (27, "catering-truck"),
    (28, "fuel-truck"),
    (29, "ground-power-unit"),
    (30, "jet-bridge"),
    (31, "ramp-loader"),
    (32, "rolling-stairway"),
    (33, "stairway"),
    (34, "tank-hose"),
)

SEGMENTATION_CLASSES: tuple[tuple[int, str], ...] = (
    (0, "aircraft"),
    (5, "tug"),
    (23, "worker"),
    (24, "safety-vest"),
    (25, "cone"),
)

SOURCE_SUPERVISED_DETECTION: dict[str, frozenset[int]] = {
    "airport-ground-operations": frozenset({0, 5, 23, 24, 25}),
    "diploma-2": frozenset({0, 5, 26, 27, 28, 29, 30, 31, 32, 33, 34}),
    "aircraft-turnaround": frozenset({0, 19, 20, 21, 22}),
}

CANONICAL_TO_DETECTION = {class_id: index for index, (class_id, _name) in enumerate(DETECTION_CLASSES)}
CANONICAL_TO_SEGMENTATION = {class_id: index for index, (class_id, _name) in enumerate(SEGMENTATION_CLASSES)}
