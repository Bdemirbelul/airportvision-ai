"""Proposed airport label ontology.

This table does not rewrite any dataset. Ambiguous source classes stay
unmapped until an operator reviews them. Background is a segmentation label,
not a detection class.
"""

from __future__ import annotations

DETECTION_CLASSES = (
    "aircraft",
    "person",
    "passenger-bus",
    "car",
    "truck",
    "tug",
    "baggage-cart",
    "ground-support-vehicle",
    "emergency-vehicle",
)

SEGMENTATION_CLASSES = (
    "background",
    "boarding-bridge",
    "runway",
    "taxiway",
    "apron",
    "aircraft-stand",
    "terminal",
    "grass",
    "building",
)

# status: direct, ambiguous, rejected. task says where the source label can land.
SOURCE_MAPPINGS = (
    {"source": "coco-yolo", "raw": "airplane", "task": "detection", "target": "aircraft", "status": "direct", "note": "COCO airplane is an aircraft instance."},
    {"source": "coco-yolo", "raw": "person", "task": "detection", "target": "person", "status": "direct", "note": "A person box is not a passenger-role label."},
    {"source": "coco-yolo", "raw": "bus", "task": "detection", "target": "passenger-bus", "status": "ambiguous", "note": "A bus is not automatically a passenger bus."},
    {"source": "coco-yolo", "raw": "car", "task": "detection", "target": "car", "status": "direct", "note": "Car stays car. It is not a tug or a baggage cart."},
    {"source": "coco-yolo", "raw": "truck", "task": "detection", "target": "truck", "status": "ambiguous", "note": "An airport truck may be a tug or a generic truck. Do not collapse them."},
    {"source": "aeroscapes", "raw": "background", "task": "segmentation", "target": "background", "status": "direct", "note": "Background is not a bounding-box class."},
    {"source": "aeroscapes", "raw": "person", "task": "segmentation", "target": "person", "status": "ambiguous", "note": "Aeroscapes person is a pixel class, not a verified detection box."},
    {"source": "aeroscapes", "raw": "car", "task": "segmentation", "target": "car", "status": "ambiguous", "note": "Pixel car is not a detection box and is not ground-support equipment."},
    {"source": "aeroscapes", "raw": "road", "task": "segmentation", "target": None, "status": "ambiguous", "note": "Road is not runway, taxiway, or apron."},
    {"source": "aeroscapes", "raw": "vegetation", "task": "segmentation", "target": "grass", "status": "ambiguous", "note": "Vegetation includes more than grass."},
    {"source": "aeroscapes", "raw": "construction", "task": "segmentation", "target": None, "status": "ambiguous", "note": "Construction is not a terminal or a boarding bridge."},
    {"source": "aeroscapes", "raw": "sky", "task": "segmentation", "target": "background", "status": "rejected", "note": "Sky must not be merged into background without a new class decision."},
    {"source": "aeroscapes", "raw": "drone", "task": "detection", "target": None, "status": "rejected", "note": "A drone is not an aircraft."},
    {"source": "aeroscapes", "raw": "boat", "task": "detection", "target": None, "status": "rejected", "note": "A boat is not an aircraft or a ground vehicle."},
    {"source": "aeroscapes", "raw": "bike", "task": "detection", "target": None, "status": "rejected", "note": "No bicycle class is in the airport detection list."},
    {"source": "aeroscapes", "raw": "animal", "task": "detection", "target": None, "status": "rejected", "note": "No animal class is in the airport detection list."},
    {"source": "aeroscapes", "raw": "obstacle", "task": "detection", "target": None, "status": "ambiguous", "note": "Obstacle is not infrastructure and not a vehicle."},
    {"source": "avss", "raw": "airplane", "task": "segmentation", "target": "aircraft", "status": "ambiguous", "note": "AVSS airplane pixels are mask candidates, not approved detection boxes."},
    {"source": "local-recall", "raw": "aircraft", "task": "detection", "target": "aircraft", "status": "direct", "note": "Only an operator-approved box counts."},
)


def ambiguous_mappings() -> list[dict[str, str | None]]:
    return [dict(row) for row in SOURCE_MAPPINGS if row["status"] == "ambiguous"]


def direct_detection_targets() -> list[str]:
    targets = []
    for row in SOURCE_MAPPINGS:
        if row["status"] == "direct" and row["task"] == "detection" and row["target"]:
            targets.append(str(row["target"]))
    return targets
