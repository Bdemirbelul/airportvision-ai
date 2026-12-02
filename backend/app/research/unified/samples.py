"""One image can supervise detection, segmentation, both, or neither.

A missing annotation is not a negative example. An image-level task mask does
not cover classes that the source never annotated.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from app.research.unified import IGNORE_INDEX, ONTOLOGY_VERSION


@dataclass
class UnifiedSample:
    sample_id: str
    image: str
    width: int
    height: int
    sha256: str
    detection_boxes: list[dict[str, float | int | str]] | None
    mask: str | None
    detection_supervision: str
    segmentation_supervision: str
    known_detection_classes: list[str] = field(default_factory=list)
    known_segmentation_classes: list[str] = field(default_factory=list)
    ignore_index: int = IGNORE_INDEX
    source: str = ""
    camera_id: str | None = None
    video_id: str | None = None
    sequence_id: str | None = None
    provenance: str = ""
    verification: str = "unverified"
    split: str = "unassigned"
    ontology_version: str = ONTOLOGY_VERSION

    def task_weights(self) -> dict[str, object]:
        detection = self.detection_supervision == "available"
        segmentation = self.segmentation_supervision == "available"
        return {
            "mDet": 1 if detection else 0,
            "mSeg": 1 if segmentation else 0,
            "knownDetectionClasses": list(self.known_detection_classes),
            "knownSegmentationClasses": list(self.known_segmentation_classes),
            "imageMaskIsSufficient": False,
            "policy": (
                "Missing supervision is not a negative. "
                "A class absent from the known-class list is not trained on this image, even when the task mask is on."
            ),
        }


def sample_errors(sample: UnifiedSample) -> list[str]:
    errors: list[str] = []
    if sample.ontology_version != ONTOLOGY_VERSION:
        errors.append("Ontology version does not match the registry.")
    if sample.width <= 0 or sample.height <= 0:
        errors.append("Image dimensions must be positive.")
    if sample.detection_supervision not in {"available", "absent"}:
        errors.append("Detection supervision must be available or absent.")
    if sample.segmentation_supervision not in {"available", "absent"}:
        errors.append("Segmentation supervision must be available or absent.")
    if sample.detection_supervision == "absent" and sample.detection_boxes:
        errors.append("Detection boxes are present while detection supervision is absent.")
    if sample.detection_supervision == "available" and sample.detection_boxes is None:
        errors.append("Available detection supervision needs a box list. An empty list is a verified empty.")
    if sample.segmentation_supervision == "absent" and sample.mask:
        errors.append("A mask path is present while segmentation supervision is absent.")
    if sample.segmentation_supervision == "available" and not sample.mask:
        errors.append("Available segmentation supervision needs a mask path.")
    if any(name == "background" for name in sample.known_detection_classes):
        errors.append("Background is not a detection class.")
    for box in sample.detection_boxes or []:
        for key in ("cx", "cy", "width", "height"):
            value = float(box[key])
            if not 0 < value <= 1:
                errors.append(f"Box {key} is outside 0 to 1.")
    return errors


def manifest_errors(samples: list[UnifiedSample]) -> list[str]:
    errors: list[str] = []
    seen: dict[str, str] = {}
    for sample in samples:
        errors.extend(f"{sample.sample_id}: {item}" for item in sample_errors(sample))
        if sample.split == "unassigned" or not sample.sha256:
            continue
        previous = seen.get(sample.sha256)
        if previous and previous != sample.split:
            errors.append(f"SHA-256 {sample.sha256} is in {previous} and {sample.split}.")
        seen[sample.sha256] = sample.split
    return errors
