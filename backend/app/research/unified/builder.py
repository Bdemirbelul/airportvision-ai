"""Convert source polygons with the approved registry.

Unapproved labels stay in the issue list. They are not written as boxes and
their pixels are not described as verified background.
"""

from __future__ import annotations

from app.research.unified.geometry import Conversion, convert_polygons
from app.research.unified.ontology import SourceDecision


def build_frame(
    width: int,
    height: int,
    shapes: list[dict],
    decisions: list[SourceDecision] | tuple[SourceDecision, ...] | None = None,
) -> dict[str, object]:
    conversion: Conversion = convert_polygons(width, height, shapes, decisions)
    detection_on = bool(conversion.boxes)
    segmentation_on = conversion.painted_polygons > 0
    return {
        "detectionSupervision": "available" if detection_on else "absent",
        "segmentationSupervision": "available" if segmentation_on else "absent",
        "boxes": [
            {
                "className": box.class_name,
                "classId": box.class_id,
                "cx": box.cx,
                "cy": box.cy,
                "width": box.width,
                "height": box.height,
            }
            for box in conversion.boxes
        ] if detection_on else None,
        "issues": conversion.issues,
        "paintedPolygons": conversion.painted_polygons,
        "unmappedPolygons": conversion.unmapped_polygons,
        "maskCounts": conversion.mask_counts,
        "negativeDetection": False,
        "width": width,
        "height": height,
    }


class ExportBlocked(ValueError):
    """A frame still has unresolved annotations, so it is not an export."""


def detection_exports(frame: dict[str, object], image_id: str) -> dict[str, object]:
    """YOLO lines and one COCO image record, only for a clean approved frame.

    Unresolved issues stay on the frame. They are not dropped from the export
    by omitting them.
    """
    if frame.get("detectionSupervision") != "available" or not frame.get("boxes"):
        raise ExportBlocked("Detection export requires approved instance boxes.")
    if frame.get("issues"):
        raise ExportBlocked("Unresolved annotation issues block detection export.")
    width = int(frame["width"])
    height = int(frame["height"])
    yolo: list[str] = []
    annotations: list[dict[str, object]] = []
    for index, box in enumerate(frame["boxes"]):  # type: ignore[arg-type]
        yolo.append(
            f"{int(box['classId'])} {float(box['cx']):.6f} {float(box['cy']):.6f} "
            f"{float(box['width']):.6f} {float(box['height']):.6f}"
        )
        box_width = float(box["width"]) * width
        box_height = float(box["height"]) * height
        annotations.append(
            {
                "id": index,
                "image_id": image_id,
                "category_id": int(box["classId"]),
                "category_name": box["className"],
                "bbox": [
                    float(box["cx"]) * width - box_width / 2,
                    float(box["cy"]) * height - box_height / 2,
                    box_width,
                    box_height,
                ],
                "iscrowd": 0,
            }
        )
    return {
        "yolo": yolo,
        "coco": {"images": [{"id": image_id, "width": width, "height": height}], "annotations": annotations},
    }
