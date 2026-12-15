"""Admission gates for an external detection source.

A gate records a failure. It does not rewrite a bad box into a valid one,
and it does not treat a name resemblance as a verified class.
"""

from __future__ import annotations

import hashlib
import io
from collections import Counter
from pathlib import Path

from PIL import Image, ImageOps

MAPPING_STATUSES = (
    "VERIFIED_EQUIVALENT",
    "PARTIAL_MATCH",
    "AMBIGUOUS",
    "INCOMPATIBLE",
    "HUMAN_REVIEW_REQUIRED",
)

# None of these are VERIFIED_EQUIVALENT. Visual examples of the downloaded
# boxes were not available for the Roboflow sources, and the local ontology
# already refuses several near names.
RAW_DECISIONS: dict[str, dict[str, object]] = {
    "aerobridge": {
        "status": "HUMAN_REVIEW_REQUIRED",
        "candidate": "jet-bridge",
        "reason": "A jet bridge is a candidate. The connected-boarding-bridge class is only the attached state, and this export was not inspected box by box.",
    },
    "tow tug": {
        "status": "HUMAN_REVIEW_REQUIRED",
        "candidate": "tug",
        "reason": "The source does not say the tug is connected, so connected-pushback-tug is the wrong class. Tug still needs a box review.",
    },
    "belt loader": {
        "status": "HUMAN_REVIEW_REQUIRED",
        "candidate": None,
        "reason": "The diploma mapping states that a ramp loader is not relabeled as a belt loader. The names are not accepted as the same object.",
    },
    "belt loader roof": {
        "status": "INCOMPATIBLE",
        "candidate": None,
        "reason": "A roof region is not the whole ramp loader or belt loader.",
    },
    "window": {
        "status": "INCOMPATIBLE",
        "candidate": None,
        "reason": "A window is not an equipment class.",
    },
    "fuel tanker": {
        "status": "HUMAN_REVIEW_REQUIRED",
        "candidate": "fuel-truck",
        "reason": "A fuel tanker may be a fuel truck. The box extent was not reviewed.",
    },
    "fuel line": {
        "status": "HUMAN_REVIEW_REQUIRED",
        "candidate": "tank-hose",
        "reason": "A fuel line may be a hose, a ground marking, or a partial extent. It is not accepted as tank-hose.",
    },
    "fuel tube": {
        "status": "HUMAN_REVIEW_REQUIRED",
        "candidate": "tank-hose",
        "reason": "A fuel tube may be a hose. The object extent was not reviewed.",
    },
    "baggage container": {
        "status": "INCOMPATIBLE",
        "candidate": None,
        "reason": "A baggage container is not a baggage truck.",
    },
    "airplane": {
        "status": "HUMAN_REVIEW_REQUIRED",
        "candidate": "aircraft",
        "reason": "The class name matches aircraft. The boxes in this export were not opened, so the mapping stays unverified.",
    },
    "tractor": {
        "status": "HUMAN_REVIEW_REQUIRED",
        "candidate": "tug",
        "reason": "The ontology already says a tractor may be a tug and that the words are not the same object.",
    },
    "baggage_truck": {
        "status": "HUMAN_REVIEW_REQUIRED",
        "candidate": "baggage-truck",
        "reason": "The diploma export uses this name for a baggage truck. A new source still needs its own boxes reviewed.",
    },
    "catering_truck": {
        "status": "HUMAN_REVIEW_REQUIRED",
        "candidate": "catering-truck",
        "reason": "Catering truck is not the connected-catering-truck class unless the source says the truck is connected.",
    },
    "gpu_unit": {
        "status": "HUMAN_REVIEW_REQUIRED",
        "candidate": "ground-power-unit",
        "reason": "A GPU unit may be a ground power unit. The physical object was not reviewed.",
    },
    "belt_loader": {
        "status": "HUMAN_REVIEW_REQUIRED",
        "candidate": None,
        "reason": "A belt loader is not accepted as a ramp loader.",
    },
    "pushback_tractor": {
        "status": "HUMAN_REVIEW_REQUIRED",
        "candidate": "tug",
        "reason": "Pushback tractor is not the connected-only pushback class unless connection is the annotation rule.",
    },
    "fuel_tanker": {
        "status": "HUMAN_REVIEW_REQUIRED",
        "candidate": "fuel-truck",
        "reason": "A fuel tanker may be a fuel truck. The box was not reviewed.",
    },
    "fmc_loader": {
        "status": "AMBIGUOUS",
        "candidate": None,
        "reason": "An FMC loader can be cargo equipment or a loader. One official class is not established.",
    },
    "person": {
        "status": "INCOMPATIBLE",
        "candidate": None,
        "reason": "Person is omitted from the detector. It is not worker.",
    },
    "person wearing reflective vests": {
        "status": "INCOMPATIBLE",
        "candidate": None,
        "reason": "A person wearing a vest is not the vest class and is not automatically worker.",
    },
    "transport container": {
        "status": "INCOMPATIBLE",
        "candidate": None,
        "reason": "A container is not a baggage truck.",
    },
    "container trolley": {
        "status": "INCOMPATIBLE",
        "candidate": None,
        "reason": "A container trolley is a cart, not a baggage truck.",
    },
    "passenger stairway": {
        "status": "HUMAN_REVIEW_REQUIRED",
        "candidate": None,
        "reason": "The source does not say whether the stairway rolls. Rolling-stairway and stairway stay separate.",
    },
    "traffic cone": {
        "status": "HUMAN_REVIEW_REQUIRED",
        "candidate": "cone",
        "reason": "A traffic cone may be the cone class. The apron cone variants include lights and signs, so the specific id still needs review.",
    },
    "tank truck": {
        "status": "HUMAN_REVIEW_REQUIRED",
        "candidate": "fuel-truck",
        "reason": "A tank truck may be a fuel truck or another tanker. The picture was not reviewed.",
    },
    "conveyer vehicle": {
        "status": "HUMAN_REVIEW_REQUIRED",
        "candidate": None,
        "reason": "A conveyer vehicle is not accepted as a ramp loader.",
    },
    "loading ramp": {
        "status": "AMBIGUOUS",
        "candidate": None,
        "reason": "A loading ramp may be a stair, a belt, or a ramp. It is not one official class.",
    },
    "license plate": {
        "status": "INCOMPATIBLE",
        "candidate": None,
        "reason": "A plate is not an equipment class.",
    },
    "fleet number": {
        "status": "INCOMPATIBLE",
        "candidate": None,
        "reason": "A fleet number is not an equipment class.",
    },
}


def decide_raw_label(raw: str) -> dict[str, object]:
    """One mapping decision. Unknown names stay human-review and are not guessed."""
    key = " ".join(raw.replace("_", " ").replace("-", " ").split()).casefold()
    found = RAW_DECISIONS.get(key)
    if found is None:
        return {
            "raw": raw,
            "status": "HUMAN_REVIEW_REQUIRED",
            "candidate": None,
            "reason": "No reviewed mapping exists for this source string.",
        }
    return {"raw": raw, **found}


def _ahash(image: Image.Image) -> int:
    gray = image.convert("L").resize((8, 8))
    pixels = list(gray.get_flattened_data())
    average = sum(pixels) / len(pixels)
    bits = 0
    for index, value in enumerate(pixels):
        if value >= average:
            bits |= 1 << index
    return bits


def inspect_yolo_tree(
    root: Path,
    *,
    annotation_generation: str,
    locked_sha256: set[str] | None = None,
) -> dict[str, object]:
    """Open every image under ``root`` and parse paired YOLO label files.

    Invalid lines are counted and left unchanged. A pseudo-label file cannot
    become an accepted box.
    """
    locked = locked_sha256 or set()
    images = sorted(
        path
        for path in root.rglob("*")
        if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"} and ".cache" not in path.parts
    )
    decoded = 0
    unreadable: list[str] = []
    exact_overlap: list[str] = []
    overlap_count = 0
    hashes: list[str] = []
    hash_counts: Counter[str] = Counter()
    visual: list[int] = []
    label_problems: list[str] = []
    class_ids: Counter[str] = Counter()
    boxes = 0
    invalid_boxes = 0
    exif_transposed = 0
    for path in images:
        try:
            data = path.read_bytes()
        except OSError as exc:
            if len(unreadable) < 24:
                unreadable.append(f"{path.name}: {exc.__class__.__name__}")
            continue
        digest = hashlib.sha256(data).hexdigest()
        hashes.append(digest)
        hash_counts[digest] += 1
        if digest in locked:
            overlap_count += 1
            if len(exact_overlap) < 24:
                exact_overlap.append(path.name)
        try:
            with Image.open(io.BytesIO(data)) as image:
                image.verify()
            with Image.open(io.BytesIO(data)) as image:
                exif = image.getexif()
                orientation = int(exif.get(274, 1) or 1) if exif else 1
                if orientation not in {0, 1}:
                    exif_transposed += 1
                    image = ImageOps.exif_transpose(image)
                visual.append(_ahash(image))
            decoded += 1
        except (OSError, SyntaxError, ValueError) as exc:
            if len(unreadable) < 24:
                unreadable.append(f"{path.name}: {exc.__class__.__name__}")
            continue
        label = _label_for(path)
        if label is None or not label.is_file():
            continue
        text = label.read_text(encoding="utf-8", errors="replace")
        for line_number, line in enumerate(text.splitlines(), start=1):
            if not line.strip():
                continue
            problem = _yolo_line(line)
            boxes += 1
            if problem is not None:
                invalid_boxes += 1
                if len(label_problems) < 24:
                    label_problems.append(f"{label.name}:{line_number}: {problem}")
                continue
            class_ids[line.split()[0]] += 1
    near = 0
    ordered = sorted(visual)
    for left, right in zip(ordered, ordered[1:], strict=False):
        if int(left ^ right).bit_count() <= 6:
            near += 1
    accepted = 0
    if annotation_generation != "human-publisher" or exact_overlap or unreadable or invalid_boxes:
        accepted = 0
    return {
        "images_found": len(images),
        "decoded": decoded,
        "unreadable": unreadable,
        "exif_orientations_not_identity": exif_transposed,
        "exact_hash_extras": sum(count - 1 for count in hash_counts.values() if count > 1),
        "locked_split_sha256_overlaps": overlap_count,
        "locked_overlap_examples": exact_overlap,
        "near_duplicate_pairs_in_sorted_hash": near,
        "boxes": boxes,
        "invalid_boxes": invalid_boxes,
        "label_problems": label_problems,
        "class_id_counts": dict(class_ids),
        "accepted_boxes": accepted,
        "rejected_boxes": boxes,
        "provisional_boxes": boxes if annotation_generation != "human-publisher" else 0,
        "annotation_generation": annotation_generation,
        "repairs_applied": 0,
    }


def _label_for(image: Path) -> Path | None:
    if "images" in image.parts:
        parts = list(image.parts)
        index = parts.index("images")
        parts[index] = "labels"
        return Path(*parts).with_suffix(".txt")
    return image.with_suffix(".txt")


def _yolo_line(line: str) -> str | None:
    parts = line.split()
    if len(parts) != 5:
        return "A YOLO box needs five fields."
    try:
        class_id = int(parts[0])
        values = [float(part) for part in parts[1:]]
    except ValueError:
        return "A field is not numeric."
    if class_id < 0:
        return "The class index is negative."
    cx, cy, width, height = values
    if not all(map(_finite, values)):
        return "A coordinate is not finite."
    if width <= 0 or height <= 0:
        return "The box has no positive area."
    if not 0 <= cx <= 1 or not 0 <= cy <= 1 or width > 1 or height > 1:
        return "A normalized coordinate is outside 0 to 1."
    if cx - width / 2 < -1e-6 or cy - height / 2 < -1e-6 or cx + width / 2 > 1 + 1e-6 or cy + height / 2 > 1 + 1e-6:
        return "The box leaves the frame."
    return None


def _finite(value: float) -> bool:
    return value == value and value not in {float("inf"), float("-inf")}
