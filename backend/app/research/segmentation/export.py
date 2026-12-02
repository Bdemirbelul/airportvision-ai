"""Write masks and manifests one frame at a time.

The writer keeps counters and the current frame. It does not retain the mask stack.
trainingUse is copied from the mapping and the proposed writer cannot set it to allowed.
"""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

from app.research.segmentation.io import read_bgr, write_image

from app.config import get_settings
from app.research.segmentation import MAPPING_ID_SOURCE, SEGMENTATION_SPEC_VERSION
from app.research.segmentation.errors import SegmentationDataError
from app.research.segmentation.mapping import SemanticClassMap, alias_table, training_blockers
from app.research.segmentation.raster import rasterize_polygons
from app.research.segmentation.splits import assign_sequence_splits, sequence_frames

PROTECTED_DATASET_IDS = {"aircraft-v1"}
EXPORT_STATEMENT = (
    "This export prepares masks and manifests. It is not a trained model and it is not a benchmark result."
)


def export_segmentation(
    roots: list[Path],
    destination: Path,
    *,
    dataset_id: str,
    mapping: SemanticClassMap,
    seed: int,
    accept_proposed: bool,
    groups_confirmed: bool = False,
    created_at: str | None = None,
    chunk_size: int = 32,
) -> dict[str, object]:
    _reject_protected_destination(dataset_id, destination)
    if not accept_proposed and not mapping.verified:
        raise SegmentationDataError(
            "The mapping is not verified. Pass accept_proposed to build a provisional dataset. "
            "That flag does not approve the labels or the license."
        )
    aliases = alias_table(mapping, accept_proposed=accept_proposed)
    split = assign_sequence_splits(roots, seed, groups_confirmed=groups_confirmed)
    destination.mkdir(parents=True, exist_ok=True)
    mask_dir = destination / "masks"
    mask_dir.mkdir(exist_ok=True)
    samples_path = destination / "samples.jsonl"
    counts = {"train": 0, "val": 0, "test": 0}
    written = 0
    skipped = 0
    with samples_path.open("w", encoding="utf-8") as handle:
        for sequence_id, annotation, image in sequence_frames(roots):
            record, mask = _one_frame(sequence_id, annotation, image, aliases, mapping, split)
            if mask is None:
                skipped += 1
                handle.write(json.dumps(record, separators=(",", ":")) + "\n")
                continue
            sample_id = str(record["sampleId"])
            mask_path = mask_dir / f"{sample_id}.png"
            if not write_image(mask_path, mask):
                raise SegmentationDataError(f"Could not write {mask_path.name}.")
            record["mask"] = f"masks/{sample_id}.png"
            record["maskSha256"] = _sha256(mask_path)
            handle.write(json.dumps(record, separators=(",", ":")) + "\n")
            written += 1
            counts[str(record["split"])] = counts.get(str(record["split"]), 0) + 1
            del mask
            if chunk_size > 0 and written % chunk_size == 0:
                handle.flush()
    blockers = training_blockers(mapping, groups_confirmed=groups_confirmed)
    header = {
        "datasetId": dataset_id,
        "exportVersion": SEGMENTATION_SPEC_VERSION,
        "createdAt": created_at or datetime.now(timezone.utc).isoformat(),
        "mappingVersion": mapping.mapping_version,
        "mappingVerified": mapping.verified,
        "mappingSha256": _sha256_text(json.dumps(mapping.model_dump(mode="json"), sort_keys=True)),
        "trainingUse": mapping.training_use,
        "redistribution": mapping.redistribution,
        "license": mapping.license,
        "usageTerms": mapping.usage_terms,
        "ignoreIndex": mapping.ignore_index,
        "overlapPolicy": mapping.overlap_policy,
        "idSource": MAPPING_ID_SOURCE,
        "officialAvssClassIds": False,
        "acceptProposed": accept_proposed,
        "groupsConfirmed": groups_confirmed,
        "scoringBlocked": not groups_confirmed,
        "trainingBlocked": True,
        "blockers": blockers,
        "seed": seed,
        "split": split,
        "sampleCount": written,
        "skipped": skipped,
        "splitCounts": counts,
        "samplesSha256": _sha256(samples_path),
        "sourceRoots": [str(path) for path in roots],
        "measuredAccuracy": None,
        "statement": EXPORT_STATEMENT,
    }
    if mapping.training_use != "allowed" or not mapping.verified or not groups_confirmed:
        header["trainingBlocked"] = True
    else:
        header["trainingBlocked"] = False
    _write_header(destination / "dataset.json", header)
    return header


def _one_frame(sequence_id, annotation, image, aliases, mapping, split):
    payload = json.loads(annotation.read_text(encoding="utf-8"))
    width = payload.get("imageWidth") if isinstance(payload, dict) else None
    height = payload.get("imageHeight") if isinstance(payload, dict) else None
    sample_id = _sample_id(sequence_id, annotation.stem)
    base = {
        "sampleId": sample_id,
        "sequenceId": sequence_id,
        "filenamePrefix": annotation.stem.split("_", 1)[0],
        "imageName": image.name,
        "annotationName": annotation.name,
        "split": split["assignments"].get(sequence_id, "unassigned"),
        "imageSha256": _sha256(image),
        "annotationSha256": _sha256(annotation),
    }
    decoded = read_bgr(image)
    if decoded is None or not isinstance(width, int) or not isinstance(height, int):
        base["status"] = "skipped"
        base["reason"] = "image-or-size-unreadable"
        return base, None
    if decoded.shape[1] != width or decoded.shape[0] != height:
        base["status"] = "skipped"
        base["reason"] = "size-mismatch"
        return base, None
    shapes = [shape for shape in (payload.get("shapes") or []) if isinstance(shape, dict)]
    result = rasterize_polygons(
        width,
        height,
        shapes,
        aliases,
        overlap_policy=mapping.overlap_policy,
        ignore_index=mapping.ignore_index,
    )
    base.update(
        {
            "status": "written",
            "width": width,
            "height": height,
            "paintedPolygons": result.painted_polygons,
            "unmappedPolygons": result.unmapped_polygons,
            "invalidPolygons": result.invalid_polygons,
            "outOfBoundsPolygons": result.out_of_bounds_polygons,
            "overlapPixels": result.overlap_pixels,
        }
    )
    mask = result.mask
    del result
    return base, mask


def _reject_protected_destination(dataset_id: str, destination: Path) -> None:
    if dataset_id in PROTECTED_DATASET_IDS:
        raise SegmentationDataError("Refusing to write segmentation data over aircraft-v1.")
    detection = get_settings().detection_dataset_path.resolve()
    resolved = destination.resolve()
    if resolved == detection or detection in resolved.parents:
        raise SegmentationDataError("Segmentation export cannot write inside the detection dataset directory.")


def _sample_id(sequence_id: str, stem: str) -> str:
    raw = f"{sequence_id}-{stem}".lower().replace("_", "-")
    cleaned = "".join(character if character.isalnum() or character == "-" else "-" for character in raw)
    return cleaned.strip("-")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _write_header(path: Path, header: dict[str, object]) -> None:
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(header, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)
