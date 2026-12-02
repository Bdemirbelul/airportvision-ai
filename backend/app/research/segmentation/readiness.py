"""Read-only training readiness. The command records blockers and does not clear them."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from app.research.segmentation import IGNORE_INDEX
from app.research.segmentation.io import read_bgr, read_unchanged
from app.research.segmentation.mapping import SemanticClassMap


def training_readiness(
    mapping: SemanticClassMap,
    *,
    groups_confirmed: bool,
    dataset_dir: Path | None = None,
    repair_summary: dict[str, object] | None = None,
    boundary_summary: dict[str, object] | None = None,
    leakage: dict[str, object] | None = None,
) -> dict[str, object]:
    checks = [
        _mapping_check(mapping),
        _license_check(mapping),
        _group_check(groups_confirmed, leakage),
        _polygon_check(repair_summary, boundary_summary),
    ]
    if dataset_dir is None:
        checks.append(_missing("mask-integrity", "No dataset directory was supplied."))
        checks.append(_missing("rgb-mask-alignment", "No dataset directory was supplied."))
        checks.append(_missing("class-coverage", "No dataset directory was supplied."))
        checks.append(_missing("checksums", "No dataset directory was supplied."))
    else:
        header, samples, checksum_ok = _load_dataset(dataset_dir)
        checks.append(_checksum_check(header, checksum_ok))
        checks.extend(_mask_checks(dataset_dir, header, samples, mapping))
    checks.append(_ignore_check(mapping, dataset_dir))
    status = _overall(checks)
    return {
        "status": status,
        "trainingUse": mapping.training_use,
        "verified": mapping.verified,
        "measuredAccuracy": None,
        "checks": checks,
        "statement": "This report does not authorize training and does not change trainingUse.",
    }


def _mapping_check(mapping: SemanticClassMap) -> dict[str, str]:
    if mapping.verified:
        return _row("mapping-verification", "PASS", "The class mapping file is marked verified.")
    return _row(
        "mapping-verification",
        "BLOCK",
        "The class mapping is not verified.",
        "Review the mapping table and set verified true only after an operator approves every row.",
    )


def _license_check(mapping: SemanticClassMap) -> dict[str, str]:
    if mapping.training_use == "allowed" and mapping.license.strip() and mapping.usage_terms.strip() and mapping.verified:
        return _row("training-license", "PASS", "trainingUse is allowed and the terms are recorded.")
    return _row(
        "training-license",
        "BLOCK",
        f"trainingUse is {mapping.training_use}. License text is empty." if not mapping.license.strip() else f"trainingUse is {mapping.training_use}.",
        "Set trainingUse to allowed only from verified source terms. This command will not do that.",
    )


def _group_check(groups_confirmed: bool, leakage: dict[str, object] | None) -> dict[str, str]:
    if not groups_confirmed:
        detail = "Sequence groups are not confirmed as independent cameras."
        if leakage and int(leakage.get("crossSplitPairs") or 0) > 0:
            detail += f" {leakage['crossSplitPairs']} cross-split pairs are within the near-duplicate distance."
        return _row(
            "group-split",
            "BLOCK",
            detail,
            "Confirm the camera relationship in writing before using the split for a published score.",
        )
    if leakage and int(leakage.get("crossSplitPairs") or 0) > 0:
        return _row(
            "group-split",
            "WARN",
            f"Groups are marked confirmed, and {leakage['crossSplitPairs']} cross-split near-duplicates remain.",
            "Inspect the listed pairs before publishing a score.",
        )
    return _row("group-split", "PASS", "Group confirmation is present and no cross-split near-duplicate was supplied.")


def _polygon_check(repairs: dict[str, object] | None, boundaries: dict[str, object] | None) -> dict[str, str]:
    if repairs is None or boundaries is None:
        return _row(
            "polygon-quality",
            "WARN",
            "Polygon and boundary audits were not supplied.",
            "Run the polygon audit and keep self-intersecting regions at the ignore index until they are reviewed.",
        )
    repair_count = int(repairs.get("count") or 0)
    malformed = int((boundaries.get("byCategory") or {}).get("mostly-outside") or 0)
    partial = int((boundaries.get("byCategory") or {}).get("partial-outside") or 0)
    if repair_count or malformed or partial:
        return _row(
            "polygon-quality",
            "WARN",
            (
                f"{repair_count} self-intersecting polygons and {malformed + partial} "
                "out-of-frame polygons need review. Source JSON was not changed."
            ),
            "Accept or reject each repair candidate. Ambiguous pixels stay ignore index 255.",
        )
    return _row("polygon-quality", "PASS", "The supplied audit has no self-intersections or substantial out-of-frame area.")


def _checksum_check(header: dict | None, checksum_ok: bool) -> dict[str, str]:
    if header is None:
        return _row("checksums", "BLOCK", "dataset.json is missing.", "Export the dataset before the readiness check.")
    if checksum_ok:
        return _row("checksums", "PASS", "samples.jsonl matches the recorded SHA-256.")
    return _row("checksums", "BLOCK", "samples.jsonl does not match samplesSha256.", "Export the dataset again. Do not train from a changed manifest.")


def _mask_checks(dataset_dir: Path, header: dict | None, samples: list[dict], mapping: SemanticClassMap) -> list[dict[str, str]]:
    if header is None or not samples:
        return [
            _row("mask-integrity", "BLOCK", "No written masks were listed.", "Export the provisional masks first."),
            _row("rgb-mask-alignment", "BLOCK", "No samples were available to compare.", "Export the provisional masks first."),
            _row("class-coverage", "WARN", "Class coverage could not be counted."),
        ]
    allowed = {item.id for item in mapping.classes} | {int(header.get("ignoreIndex") or IGNORE_INDEX)}
    bad_values = 0
    bad_shape = 0
    misaligned = 0
    coverage: dict[str, Counter] = {}
    for sample in samples:
        mask_path = dataset_dir / str(sample.get("mask") or "")
        mask = read_unchanged(mask_path)
        split = str(sample.get("split") or "unassigned")
        if mask is None or mask.ndim != 2:
            bad_shape += 1
            continue
        if mask.shape != (sample.get("height"), sample.get("width")):
            bad_shape += 1
        values = {int(value) for value in np.unique(mask)}
        if not values <= allowed:
            bad_values += 1
        coverage.setdefault(split, Counter())
        for value, count in zip(*np.unique(mask, return_counts=True)):
            coverage[split][int(value)] += int(count)
        image = _source_image(header, sample)
        decoded = read_bgr(image) if image is not None else None
        if decoded is None or decoded.shape[0] != mask.shape[0] or decoded.shape[1] != mask.shape[1]:
            misaligned += 1
        del mask, decoded
    integrity = (
        _row("mask-integrity", "PASS", f"{len(samples)} masks are single-channel and use mapped class ids or the ignore index.")
        if bad_values == 0 and bad_shape == 0
        else _row(
            "mask-integrity",
            "BLOCK",
            f"{bad_shape} masks have the wrong shape and {bad_values} contain values outside the map.",
            "Rebuild the masks. Do not relabel ignore pixels as a class.",
        )
    )
    alignment = (
        _row("rgb-mask-alignment", "PASS", "Each checked image matches its mask height and width.")
        if misaligned == 0
        else _row(
            "rgb-mask-alignment",
            "BLOCK",
            f"{misaligned} images do not match their mask size.",
            "Rebuild the sample from the source frame. Do not resize the mask to fit.",
        )
    )
    return [integrity, alignment, _coverage_check(mapping, coverage)]


def _coverage_check(mapping: SemanticClassMap, coverage: dict[str, Counter]) -> dict[str, str]:
    missing = []
    for split, counts in sorted(coverage.items()):
        present = {class_id for class_id in counts if class_id != IGNORE_INDEX and counts[class_id] > 0}
        absent = [item.name for item in mapping.classes if item.id not in present]
        if absent:
            missing.append(f"{split}: {', '.join(absent)}")
    if not coverage:
        return _row("class-coverage", "WARN", "No mask pixels were counted.")
    if missing:
        return _row(
            "class-coverage",
            "WARN",
            "Some proposed classes have no pixels in a split. " + " | ".join(missing),
            "This is expected for a rare class. Do not invent pixels to balance the split.",
        )
    return _row("class-coverage", "PASS", "Every proposed class has at least one pixel in every split that was counted.")


def _ignore_check(mapping: SemanticClassMap, dataset_dir: Path | None) -> dict[str, str]:
    if mapping.ignore_index != IGNORE_INDEX:
        return _row(
            "ignore-index",
            "BLOCK",
            f"The ignore index is {mapping.ignore_index}, not {IGNORE_INDEX}.",
            "Keep unmapped and ambiguous pixels at 255.",
        )
    if dataset_dir is None:
        return _row("ignore-index", "PASS", "The mapping reserves 255 for unpainted, unmapped, and ambiguous pixels.")
    return _row(
        "ignore-index",
        "PASS",
        "Ignore index 255 is reserved. Ambiguous repairs and unpainted pixels use it instead of a class id.",
    )


def _load_dataset(dataset_dir: Path) -> tuple[dict | None, list[dict], bool]:
    header_path = dataset_dir / "dataset.json"
    samples_path = dataset_dir / "samples.jsonl"
    if not header_path.is_file() or not samples_path.is_file():
        return None, [], False
    header = json.loads(header_path.read_text(encoding="utf-8"))
    raw = samples_path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    samples = []
    for line in raw.decode("utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("status") == "written":
            samples.append(row)
    return header, samples, digest == header.get("samplesSha256")


def _source_image(header: dict, sample: dict) -> Path | None:
    name = str(sample.get("imageName") or "")
    sequence = str(sample.get("sequenceId") or "")
    for root in header.get("sourceRoots") or []:
        candidate = Path(root)
        if candidate.name == sequence and (candidate / name).is_file():
            return candidate / name
        if (candidate / name).is_file():
            return candidate / name
    return None


def _missing(check_id: str, detail: str) -> dict[str, str]:
    return _row(check_id, "WARN", detail, "Point the command at the exported dataset directory.")


def _overall(checks: list[dict[str, str]]) -> str:
    statuses = [item["status"] for item in checks]
    if "BLOCK" in statuses:
        return "BLOCK"
    if "WARN" in statuses:
        return "WARN"
    return "PASS"


def _row(check_id: str, status: str, detail: str, remediation: str = "") -> dict[str, str]:
    return {"id": check_id, "status": status, "detail": detail, "remediation": remediation}
