"""Apply operator review decisions to a new map version.

Case-only spellings can share a research id when the operator accepted that fold.
car, other car, boarding bridge, and boarding bridge car stay separate classes.
A case fold inside one of those names does not merge it with the others.
verified and trainingUse are never set by this module.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from app.research.segmentation.errors import SegmentationDataError
from app.research.segmentation.mapping import (
    MappingConflict,
    SemanticClass,
    SemanticClassMap,
    normalize_label,
)

DECISIONS = {"approve-proposed-id", "keep-separate", "reject", "undecided"}
DISTINCT = ("car", "other car", "boarding bridge", "boarding bridge car")
VERSION_NAME = re.compile(r"semantic-classes-(\d+\.\d+\.\d+)\.json")


def load_review_decisions(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not isinstance(payload.get("decisions"), list):
        raise ValueError("The decisions file must contain a decisions list.")
    return payload


def mapping_version_key(version: str) -> tuple[int, int, int]:
    parts = str(version).split(".")
    if len(parts) != 3 or any(not part.isdigit() for part in parts):
        raise SegmentationDataError(f"Mapping version {version} is not major.minor.patch.")
    return tuple(int(part) for part in parts)


def next_mapping_version(version: str) -> str:
    major, minor, patch = mapping_version_key(version)
    return f"{major}.{minor}.{patch + 1}"


def destination_mapping_version(source_version: str, output: Path) -> str:
    """Choose a new map version and refuse to replace an earlier map file."""

    match = VERSION_NAME.fullmatch(output.name)
    version = match.group(1) if match else next_mapping_version(source_version)
    if mapping_version_key(version) <= mapping_version_key(source_version):
        raise SegmentationDataError(
            f"Mapping version {version} is not newer than {source_version}. The existing map was not overwritten."
        )
    if output.is_file() and match:
        current = _stored_mapping_version(output)
        if current == match.group(1):
            raise SegmentationDataError(
                f"{output.name} already records mapping version {current}. It was not overwritten."
            )
    if output.parent.is_dir():
        for path in output.parent.glob("semantic-classes-*.json"):
            if path.resolve() == output.resolve():
                continue
            taken = _file_versions(path)
            if version in taken:
                raise SegmentationDataError(
                    f"Mapping version {version} already exists in {path.name}. The previous map was not overwritten."
                )
    return version


def _stored_mapping_version(path: Path) -> str:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise SegmentationDataError(f"Class mapping {path.name} is not UTF-8 JSON.") from exc
    if not isinstance(payload, dict):
        raise SegmentationDataError(f"Class mapping {path.name} is not an object.")
    return str(payload.get("mappingVersion") or "")


def _file_versions(path: Path) -> set[str]:
    taken = set()
    match = VERSION_NAME.fullmatch(path.name)
    if match:
        taken.add(match.group(1))
    taken.add(_stored_mapping_version(path))
    return taken


def apply_review_decisions(
    mapping: SemanticClassMap,
    payload: dict,
    version: str | None = None,
) -> tuple[SemanticClassMap, dict]:
    """Validate every row and return a new unverified map plus a report."""

    reviewed_version = version or next_mapping_version(mapping.mapping_version)
    if mapping_version_key(reviewed_version) <= mapping_version_key(mapping.mapping_version):
        raise SegmentationDataError(
            f"Mapping version {reviewed_version} is not newer than {mapping.mapping_version}."
        )

    expected = {
        written: item
        for item in mapping.classes
        for written in item.proposed_from
    }
    seen: dict[str, dict] = {}
    errors = []
    rows = []
    claimed_verified = payload.get("verified") is True or payload.get("trainingUse") == "allowed"
    for raw in payload.get("decisions") or []:
        if not isinstance(raw, dict):
            errors.append("A decision row is not an object.")
            continue
        label = str(raw.get("rawLabel") or "")
        decision = str(raw.get("operatorDecision") or "undecided")
        normalized = normalize_label(label)
        item = expected.get(label)
        problems = []
        if label in seen:
            problems.append("duplicate raw label")
        if item is None:
            problems.append("raw label is not in the current map")
        elif normalize_label(str(raw.get("normalizedLabel") or label)) != item.name:
            problems.append("normalized label does not match the map")
        elif raw.get("proposedClassId") != item.id:
            problems.append(f"proposed class id {raw.get('proposedClassId')} does not match {item.id}")
        if decision not in DECISIONS:
            problems.append(f"unknown decision {decision}")
            decision = "undecided"
        if problems:
            errors.extend(f"{label or '(blank)'}: {problem}" for problem in problems)
        seen[label] = raw
        rows.append(
            {
                "rawLabel": label,
                "normalizedLabel": item.name if item is not None else normalized,
                "proposedClassId": None if item is None else item.id,
                "operatorDecision": decision,
                "accepted": False,
                "problems": problems,
            }
        )
    missing = [label for label in expected if label not in seen]
    for label in missing:
        item = expected[label]
        errors.append(f"{label}: missing from the decisions file")
        rows.append(
            {
                "rawLabel": label,
                "normalizedLabel": item.name,
                "proposedClassId": item.id,
                "operatorDecision": "undecided",
                "accepted": False,
                "problems": ["missing from the decisions file"],
            }
        )
    accepted_case = _accepted_case_names(mapping, rows)
    classes = []
    for item in mapping.classes:
        status = "case-alias-accepted" if item.name in accepted_case else "proposed"
        classes.append(
            SemanticClass(
                id=item.id,
                name=item.name,
                proposed_from=list(item.proposed_from),
                status=status,
            )
        )
    conflicts = []
    for conflict in mapping.conflicts:
        if conflict.kind == "case" and conflict.normalized in accepted_case:
            conflicts.append(
                MappingConflict(
                    kind="case",
                    status="case-alias-accepted",
                    normalized=conflict.normalized,
                    written=list(conflict.written),
                    note="The operator accepted these spellings as one research class. The class is not verified.",
                )
            )
            continue
        conflicts.append(conflict)
    updated = mapping.model_copy(
        update={
            "mapping_version": reviewed_version,
            "verified": False,
            "official_avss_class_ids": False,
            "training_use": "unresolved",
            "classes": classes,
            "conflicts": conflicts,
        }
    )
    for row in rows:
        row["accepted"] = _row_resolved(row, accepted_case, mapping)
    unresolved = [row for row in rows if not row["accepted"]]
    distinct_ids = {item.name: item.id for item in updated.classes if item.name in DISTINCT}
    report = {
        "mappingVersion": reviewed_version,
        "verified": False,
        "officialAvssClassIds": False,
        "trainingUse": "unresolved",
        "mappingVerified": False,
        "classCount": len(updated.classes),
        "researchClassIdsPreserved": [item.id for item in updated.classes] == [item.id for item in mapping.classes],
        "distinctCategories": distinct_ids,
        "caseMergesAccepted": sorted(accepted_case),
        "unresolved": [
            {
                "rawLabel": row["rawLabel"],
                "normalizedLabel": row["normalizedLabel"],
                "proposedClassId": row["proposedClassId"],
                "operatorDecision": row["operatorDecision"],
                "problems": row["problems"],
            }
            for row in unresolved
        ],
        "errors": errors,
        "ignoredVerificationClaim": claimed_verified,
        "decisionsApplied": len(errors) == 0,
        "sourceAnnotationsModified": False,
        "trainingStarted": False,
        "remainingBeforeTraining": _remaining(updated, unresolved),
    }
    if errors:
        report["decisionsApplied"] = False
    return updated, report


def _accepted_case_names(mapping: SemanticClassMap, rows: list[dict]) -> set[str]:
    by_label = {row["rawLabel"]: row for row in rows}
    accepted = set()
    for item in mapping.classes:
        spellings = list(item.proposed_from)
        if len(spellings) < 2:
            continue
        if any(normalize_label(label) != item.name for label in spellings):
            continue
        if all(
            by_label.get(label, {}).get("operatorDecision") == "approve-proposed-id" and not by_label.get(label, {}).get("problems")
            for label in spellings
        ):
            accepted.add(item.name)
    return accepted


def _row_resolved(row: dict, accepted_case: set[str], mapping: SemanticClassMap) -> bool:
    if row["problems"]:
        return False
    decision = row["operatorDecision"]
    name = row["normalizedLabel"]
    if name in DISTINCT and decision in {"approve-proposed-id", "keep-separate"}:
        return True
    if name in accepted_case and decision == "approve-proposed-id":
        return True
    return _single_spelling(mapping, name) and decision == "approve-proposed-id"


def _single_spelling(mapping: SemanticClassMap, name: str) -> bool:
    item = next((candidate for candidate in mapping.classes if candidate.name == name), None)
    return item is not None and len(item.proposed_from) == 1


def _remaining(mapping: SemanticClassMap, unresolved: list[dict]) -> list[str]:
    items = [
        "mappingVerified is false. This review does not verify the 20 research classes.",
        "trainingUse is unresolved. It was not set to allowed.",
        "Official AVSS class ids were not assigned.",
        "License and usage terms are empty.",
        "Sequence folders are not confirmed as independent cameras.",
        "car, other car, boarding bridge, and boarding bridge car remain separate classes.",
    ]
    if unresolved:
        labels = ", ".join(str(row["rawLabel"]) for row in unresolved)
        items.append(f"Unresolved review rows: {labels}.")
    for conflict in mapping.conflicts:
        if conflict.status == "case-alias-accepted":
            continue
        if conflict.kind == "possible-synonym" and len(conflict.labels) == 2:
            left, right = conflict.labels
            items.append(f"Synonym pair {left} / {right} is still needs-approval. The names were not merged.")
            continue
        if conflict.kind == "case" and conflict.normalized:
            items.append(f"Case spellings of {conflict.normalized} are still {conflict.status}.")
            continue
        items.append(f"Mapping conflict {conflict.kind} is still {conflict.status}.")
    items.append("No repair candidate has been approved into a new mask version.")
    return items
