"""Label inventory and a versioned class map.

Ids in this map are AirportVision research ids. They are not AVSS official class
ids. Case folding and synonym decisions stay proposed until an operator verifies
the file. This module never writes trainingUse as allowed.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from pydantic import Field, model_validator

from app.research.labelme import inspect_labelme
from app.research.segmentation import IGNORE_INDEX, MAPPING_ID_SOURCE, SEGMENTATION_SPEC_VERSION
from app.research.segmentation.errors import SegmentationDataError
from app.schemas.common import ApiModel
from app.schemas.detection_dataset import UsageFlag

OverlapPolicy = str
WHITESPACE = re.compile(r"\s+")


class SemanticClass(ApiModel):
    id: int = Field(ge=0, le=254)
    name: str = Field(min_length=1)
    proposed_from: list[str] = Field(min_length=1)
    status: str = "proposed"


class MappingConflict(ApiModel):
    kind: str
    status: str = "needs-approval"
    normalized: str = ""
    written: list[str] = Field(default_factory=list)
    labels: list[str] = Field(default_factory=list)
    note: str


class SemanticClassMap(ApiModel):
    mapping_version: str = SEGMENTATION_SPEC_VERSION
    id_source: str = MAPPING_ID_SOURCE
    official_avss_class_ids: bool = False
    verified: bool = False
    ignore_index: int = IGNORE_INDEX
    overlap_policy: str = "smaller-wins"
    overlap_policy_status: str = "proposed"
    license: str = ""
    usage_terms: str = ""
    redistribution: UsageFlag = "unresolved"
    training_use: UsageFlag = "unresolved"
    classes: list[SemanticClass]
    conflicts: list[MappingConflict] = Field(default_factory=list)

    @model_validator(mode="after")
    def research_ids_only(self) -> SemanticClassMap:
        if self.official_avss_class_ids:
            raise ValueError("A semantic map cannot claim official AVSS class ids.")
        if self.id_source != MAPPING_ID_SOURCE:
            raise ValueError("Semantic class ids must be marked airportvision-research.")
        if self.ignore_index in {item.id for item in self.classes}:
            raise ValueError("A class id collides with the ignore index.")
        if self.training_use == "allowed" and not self.verified:
            raise ValueError("trainingUse cannot be allowed until the mapping is verified.")
        if self.training_use == "allowed" and (not self.license.strip() or not self.usage_terms.strip()):
            raise ValueError("trainingUse cannot be allowed without license and usageTerms.")
        aliases: dict[str, int] = {}
        for item in self.classes:
            for written in item.proposed_from:
                if written in aliases:
                    raise ValueError(f"Label {written} is assigned twice.")
                aliases[written] = item.id
        if self.overlap_policy not in {"smaller-wins", "later-wins", "ignore-different"}:
            raise ValueError("Unknown overlap policy.")
        return self


def normalize_label(written: str) -> str:
    """Case-fold and collapse whitespace. This is a suggestion, not an approved name."""

    return WHITESPACE.sub(" ", written.strip()).casefold()


def inventory_labels(roots: list[Path]) -> dict[str, object]:
    """Count written labels and list conflicts that still need an operator."""

    inspection = inspect_labelme(roots)
    grouped: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for written, count in inspection.raw_labels.items():
        grouped[normalize_label(written)].append((written, count))
    rows = []
    for normalized, items in sorted(grouped.items()):
        written = [{"label": label, "count": count} for label, count in sorted(items, key=lambda item: (-item[1], item[0]))]
        rows.append(
            {
                "normalized": normalized,
                "count": sum(item[1] for item in items),
                "written": written,
                "caseConflict": len(items) > 1,
                "suggestion": normalized,
                "status": "proposed",
            }
        )
    synonym_pairs = _synonym_pairs([row["normalized"] for row in rows])
    return {
        "specVersion": SEGMENTATION_SPEC_VERSION,
        "frames": inspection.frames,
        "paired": inspection.paired,
        "groupIdPresent": inspection.group_id_present,
        "nonPolygon": inspection.non_polygon,
        "folders": [
            {
                "name": folder.name,
                "frames": folder.json_files,
                "paired": folder.paired,
                "sizes": folder.sizes,
                "filenamePrefixes": folder.filename_prefixes,
            }
            for folder in inspection.folders
        ],
        "labels": rows,
        "caseConflicts": [
            {"normalized": row["normalized"], "written": [item["label"] for item in row["written"]], "status": "needs-approval"}
            for row in rows
            if row["caseConflict"]
        ],
        "synonymConflicts": [
            {
                "labels": [left, right],
                "status": "needs-approval",
                "note": "These names were not merged. They need an operator decision.",
            }
            for left, right in synonym_pairs
        ],
        "notes": [
            "Counts are annotation frequencies. They are not detector accuracy.",
            "Normalized names are case-folded suggestions. Nothing here is verified.",
            "Possible synonyms stay as separate classes until an operator merges them.",
        ],
    }


def propose_mapping(written_counts: dict[str, int], version: str = SEGMENTATION_SPEC_VERSION) -> SemanticClassMap:
    """Build an unverified map. Case variants share a proposed id. Synonyms do not."""

    grouped: dict[str, list[str]] = defaultdict(list)
    for written in written_counts:
        grouped[normalize_label(written)].append(written)
    classes = []
    for class_id, normalized in enumerate(sorted(grouped)):
        classes.append(
            SemanticClass(
                id=class_id,
                name=normalized,
                proposed_from=sorted(grouped[normalized], key=lambda label: (label.casefold() != label, label)),
                status="proposed",
            )
        )
    conflicts: list[MappingConflict] = []
    for normalized, labels in sorted(grouped.items()):
        if len(labels) > 1:
            conflicts.append(
                MappingConflict(
                    kind="case",
                    normalized=normalized,
                    written=sorted(labels),
                    note="These spellings are one proposed class. The mapping is not verified.",
                )
            )
    for left, right in _synonym_pairs(list(grouped)):
        conflicts.append(
            MappingConflict(
                kind="possible-synonym",
                labels=[left, right],
                note="These names were not merged. Approving the file keeps them as different classes.",
            )
        )
    return SemanticClassMap(
        mapping_version=version,
        verified=False,
        training_use="unresolved",
        redistribution="unresolved",
        license="",
        usage_terms="",
        classes=classes,
        conflicts=conflicts,
    )


def mapping_document(mapping: SemanticClassMap) -> dict[str, object]:
    if mapping.verified or mapping.training_use == "allowed" or mapping.official_avss_class_ids:
        raise SegmentationDataError("The proposed mapping writer cannot approve labels, license terms, or official ids.")
    return {
        "mappingVersion": mapping.mapping_version,
        "idSource": MAPPING_ID_SOURCE,
        "officialAvssClassIds": False,
        "verified": False,
        "ignoreIndex": mapping.ignore_index,
        "overlapPolicy": mapping.overlap_policy,
        "overlapPolicyStatus": "proposed",
        "license": mapping.license,
        "usageTerms": mapping.usage_terms,
        "redistribution": mapping.redistribution,
        "trainingUse": "unresolved",
        "classes": [
            {
                "id": item.id,
                "name": item.name,
                "proposedFrom": list(item.proposed_from),
                "status": item.status if item.status in {"proposed", "case-alias-accepted"} else "proposed",
            }
            for item in mapping.classes
        ],
        "conflicts": [
            {
                "kind": item.kind,
                "status": item.status if item.status in {"needs-approval", "case-alias-accepted"} else "needs-approval",
                "normalized": item.normalized,
                "written": list(item.written),
                "labels": list(item.labels),
                "note": item.note,
            }
            for item in mapping.conflicts
        ],
    }


def write_mapping(path: Path, mapping: SemanticClassMap) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(mapping_document(mapping), indent=2) + "\n", encoding="utf-8")


def load_mapping(path: Path) -> SemanticClassMap:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise SegmentationDataError(f"Class mapping {path.name} is not UTF-8 JSON.") from exc
    if not isinstance(payload, dict):
        raise SegmentationDataError("Class mapping JSON must be an object.")
    if payload.get("officialAvssClassIds") is True:
        raise SegmentationDataError("This mapping cannot claim official AVSS class ids.")
    try:
        mapping = SemanticClassMap.model_validate(
            {
                "mapping_version": payload.get("mappingVersion"),
                "id_source": payload.get("idSource"),
                "official_avss_class_ids": payload.get("officialAvssClassIds", False),
                "verified": payload.get("verified", False),
                "ignore_index": payload.get("ignoreIndex", IGNORE_INDEX),
                "overlap_policy": payload.get("overlapPolicy", "smaller-wins"),
                "overlap_policy_status": payload.get("overlapPolicyStatus", "proposed"),
                "license": payload.get("license") or "",
                "usage_terms": payload.get("usageTerms") or "",
                "redistribution": payload.get("redistribution", "unresolved"),
                "training_use": payload.get("trainingUse", "unresolved"),
                "classes": [
                    {
                        "id": item.get("id"),
                        "name": item.get("name"),
                        "proposed_from": item.get("proposedFrom") or [],
                        "status": item.get("status") or "proposed",
                    }
                    for item in payload.get("classes") or []
                ],
                "conflicts": payload.get("conflicts") or [],
            }
        )
    except ValueError as exc:
        raise SegmentationDataError(str(exc)) from exc
    return mapping


def alias_table(mapping: SemanticClassMap, *, accept_proposed: bool) -> dict[str, int]:
    """Resolve written labels. An unverified map resolves only when the caller accepts proposals."""

    if not mapping.verified and not accept_proposed:
        return {}
    return {written: item.id for item in mapping.classes for written in item.proposed_from}


def training_blockers(mapping: SemanticClassMap, *, groups_confirmed: bool) -> list[str]:
    blockers = []
    if not mapping.verified:
        blockers.append("The class mapping is not verified. Case variants and class ids are proposals.")
    if mapping.training_use != "allowed":
        blockers.append(f"trainingUse is {mapping.training_use}. It has not been set to allowed.")
    if not mapping.license.strip() or not mapping.usage_terms.strip():
        blockers.append("License and usage terms are empty. Source terms have not been verified.")
    if not groups_confirmed:
        blockers.append("Sequence groups are not confirmed. The split cannot be used for a published score.")
    open_conflicts = [conflict for conflict in mapping.conflicts if conflict.status == "needs-approval"]
    if open_conflicts and not mapping.verified:
        blockers.append("The mapping still lists conflicts that need operator approval.")
    return blockers


def default_mapping_path() -> Path:
    return Path(__file__).resolve().parent / "maps" / "semantic-classes-0.1.0.json"


def _synonym_pairs(names: list[str]) -> list[tuple[str, str]]:
    pairs = []
    ordered = sorted(set(names), key=lambda name: (len(name), name))
    for index, left in enumerate(ordered):
        for right in ordered[index + 1 :]:
            if _contains_phrase(right, left):
                pairs.append((left, right))
    return pairs


def _contains_phrase(text: str, phrase: str) -> bool:
    if not phrase or phrase == text:
        return False
    start = 0
    while True:
        found = text.find(phrase, start)
        if found < 0:
            return False
        before = found == 0 or text[found - 1] == " "
        after_at = found + len(phrase)
        after = after_at == len(text) or text[after_at] == " "
        if before and after:
            return True
        start = found + 1


def counts_from_inventory(inventory: dict[str, object]) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for row in inventory["labels"]:
        for item in row["written"]:
            counts[item["label"]] += int(item["count"])
    return dict(counts)
