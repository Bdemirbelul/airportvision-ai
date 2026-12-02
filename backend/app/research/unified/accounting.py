"""Explain the unified release counts without treating a filename as an original.

The 2,705 / 523 / 734 held-out figures count every non-representative copy in
airport-unified-v1.0.0. They are not Ground Operations sequence sizes.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

REPRESENTATIVE_POLICY = "minimum-sha256"
POLICY_NOTE = (
    "extra.name groups a Roboflow export pair. date_captured matches on most pairs and differs by one second on the rest, "
    "so it is an export clock rather than an unaugmented-file marker. The representative is the copy with the smaller SHA-256. "
    "That choice is stable and is not an original-identity claim."
)


def stem_of(file_name: str) -> str:
    return Path(file_name).name.split(".rf.")[0]


def representative_index(samples: list[dict]) -> tuple[list[dict], list[dict]]:
    grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for sample in samples:
        grouped[(str(sample["source"]), stem_of(str(sample["image"])))].append(sample)
    representatives: list[dict] = []
    mates: list[dict] = []
    for group in grouped.values():
        ordered = sorted(group, key=lambda sample: (str(sample["sha256"]), Path(str(sample["image"])).name))
        representatives.append(ordered[0])
        mates.extend(ordered[1:])
    return representatives, mates


def account(samples: list[dict]) -> dict[str, object]:
    representatives, mates = representative_index(samples)
    by_source = Counter(str(sample["source"]) for sample in samples)
    stems: dict[str, Counter] = defaultdict(Counter)
    crossing = []
    for (source, _stem), group in _groups(samples).items():
        stems[source][len(group)] += 1
        splits = {str(sample["split"]) for sample in group}
        if len(splits) > 1:
            crossing.append({"source": source, "splits": sorted(splits)})
    mate_splits = Counter(str(sample["split"]) for sample in mates)
    mate_sources = Counter(str(sample["source"]) for sample in mates)
    mate_source_split = Counter(f"{sample['source']}|{sample['split']}" for sample in mates)
    name_mates = _filename_mates(samples)
    ground = [sample for sample in samples if sample["source"] == "airport-ground-operations"]
    ground_sequences = Counter((str(sample["sequence_id"]), str(sample["split"])) for sample in ground)
    detection = [sample for sample in samples if sample.get("detection_supervision") == "available"]
    absent = [sample for sample in samples if sample.get("detection_supervision") != "available"]
    report = {
        "files": len(samples),
        "bySource": dict(by_source),
        "detectionEligible": len(detection),
        "detectionAbsent": len(absent),
        "detectionAbsentBySource": dict(Counter(str(sample["source"]) for sample in absent)),
        "stemCopiesBySource": {source: dict(counts) for source, counts in stems.items()},
        "groundFiles": len(ground),
        "groundStems": sum(stems["airport-ground-operations"].values()) if "airport-ground-operations" in stems else 0,
        "groundPairedStems": int(stems["airport-ground-operations"].get(2, 0)),
        "groundSequenceSplits": {f"{sequence}|{split}": count for (sequence, split), count in sorted(ground_sequences.items())},
        "representativePolicy": REPRESENTATIVE_POLICY,
        "policyNote": POLICY_NOTE,
        "representatives": len(representatives),
        "heldOutCopiesBySplit": dict(mate_splits),
        "heldOutCopiesBySource": dict(mate_sources),
        "heldOutCopiesBySourceAndSplit": dict(mate_source_split),
        "filenamePolicyHeldOutBySplit": dict(Counter(str(sample["split"]) for sample in name_mates)),
        "stemsCrossingSplits": crossing,
        "originalsIdentified": 0,
    }
    _assert_consistent(report)
    return report


def _groups(samples: list[dict]) -> dict[tuple[str, str], list[dict]]:
    grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for sample in samples:
        grouped[(str(sample["source"]), stem_of(str(sample["image"])))].append(sample)
    return grouped


def _filename_mates(samples: list[dict]) -> list[dict]:
    mates = []
    for group in _groups(samples).values():
        ordered = sorted(group, key=lambda sample: Path(str(sample["image"])).name)
        mates.extend(ordered[1:])
    return mates


def _assert_consistent(report: dict[str, object]) -> None:
    files = int(report["files"])
    if int(report["detectionEligible"]) + int(report["detectionAbsent"]) != files:
        raise AssertionError("Detection-eligible and detection-absent images do not cover every file.")
    held = report["heldOutCopiesBySource"]
    assert isinstance(held, dict)
    split_held = report["heldOutCopiesBySplit"]
    assert isinstance(split_held, dict)
    if sum(held.values()) != sum(split_held.values()):
        raise AssertionError("Held-out source counts and split counts differ.")
    if report["stemsCrossingSplits"]:
        raise AssertionError("A source stem crosses splits.")
    if int(report["originalsIdentified"]) != 0:
        raise AssertionError("Original identity was not established.")


def main() -> None:
    root = Path(__file__).resolve().parents[3]
    manifest = json.loads((root / "data" / "external" / "unified" / "airport-unified-v1.0.0" / "manifest.json").read_text(encoding="utf-8"))
    report = account(manifest["samples"])
    report["captureClock"] = _capture_clock(root / "data" / "external" / "sources" / "airport-ground-operations")
    destination = root.parent / "docs" / "research" / "dataset-accounting-v1.1.json"
    destination.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("files", "groundFiles", "groundStems", "groundPairedStems", "heldOutCopiesBySplit", "heldOutCopiesBySource", "filenamePolicyHeldOutBySplit", "originalsIdentified")}, indent=2))


def _capture_clock(ground_root: Path) -> dict[str, int]:
    groups: dict[str, list[str]] = defaultdict(list)
    for split in ("train", "valid", "test"):
        payload = json.loads((ground_root / split / "_annotations.coco.json").read_text(encoding="utf-8"))
        for image in payload["images"]:
            groups[str(image["extra"]["name"])].append(str(image["date_captured"]))
    identical = 0
    one_second = 0
    other = 0
    for dates in groups.values():
        if len(dates) < 2:
            continue
        unique = sorted(set(dates))
        if len(unique) == 1:
            identical += 1
        elif len(unique) == 2 and abs(_seconds(unique[0]) - _seconds(unique[1])) == 1:
            one_second += 1
        else:
            other += 1
    return {"pairsWithIdenticalExportClock": identical, "pairsOneSecondApart": one_second, "other": other}


def _seconds(value: str) -> int:
    from datetime import datetime

    return int(datetime.fromisoformat(value).timestamp())


if __name__ == "__main__":
    main()
