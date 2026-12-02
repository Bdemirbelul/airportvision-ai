"""Class coverage for every whole-folder train/val/test assignment.

The recommendation stays provisional. It does not confirm cameras or a published split.
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path

from app.research.segmentation.mapping import normalize_label


def sequence_class_sets(roots: list[Path]) -> dict[str, object]:
    """Count normalized labels written in each folder. This does not rasterize."""

    presence: dict[str, set[str]] = {}
    frames: dict[str, int] = {}
    for root in roots:
        labels: set[str] = set()
        count = 0
        for path in sorted(root.glob("*.json")):
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, UnicodeError, json.JSONDecodeError):
                continue
            if not isinstance(payload, dict):
                continue
            count += 1
            for shape in payload.get("shapes") or []:
                if isinstance(shape, dict):
                    labels.add(normalize_label(str(shape.get("label") or "")))
        presence[root.name] = labels
        frames[root.name] = count
    classes = sorted(set().union(*presence.values())) if presence else []
    return {
        "frameCounts": frames,
        "classes": classes,
        "bySequence": {name: sorted(labels) for name, labels in sorted(presence.items())},
    }


def recommend_group_split(
    coverage: dict[str, object],
    *,
    blocked_pairs: list[tuple[str, str]] | None = None,
) -> dict[str, object]:
    """Pick a 3/1/1 folder assignment that leaves the fewest classes out of a split.

    Pairs in ``blocked_pairs`` are kept in the same split when any such assignment
    exists. The result stays provisional.
    """

    frames = {str(name): int(count) for name, count in (coverage.get("frameCounts") or {}).items()}
    classes = [str(name) for name in coverage.get("classes") or []]
    owned = {
        name: set(labels)
        for name, labels in (coverage.get("bySequence") or {}).items()
    }
    names = sorted(frames)
    if len(names) < 3:
        raise ValueError("A train/val/test recommendation needs at least three sequence folders.")
    pairs = {tuple(sorted(pair)) for pair in (blocked_pairs or [])}
    ranked = []
    for val, test in itertools.permutations(names, 2):
        train = [name for name in names if name not in {val, test}]
        if len(train) != len(names) - 2:
            continue
        if _separates(train, val, test, pairs):
            continue
        missing = _missing(train, val, test, owned, classes)
        missing_count = sum(len(labels) for labels in missing.values())
        balance = _balance(train, val, test, frames)
        val_count = frames[val]
        test_count = frames[test]
        ranked.append((missing_count, -min(val_count, test_count), -val_count, balance, train, val, test, missing))
    constrained = bool(pairs)
    if not ranked and pairs:
        return recommend_group_split(coverage, blocked_pairs=None) | {
            "blockedPairsDropped": [list(pair) for pair in sorted(pairs)],
            "note": "No assignment kept every flagged pair together. The unconstrained provisional split is listed instead.",
        }
    ranked.sort(key=lambda item: (item[0], item[1], item[2], item[3], item[4]))
    missing_count, _held_out, _val_frames, balance, train, val, test, missing = ranked[0]
    return {
        "provisional": True,
        "groupsConfirmed": False,
        "scoringBlocked": True,
        "usableForScoring": False,
        "recommended": {"train": train, "val": val, "test": test},
        "frameCounts": {
            "train": sum(frames[name] for name in train),
            "val": frames[val],
            "test": frames[test],
        },
        "missingClassCount": missing_count,
        "missingClasses": missing,
        "balanceScore": balance,
        "assignmentsCompared": len(ranked),
        "blockedPairsHonored": [list(pair) for pair in sorted(pairs)] if constrained else [],
        "camerasConfirmed": False,
        "note": (
            "This split is provisional. Sequence folders are not confirmed cameras, "
            "and a lower missing-class count is not approval to train or publish a score."
        ),
    }


def coverage_matrix(coverage: dict[str, object]) -> list[dict[str, object]]:
    """One row per whole-folder assignment, including how many classes each split misses."""

    frames = {str(name): int(count) for name, count in (coverage.get("frameCounts") or {}).items()}
    classes = [str(name) for name in coverage.get("classes") or []]
    owned = {name: set(labels) for name, labels in (coverage.get("bySequence") or {}).items()}
    names = sorted(frames)
    rows = []
    for val, test in itertools.permutations(names, 2):
        train = [name for name in names if name not in {val, test}]
        missing = _missing(train, val, test, owned, classes)
        rows.append(
            {
                "train": train,
                "val": val,
                "test": test,
                "frameCounts": {
                    "train": sum(frames[name] for name in train),
                    "val": frames[val],
                    "test": frames[test],
                },
                "missingClassCount": sum(len(labels) for labels in missing.values()),
                "missingClasses": missing,
            }
        )
    rows.sort(key=lambda item: (item["missingClassCount"], item["val"], item["test"]))
    return rows


def _separates(train: list[str], val: str, test: str, pairs: set[tuple[str, str]]) -> bool:
    placed = {name: "train" for name in train}
    placed[val] = "val"
    placed[test] = "test"
    for left, right in pairs:
        if left in placed and right in placed and placed[left] != placed[right]:
            return True
    return False


def _missing(train, val, test, owned, classes) -> dict[str, list[str]]:
    splits = {
        "train": set().union(*(owned.get(name, set()) for name in train)),
        "val": set(owned.get(val, set())),
        "test": set(owned.get(test, set())),
    }
    return {
        name: [label for label in classes if label not in present]
        for name, present in splits.items()
        if any(label not in present for label in classes)
    }


def rank_painted_assignments(
    class_ids_by_sequence: dict[str, set[int]],
    frames: dict[str, int],
    *,
    class_count: int = 20,
) -> list[dict[str, object]]:
    """Rank whole-folder splits by classes that train shares with val and test.

    A class with no painted pixels in train cannot support a supervised macro score.
    Sequence ids are folder names. This ranking does not confirm physical cameras.
    """

    names = sorted(set(class_ids_by_sequence) & set(frames))
    if len(names) < 3:
        raise ValueError("A painted-split ranking needs at least three sequence folders.")
    universe = set(range(class_count))
    ranked: list[dict[str, object]] = []
    for val, test in itertools.permutations(names, 2):
        train = [name for name in names if name not in {val, test}]
        train_ids = set().union(*(class_ids_by_sequence.get(name, set()) for name in train))
        val_ids = set(class_ids_by_sequence.get(val, set()))
        test_ids = set(class_ids_by_sequence.get(test, set()))
        ranked.append(
            {
                "train": train,
                "val": val,
                "test": test,
                "frameCounts": {
                    "train": sum(frames[name] for name in train),
                    "val": frames[val],
                    "test": frames[test],
                },
                "supervisedValClasses": sorted(train_ids & val_ids),
                "supervisedTestClasses": sorted(train_ids & test_ids),
                "missingClasses": {
                    "train": sorted(universe - train_ids),
                    "val": sorted(universe - val_ids),
                    "test": sorted(universe - test_ids),
                },
                "missingClassCount": len(universe - train_ids) + len(universe - val_ids) + len(universe - test_ids),
                "sequenceOverlap": False,
                "physicalCamerasKnown": False,
                "groupsConfirmed": False,
            }
        )
    ranked.sort(
        key=lambda item: (
            -len(item["supervisedTestClasses"]),
            -len(item["supervisedValClasses"]),
            item["missingClassCount"],
            -min(item["frameCounts"]["val"], item["frameCounts"]["test"]),
            item["val"],
            item["test"],
        )
    )
    return ranked


def _balance(train, val, test, frames) -> int:
    total = sum(frames.values()) or 1
    counts = {
        "train": sum(frames[name] for name in train),
        "val": frames[val],
        "test": frames[test],
    }
    targets = {"train": 0.70, "val": 0.15, "test": 0.15}
    return int(sum(abs(counts[name] / total - targets[name]) * 1000 for name in targets))
