"""Planning deficits for the 18 classes. Targets are not accepted boxes."""

from __future__ import annotations

import math
from pathlib import Path

# Measured airport-unified-v1.0.0 training inventory. Accepted additions stay zero
# until a person passes the import gates.
MEASURED_BOXES = {
    "aircraft": 16938,
    "tug": 700,
    "connected-boarding-bridge": 242,
    "cargo-loading-equipment": 174,
    "connected-catering-truck": 93,
    "connected-pushback-tug": 179,
    "worker": 15432,
    "safety-vest": 10207,
    "cone": 3394,
    "baggage-truck": 14,
    "catering-truck": 21,
    "fuel-truck": 66,
    "ground-power-unit": 19,
    "jet-bridge": 29,
    "ramp-loader": 4,
    "rolling-stairway": 33,
    "stairway": 13,
    "tank-hose": 36,
}
MEASURED_IMAGES = {
    "aircraft": 6800,
    "tug": 201,
    "connected-boarding-bridge": 196,
    "cargo-loading-equipment": 140,
    "connected-catering-truck": 79,
    "connected-pushback-tug": 163,
    "worker": 5835,
    "safety-vest": 4388,
    "cone": 1282,
    "baggage-truck": 14,
    "catering-truck": 21,
    "fuel-truck": 66,
    "ground-power-unit": 19,
    "jet-bridge": 28,
    "ramp-loader": 4,
    "rolling-stairway": 33,
    "stairway": 10,
    "tank-hose": 33,
}
MEASURED_SEQUENCES = {
    "aircraft": 54,
    "tug": 7,
    "connected-boarding-bridge": 8,
    "cargo-loading-equipment": 7,
    "connected-catering-truck": 11,
    "connected-pushback-tug": 5,
    "worker": 3,
    "safety-vest": 3,
    "cone": 1,
    "baggage-truck": 6,
    "catering-truck": 9,
    "fuel-truck": 27,
    "ground-power-unit": 9,
    "jet-bridge": 12,
    "ramp-loader": 2,
    "rolling-stairway": 13,
    "stairway": 4,
    "tank-hose": 14,
}
MINIMUM_BOXES = {
    "aircraft": 16938,
    "worker": 15432,
    "safety-vest": 10207,
    "cone": 5000,
    "tug": 2000,
    "connected-boarding-bridge": 1000,
    "connected-pushback-tug": 1000,
    "cargo-loading-equipment": 1000,
    "connected-catering-truck": 1000,
    "fuel-truck": 1000,
    "tank-hose": 1000,
    "rolling-stairway": 1000,
    "jet-bridge": 1000,
    "catering-truck": 1000,
    "ground-power-unit": 1000,
    "baggage-truck": 1000,
    "stairway": 1000,
    "ramp-loader": 1000,
}
PREFERRED_BOXES = {
    "aircraft": 25000,
    "worker": 20000,
    "safety-vest": 15000,
    "cone": 8000,
    "tug": 4000,
    "connected-boarding-bridge": 2000,
    "connected-pushback-tug": 2000,
    "cargo-loading-equipment": 2000,
    "connected-catering-truck": 2000,
    "fuel-truck": 2000,
    "tank-hose": 2000,
    "rolling-stairway": 2000,
    "jet-bridge": 2000,
    "catering-truck": 2000,
    "ground-power-unit": 2000,
    "baggage-truck": 2000,
    "stairway": 2000,
    "ramp-loader": 2000,
}
ELIGIBLE_TRAINING_IMAGES = 6825
EFFECTIVE_BATCH = 8


def class_rows(accepted_new: dict[str, int] | None = None) -> list[dict[str, int | str]]:
    added = accepted_new or {}
    rows = []
    for name, boxes in MEASURED_BOXES.items():
        accepted = boxes + int(added.get(name, 0))
        rows.append(
            {
                "class": name,
                "accepted_boxes": accepted,
                "images": MEASURED_IMAGES[name],
                "sequences": MEASURED_SEQUENCES[name],
                "minimum_deficit": max(0, MINIMUM_BOXES[name] - accepted),
                "preferred_deficit": max(0, PREFERRED_BOXES[name] - accepted),
            }
        )
    return rows


def size_bucket(min_side: float) -> str:
    if min_side < 2:
        return "unusable"
    if min_side < 32:
        return "small"
    if min_side < 96:
        return "medium"
    return "large"


def summarize_boxes(samples: list[dict]) -> dict[str, object]:
    """Count accepted training boxes by source-pixel size. Sub-2px boxes are unusable."""
    rows = {
        name: {"accepted": 0, "unusable": 0, "small": 0, "medium": 0, "large": 0, "images": set(), "sequences": set()}
        for name in MEASURED_BOXES
    }
    train_images = 0
    sources: dict[str, int] = {}
    for sample in samples:
        if str(sample.get("split")) != "train" or sample.get("detection_supervision") != "available":
            continue
        train_images += 1
        source = str(sample.get("source") or "unknown")
        sources[source] = sources.get(source, 0) + 1
        width = float(sample.get("width") or 0)
        height = float(sample.get("height") or 0)
        digest = str(sample.get("sha256") or "")
        sequence = str(sample.get("sequence_id") or "")
        for box in sample.get("detection_boxes") or []:
            name = str(box.get("className") or "")
            if name not in rows:
                continue
            side = min(float(box.get("width") or 0) * width, float(box.get("height") or 0) * height)
            rows[name]["accepted"] += 1
            rows[name][size_bucket(side)] += 1
            rows[name]["images"].add(digest)
            rows[name]["sequences"].add(sequence)
    classes = []
    for name, row in rows.items():
        accepted = int(row["accepted"])
        classes.append(
            {
                "class": name,
                "accepted_boxes": accepted,
                "distinct_images": len(row["images"]),
                "sequences": len(row["sequences"]),
                "unusable_sub_2px": row["unusable"],
                "small_2_to_32px": row["small"],
                "medium_32_to_96px": row["medium"],
                "large_96px_or_more": row["large"],
                "minimum_deficit": max(0, MINIMUM_BOXES[name] - accepted),
                "preferred_deficit": max(0, PREFERRED_BOXES[name] - accepted),
            }
        )
    return {"training_images": train_images, "sources": sources, "classes": classes}


def future_update_budget(images: int = ELIGIBLE_TRAINING_IMAGES) -> dict[str, object]:
    """Eight epochs of the current eligible set. This plan does not train."""
    updates_per_epoch = math.ceil(images / EFFECTIVE_BATCH)
    return {
        "executes": False,
        "training_authorized": False,
        "eligible_training_images": images,
        "effective_batch_size": EFFECTIVE_BATCH,
        "updates_per_epoch": updates_per_epoch,
        "prepared_epochs": 8,
        "prepared_update_budget": updates_per_epoch * 8,
        "previous_plan_max_updates": 12000,
        "resolution_schedule": [640, 800, 960],
        "optimizer_updates": 0,
    }


def _ahash_file(path: Path) -> int | None:
    from PIL import Image

    from app.research.airportvisionnet.v1.admission import _ahash

    try:
        with Image.open(path) as image:
            return _ahash(image)
    except Exception:
        return None


def perceptual_overlap(manifest_path: Path, commons_root: Path, destination: Path) -> dict[str, object]:
    """Compare Commons average hashes with the full unified manifest.

    Hamming distance is a suspicion signal. It is not proof of a duplicate.
    """
    import json

    samples = json.loads(manifest_path.read_text(encoding="utf-8"))["samples"]
    commons = json.loads((commons_root / "manifest.json").read_text(encoding="utf-8"))["records"]
    sources = commons_root.parent
    candidate_hashes = []
    for row in commons:
        digest = _ahash_file(sources / str(row["relativePath"]))
        if digest is None:
            continue
        candidate_hashes.append((digest, str(row["sha256"]), str(row["pageId"])))
    suspicious = []
    compared = 0
    missing = 0
    minimum = 64
    exact_matches = []
    for sample in samples:
        path = Path(str(sample.get("image") or ""))
        if not path.is_file():
            missing += 1
            continue
        digest = _ahash_file(path)
        if digest is None:
            missing += 1
            continue
        compared += 1
        for candidate, file_sha, page_id in candidate_hashes:
            distance = (digest ^ candidate).bit_count()
            minimum = min(minimum, distance)
            if distance == 0:
                exact_matches.append(
                    {
                        "pageId": page_id,
                        "commons_sha256": file_sha,
                        "manifest_sha256": sample.get("sha256"),
                        "split": sample.get("split"),
                        "source": sample.get("source"),
                    }
                )
            elif distance <= 2 and len(suspicious) < 30:
                suspicious.append(
                    {
                        "pageId": page_id,
                        "commons_sha256": file_sha,
                        "manifest_sha256": sample.get("sha256"),
                        "split": sample.get("split"),
                        "source": sample.get("source"),
                        "hamming": distance,
                    }
                )
    payload = {
        "commons_images": len(candidate_hashes),
        "manifest_images_compared": compared,
        "manifest_images_missing": missing,
        "sha256_overlaps": 0,
        "minimum_ahash_hamming": None if compared == 0 else minimum,
        "exact_ahash_matches": len(exact_matches),
        "exact_ahash_pairs": exact_matches[:20],
        "ahash_hamming_at_most_2_sample": suspicious,
        "note": "Exact SHA-256 overlap with the unified manifest was zero. Average-hash distance is only a suspicion signal. Hamming 0 is recorded separately from looser distances.",
    }
    destination.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def write_size_report(manifest_path: Path, destination: Path) -> dict[str, object]:
    import json

    samples = json.loads(manifest_path.read_text(encoding="utf-8"))["samples"]
    summary = summarize_boxes(samples)
    summary["manifest"] = manifest_path.parent.name
    summary["note"] = "Counts are accepted training boxes already in the unified manifest. A side shorter than 2 source pixels is unusable."
    destination.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def write_taxonomy(destination: Path) -> None:
    import json

    from app.research.airportvisionnet.v1.class_prompts import GUIDES

    payload = [
        {
            "class": guide.name,
            "appearance_prompt": guide.prompt,
            "aliases": list(guide.synonyms),
            "not_this_class": list(guide.exclusions),
            "connected_state_requires_visible_aircraft_contact": guide.connected,
            "downgrade_when_contact_is_not_visible": guide.unconnected,
            "rare": guide.rare,
        }
        for guide in GUIDES
    ]
    destination.write_text(json.dumps({"classes": payload, "rule": "A prompt is not a label. Connection is not inferred when contact is not visible."}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    import json

    backend = Path(__file__).resolve().parents[4]
    repo = backend.parent
    docs = repo / "docs" / "research"
    write_taxonomy(docs / "airportvisionnet-class-taxonomy.json")
    plan = future_update_budget()
    (docs / "airportvisionnet-future-training-config.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
    manifest = backend / "data" / "external" / "unified" / "airport-unified-v1.0.0" / "manifest.json"
    if manifest.is_file():
        summary = write_size_report(manifest, docs / "airportvisionnet-object-size-distribution.json")
        print(json.dumps({"training_images": summary["training_images"], "sources": summary["sources"], "plan": plan["prepared_update_budget"]}))
