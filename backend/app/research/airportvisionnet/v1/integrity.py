"""Train and validation duplicate screen.

Perceptual hashes are computed for the train and val rows only. Test image
pixels are not opened. The original manifest is not written.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageOps


def average_hash(path: Path) -> int:
    """64-bit average hash of the oriented grayscale image."""
    with Image.open(path) as image:
        gray = ImageOps.exif_transpose(image).convert("L").resize((8, 8), Image.Resampling.BOX)
        pixels = list(gray.getdata())
    mean = sum(pixels) / float(len(pixels))
    bits = 0
    for index, value in enumerate(pixels):
        if value >= mean:
            bits |= 1 << index
    return bits


def _popcount(bits: torch.Tensor) -> torch.Tensor:
    """Population count for an int64 tensor. The bit pattern is what matters."""
    import numpy as np
    import torch

    table = np.unpackbits(np.arange(256, dtype=np.uint8)).reshape(256, 8).sum(axis=1).astype(np.int16)
    array = bits.detach().cpu().numpy()
    raw = array.view(np.uint8).reshape(array.shape + (8,))
    counts = table[raw].sum(axis=-1)
    return torch.from_numpy(np.ascontiguousarray(counts))


def _signed_bits(value: int) -> int:
    """Pack a 64-bit pattern into a signed int so XOR keeps the same bits."""
    value &= (1 << 64) - 1
    if value >= (1 << 63):
        value -= 1 << 64
    return value


def _cross_matches(train: list[dict[str, object]], val: list[dict[str, object]], near_bits: int) -> tuple[int, int, list[dict[str, object]]]:
    """Count train/val pairs whose average-hash distance is within ``near_bits``."""
    if not train or not val:
        return 0, 0, []
    import torch

    val_bits = torch.tensor([_signed_bits(int(item["hash"])) for item in val], dtype=torch.int64)
    total = 0
    exact = 0
    examples: list[dict[str, object]] = []
    for start in range(0, len(train), 256):
        chunk = train[start : start + 256]
        left = torch.tensor([_signed_bits(int(item["hash"])) for item in chunk], dtype=torch.int64)
        distance = _popcount(torch.bitwise_xor(left[:, None], val_bits[None, :]))
        exact += int((distance == 0).sum())
        hits = (distance <= near_bits).nonzero(as_tuple=False)
        total += int(hits.shape[0])
        for row_index, column_index in hits.tolist():
            if len(examples) >= 30:
                break
            right = val[int(column_index)]
            left_item = chunk[int(row_index)]
            examples.append(
                {
                    "distance": int(distance[int(row_index), int(column_index)]),
                    "train": left_item["id"],
                    "val": right["id"],
                    "train_source": left_item["source"],
                    "val_source": right["source"],
                }
            )
    return total, exact, examples


def screen_manifest(manifest: Path, *, near_bits: int = 4, cache: Path | None = None) -> dict[str, object]:
    """Hash train and val images and compare those two splits.

    Exact sha256 and sequence checks use metadata for every split, including
    test, and do not read pixels.
    """
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    rows = list(payload["samples"])
    root = manifest.parent
    hashed: list[dict[str, object]] = []
    missing = 0
    opened_test = 0
    hash_groups: dict[int, list[dict[str, object]]] = defaultdict(list)
    sequences: dict[str, str] = {}
    sequence_leaks = []
    exact: dict[str, str] = {}
    exact_leaks = []
    sources: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        split = str(row.get("split") or "")
        source = str(row.get("source") or "unknown")
        sources[source].add(split)
        digest = str(row.get("sha256") or "")
        if digest:
            previous = exact.get(digest)
            if previous is not None and previous != split:
                exact_leaks.append({"sha256": digest, "splits": f"{previous},{split}"})
            exact.setdefault(digest, split)
        sequence = row.get("sequence_id")
        if sequence:
            previous = sequences.get(str(sequence))
            if previous is not None and previous != split:
                sequence_leaks.append({"sequence": str(sequence), "splits": f"{previous},{split}"})
            sequences.setdefault(str(sequence), split)
        if split == "test":
            continue
        if split not in {"train", "val"}:
            continue
        image = Path(str(row.get("image") or ""))
        if not image.is_absolute():
            image = root / image
        if not image.is_file():
            missing += 1
            continue
        digest_bits = average_hash(image)
        item = {"split": split, "source": source, "id": str(row.get("sample_id") or row.get("sha256") or image.name), "hash": digest_bits}
        hashed.append(item)
        hash_groups[digest_bits].append(item)
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text("\n".join(json.dumps(item) for item in hashed) + "\n", encoding="utf-8")
    train = [item for item in hashed if item["split"] == "train"]
    val = [item for item in hashed if item["split"] == "val"]
    cross_count, exact_perceptual, cross_examples = _cross_matches(train, val, near_bits)
    within = []
    for group in hash_groups.values():
        if len(group) < 2:
            continue
        splits = sorted({str(item["split"]) for item in group})
        if splits == ["train"] or splits == ["val"]:
            within.append({"count": len(group), "split": splits[0], "source": sorted({str(item["source"]) for item in group}), "ids": [str(item["id"]) for item in group[:8]]})
    return {
        "train_hashed": len(train),
        "val_hashed": len(val),
        "test_images_opened": opened_test,
        "missing_train_val_files": missing,
        "near_bits": near_bits,
        "cross_split_near_duplicates": cross_count,
        "cross_split_exact_perceptual": exact_perceptual,
        "cross_examples": cross_examples,
        "within_split_exact_groups": len(within),
        "within_examples": within[:30],
        "sequence_leaks": sequence_leaks,
        "exact_sha256_leaks": exact_leaks,
        "sources_in_multiple_splits": {name: sorted(splits) for name, splits in sources.items() if len(splits) > 1},
        "manifest_modified": False,
    }
