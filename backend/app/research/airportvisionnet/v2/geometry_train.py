"""Train the v0.2.3 local size readout on the v0.2.2 attention recipe.

Width and height come from the attention-pooled image features. The center
readout and the Gaussian attention target are unchanged. Run from ``backend``:

    .\\.venv\\Scripts\\python -m app.research.airportvisionnet.v2.geometry_train
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

from app.research.airportvisionnet.evaluation_stability import _cone_sample, _device, _four_samples
from app.research.airportvisionnet.v2.model import AirportVisionNetV2
from app.research.airportvisionnet.v2 import stability

_ROOT = Path(__file__).resolve().parents[5]
_DOCS = _ROOT / "docs" / "research"
_RECORD = _DOCS / "airportvisionnet-v0.2.3-stride4.json"
_WEIGHT = 1.0


def _save(record: dict[str, object]) -> None:
    _DOCS.mkdir(parents=True, exist_ok=True)
    temporary = _RECORD.with_suffix(".tmp.json")
    temporary.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    temporary.replace(_RECORD)


def _load() -> dict[str, object]:
    if not _RECORD.is_file():
        return {}
    return json.loads(_RECORD.read_text(encoding="utf-8"))


def _four_gate(result: dict[str, object]) -> bool:
    scores = result["scores"]
    visual = result["visual"]
    assert isinstance(scores, dict)
    assert isinstance(visual, dict)
    return (
        float(scores["ap50"]) >= 0.90
        and float(scores["precisionAt50"]) >= 0.90
        and float(scores["recallAt50"]) >= 0.90
        and not result["unsupervisedDecoded"]
        and float(visual["blankPermutationL1"]) >= 0.01
        and float(visual["spatialMeanCenterPixels"]) >= 40.0
    )


def main() -> None:
    stability._RUNS = _ROOT / "backend" / "data" / "external" / "runs" / "sanity" / "v2" / "stride4"
    stability._OVERLAYS = _DOCS / "airportvisionnet-v0.2.3-stride4-overlays"
    device = _device()
    image, cone = _cone_sample(device)
    prepared, descriptions = _four_samples(device)
    four_images = torch.stack([sample for sample, _target in prepared])
    four_targets = [target for _sample, target in prepared]
    record = _load()
    record["version"] = "0.2.3"
    record["recipe"] = "matched background, Gaussian attention weight 1 sigma 0.02, residual size head, stride-4 tokens added"
    record["parameters"] = AirportVisionNetV2().parameter_count()
    record["descriptions"] = descriptions
    _save(record)
    runs = dict(record.get("runs") or {})
    one_image = []
    for seed in stability._SEEDS:
        key = f"one-image-stride4-seed-{seed}"
        if key not in runs:
            print(json.dumps({"start": key}), flush=True)
            runs[key] = stability._train(
                "one-image-stride4",
                seed,
                image.unsqueeze(0),
                [cone],
                device,
                attention_weight=_WEIGHT,
            )
            runs[key]["gate1"] = stability._gate1(runs[key])
            record["runs"] = runs
            _save(record)
        one_image.append(runs[key])
    if not all(row.get("gate1") for row in one_image):
        record["decision"] = "Gate 1 failed. Four-image training was not started."
        _save(record)
        print(json.dumps({"decision": record["decision"], "gates": [row.get("gate1") for row in one_image]}), flush=True)
        return
    four = []
    for seed in stability._SEEDS:
        key = f"four-image-stride4-seed-{seed}"
        if key not in runs:
            print(json.dumps({"start": key}), flush=True)
            runs[key] = stability._train(
                "four-image-stride4",
                seed,
                four_images,
                four_targets,
                device,
                attention_weight=_WEIGHT,
            )
            runs[key]["gate2"] = _four_gate(runs[key])
            record["runs"] = runs
            _save(record)
        four.append(runs[key])
    record["decision"] = (
        "Gate 2 passed on three seeds."
        if all(row.get("gate2") for row in four)
        else "Gate 1 passed. Gate 2 did not. Sixteen-image training was not started."
    )
    _save(record)
    print(json.dumps({"decision": record["decision"], "wrote": str(_RECORD)}), flush=True)


if __name__ == "__main__":
    main()
