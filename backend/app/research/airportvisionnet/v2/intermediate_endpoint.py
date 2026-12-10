"""Post-hoc oracle and foreign-margin report for the finished 128-image checkpoint.

Does not train and does not change the detector. Run only after step 32000 exists.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

from app.research.airportvisionnet.evaluation_stability import _device
from app.research.airportvisionnet.records import load_manifest
from app.research.airportvisionnet.v2.criterion import supervision_roles
from app.research.airportvisionnet.v2.intermediate import (
    _ENDPOINT,
    _RUNS,
    _allowed_names,
    _evaluate,
    _forward,
    _load_images,
    _num,
    freeze_manifest,
)
from app.research.airportvisionnet.v2.model import AirportVisionNetV2
from app.research.airportvisionnet.v2.research_checkpoint import load_research_checkpoint
from app.research.airportvisionnet.v2.sixteen import _SIZE, _oracle
from app.research.airportvisionnet.vocabulary import DETECTION_CLASSES

_FOCUS = (
    "safety-vest",
    "baggage-truck",
    "connected-boarding-bridge",
    "cargo-loading-equipment",
    "jet-bridge",
    "tug",
    "connected-pushback-tug",
    "catering-truck",
    "connected-catering-truck",
)


def _margins(outputs, targets, identities, sources) -> dict[str, object]:
    names = [name for _class_id, name in DETECTION_CLASSES]
    identity = {(int(row["image"]), int(row["targetIndex"])): row for row in identities}
    rows = []
    background = []
    for image, target in enumerate(targets):
        roles = supervision_roles(outputs["logits"][image].float(), outputs["boxes"][image].float(), target, (_SIZE, _SIZE))
        probability = torch.softmax(outputs["logits"][image].float(), dim=-1)
        matched = {int(query) for query in roles["query_index"].tolist()}
        foreground = probability[:, :-1].amax(dim=-1)
        for query in range(int(foreground.shape[0])):
            if query not in matched:
                background.append(float(foreground[query]))
        allowed = _allowed_names(sources[image])
        for query, target_index in zip(roles["query_index"].tolist(), roles["target_index"].tolist(), strict=True):
            info = identity[(image, int(target_index))]
            logits = outputs["logits"][image, int(query)].float()
            correct = names.index(str(info["className"]))
            order = torch.argsort(logits[:-1], descending=True)
            winner = int(order[0])
            foreign_pool = [index for index, name in enumerate(names) if name not in allowed]
            foreign_logit = max(float(logits[index]) for index in foreign_pool) if foreign_pool else None
            rows.append(
                {
                    "className": info["className"],
                    "predicted": names[winner],
                    "foreign": names[winner] not in allowed,
                    "correctLogit": _num(float(logits[correct])),
                    "winnerLogit": _num(float(logits[winner])),
                    "foreignMaxLogit": _num(foreign_logit) if foreign_logit is not None else None,
                    "marginToForeign": _num(float(logits[correct]) - foreign_logit) if foreign_logit is not None else None,
                }
            )
    focus = {}
    for name in _FOCUS:
        chosen = [row for row in rows if row["className"] == name]
        predicted: dict[str, int] = {}
        for row in chosen:
            predicted[str(row["predicted"])] = predicted.get(str(row["predicted"]), 0) + 1
        focus[name] = {
            "objects": len(chosen),
            "foreignWinners": sum(1 for row in chosen if row["foreign"]),
            "medianMarginToForeign": _num(sorted(float(row["marginToForeign"]) for row in chosen)[len(chosen) // 2]) if chosen else None,
            "predicted": dict(sorted(predicted.items(), key=lambda item: (-item[1], item[0]))),
        }
    foreign_rows = [row for row in rows if row["foreign"]]
    return {
        "matched": len(rows),
        "foreignWinners": len(foreign_rows),
        "medianMarginToForeign": _num(sorted(float(row["marginToForeign"]) for row in rows)[len(rows) // 2]) if rows else None,
        "medianForeignWinnerMargin": _num(sorted(float(row["marginToForeign"]) for row in foreign_rows)[len(foreign_rows) // 2]) if foreign_rows else None,
        "focus": focus,
        "meanUnmatchedForeground": _num(sum(background) / len(background)) if background else None,
    }


def main() -> None:
    checkpoint = _RUNS / "seed-4101-step-32000.pt"
    if not checkpoint.is_file():
        raise RuntimeError("Step 32000 is not saved yet.")
    device = _device()
    manifest = freeze_manifest(load_manifest())
    images, targets, identities = _load_images(manifest, device)
    model = AirportVisionNetV2().to(device)
    payload = load_research_checkpoint(checkpoint, model, policy="weights-only")
    if int(payload["globalStep"]) != _ENDPOINT:
        raise RuntimeError(f"Checkpoint step is {payload['globalStep']}, not {_ENDPOINT}.")
    if model.parameter_count() != 822_407:
        raise RuntimeError("The endpoint checkpoint is not Nano.")
    metrics = _evaluate(model, images, targets, identities, manifest, _ENDPOINT)
    outputs, _decoded = _forward(model, images)
    sources = [str(row["source"]) for row in manifest["images"]]
    oracle = _oracle(model, images, targets)
    margins = _margins(outputs, targets, identities, sources)
    record = {"metrics": metrics, "oracle": oracle, "margins": margins, "parameters": 822_407}
    path = _RUNS / "endpoint-analysis.json"
    path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(json.dumps({"wrote": str(path), "ap50": metrics["unrestricted"]["ap50"], "masked": metrics["sourceMasked"]["ap50"], "classOracle": oracle["groundTruthClass"]["ap50"], "geometryOracle": oracle["groundTruthGeometry"]["ap50"]}), flush=True)


if __name__ == "__main__":
    main()
