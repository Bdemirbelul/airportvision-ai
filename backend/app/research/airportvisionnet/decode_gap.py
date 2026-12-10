"""One training image: compare positive-cell boxes with what decode keeps.

Training-only. Does not read or write Experiment A checkpoints.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

from app.research.airportvisionnet.decode import decode_detections
from app.research.airportvisionnet.loss import airportvision_loss, decode_ltrb
from app.research.airportvisionnet.metrics import box_iou
from app.research.airportvisionnet.model import AirportVisionNet
from app.research.airportvisionnet.records import development_samples, load_manifest, prepare_detection
from app.research.airportvisionnet.sanity import _images_with
from app.research.airportvisionnet.targets import assign_level
from app.research.airportvisionnet.vocabulary import CANONICAL_TO_DETECTION

_DOCS = Path(__file__).resolve().parents[4] / "docs" / "research"


def run(class_prior: float) -> dict[str, object]:
    torch.manual_seed(4101)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train = development_samples(load_manifest(), "train", representatives_only=True)
    train.sort(key=lambda sample: str(sample["sha256"]))
    sample = _images_with(train, 25, 1)[0]
    image, target = prepare_detection(sample, 320, device)
    mask = torch.zeros_like(target["supervised"])
    mask[CANONICAL_TO_DETECTION[25]] = True
    target["supervised"] = mask
    model = AirportVisionNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    for _step in range(160):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss = airportvision_loss(model(image.unsqueeze(0)), [target], class_prior=class_prior)
        loss.total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    model.eval()
    with torch.no_grad():
        outputs = model(image.unsqueeze(0))
        cell_ious = []
        positive_objectness = []
        negative_objectness = []
        passed = 0
        positives = 0
        for level, stride in zip(outputs["detection"], outputs["strides"], strict=True):
            assigned = assign_level(
                int(level["logits"].shape[2]),
                int(level["logits"].shape[3]),
                int(stride),
                target["boxes"],
                target["labels"],
                target["ignore_boxes"],
                target["supervised"],
                device,
            )
            positive = assigned.class_index >= 0
            objectness = level["objectness"][0, 0].sigmoid()
            class_score = level["logits"][0].sigmoid().amax(dim=0)
            positives += int(positive.sum())
            passed += int((positive & (objectness > 0.05) & (class_score > 0.05)).sum())
            if bool(positive.any()):
                positive_objectness.extend(float(value) for value in objectness[positive])
                decoded = decode_ltrb(level["box"], int(stride))[0].permute(1, 2, 0)
                height, width = positive.shape
                ys = (torch.arange(height, device=device) + 0.5) * int(stride)
                xs = (torch.arange(width, device=device) + 0.5) * int(stride)
                grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
                truth = torch.stack(
                    (
                        grid_x - assigned.box[..., 0] * int(stride),
                        grid_y - assigned.box[..., 1] * int(stride),
                        grid_x + assigned.box[..., 2] * int(stride),
                        grid_y + assigned.box[..., 3] * int(stride),
                    ),
                    dim=-1,
                )
                cell_ious.extend(float(value) for value in box_iou(decoded[positive], truth[positive]).diag())
            negative_objectness.extend(float(value) for value in objectness[~positive])
        decoded = decode_detections(outputs, score_threshold=0.05, max_candidates=1000)[0].detach().cpu()
        labels = sorted({int(value) for value in decoded[:, 5].tolist()}) if decoded.numel() else []
    report = {
        "image": "one representative training image containing cones",
        "classPrior": class_prior,
        "steps": 160,
        "positiveCells": positives,
        "positiveCellsPassingDecodeGate": passed,
        "meanPositiveCellIou": None if not cell_ious else sum(cell_ious) / len(cell_ious),
        "meanPositiveObjectness": None if not positive_objectness else sum(positive_objectness) / len(positive_objectness),
        "meanNegativeObjectness": None if not negative_objectness else sum(negative_objectness) / len(negative_objectness),
        "decodedBoxes": int(decoded.shape[0]),
        "decodedClassIndexes": labels,
        "frozenTestUsed": False,
    }
    print(json.dumps(report), flush=True)
    return report


def main() -> None:
    reports = [run(0.0), run(1.0), run(100.0)]
    path = _DOCS / "sanity-decode-gap.json"
    path.write_text(json.dumps({"runs": reports}, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"wrote": str(path)}))


if __name__ == "__main__":
    main()
