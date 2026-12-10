"""AirportVisionNet forward, masked loss, polygons, and checkpoint resume."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from app.research.airportvisionnet.decode import decode_detections
from app.research.airportvisionnet.loss import airportvision_loss, downsample_mask
from app.research.airportvisionnet.model import AirportVisionNet
from app.research.airportvisionnet.targets import assign_level
from app.research.unified.masks import semantic_mask
from app.research.unified.ontology import HIERARCHY_PROPOSALS, mapping_for


def _sample(detection: bool, segmentation: bool, device: torch.device) -> dict:
    supervised = torch.zeros(18, dtype=torch.bool, device=device)
    supervised[0] = True
    mask = torch.full((64, 64), 255, dtype=torch.uint8, device=device)
    if segmentation:
        mask[16:48, 16:48] = 0
    return {
        "detection": detection,
        "segmentation": segmentation,
        "boxes": torch.tensor([[16.0, 16.0, 48.0, 48.0]], device=device) if detection else torch.zeros((0, 4), device=device),
        "labels": torch.tensor([0], device=device) if detection else torch.zeros((0,), dtype=torch.long, device=device),
        "ignore_boxes": torch.tensor([[50.0, 50.0, 60.0, 60.0]], device=device),
        "supervised": supervised,
        "mask": mask,
    }


def test_worker_hierarchy_stays_pending_and_person_stays_quarantined():
    worker = mapping_for("airport-ground-operations", "worker")
    person = mapping_for("diploma-2", "person")
    equipment = mapping_for("airport-ground-operations", "ground support equipment")
    assert worker is not None and worker.canonical == "worker" and worker.segmentation is True
    assert person is not None and person.verification == "ambiguous" and person.detection is False
    assert equipment is not None and equipment.canonical is None
    assert HIERARCHY_PROPOSALS[0]["status"] == "pending-operator"
    assert HIERARCHY_PROPOSALS[0]["child"] == "airport-worker"


def test_polygon_outside_and_conflicts_are_ignore():
    shapes = [
        {"label": "aircraft", "points": [[10, 10], [40, 10], [40, 40], [10, 40]], "shape_type": "polygon"},
        {"label": "worker", "points": [[30, 30], [50, 30], [50, 50], [30, 50]], "shape_type": "polygon"},
        {"label": "not-a-class", "points": [[0, 0], [4, 0], [4, 4]], "shape_type": "polygon"},
    ]
    result = semantic_mask(64, 64, shapes, {"aircraft": 0, "worker": 23})
    assert result.mask[0, 0] == 255
    assert result.mask[20, 20] == 0
    assert result.mask[35, 35] == 255
    assert result.painted_polygons == 2
    degenerate = semantic_mask(32, 32, [{"label": "cone", "points": [[1, 1], [1, 1], [1, 1]], "shape_type": "polygon"}], {"cone": 25})
    assert degenerate.painted_polygons == 0
    assert degenerate.invalid_polygons == 1


def test_ignored_location_and_absent_class_have_no_assignment():
    supervised = torch.zeros(4, dtype=torch.bool)
    supervised[0] = True
    target = assign_level(
        4,
        4,
        8,
        torch.tensor([[8.0, 8.0, 24.0, 24.0]]),
        torch.tensor([0]),
        torch.tensor([[24.0, 24.0, 32.0, 32.0]]),
        supervised,
        torch.device("cpu"),
    )
    assert target.positives > 0
    assert target.class_index[1, 1] == 0
    assert float(target.objectness_weights[3, 3]) == 0.0
    assert bool(target.class_weights[0, 0, 1]) is False


def test_missing_segmentation_does_not_train_the_segmentation_head():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AirportVisionNet().to(device)
    images = torch.rand(1, 3, 64, 64, device=device)
    loss = airportvision_loss(model(images), [_sample(True, False, device)])
    loss.total.backward()
    assert torch.isfinite(loss.total)
    assert model.segmentation_head.weight.grad is None or float(model.segmentation_head.weight.grad.abs().sum()) == 0.0
    assert float(model.detection_heads[0].logits.weight.grad.abs().sum()) > 0


def test_ignored_segmentation_pixels_do_not_create_a_gradient():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AirportVisionNet().to(device)
    images = torch.rand(1, 3, 64, 64, device=device)
    sample = _sample(False, True, device)
    sample["mask"] = torch.full((64, 64), 255, dtype=torch.uint8, device=device)
    loss = airportvision_loss(model(images), [sample])
    loss.total.backward()
    assert loss.supervised_pixels == 0
    assert model.segmentation_head.weight.grad is None or float(model.segmentation_head.weight.grad.abs().sum()) == 0.0


def test_forward_backward_optimizer_and_checkpoint(tmp_path: Path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AirportVisionNet().to(device)
    images = torch.rand(2, 3, 64, 64, device=device)
    outputs = model(images)
    assert outputs["segmentation"].shape == (2, 5, 16, 16)
    assert [level["logits"].shape[1] for level in outputs["detection"]] == [18, 18, 18]
    coarse = downsample_mask(torch.full((1, 64, 64), 255, dtype=torch.uint8), 4)
    assert int(coarse[0, 0, 0]) == 255
    loss = airportvision_loss(model(images), [_sample(True, True, device), _sample(False, False, device)])
    loss.total.backward()
    assert all(torch.isfinite(parameter.grad).all() for parameter in model.parameters() if parameter.grad is not None)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    before = model.segmentation_head.weight.detach().clone()
    optimizer.step()
    assert not torch.equal(before, model.segmentation_head.weight.detach())
    checkpoint = tmp_path / "airportvisionnet.pt"
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": 1}, checkpoint)
    restored = AirportVisionNet().to(device)
    payload = torch.load(checkpoint, map_location=device, weights_only=True)
    restored.load_state_dict(payload["model"])
    restored_optimizer = torch.optim.SGD(restored.parameters(), lr=0.01)
    restored_optimizer.load_state_dict(payload["optimizer"])
    with torch.no_grad():
        left = model(images)["segmentation"]
        right = restored(images)["segmentation"]
    assert torch.allclose(left, right)
    decoded = decode_detections(outputs, score_threshold=0.0)
    assert len(decoded) == 2
    assert decoded[0].shape[1] == 6


def test_decode_keeps_separated_boxes_and_honors_the_candidate_cap():
    outputs = {
        "detection": [
            {
                "box": torch.full((1, 4, 2, 2), 0.1),
                "objectness": torch.full((1, 1, 2, 2), 10.0),
                "logits": torch.zeros(1, 2, 2, 2),
            }
        ],
        "strides": (8,),
    }
    full = decode_detections(outputs, score_threshold=0.05, max_candidates=100)
    limited = decode_detections(outputs, score_threshold=0.05, max_candidates=1)
    assert full[0].shape[0] == 4
    assert limited[0].shape[0] == 1


def test_unsupervised_class_prior_is_off_unless_requested():
    torch.manual_seed(0)
    device = torch.device("cpu")
    images = torch.rand(1, 3, 64, 64)
    sample = _sample(True, False, device)
    model = AirportVisionNet().to(device)
    for head in model.detection_heads:
        torch.nn.init.constant_(head.logits.bias, 0.0)
    airportvision_loss(model(images), [sample], class_prior=0.0).total.backward()
    without_prior = float(model.detection_heads[0].logits.bias.grad[1])
    assert without_prior > 0.0
    model.zero_grad(set_to_none=True)
    airportvision_loss(model(images), [sample], class_prior=1.0).total.backward()
    assert float(model.detection_heads[0].logits.bias.grad[1]) > without_prior
    assigned = assign_level(
        8,
        8,
        8,
        sample["boxes"],
        sample["labels"],
        sample["ignore_boxes"],
        sample["supervised"],
        device,
    )
    assert bool(assigned.prior_weights[6, 6].any()) is False
    assert bool(assigned.prior_weights[0, 0, 1]) is True
    assert bool(assigned.prior_weights[0, 0, 0]) is False


def test_synthetic_subset_loss_decreases():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(7)
    model = AirportVisionNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    images = torch.rand(1, 3, 64, 64, device=device)
    sample = _sample(True, True, device)
    first = None
    last = None
    for _ in range(12):
        optimizer.zero_grad(set_to_none=True)
        record = airportvision_loss(model(images), [sample])
        record.total.backward()
        optimizer.step()
        last = float(record.total.detach())
        if first is None:
            first = last
    assert first is not None and last is not None
    assert last < first
    assert np.isfinite(last)


def test_supervision_release_accounts_for_every_file():
    path = Path(__file__).resolve().parents[2] / "docs" / "research" / "airport-unified-v1.1.0-summary.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    detection = report["detectionEligible"]
    assert detection["train"] + detection["val"] + detection["test"] + report["excludedFromDetection"]["images"] == report["files"]
    assert report["excludedFromDetection"]["images"] == 56
    assert report["stemsCrossingSplits"] == []
    assert report["polygons"]["backgroundPixels"] == 0
    assert report["polygons"]["segmentationEligibleImages"] == 6892
    assert report["diplomaPersonGeometry"]["invalidBoxes"] == 0
    assert report["groundSequenceSplits"]["ground:02"] == "test"


def test_augmented_stem_cannot_cross_a_sequence():
    from app.research.unified.airport_v1 import ground_sequence

    left = "03_sample_000211_jpg.rf.aaa.jpg"
    right = "03_sample_000211_jpg.rf.bbb.jpg"
    assert ground_sequence(left) == ground_sequence(right)
    representative = min(left, right)
    assert representative == left
