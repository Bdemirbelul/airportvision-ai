"""Partial-label facts and the untouched default loss."""

import torch

from app.research.airportvisionnet.model import AirportVisionNet
from app.research.airportvisionnet.records import development_samples
from app.research.airportvisionnet.v2.criterion import set_criterion
from app.research.airportvisionnet.v2.family import NANO_PARAMETERS, build
from app.research.airportvisionnet.v2.model import AirportVisionNetV2
from app.research.airportvisionnet.v2.supervision import (
    RELATED_NOT_PROVEN_EXCLUSIVE,
    query_level_candidate_negatives,
    supervision_matrix,
    unknown_classes,
)


def test_unknown_classes_are_not_verified_negatives() -> None:
    matrix = supervision_matrix()
    assert matrix["aircraft-turnaround"]["worker"] == "unknown"
    assert matrix["aircraft-turnaround"]["connected-boarding-bridge"] == "verified-foreground"
    assert matrix["diploma-2"]["baggage-truck"] == "verified-foreground"
    assert matrix["diploma-2"]["worker"] == "unknown"
    assert "worker" in unknown_classes("aircraft-turnaround")
    assert ("jet-bridge", "connected-boarding-bridge") in RELATED_NOT_PROVEN_EXCLUSIVE
    assert "verified-negative" not in {state for row in matrix.values() for state in row.values()}


def test_query_level_candidates_leave_related_names_unknown() -> None:
    vest = query_level_candidate_negatives("safety-vest")
    assert "ground-power-unit" in vest
    assert "tank-hose" in vest
    assert "safety-vest" not in vest
    assert "connected-boarding-bridge" not in query_level_candidate_negatives("jet-bridge")
    assert "jet-bridge" not in query_level_candidate_negatives("connected-boarding-bridge")
    assert "connected-pushback-tug" not in query_level_candidate_negatives("tug")
    assert "catering-truck" not in query_level_candidate_negatives("connected-catering-truck")
    assert "verified-negative" not in {state for row in supervision_matrix().values() for state in row.values()}


def test_default_loss_and_nano_stay_unchanged() -> None:
    logits = torch.full((1, 2, 19), -4.0)
    logits[0, 0, 0] = 5.0
    boxes = torch.tensor([[[0.5, 0.5, 0.2, 0.2], [0.2, 0.2, 0.1, 0.1]]])
    target = {
        "labels": torch.tensor([0]),
        "boxes": torch.tensor([[16.0, 16.0, 48.0, 48.0]]),
        "ignore_boxes": torch.zeros((0, 4)),
        "supervised": torch.tensor([True, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False]),
    }
    plain = set_criterion({"logits": logits, "boxes": boxes}, [target], (64, 64), background_norm="matched")
    again = set_criterion({"logits": logits, "boxes": boxes}, [target], (64, 64), background_norm="matched", class_weights=None)
    assert torch.allclose(plain.total, again.total)
    assert AirportVisionNetV2().parameter_count() == NANO_PARAMETERS
    assert build("nano").parameter_count() == NANO_PARAMETERS
    production = AirportVisionNet()
    assert len(production.detection_heads) == 3
    assert production.segmentation_head is not None


def test_development_loader_refuses_the_test_split() -> None:
    try:
        development_samples([{"split": "test", "detection_supervision": "available", "sequence_id": "other"}], "test", representatives_only=False)
    except ValueError as exc:
        assert "test" in str(exc)
    else:
        raise AssertionError("The test split was readable.")
