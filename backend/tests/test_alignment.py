"""Masked-gradient isolation and the refusal to invent verified negatives."""

import torch

from app.research.airportvisionnet.model import AirportVisionNet
from app.research.airportvisionnet.records import development_samples
from app.research.airportvisionnet.v2.alignment import (
    accepted_negatives,
    alignment_loss,
    coverage,
    total_with_alignment,
    verified_negative_names,
)
from app.research.airportvisionnet.v2.criterion import _log_probabilities, set_criterion
from app.research.airportvisionnet.v2.family import FAMILY, NANO_PARAMETERS, build
from app.research.airportvisionnet.v2.generalization import drop_unknown_class_predictions
from app.research.airportvisionnet.v2.model import AirportVisionNetV2
from app.research.airportvisionnet.v2.supervision import class_names


def _target() -> dict:
    supervised = torch.zeros(18, dtype=torch.bool)
    supervised[0] = True
    return {
        "labels": torch.tensor([0]),
        "boxes": torch.tensor([[240.0, 240.0, 400.0, 400.0]]),
        "ignore_boxes": torch.zeros((0, 4)),
        "supervised": supervised,
    }


def _outputs() -> dict[str, torch.Tensor]:
    logits = torch.zeros(1, 2, 19)
    logits[0, 0, 0] = 3.0
    boxes = torch.tensor([[[0.50, 0.50, 0.25, 0.25], [0.10, 0.10, 0.05, 0.05]]])
    return {"logits": logits, "boxes": boxes}


def test_masked_softmax_has_zero_gradient_outside_the_source() -> None:
    logits = torch.randn(2, 19, requires_grad=True)
    supervised = torch.zeros(18, dtype=torch.bool)
    supervised[0] = True
    supervised[4] = True
    loss = -_log_probabilities(logits, supervised)[0, 0]
    loss.backward()
    assert logits.grad is not None
    for index in range(18):
        if index not in {0, 4}:
            assert torch.count_nonzero(logits.grad[:, index]) == 0
    assert torch.count_nonzero(logits.grad[:, -1]) > 0
    assert torch.isfinite(loss)


def test_ontology_has_no_verified_negatives() -> None:
    report = coverage()
    assert report["verifiedNegativeRelations"] == 0
    assert "verified-negative" not in report["statesPresent"]
    for name in class_names():
        assert verified_negative_names(name) == []
    for proposal in (
        ("safety-vest", ["ground-power-unit"]),
        ("safety-vest", ["tank-hose"]),
        ("jet-bridge", ["connected-boarding-bridge"]),
        ("tug", ["connected-pushback-tug"]),
        ("catering-truck", ["connected-catering-truck"]),
        ("worker", ["safety-vest"]),
        ("safety-vest", ["worker"]),
    ):
        try:
            accepted_negatives(proposal[0], proposal[1])
        except ValueError as exc:
            assert "verified" in str(exc) or "protected" in str(exc)
        else:
            raise AssertionError(proposal)


def test_alignment_is_finite_and_ignores_unlisted_classes() -> None:
    logits = torch.zeros(19, requires_grad=True)
    with torch.no_grad():
        logits[5] = 4.0
    empty = alignment_loss(logits, 0, [])
    assert float(empty) == 0.0
    assert empty.grad_fn is None
    penalty = alignment_loss(logits, 0, [5], margin=1.0)
    assert torch.isfinite(penalty)
    penalty.backward()
    assert logits.grad is not None
    assert float(logits.grad[5]) > 0.0
    assert float(logits.grad[5]) <= 1.0
    assert float(logits.grad[3]) == 0.0
    assert float(logits.grad[-1]) == 0.0


def test_disabled_alignment_matches_the_original_loss() -> None:
    outputs = _outputs()
    target = _target()
    original = set_criterion(outputs, [target], (640, 640), background_norm="matched").total
    disabled = total_with_alignment(outputs, [target], (640, 640), lambda_align=0.0)
    ontology = total_with_alignment(outputs, [target], (640, 640), lambda_align=1.0, explicit_negatives=None)
    assert torch.allclose(original, disabled)
    assert torch.allclose(original, ontology)


def test_alignment_does_not_change_box_gradients() -> None:
    target = _target()

    def grads(enabled: bool) -> tuple[torch.Tensor, torch.Tensor]:
        logits = torch.zeros(1, 2, 19, requires_grad=True)
        with torch.no_grad():
            logits[0, 0, 0] = 3.0
            logits[0, 0, 5] = 2.0
        boxes = torch.tensor([[[0.50, 0.50, 0.25, 0.25], [0.10, 0.10, 0.05, 0.05]]], requires_grad=True)
        outputs = {"logits": logits, "boxes": boxes}
        if enabled:
            total = total_with_alignment(
                outputs,
                [target],
                (640, 640),
                lambda_align=1.0,
                explicit_negatives=[[[5]]],
            )
        else:
            total = total_with_alignment(outputs, [target], (640, 640), lambda_align=0.0)
        total.backward()
        assert logits.grad is not None and boxes.grad is not None
        return logits.grad.detach(), boxes.grad.detach()

    plain_logits, plain_boxes = grads(False)
    aligned_logits, aligned_boxes = grads(True)
    assert torch.allclose(plain_boxes, aligned_boxes)
    assert not torch.allclose(plain_logits, aligned_logits)
    assert float(plain_logits[0, 0, 5]) == 0.0
    assert float(aligned_logits[0, 0, 5]) != 0.0


def test_unknown_predictions_stay_out_of_the_annotation_aware_count() -> None:
    rows = torch.tensor([[0.0, 0.0, 10.0, 10.0, 0.5, 7.0], [0.0, 0.0, 12.0, 12.0, 0.4, 12.0]])
    kept, dropped = drop_unknown_class_predictions(rows, "airport-ground-operations")
    assert dropped == 1
    assert int(kept[0, 5]) == 7


def test_family_and_production_counts_stay_fixed() -> None:
    assert AirportVisionNetV2().parameter_count() == NANO_PARAMETERS == 822_407
    assert build("s1-classifier-small").parameter_count() == 2_080_135
    assert build("s2-visual-small").parameter_count() == 3_016_695
    assert build("small").parameter_count() == 2_077_943
    assert build("medium").parameter_count() == 5_301_735
    assert set(FAMILY) == {"nano", "small", "medium", "s1-classifier-small", "s2-visual-small"}
    production = AirportVisionNet()
    assert len(production.detection_heads) == 3
    assert production.segmentation_head is not None


def test_development_loader_still_refuses_test() -> None:
    try:
        development_samples([{"split": "test", "detection_supervision": "available", "sequence_id": "other"}], "test", representatives_only=False)
    except ValueError as exc:
        assert "test" in str(exc)
    else:
        raise AssertionError("The test split was readable.")
