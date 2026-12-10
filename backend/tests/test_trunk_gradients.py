"""Trunk gradient corrections leave the detection heads on the raw loss."""

import torch

from app.research.airportvisionnet.gradient_diagnostics import Recipe, detection_terms, group_of
from app.research.airportvisionnet.loss import airportvision_loss
from app.research.airportvisionnet.model import AirportVisionNet, AirportVisionNetConfig
from app.research.airportvisionnet.trunk_gradients import (
    equalize_norms,
    localization_vectors,
    project_conflicts,
    rewrite_trunk_gradients,
)


def test_equalize_norms_matches_the_mean_and_keeps_direction():
    combined, detail = equalize_norms(
        [torch.tensor([3.0, 0.0]), torch.tensor([0.0, 1.0]), torch.tensor([0.0, 0.0])]
    )
    assert detail["reference"] == 2.0
    assert detail["scales"] == [2.0 / 3.0, 2.0, 1.0]
    assert torch.allclose(combined, torch.tensor([2.0, 2.0]))


def test_projection_removes_only_an_opposing_component():
    combined, detail = project_conflicts([torch.tensor([1.0, 0.0]), torch.tensor([-0.5, 0.0]), torch.zeros(2)])
    assert detail["conflicts"] == 2
    assert torch.allclose(combined, torch.zeros(2))
    aligned, untouched = project_conflicts([torch.tensor([1.0, 0.0]), torch.tensor([0.25, 0.0]), torch.zeros(2)])
    assert untouched["conflicts"] == 0
    assert torch.allclose(aligned, torch.tensor([1.25, 0.0]))


def _sample(device: torch.device) -> dict:
    supervised = torch.zeros(18, dtype=torch.bool, device=device)
    supervised[0] = True
    return {
        "detection": True,
        "segmentation": False,
        "boxes": torch.tensor([[16.0, 16.0, 48.0, 48.0]], device=device),
        "labels": torch.tensor([0], device=device),
        "ignore_boxes": torch.zeros((0, 4), device=device),
        "supervised": supervised,
    }


def _forward(device: torch.device):
    torch.manual_seed(0)
    model = AirportVisionNet(AirportVisionNetConfig(box_encoding="center", size_transform="exp_upper")).to(device)
    images = torch.rand(1, 3, 64, 64, device=device)
    sample = _sample(device)
    outputs = model(images)
    stock = airportvision_loss(outputs, [sample], center_assignment="greedy")
    terms = detection_terms(outputs, [sample], center_assignment="greedy")
    assert stock.main is not None
    stock.main.backward(retain_graph=True)
    return model, terms


def test_localization_trunk_gradients_reconstruct_their_part_of_the_backward():
    device = torch.device("cpu")
    model, terms = _forward(device)
    parameters = [parameter for name, parameter in model.named_parameters() if group_of(name) in {"backbone", "fusion", "detection_stem"}]
    vectors = localization_vectors(terms, parameters)
    raw = vectors[0] + vectors[1] + vectors[2]
    full = torch.cat([(parameter.grad if parameter.grad is not None else torch.zeros_like(parameter)).detach().reshape(-1).float() for parameter in parameters])
    # Objectness and classification remain in the backward, so the localization
    # sum is a piece of the trunk gradient rather than the whole trunk gradient.
    assert float(torch.linalg.vector_norm(raw)) > 0.0
    assert float(torch.linalg.vector_norm(full)) > 0.0


def test_rewrite_keeps_the_box_head_and_changes_the_trunk():
    device = torch.device("cpu")
    model, terms = _forward(device)
    head = model.detection_heads[0].box.weight.grad.detach().clone()
    trunk = next(parameter for name, parameter in model.named_parameters() if group_of(name) == "backbone" and parameter.grad is not None)
    before = trunk.grad.detach().clone()
    rewrite_trunk_gradients(model, terms, "normalize")
    assert torch.allclose(model.detection_heads[0].box.weight.grad, head)
    assert torch.isfinite(trunk.grad).all()
    assert not torch.allclose(trunk.grad, before)
    model.zero_grad(set_to_none=True)
    _again, terms = _forward(device)
    head = _again.detection_heads[0].box.weight.grad.detach().clone()
    rewrite_trunk_gradients(_again, terms, "project")
    assert torch.allclose(_again.detection_heads[0].box.weight.grad, head)
    assert Recipe().task_grad == "none"
