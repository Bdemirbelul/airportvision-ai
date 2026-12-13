"""Phase 1 correctness checks. These do not load a checkpoint or open the airport set."""

from __future__ import annotations

import torch

from app.research.airportvisionnet.v1.candidate_audit import audit_candidates, classify_detection
from app.research.airportvisionnet.v1.dataset import letterbox_image
from app.research.airportvisionnet.v1.decode import evaluation_decode_config
from app.research.airportvisionnet.v1.evaluation import detection_scores
from app.research.airportvisionnet.v1.geometry import centered_scale_iou, expected_bins, level_boxes
from app.research.airportvisionnet.v1.losses import distribution_focal as loss_distribution_focal
from app.research.airportvisionnet.v1.losses import quality_focal
from app.research.airportvisionnet.v1.preprocessing import apply_letterbox, invert_letterbox, letterbox_params


def test_a_640_distance_is_below_ap50_when_the_canvas_grows_to_960() -> None:
    overlap = centered_scale_iou(640 / 960)
    assert abs(overlap - 4.0 / 9.0) < 1.0e-6
    assert overlap < 0.5


def test_letterbox_pixels_and_boxes_share_one_scale() -> None:
    image = torch.zeros(1, 32, 40)
    image[0, 8, 10] = 1.0
    canvas, frame = letterbox_image(image, 64, align_corners=False)
    center_x = (10.5) * frame.resized_width / 40.0 + frame.pad_x
    center_y = (8.5) * frame.resized_height / 32.0 + frame.pad_y
    peak = torch.nonzero(canvas[0] == canvas[0].amax(), as_tuple=False).float().mean(dim=0)
    assert abs(float(peak[1]) + 0.5 - center_x) < 0.51
    assert abs(float(peak[0]) + 0.5 - center_y) < 0.51
    historical, _historical_frame = letterbox_image(image, 64, align_corners=True)
    assert not torch.equal(canvas, historical)


def test_decode_batch_keeps_predictions_and_truths_in_one_frame() -> None:
    import types

    from torch import nn

    from app.research.airportvisionnet.v1.decode import decode_detections
    from app.research.airportvisionnet.v1.validation import decode_batch

    frame = letterbox_params(80, 100, 64)
    source = torch.tensor([[8.0, 10.0, 30.0, 40.0]])
    canvas_truth = apply_letterbox(source, frame)

    class Stub(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.bias = nn.Parameter(torch.zeros(1))
            self.config = types.SimpleNamespace(reg_max=4)

        def forward(self, images: torch.Tensor) -> dict[str, object]:
            return {
                "strides": torch.tensor([32]),
                "cls_logits": [torch.zeros(images.shape[0], 1, 2, 2)],
                "distance_logits": [torch.zeros(images.shape[0], 20, 2, 2)],
                "offset_logits": [torch.zeros(images.shape[0], 2, 2, 2)],
            }

    stub = Stub().eval()
    images = torch.zeros(1, 3, 64, 64)
    batch = {
        "images": images,
        "boxes": [canvas_truth],
        "labels": [torch.tensor([0])],
        "letterboxes": [frame],
        "sources": ["unit"],
        "hashes": ["h"],
        "ignore_boxes": [torch.zeros((0, 4))],
    }
    report = decode_batch(stub, batch)
    assert torch.allclose(report["truths"][0]["boxes"], source, atol=1.0e-5)
    direct = decode_detections(
        stub(images),
        image_size=(64, 64),
        reg_max=4,
        letterbox=frame,
        config=evaluation_decode_config(),
    )
    assert torch.allclose(report["predictions"][0]["boxes"], direct[0]["boxes"], atol=1.0e-5)
    bare = dict(batch)
    bare["letterboxes"] = [None]
    canvas_report = decode_batch(stub, bare)
    assert torch.allclose(canvas_report["truths"][0]["boxes"], canvas_truth, atol=1.0e-5)
    assert not torch.allclose(canvas_report["predictions"][0]["boxes"], report["predictions"][0]["boxes"])


def test_source_round_trip_survives_a_non_square_letterbox() -> None:
    frame = letterbox_params(100, 80, 64)
    original = torch.tensor([[10.0, 12.0, 40.0, 55.0]])
    restored = invert_letterbox(apply_letterbox(original, frame), frame)
    assert torch.allclose(restored, original, atol=1.0e-5)


def test_distribution_focal_loss_recovers_the_two_neighbor_bins() -> None:
    bins = 5
    target = torch.tensor([2.25])
    logits = torch.zeros(1, bins, requires_grad=True)
    loss = loss_distribution_focal(logits, target)
    loss.backward()
    assert torch.isfinite(logits.grad).all()
    # The expectation of a one-hot bin is the bin index. That is the decode contract.
    one_hot = torch.full((1, 1, bins, 1, 1), -40.0)
    one_hot[0, 0, 2] = 40.0
    # expected_bins wants (B, 4*bins, H, W) or (N, 4, bins).
    packed = one_hot.expand(1, 4, bins, 1, 1).reshape(1, 4 * bins, 1, 1)
    assert abs(float(expected_bins(packed, bins - 1)[0, 0, 0, 0]) - 2.0) < 1.0e-4
    boxes, _offset, distances = level_boxes(packed, torch.zeros(1, 2, 1, 1), stride=4, reg_max=bins - 1)
    assert abs(float(distances[0, 0, 0, 0]) - 2.0) < 1.0e-4
    # Cell (0, 0) center is 2 px. Distance 2 bins * stride 4 = 8 px.
    assert abs(float(boxes[0, 0, 0, 0]) - (2.0 - 8.0)) < 1.0e-4


def test_quality_focal_is_zero_on_a_perfect_target_and_finite_on_a_soft_iou() -> None:
    perfect = quality_focal(torch.tensor([40.0]), torch.tensor([1.0]), 2.0)
    assert float(perfect) < 1.0e-6
    soft = quality_focal(torch.tensor([0.0], requires_grad=True), torch.tensor([0.4]), 2.0)
    soft.backward()
    assert torch.isfinite(soft).all()


def test_a_low_score_match_still_has_positive_ap50() -> None:
    prediction = {
        "labels": ["8"],
        "scores": [0.02],
        "boxes": torch.tensor([[0.0, 0.0, 10.0, 10.0]]),
    }
    truth = {
        "labels": ["8"],
        "boxes": torch.tensor([[0.0, 0.0, 10.0, 10.0]]),
        "supervision": "available",
        "ignore": [],
        "source": "synthetic",
    }
    scores = detection_scores([prediction], [truth])
    assert float(scores["per_class"]["8"]) > 0.5
    assert classify_detection(1.0, 1.0, 1.0, 0.02) == "localized_below_0.05"
    assert classify_detection(1.0, 1.0, 1.0, 0.2) == "ranked_below_0.50"
    assert classify_detection(0.0, 0.0, 0.0, 0.0) == "no_candidate"


def test_top_k_removal_is_visible_before_nms() -> None:
    reg_max = 4
    bins = reg_max + 1
    stride = 8
    cells = 4
    distance = torch.full((1, 4 * bins, cells, cells), -20.0)
    # Bin 1 at every cell makes a positive-area box. The true cell is (1, 1).
    distance.view(1, 4, bins, cells, cells)[:, :, 1] = 20.0
    offset = torch.zeros(1, 2, cells, cells)
    classes = 2
    logits = torch.full((1, classes, cells, cells), -20.0)
    logits[0, 0, 0, 0] = 8.0
    logits[0, 0, 1, 1] = -2.0
    outputs = {
        "strides": torch.tensor([stride]),
        "cls_logits": [logits],
        "distance_logits": [distance],
        "offset_logits": [offset],
    }
    _boxes, _offset, distances = level_boxes(distance, offset, stride, reg_max)
    center = (1.5) * stride
    extent = float(distances[0, 0, 1, 1]) * stride
    truth = torch.tensor([[center - extent, center - extent, center + extent, center + extent]])
    config = evaluation_decode_config()
    # One candidate per class keeps the higher-scoring wrong cell.
    tight = type(config)(config.name, None, 1, 1, 0.5, True, False)
    report = audit_candidates(outputs, truth, torch.tensor([0]), reg_max=reg_max, config=tight)
    assert report["reasons"] == ["removed_by_topk"]
    kept = evaluation_decode_config()
    generous = type(kept)(kept.name, None, 10, 10, 0.5, True, False)
    found = audit_candidates(outputs, truth, torch.tensor([0]), reg_max=reg_max, config=generous)
    assert found["reasons"] == ["ranked_below_0.50"]
