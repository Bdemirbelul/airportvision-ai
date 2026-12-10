"""Horizontal-flip geometry, masks, and deterministic draws."""

import torch

from app.research.airportvisionnet.geometry import apply_letterbox, letterbox_params
from app.research.airportvisionnet.model import AirportVisionNet
from app.research.airportvisionnet.v2.boxes import xyxy_to_cxcywh
from app.research.airportvisionnet.v2.decoder import token_coordinates
from app.research.airportvisionnet.v2.flip import (
    directional_class_names,
    draw_flip,
    flip_attention,
    flip_cxcywh,
    flip_image,
    flip_target,
    flip_xyxy,
    horizontal_token_permutation,
    permutation_correspondence,
    query_correspondence,
)
from app.research.airportvisionnet.v2.model import AirportVisionNetV2
from app.research.airportvisionnet.v2.precision import gaussian_target


def test_pixel_and_normalized_flip_agree() -> None:
    width = 640
    original = torch.tensor([[12.5, 4.0, 40.25, 80.5], [0.0, 0.0, 3.5, 2.0]])
    flipped = flip_xyxy(original, width)
    restored = flip_xyxy(flipped, width)
    assert torch.allclose(restored, original)
    normalized = xyxy_to_cxcywh(original, width, width)
    assert torch.allclose(flip_cxcywh(normalized), xyxy_to_cxcywh(flipped, width, width), atol=1e-5)


def test_asymmetric_letterbox_content_moves_with_the_canvas() -> None:
    frame = letterbox_params(1000, 720, 640)
    assert frame.pad_x != 640 - frame.pad_x - frame.resized_width or frame.pad_y != 640 - frame.pad_y - frame.resized_height
    box = torch.tensor([[100.0, 80.0, 400.0, 500.0]])
    canvas = apply_letterbox(box, frame)
    flipped = flip_xyxy(canvas, 640)
    content_right = frame.pad_x + frame.resized_width
    assert float(flipped[0, 0]) == 640 - float(canvas[0, 2])
    assert abs((640 - content_right) - (640 - frame.resized_width - frame.pad_x)) < 1e-6


def test_gaussian_target_follows_the_flipped_center() -> None:
    coordinates = token_coordinates(8, 8, torch.device("cpu"), torch.float64)
    center = torch.tensor([[0.2, 0.7]], dtype=torch.float64)
    original = gaussian_target(coordinates, center, 0.05)
    flipped_center = torch.tensor([[0.8, 0.7]], dtype=torch.float64)
    flipped = gaussian_target(coordinates, flipped_center, 0.05)
    permutation = horizontal_token_permutation(((8, 8),))
    assert torch.allclose(flip_attention(original, permutation), flipped, atol=1e-6)


def test_quarantine_labels_and_subpixel_boxes_survive() -> None:
    target = {
        "boxes": torch.tensor([[10.25, 20.5, 30.75, 40.0]]),
        "ignore_boxes": torch.tensor([[1.5, 2.5, 3.5, 4.5]]),
        "labels": torch.tensor([7]),
        "supervised": torch.tensor([True, False]),
        "mask": torch.arange(16, dtype=torch.uint8).reshape(4, 4),
    }
    flipped = flip_target(target, 64)
    assert torch.equal(flipped["labels"], target["labels"])
    assert torch.equal(flipped["supervised"], target["supervised"])
    assert flipped["boxes"].shape == target["boxes"].shape
    assert float(flipped["boxes"][0, 0]) == 64 - 30.75
    assert torch.equal(flipped["mask"], target["mask"].flip(-1))
    assert torch.allclose(flip_xyxy(flipped["ignore_boxes"], 64), target["ignore_boxes"])


def test_disabled_flip_does_not_consume_the_generator() -> None:
    generator = torch.Generator().manual_seed(4101)
    before = generator.get_state().clone()
    assert draw_flip(generator, 0.0) is False
    assert torch.equal(generator.get_state(), before)
    image = torch.arange(12, dtype=torch.float32).reshape(1, 3, 2, 2)
    assert torch.equal(image, image)
    target = {"boxes": torch.tensor([[1.0, 1.0, 2.0, 2.0]]), "ignore_boxes": torch.zeros((0, 4)), "labels": torch.tensor([0])}
    held = flip_target(target, 8)
    assert torch.equal(held["labels"], target["labels"])


def test_flip_draw_resumes_from_the_saved_generator() -> None:
    first = torch.Generator().manual_seed(4101)
    uninterrupted = [draw_flip(first, 0.5) for _ in range(8)]
    resumed = torch.Generator().manual_seed(4101)
    prefix = [draw_flip(resumed, 0.5) for _ in range(3)]
    state = resumed.get_state()
    restored = torch.Generator()
    restored.set_state(state)
    assert prefix == uninterrupted[:3]
    assert [draw_flip(restored, 0.5) for _ in range(5)] == uninterrupted[3:]


def test_image_flip_is_its_own_inverse() -> None:
    image = torch.rand(2, 3, 16, 20)
    assert torch.equal(flip_image(flip_image(image)), image)


def test_permutation_match_ignores_query_order() -> None:
    original = torch.tensor([[0.2, 0.3, 0.1, 0.2], [0.7, 0.4, 0.2, 0.1]])
    flipped = flip_cxcywh(original).flip(0)
    query = query_correspondence(original, flip_cxcywh(original), 640)
    assert query["centerPx"] < 1e-4
    matched = permutation_correspondence(original, flipped, 640)
    assert matched["centerPx"] < 1e-3
    assert matched["iou"] > 0.99


def test_no_directional_detection_class_and_architecture() -> None:
    assert directional_class_names() == []
    assert AirportVisionNetV2().parameter_count() == 822_407
    production = AirportVisionNet()
    assert len(production.detection_heads) == 3
    assert production.segmentation_head is not None
