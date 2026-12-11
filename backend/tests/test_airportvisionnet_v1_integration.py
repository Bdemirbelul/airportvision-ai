"""Bounded integration checks on the real v1 modules.

No AdamW step, no airport image, and no profile-sized model.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import nn

from app.research.airportvisionnet.v1.augment import AugmentConfig
from app.research.airportvisionnet.v1.batching import move_batch, validate_batch
from app.research.airportvisionnet.v1.dataset import (
    AirportVisionDataset,
    _xyxy,
    class_supervision_vector,
    load_categorical_mask,
    load_image,
)
from app.research.airportvisionnet.v1.execution import amp_plan, build_stage_model, compute_batch_loss
from app.research.airportvisionnet.v1.inference import ResearchPredictor
from app.research.airportvisionnet.v1.model import AirportVisionNetV1
from app.research.airportvisionnet.v1.multitask import TaskRequest
from app.research.airportvisionnet.v1.objectives import TaskAvailability
from app.research.airportvisionnet.v1.preprocessing import apply_letterbox, letterbox_params, restore_segmentation
from app.research.airportvisionnet.v1.registry import toy_config
from app.research.airportvisionnet.v1.runtime import OperatingMode, VideoRuntime
from app.research.airportvisionnet.v1.stages import apply_stage
from app.research.airportvisionnet.v1.train import main
from app.research.airportvisionnet.v1.trainer import TrainConfig, TrainFactories, execute_training


def _image_batch(supervision: torch.Tensor, boxes: torch.Tensor, labels: torch.Tensor, *, detection: bool = True, mask: torch.Tensor | None = None) -> dict[str, object]:
    image = torch.rand(1, 3, 64, 64)
    return {
        "images": image,
        "boxes": [boxes],
        "labels": [labels],
        "masks": [mask],
        "availability": [TaskAvailability(detection, mask is not None, False)],
        "class_supervision": supervision.view(1, -1),
        "ignore_boxes": [torch.zeros((0, 4))],
    }


def test_jpeg_png_and_partial_supervision(tmp_path: Path) -> None:
    from PIL import Image

    absolute = _xyxy({"box_format": "xyxy-absolute", "x1": 1, "y1": 2, "x2": 3, "y2": 4}, 10, 10)
    polygon = _xyxy({"box_format": "polygon", "polygon": [[0, 1], [4, 1], [4, 5]]}, 10, 10)
    assert absolute.tolist() == [1.0, 2.0, 3.0, 4.0]
    assert polygon.tolist() == [0.0, 1.0, 4.0, 5.0]
    try:
        _xyxy({"x1": 0, "y1": 0, "x2": 1, "y2": 1}, 10, 10)
    except ValueError:
        pass
    else:
        raise AssertionError("An undeclared xyxy box was guessed.")
    color = Image.new("RGB", (8, 6), (20, 40, 60))
    color.save(tmp_path / "frame.jpg", quality=95)
    loaded = load_image(tmp_path / "frame.jpg")
    assert loaded.shape == (3, 6, 8)
    assert loaded.dtype == torch.float32
    assert float(loaded.max()) <= 1.0
    oriented = Image.new("RGB", (8, 4), (255, 0, 0))
    exif = Image.Exif()
    exif[274] = 6
    oriented.save(tmp_path / "turned.jpg", exif=exif.tobytes())
    turned = load_image(tmp_path / "turned.jpg")
    assert turned.shape[-2:] == (8, 4)
    mask_values = torch.zeros(6, 8, dtype=torch.uint8)
    mask_values[1, 2] = 3
    Image.fromarray(mask_values.numpy(), mode="L").save(tmp_path / "labels.png")
    mask = load_categorical_mask(tmp_path / "labels.png")
    assert int(mask[1, 2]) == 3 and mask.dtype == torch.long
    Image.new("RGB", (4, 4), (1, 2, 3)).save(tmp_path / "color-mask.png")
    try:
        load_categorical_mask(tmp_path / "color-mask.png")
    except ValueError:
        pass
    else:
        raise AssertionError("An RGB mask was accepted as class ids.")
    (tmp_path / "broken.jpg").write_bytes(b"not-a-jpeg")
    try:
        load_image(tmp_path / "broken.jpg")
    except ValueError:
        pass
    else:
        raise AssertionError("A corrupt JPEG was decoded.")
    rows = [
        {
            "image": "frame.jpg",
            "width": 8,
            "height": 6,
            "sha256": "jpg-a",
            "source": "airport-ground-operations",
            "sequence_id": "jpg-seq",
            "split": "train",
            "detection_supervision": "available",
            "detection_boxes": [{"classId": 0, "className": "aircraft", "cx": 0.5, "cy": 0.5, "width": 0.25, "height": 0.25}],
            "segmentation_supervision": "available",
            "mask": "labels.png",
            "camera_id": "cam-1",
        }
    ]
    (tmp_path / "manifest.json").write_text(json.dumps({"samples": rows}), encoding="utf-8")
    sample = AirportVisionDataset(tmp_path / "manifest.json", "train", resolution=64, augment=AugmentConfig(horizontal_flip=True))[0]
    assert sample.image.shape[-1] == 64
    assert sample.mask is not None and sample.mask.dtype == torch.long
    assert bool(sample.class_supervision[0]) and bool(sample.class_supervision[1]) and not bool(sample.class_supervision[2])
    assert sample.camera_id == "cam-1"
    assert sample.coordinate_system == "canvas-augmented"
    assert int(sample.padding_mask.sum()) > 0
    missing = class_supervision_vector("airport-ground-operations", "missing")
    assert not bool(missing.any())
    empty = class_supervision_vector("airport-ground-operations", "verified-empty")
    assert bool(empty[0]) and not bool(empty[2])
    assert main(["--preflight", "--manifest", str(tmp_path / "manifest.json"), "--stage", "B"]) == 0
    (tmp_path / "manifest.json").write_text(
        json.dumps({"samples": [{**rows[0], "image": "turned.jpg", "width": 8, "height": 4}]}),
        encoding="utf-8",
    )
    try:
        AirportVisionDataset(tmp_path / "manifest.json", "train", resolution=64)[0]
    except ValueError as error:
        assert "EXIF" in str(error)
    else:
        raise AssertionError("A manifest size from before EXIF orientation was accepted.")


def test_supervision_reaches_the_real_detection_loss() -> None:
    model = AirportVisionNetV1(toy_config(num_classes=4))
    supervision = torch.tensor([True, False, True, False])
    batch = _image_batch(supervision, torch.tensor([[16.0, 16.0, 48.0, 48.0]]), torch.tensor([0]))
    loss = compute_batch_loss(model, batch, "A")
    assert loss.dtype == torch.float32 and torch.isfinite(loss)
    loss.backward()
    gradient = model.heads.cls.weight.grad
    assert gradient is not None
    assert float(gradient[1].abs().sum()) == 0.0
    assert float(gradient[3].abs().sum()) == 0.0
    assert float(gradient[0].abs().sum()) > 0.0 or float(gradient[2].abs().sum()) > 0.0


def test_stage_modules_and_gradients() -> None:
    detector = AirportVisionNetV1(toy_config())
    segmentation_model = build_stage_model("B", detector, decoder_width=8)
    apply_stage(segmentation_model, "B")
    mask = torch.full((64, 64), 255, dtype=torch.long)
    mask[20:40, 20:40] = 0
    batch = _image_batch(torch.zeros(1, dtype=torch.bool), torch.zeros(0, 4), torch.zeros(0, dtype=torch.long), detection=False, mask=mask)
    segmentation_loss = compute_batch_loss(segmentation_model, batch, "B")
    segmentation_loss.backward()
    assert segmentation_model.detector.heads.cls.weight.grad is None
    assert float(segmentation_model.segmentation.logits.weight.grad.abs().sum()) > 0.0

    evidence_model = build_stage_model("D", AirportVisionNetV1(toy_config()), decoder_width=8)
    apply_stage(evidence_model, "D")
    detected = _image_batch(torch.tensor([True]), torch.tensor([[16.0, 16.0, 48.0, 48.0]]), torch.tensor([0]))
    detected["evidence"] = {"gray": torch.rand(1, 1, 64, 64), "edge_magnitude": torch.rand(1, 1, 64, 64)}
    compute_batch_loss(evidence_model, detected, "D").backward()
    assert evidence_model.detector.heads.cls.weight.grad is None
    assert float(evidence_model.adapter.proj.weight.grad.abs().sum()) > 0.0

    temporal_model = build_stage_model("E", AirportVisionNetV1(toy_config()), decoder_width=8)
    apply_stage(temporal_model, "E")
    images = torch.rand(1, 3, 64, 64)
    flows = tuple(torch.zeros(1, 2, 16, 16) for _ in range(4))
    first = temporal_model.forward_tasks(images, TaskRequest(detection=False, temporal=True), flows=flows, temporal_valid=True, timestamp=0.0)
    temporal_batch = {
        "images": images,
        "boxes": [torch.zeros(0, 4)],
        "labels": [torch.zeros(0, dtype=torch.long)],
        "masks": [None],
        "availability": [TaskAvailability(False, False, True)],
        "ignore_boxes": [torch.zeros(0, 4)],
        "temporal_flows": flows,
        "previous_features": [level.detach() for level in first["fused"]],
        "temporal_valid": True,
        "stream_id": "default",
        "timestamp": 0.2,
    }
    compute_batch_loss(temporal_model, temporal_batch, "E").backward()
    assert temporal_model.detector.heads.cls.weight.grad is None
    assert float(temporal_model.temporal.fusion.residual.weight.grad.abs().sum()) > 0.0


def test_accumulation_scale_and_overflow() -> None:
    weight = nn.Parameter(torch.tensor(1.0))

    class _Module(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = weight

    class _Snap:
        def __init__(self) -> None:
            self.steps = 0
            self.seen: list[float] = []
            self.param_groups = [{"lr": 0.1}]

        def step(self) -> None:
            self.steps += 1
            self.seen.append(float(weight.grad))

        def zero_grad(self) -> None:
            if weight.grad is not None:
                weight.grad = None

    snap = _Snap()

    def loss_fn(model: nn.Module, _batch: dict) -> torch.Tensor:
        return model.weight * 1.0

    def factories(optimizer: object, batches: list[dict], scaler: object | None = None) -> TrainFactories:
        return TrainFactories(
            open_dataset=lambda _config: object(),
            build_model=lambda _config: _Module(),
            build_optimizer=lambda _model, _config: optimizer,
            build_loader=lambda _dataset, _config: batches,
            loss_fn=loss_fn,
            scaler=scaler,
        )

    result = execute_training(
        TrainConfig(stage="A", manifest="synthetic", accumulation=2, max_updates=5),
        authorized=True,
        factories=factories(snap, [{"valid_samples": 1, "finite": True}, {"valid_samples": 1, "finite": False}, {"valid_samples": 1, "finite": True}, {"valid_samples": 1, "finite": True}]),
    )
    assert abs(snap.seen[0] - 1.0) < 1.0e-5
    assert result.updates == 1 and result.scheduler_steps == 1

    class _Scaler:
        def __init__(self) -> None:
            self.unscaled = False

        def scale(self, loss: torch.Tensor) -> torch.Tensor:
            return loss

        def unscale_(self, _optimizer: object) -> None:
            self.unscaled = True

        def step(self, _optimizer: object) -> bool:
            return False

        def update(self) -> None:
            return None

    held = _Scaler()
    skipped = execute_training(
        TrainConfig(stage="A", manifest="synthetic", accumulation=1, max_updates=5),
        authorized=True,
        factories=factories(_Snap(), [{"valid_samples": 1, "finite": True}], held),
    )
    assert held.unscaled
    assert skipped.updates == 0 and skipped.scheduler_steps == 0
    try:
        amp_plan("fp16", "cpu")
    except RuntimeError:
        pass
    else:
        raise AssertionError("CPU FP16 autocast was accepted.")
    assert amp_plan("off", "cpu")["scaler"] is False


def test_letterbox_is_inverted_once_and_masks_are_cropped() -> None:
    frame = letterbox_params(8, 4, 32)
    original = torch.tensor([[1.0, 0.5, 3.0, 2.0]])
    once = apply_letterbox(original, frame)
    restored = __import__("app.research.airportvisionnet.v1.preprocessing", fromlist=["invert_letterbox"]).invert_letterbox(once, frame)
    assert torch.allclose(restored, original, atol=1e-5)
    canvas = torch.full((32, 32), 7, dtype=torch.long)
    canvas[frame.pad_y : frame.pad_y + frame.resized_height, frame.pad_x : frame.pad_x + frame.resized_width] = 2
    labels = restore_segmentation(canvas, frame)
    assert tuple(labels.shape) == (4, 8)
    assert int(labels.unique().item()) == 2

    class _Head(nn.Module):
        def forward(self, images: torch.Tensor) -> dict[str, list[torch.Tensor]]:
            return {"cls_logits": [images.new_zeros(images.shape[0], 1, 2, 2)]}

    import app.research.airportvisionnet.v1.inference as inference

    def _decode(*_args, **_kwargs):
        return [{"boxes": torch.tensor([[1.0, 2.0, 3.0, 4.0]]), "scores": torch.tensor([0.2]), "labels": torch.tensor([0])}]

    original_decode = inference.decode_detections
    inference.decode_detections = _decode
    try:
        prediction = ResearchPredictor(_Head(), "initialized").predict_diagnostic(torch.zeros(1, 3, 32, 32), frame)
    finally:
        inference.decode_detections = original_decode
    assert prediction["detections"][0]["box"] == [1.0, 2.0, 3.0, 4.0]
    assert prediction["detections"][0]["coordinate_system"] == "source"
    assert not hasattr(inference, "invert_letterbox")


def test_runtime_keeps_motion_and_one_forward() -> None:
    detector = AirportVisionNetV1(toy_config())
    withheld = ResearchPredictor(detector, "initialized")
    runtime = VideoRuntime(provider=withheld)
    frame = torch.rand(3, 32, 32)
    rgb = runtime.step(frame, 0.0, mode=OperatingMode.RGB_ONLY, stream_id="rgb")
    assert rgb.motion_ran is False and withheld.last_evidence is None
    assert runtime.streams["rgb"].pipeline.previous is None
    full = VideoRuntime(provider=withheld)
    first = full.step(frame, 0.0, mode=OperatingMode.FULL, stream_id="full", camera_mode="stationary")
    assert first.detection_input == "withheld" and first.motion_ran and withheld.forward_calls == 0
    assert full.streams["full"].pipeline.previous is not None
    assert withheld.last_evidence is not None and "gray" in withheld.last_evidence

    bundle = build_stage_model("C", AirportVisionNetV1(toy_config()), decoder_width=8)
    predictor = ResearchPredictor(bundle, "trained-unvalidated")
    analysis = VideoRuntime(provider=predictor)
    result = analysis.step(torch.rand(3, 64, 64), 0.0, mode=OperatingMode.FULL, camera_mode="stationary")
    assert predictor.forward_calls == 1
    assert result.validated is False
    assert result.provenance == "unvalidated-checkpoint"
    assert result.segmentation_ran
    assert result.segmentation_ran and analysis.streams["default"].pipeline.previous is not None


def test_checkpoint_resume_rejects_a_shape_mismatch(tmp_path: Path) -> None:
    from app.research.airportvisionnet.v1.checkpoints import save_research_checkpoint

    source = AirportVisionNetV1(toy_config())
    with torch.no_grad():
        source.heads.cls.weight.zero_()
    path = tmp_path / "initialized.pt"
    save_research_checkpoint(
        path,
        source.state_dict(),
        readiness="initialized",
        profile="toy",
        stage="A",
        config=source.config.to_dict(),
        dataset_fingerprint="synthetic",
        class_mapping_version="airportvision-ontology-0.5.0",
        git_commit="test",
    )
    fresh = AirportVisionNetV1(toy_config())

    class _Recorder:
        def __init__(self) -> None:
            self.steps = 0
            self.param_groups = [{"lr": 0.0}]

        def step(self) -> None:
            self.steps += 1

        def zero_grad(self) -> None:
            return None

    execute_training(
        TrainConfig(stage="A", manifest="synthetic", max_updates=0, resume_checkpoint=str(path)),
        authorized=True,
        factories=TrainFactories(
            open_dataset=lambda _config: object(),
            build_model=lambda _config: fresh,
            build_optimizer=lambda _model, _config: _Recorder(),
            build_loader=lambda _dataset, _config: [],
            loss_fn=lambda _model, _batch: torch.tensor(0.0),
        ),
    )
    assert float(fresh.heads.cls.weight.detach().abs().sum()) == 0.0
    other = AirportVisionNetV1(toy_config(num_classes=4))
    try:
        execute_training(
            TrainConfig(stage="A", manifest="synthetic", max_updates=0, resume_checkpoint=str(path)),
            authorized=True,
            factories=TrainFactories(
                open_dataset=lambda _config: object(),
                build_model=lambda _config: other,
                build_optimizer=lambda _model, _config: _Recorder(),
                build_loader=lambda _dataset, _config: [],
                loss_fn=lambda _model, _batch: torch.tensor(0.0),
            ),
        )
    except ValueError:
        pass
    else:
        raise AssertionError("A class-head shape mismatch was loaded.")


def test_device_transfer_keeps_labels_integral() -> None:
    batch = _image_batch(torch.tensor([True, False]), torch.zeros(0, 4), torch.zeros(0, dtype=torch.long))
    validate_batch(batch)
    moved = move_batch(batch, "cpu")
    assert moved["labels"][0].dtype == torch.long
    assert moved["images"].device.type == "cpu"
    if torch.cuda.is_available():
        cuda_batch = move_batch(batch, "cuda")
        assert cuda_batch["images"].device.type == "cuda"
        assert cuda_batch["labels"][0].dtype == torch.long
        assert cuda_batch["class_supervision"].dtype == torch.bool
