import sys
import types
from pathlib import Path

import pytest

from app.schemas.pipeline import BoundingBox, Detection
from app.services.detector import (
    YoloAircraftDetector,
    allowed_name_set,
    get_yolo_model,
    parse_detections,
    resolve_device,
    resolve_weights,
    sanitize_detection,
)
from app.services import detector as detector_module


NAMES = {0: "person", 4: "airplane", 5: "bus"}


def test_sanitize_keeps_in_frame_airplane_coordinates():
    parsed = sanitize_detection(
        10, 20, 110, 80, 0.91, "airplane", 4, 7, 1.25, 640, 480, allowed_name_set(["airplane"])
    )
    assert parsed is not None
    assert parsed.bbox == BoundingBox(x1=10, y1=20, x2=110, y2=80)
    assert parsed.confidence == 0.91
    assert parsed.class_name == "airplane"
    assert parsed.class_id == 4
    assert parsed.frame_index == 7
    assert parsed.timestamp_sec == 1.25
    assert parsed.source == "detector"


def test_sanitize_drops_other_classes_and_invalid_boxes():
    allowed = allowed_name_set(["airplane", "aircraft", "plane"])
    assert sanitize_detection(1, 1, 8, 8, 0.9, "person", 0, 0, 0, 64, 48, allowed) is None
    assert sanitize_detection(8, 1, 2, 8, 0.9, "airplane", 4, 0, 0, 64, 48, allowed) is None
    assert sanitize_detection(1, 1, 1, 8, 0.9, "airplane", 4, 0, 0, 64, 48, allowed) is None
    assert sanitize_detection(1, 1, 8, 8, 1.4, "airplane", 4, 0, 0, 64, 48, allowed) is None
    assert sanitize_detection(1, 1, 8, 8, -0.1, "airplane", 4, 0, 0, 64, 48, allowed) is None


def test_sanitize_clips_boxes_that_cross_the_frame():
    parsed = sanitize_detection(-5, 1, 70, 40, 0.5, "aircraft", 1, 0, 0, 64, 48, {"aircraft"})
    assert parsed is not None
    assert parsed.bbox.x1 == 0
    assert parsed.bbox.y1 == 1
    assert parsed.bbox.x2 == 64
    assert parsed.bbox.y2 == 40
    assert parsed.class_name == "aircraft"


def test_parse_returns_empty_when_the_model_has_no_boxes():
    assert parse_detections([], [], [], NAMES, 0, 0, 64, 48, {"airplane"}) == []
    assert parse_detections(None, None, None, NAMES, 0, 0, 64, 48, {"airplane"}) == []


def test_parse_keeps_only_allowed_model_labels():
    found = parse_detections(
        [[1, 2, 10, 12], [3, 4, 9, 14]],
        [0.42, 0.99],
        [4, 0],
        NAMES,
        2,
        0.2,
        64,
        48,
        {"airplane"},
    )
    assert len(found) == 1
    assert found[0].class_name == "airplane"
    assert found[0].confidence == 0.42
    assert found[0].source == "detector"


class _Frame:
    shape = (48, 64, 3)


class _Boxes:
    def __init__(self, rows, scores, classes):
        self.xyxy = rows
        self.conf = scores
        self.cls = classes

    def __len__(self) -> int:
        return len(self.xyxy)


class _Result:
    def __init__(self, boxes):
        self.boxes = boxes
        self.names = NAMES


class _Model:
    names = NAMES

    def __init__(self, rows=None, fail_device: str | None = None):
        self.rows = [[10, 12, 30, 28]] if rows is None else rows
        self.fail_device = fail_device
        self.calls: list[str] = []

    def predict(self, **kwargs):
        device = str(kwargs["device"])
        self.calls.append(device)
        if device == self.fail_device:
            raise RuntimeError("CUDA kernel is unavailable")
        assert kwargs["classes"] == [4]
        assert kwargs["save"] is False
        return [_Result(_Boxes(self.rows, [0.77], [4]))]


def _detector(tmp_path, device: str = "cpu") -> YoloAircraftDetector:
    return YoloAircraftDetector(
        weights="yolo11n.pt",
        device=device,
        confidence=0.25,
        iou=0.45,
        image_size=640,
        class_names=["airplane", "aircraft", "plane"],
        models_dir=tmp_path,
    )


def test_adapter_uses_one_model_and_preserves_coordinates(tmp_path, monkeypatch):
    model = _Model()
    monkeypatch.setattr(detector_module, "get_yolo_model", lambda *args, **kwargs: model)
    monkeypatch.setattr(detector_module, "resolve_device", lambda requested: "cpu")
    engine = _detector(tmp_path)
    first = engine.detect(_Frame(), 6, 0.6)
    second = engine.detect(_Frame(), 11, 1.1)
    assert model.calls == ["cpu", "cpu"]
    assert len(first) == 1
    assert first[0].bbox == BoundingBox(x1=10, y1=12, x2=30, y2=28)
    assert first[0].frame_index == 6
    assert second[0].timestamp_sec == 1.1
    assert all(item.source == "detector" for item in first + second)


def test_adapter_returns_no_detections_for_an_empty_result(tmp_path, monkeypatch):
    model = _Model(rows=[])
    monkeypatch.setattr(detector_module, "get_yolo_model", lambda *args, **kwargs: model)
    monkeypatch.setattr(detector_module, "resolve_device", lambda requested: "cpu")
    assert _detector(tmp_path).detect(_Frame(), 0, 0) == []


def test_adapter_refuses_a_model_without_aircraft_classes(tmp_path, monkeypatch):
    class PersonModel:
        names = {0: "person"}

        def predict(self, **kwargs):
            raise AssertionError("predict should not run")

    monkeypatch.setattr(detector_module, "get_yolo_model", lambda *args, **kwargs: PersonModel())
    monkeypatch.setattr(detector_module, "resolve_device", lambda requested: "cpu")
    with pytest.raises(RuntimeError, match="none of the configured aircraft classes"):
        _detector(tmp_path).detect(_Frame(), 0, 0)


def test_cuda_predict_failure_falls_back_to_cpu(tmp_path, monkeypatch):
    models = {"cuda": _Model(fail_device="cuda"), "cpu": _Model()}

    def fake_get(weights, device, models_dir):
        return models[device]

    monkeypatch.setattr(detector_module, "get_yolo_model", fake_get)
    monkeypatch.setattr(detector_module, "resolve_device", lambda requested: "cuda")
    engine = _detector(tmp_path, device="cuda")
    found = engine.detect(_Frame(), 1, 0.1)
    assert engine.device == "cpu"
    assert len(found) == 1
    assert models["cuda"].calls == ["cuda"]
    assert models["cpu"].calls == ["cpu"]


def test_bare_weight_name_stays_inside_the_models_directory(tmp_path):
    target = Path(resolve_weights("yolo11n.pt", tmp_path))
    assert target == (tmp_path / "yolo11n.pt").resolve()
    assert not target.is_file()


def test_model_is_cached_for_the_same_weights_and_device(tmp_path, monkeypatch):
    detector_module._MODELS.clear()
    calls: list[str] = []
    ultralytics = types.ModuleType("ultralytics")

    class FakeYolo:
        def __init__(self, weights: str):
            calls.append(weights)
            self.names = NAMES

    ultralytics.YOLO = FakeYolo
    monkeypatch.setitem(sys.modules, "ultralytics", ultralytics)
    try:
        first = get_yolo_model("yolo11n.pt", "cpu", tmp_path)
        second = get_yolo_model("yolo11n.pt", "cpu", tmp_path)
        assert first is second
        assert calls == [str((tmp_path / "yolo11n.pt").resolve())]
    finally:
        detector_module._MODELS.clear()


def test_resolve_device_uses_cpu_when_cuda_cannot_allocate(monkeypatch):
    torch = types.ModuleType("torch")

    class Cuda:
        @staticmethod
        def is_available() -> bool:
            return True

    def zeros(*args, **kwargs):
        if kwargs.get("device") == "cuda":
            raise RuntimeError("no kernel")
        return object()

    torch.cuda = Cuda()
    torch.zeros = zeros
    monkeypatch.setitem(sys.modules, "torch", torch)
    assert resolve_device("auto") == "cpu"
    assert resolve_device("cpu") == "cpu"
    with pytest.raises(RuntimeError, match="could not be used"):
        resolve_device("cuda")


def test_detection_schema_rejects_a_non_detector_label_only_when_source_is_wrong():
    detection = Detection(
        frame_index=0,
        timestamp_sec=0,
        bbox=BoundingBox(x1=1, y1=1, x2=4, y2=4),
        confidence=0.5,
        class_name="airplane",
        source="detector",
    )
    assert detection.source == "detector"
