import pytest
from fastapi.testclient import TestClient

from app.config import get_settings
from app.main import create_app


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path / "uploads"))
    monkeypatch.setenv("ANALYSIS_DIR", str(tmp_path / "analyses"))
    monkeypatch.setenv("ZONES_DIR", str(tmp_path / "zones"))
    monkeypatch.setenv("CALIBRATION_DIR", str(tmp_path / "calibrations"))
    monkeypatch.setenv("REFERENCE_MAPS_DIR", str(tmp_path / "reference-maps"))
    monkeypatch.setenv("ACTIVITIES_DIR", str(tmp_path / "activities"))
    monkeypatch.setenv("DATASETS_DIR", str(tmp_path / "datasets"))
    monkeypatch.setenv("DETECTION_DATASETS_DIR", str(tmp_path / "detection-datasets"))
    monkeypatch.setenv("ANNOTATIONS_DIR", str(tmp_path / "annotations"))
    monkeypatch.setenv("EVALUATIONS_DIR", str(tmp_path / "evaluations"))
    monkeypatch.setenv("IMPORTS_DIR", str(tmp_path / "imports"))
    monkeypatch.setenv("EXPORTS_DIR", str(tmp_path / "exports"))
    monkeypatch.setenv("MODELS_DIR", str(tmp_path / "models"))
    monkeypatch.setenv("YOLO_DEVICE", "cpu")
    monkeypatch.setenv("AIRPORTVISION_AUTO_ANALYZE", "false")
    monkeypatch.setenv("AIRPORTVISION_AUTO_EXPORT", "false")
    monkeypatch.setenv("AIRPORTVISION_ANALYSIS_MODE", "detection")
    monkeypatch.setenv("AIRPORTVISION_DETECTION_MODEL", "yolo11n.pt")
    monkeypatch.setenv("AIRPORTVISION_DETECTION_IMGSZ", "640")
    monkeypatch.setenv("AIRPORTVISION_DETECTION_CONF", "0.25")
    monkeypatch.setenv("AIRPORTVISION_DETECTION_IOU", "0.45")
    monkeypatch.setenv("AIRPORTVISION_ENABLE_TILING", "false")
    monkeypatch.setenv("AIRPORTVISION_TILING_POLICY", "off")
    monkeypatch.setenv("AIRPORTVISION_TRACK_BUFFER", "30")
    monkeypatch.setenv("AIRPORTVISION_USE_CUDA", "false")
    monkeypatch.setenv("AIRPORTVISION_USE_AMP", "false")
    monkeypatch.setenv("AIRPORTVISION_FRAME_BATCH_SIZE", "1")
    monkeypatch.setenv("AIRPORTVISION_MAX_CONCURRENT_JOBS", "1")
    monkeypatch.setenv("AIRPORTVISION_ENABLE_ACTIVITY_INFERENCE", "false")
    get_settings.cache_clear()
    application = create_app()
    with TestClient(application) as test_client:
        yield test_client
    get_settings.cache_clear()


def mp4_bytes(payload_size: int = 64) -> bytes:
    header = bytes.fromhex("000000186674797069736f6d0000000069736f6d6d703432")
    return header + (b"\x00" * payload_size)
