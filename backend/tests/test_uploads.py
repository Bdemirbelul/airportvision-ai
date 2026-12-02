import cv2
import numpy as np
import pytest

from tests.conftest import mp4_bytes


def test_rejects_non_mp4_extension(client):
    response = client.post(
        "/api/uploads",
        files={"file": ("clip.txt", mp4_bytes(), "video/mp4")},
    )
    assert response.status_code == 400
    assert "mp4" in response.json()["detail"].lower()


def test_rejects_bad_content_type(client):
    response = client.post(
        "/api/uploads",
        files={"file": ("clip.mp4", mp4_bytes(), "image/jpeg")},
    )
    assert response.status_code == 400


def test_rejects_missing_ftyp(client):
    response = client.post(
        "/api/uploads",
        files={"file": ("clip.mp4", b"this is not a video file at all", "video/mp4")},
    )
    assert response.status_code == 400
    assert "ftyp" in response.json()["detail"]


def test_accepts_mp4_and_reads_it_back(client):
    payload = mp4_bytes()
    response = client.post(
        "/api/uploads",
        files={"file": ("ramp.mp4", payload, "video/mp4")},
    )
    assert response.status_code == 201
    body = response.json()
    assert body["analyzed"] is False
    assert body["isSimulated"] is False
    assert body["filename"] == "ramp.mp4"
    assert body["sizeBytes"] == len(payload)
    assert "does not analyze" in body["message"]
    assert body["probeWarning"]

    fetched = client.get(f"/api/uploads/{body['id']}")
    assert fetched.status_code == 200
    assert fetched.content[:12] == payload[:12]


def test_accepts_octet_stream(client):
    response = client.post(
        "/api/uploads",
        files={"file": ("ramp.mp4", mp4_bytes(), "application/octet-stream")},
    )
    assert response.status_code == 201


def test_rejects_oversize(tmp_path, monkeypatch):
    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path / "uploads"))
    monkeypatch.setenv("MAX_UPLOAD_BYTES", "40")
    monkeypatch.setenv("AIRPORTVISION_AUTO_ANALYZE", "false")
    monkeypatch.setenv("AIRPORTVISION_ENABLE_TILING", "false")
    monkeypatch.setenv("AIRPORTVISION_TILING_POLICY", "off")
    monkeypatch.setenv("AIRPORTVISION_ANALYSIS_MODE", "detection")
    from app.config import get_settings
    from app.main import create_app
    from fastapi.testclient import TestClient

    get_settings.cache_clear()
    with TestClient(create_app()) as client:
        response = client.post(
            "/api/uploads",
            files={"file": ("big.mp4", mp4_bytes(80), "video/mp4")},
        )
    get_settings.cache_clear()
    assert response.status_code == 413


def test_rejects_bad_id(client):
    response = client.get("/api/uploads/../secret")
    assert response.status_code in {400, 404}


def test_missing_upload(client):
    response = client.get("/api/uploads/00000000-0000-0000-0000-000000000000")
    assert response.status_code == 404


def test_probe_generated_clip(client, tmp_path):
    path = tmp_path / "clip.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (64, 48))
    if not writer.isOpened():
        pytest.skip("OpenCV MP4 writer is unavailable")
    frame = np.zeros((48, 64, 3), dtype=np.uint8)
    for _ in range(4):
        writer.write(frame)
    writer.release()
    data = path.read_bytes()
    if len(data) < 12 or data[4:8] != b"ftyp":
        pytest.skip("OpenCV did not write an ftyp MP4")

    response = client.post("/api/uploads", files={"file": ("clip.mp4", data, "video/mp4")})
    assert response.status_code == 201
    probe = response.json()["probe"]
    assert probe is not None
    assert probe["width"] == 64
    assert probe["height"] == 48
    assert response.json()["analyzed"] is False
