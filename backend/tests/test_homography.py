"""Homography estimation stays unverified until an operator accepts the diagnostics."""

from uuid import uuid4

import cv2
import numpy as np
import pytest

from app.schemas.analysis import AnalysisJob, StoredAnalysis, TrackObservation
from app.schemas.pipeline import BoundingBox
from app.services.homography import Pair, classify_projected_point, estimate_homography
from tests.conftest import mp4_bytes

FRAME = (100, 80)
MAP = (200, 160)


def _pair(point_id: str, image: tuple[float, float], destination: tuple[float, float], role: str = "fit") -> Pair:
    return Pair(point_id, image[0], image[1], destination[0], destination[1], role)


def _corners(role_last: str = "fit") -> list[Pair]:
    image = [(0.1, 0.125), (0.9, 0.125), (0.9, 0.875), (0.1, 0.875)]
    destination = [(0.1, 0.1875), (0.9, 0.1875), (0.9, 0.9375), (0.1, 0.9375)]
    pairs = [_pair(f"p{index}", image[index], destination[index]) for index in range(4)]
    if role_last == "validation":
        pairs.append(_pair("holdout", (0.5, 0.5), (0.5, 0.5625), "validation"))
    return pairs


def _estimate(pairs: list[Pair], **overrides):
    settings = dict(
        camera_width=FRAME[0],
        camera_height=FRAME[1],
        map_width=MAP[0],
        map_height=MAP[1],
        ransac_reproj_threshold_px=3,
        max_validation_error_px=5,
        min_inlier_ratio=0.75,
        min_span=0.15,
    )
    settings.update(overrides)
    return estimate_homography(pairs, **settings)


def _normalized(matrix: list[list[float]]) -> np.ndarray:
    values = np.asarray(matrix, dtype=float)
    return values / values[2, 2]


def test_known_synthetic_homography_and_four_point_estimate():
    outcome = _estimate(_corners("validation"))
    assert outcome.state == "estimated"
    assert outcome.matrix is not None
    assert outcome.state != "verified"
    expected = np.array([[2, 0, 0], [0, 2, 10], [0, 0, 1]], dtype=float)
    assert np.allclose(_normalized(outcome.matrix), expected, atol=1e-3)
    assert outcome.diagnostics.validation_max_px is not None
    assert outcome.diagnostics.validation_max_px < 0.5
    assert outcome.diagnostics.blocks_verification == []
    assert outcome.diagnostics.independent_validation_count == 1


def test_ransac_rejects_an_outlier():
    pairs = _corners()
    pairs.append(_pair("outlier", (0.2, 0.3), (0.95, 0.95)))
    pairs.append(_pair("holdout", (0.5, 0.5), (0.5, 0.5625), "validation"))
    outcome = _estimate(pairs)
    assert outcome.state == "estimated"
    assert outcome.diagnostics.inlier_count == 4
    assert outcome.diagnostics.inlier_ratio == pytest.approx(0.8)
    outlier = next(item for item in outcome.diagnostics.residuals if item.id == "outlier")
    assert outlier.inlier is False


def test_collinear_and_degenerate_configurations_are_rejected():
    line = [_pair(f"c{index}", (0.1 + index * 0.2, 0.5), (0.1 + index * 0.2, 0.4)) for index in range(4)]
    outcome = _estimate(line)
    assert outcome.state == "insufficient_points"
    assert outcome.matrix is None
    assert "collinear" in outcome.reason
    short = _estimate(_corners()[:3])
    assert short.state == "insufficient_points"
    assert short.matrix is None


def test_invalid_coordinates_do_not_produce_a_matrix():
    pairs = _corners()
    pairs[0] = _pair("bad", (1.4, 0.2), (0.2, 0.2))
    outcome = _estimate(pairs)
    assert outcome.state == "insufficient_points"
    assert outcome.matrix is None
    assert "outside" in outcome.reason


def test_failed_matrix_estimation(monkeypatch):
    monkeypatch.setattr("app.services.homography.cv2.findHomography", lambda *args, **kwargs: (None, None))
    outcome = _estimate(_corners("validation"))
    assert outcome.state == "validation_failed"
    assert outcome.matrix is None


def test_unstable_matrix_is_not_verifiable(monkeypatch):
    def unstable(*args, **kwargs):
        return np.diag([1e9, 1e-9, 1.0]), np.ones((4, 1))

    monkeypatch.setattr("app.services.homography.cv2.findHomography", unstable)
    outcome = _estimate(_corners("validation"))
    assert outcome.state == "validation_failed"
    assert outcome.diagnostics.stable is False
    assert any("unstable" in item for item in outcome.diagnostics.blocks_verification)


def test_in_sample_error_alone_does_not_open_verification():
    outcome = _estimate(_corners())
    assert outcome.state == "estimated"
    assert outcome.diagnostics.rms_reprojection_px is not None
    assert outcome.diagnostics.rms_reprojection_px < 0.5
    assert any("validation" in item.lower() for item in outcome.diagnostics.blocks_verification)


def test_independent_validation_error_fails_the_estimate():
    pairs = _corners()
    pairs.append(_pair("holdout", (0.5, 0.5), (0.05, 0.05), "validation"))
    outcome = _estimate(pairs)
    assert outcome.state == "validation_failed"
    assert outcome.diagnostics.validation_max_px is not None
    assert outcome.diagnostics.validation_max_px > 5


def test_projection_bounds_support_and_non_finite_results():
    outcome = _estimate(_corners("validation"))
    assert outcome.matrix is not None
    support = outcome.inliers
    status, point, _reason = classify_projected_point(
        outcome.matrix, 0.5, 0.5, camera_width=100, camera_height=80, map_width=200, map_height=160, support=support
    )
    assert status == "projected"
    assert point == pytest.approx((0.5, 0.5625), abs=1e-3)
    outside, hidden, reason = classify_projected_point(
        outcome.matrix, 0.01, 0.0125, camera_width=100, camera_height=80, map_width=200, map_height=160, support=support
    )
    assert outside == "unavailable"
    assert hidden is None
    assert "support" in reason
    shift = [[1, 0, -80], [0, 1, 0], [0, 0, 1]]
    bounded, dropped, bound_reason = classify_projected_point(
        shift, 0.5, 0.5, camera_width=100, camera_height=80, map_width=200, map_height=160, support=support
    )
    assert bounded == "unavailable"
    assert dropped is None
    assert "outside the reference map" in bound_reason
    singular, missing, finite_reason = classify_projected_point(
        [[1, 0, 0], [0, 1, 0], [0, 0, 0]],
        0.5,
        0.5,
        camera_width=100,
        camera_height=80,
        map_width=200,
        map_height=160,
        support=support,
    )
    assert singular == "unavailable"
    assert missing is None
    assert "finite" in finite_reason


def test_api_verification_invalidation_eligibility_and_simulation_isolation(client, tmp_path):
    upload_id = _upload(client)
    other_id = _upload(client)
    image = np.zeros((160, 200, 3), dtype=np.uint8)
    ok, encoded = cv2.imencode(".png", image)
    assert ok
    created = client.post(
        "/api/reference-maps",
        files={"file": ("plan.png", encoded.tobytes(), "image/png")},
        data={"name": "Synthetic plan"},
    )
    assert created.status_code == 201
    plan = created.json()
    assert plan["kind"] == "uploaded"
    assert plan["surveyed"] is False
    assert plan["geographic"] is False
    assert plan["width"] == 200
    assert plan["height"] == 160
    maps = client.get("/api/reference-maps")
    assert maps.status_code == 200
    assert all(item["kind"] != "simulation" for item in maps.json()["maps"])
    assert all("harborfield" not in item["name"].lower() for item in maps.json()["maps"])
    assert any(item["id"] == "synthetic-grid" and "not the Harborfield" in item["disclaimer"] for item in maps.json()["maps"])
    saved = client.put(f"/api/uploads/{upload_id}/homography", json=_body(plan["id"]))
    assert saved.status_code == 200
    assert saved.json()["state"] == "unconfigured"
    assert saved.json()["projectionEnabled"] is False
    estimated = client.post(f"/api/uploads/{upload_id}/homography/estimate")
    assert estimated.status_code == 200
    assert estimated.json()["state"] == "estimated"
    assert estimated.json()["projectionEnabled"] is False
    assert estimated.json()["matrix"] is not None
    blocked = client.post(f"/api/uploads/{upload_id}/homography/verify", json={})
    assert blocked.status_code == 422
    verified = client.post(
        f"/api/uploads/{upload_id}/homography/verify",
        json={"acknowledgeDiagnostics": True},
    )
    assert verified.status_code == 200
    assert verified.json()["state"] == "verified"
    assert verified.json()["verifiedRevision"] == verified.json()["revision"]
    draft = client.get(f"/api/uploads/{upload_id}/calibration")
    assert draft.json()["projectionActive"] is False
    assert draft.json()["matrix"] is None
    assert draft.json()["homographyVerified"] is False
    untouched = client.get(f"/api/uploads/{other_id}/homography")
    assert untouched.json()["state"] == "unconfigured"
    job_id = _store_job(tmp_path, upload_id, [_track("6", 0, (40, 10, 60, 40)), _track("9", 0, (0, 0, 2, 1))])
    before = client.get(f"/api/analysis/{job_id}/projections")
    assert before.status_code == 200
    assert {item["projectionStatus"] for item in before.json()["observations"]} == {"unavailable"}
    assert all(item["mapPoint"] is None for item in before.json()["observations"])
    assert all("Ground contact" in item["unavailableReason"] for item in before.json()["observations"])
    assert all(item["source"] == "homography" for item in before.json()["observations"])
    status = client.get(f"/api/analysis/{job_id}/projections/status")
    assert status.json()["compatible"] is True
    assert status.json()["projectedCount"] == 0
    assert status.json()["surveyed"] is False
    approved = client.post(
        f"/api/uploads/{upload_id}/homography/eligibility",
        json={"trackId": "6", "reason": "Operator confirmed this box touches the pavement."},
    )
    assert approved.status_code == 200
    assert approved.json()["overrides"][0]["label"] == "manual-ground-contact"
    projected = client.get(f"/api/analysis/{job_id}/projections")
    rows = {item["trackId"]: item for item in projected.json()["observations"]}
    assert rows["6"]["projectionStatus"] == "projected"
    assert rows["6"]["eligibility"] == "manual-ground-contact"
    assert rows["6"]["mapPoint"]["x"] == pytest.approx(0.5, abs=1e-3)
    assert rows["6"]["mapPoint"]["y"] == pytest.approx(0.5625, abs=1e-3)
    assert rows["6"]["cameraPoint"]["x"] == pytest.approx(0.5)
    assert rows["9"]["projectionStatus"] == "unavailable"
    assert "Ground contact" in rows["9"]["unavailableReason"]
    moved = _body(plan["id"])
    moved["points"][0]["image"] = {"x": 0.16, "y": 0.2}
    changed = client.put(f"/api/uploads/{upload_id}/homography", json=moved)
    assert changed.json()["state"] == "invalidated"
    assert changed.json()["projectionEnabled"] is False
    assert changed.json()["matrix"] is None
    after = client.get(f"/api/analysis/{job_id}/projections")
    assert all(item["projectionStatus"] == "unavailable" for item in after.json()["observations"])
    assert client.get("/api/simulation/state", params={"t": 0}).json()["source"] == "simulation"
    script = b'<svg xmlns="http://www.w3.org/2000/svg" width="100" height="80"><script>alert(1)</script></svg>'
    assert client.post("/api/reference-maps", files={"file": ("bad.svg", script, "image/svg+xml")}, data={"name": "Bad"}).status_code == 422
    safe = b'<svg xmlns="http://www.w3.org/2000/svg" width="320" height="180"><rect width="320" height="180" fill="#123456"/></svg>'
    stored = client.post("/api/reference-maps", files={"file": ("safe.svg", safe, "image/svg+xml")}, data={"name": "Safe plan"})
    assert stored.status_code == 201
    assert stored.json()["width"] == 320
    assert client.delete(f"/api/reference-maps/{plan['id']}").status_code == 204
    assert client.delete("/api/reference-maps/synthetic-grid").status_code == 409
    assert client.get("/api/reference-maps/bad_id").status_code == 400


def _body(map_id: str) -> dict:
    points = []
    for pair in _corners("validation"):
        points.append(
            {
                "id": pair.id,
                "role": pair.role,
                "image": {"x": pair.image_x, "y": pair.image_y},
                "map": {"x": pair.map_x, "y": pair.map_y},
            }
        )
    return {"referenceMapId": map_id, "cameraWidth": 100, "cameraHeight": 80, "points": points}


def _upload(client) -> str:
    response = client.post("/api/uploads", files={"file": ("clip.mp4", mp4_bytes(), "video/mp4")})
    assert response.status_code == 201
    return response.json()["id"]


def _track(track_id: str, frame: int, box: tuple[float, float, float, float]) -> TrackObservation:
    return TrackObservation(
        track_id=track_id,
        frame_index=frame,
        timestamp_sec=frame / 10,
        bbox=BoundingBox(x1=box[0], y1=box[1], x2=box[2], y2=box[3]),
        confidence=0.9,
        class_name="airplane",
        source="tracker",
        status="tracked",
    )


def _store_job(tmp_path, upload_id: str, tracks: list[TrackObservation]) -> str:
    job = AnalysisJob(
        id=str(uuid4()),
        upload_id=upload_id,
        status="completed",
        progress=1,
        requested_device="cpu",
        weights="yolo11n.pt",
        confidence=0.25,
        image_size=640,
        frame_stride=1,
        output_stride=1,
        created_at="2026-01-01T00:00:00+00:00",
        frame_width=100,
        frame_height=80,
        fps=10,
        frames_read=10,
        processed_frames=10,
        total_frames=10,
    )
    path = tmp_path / "analyses" / f"{job.id}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(StoredAnalysis(job=job, detections=[], tracks=tracks).model_dump_json(by_alias=True), encoding="utf-8")
    return job.id
