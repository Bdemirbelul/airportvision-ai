from uuid import uuid4

from app.schemas.analysis import AnalysisJob, StoredAnalysis, TrackObservation
from app.schemas.pipeline import BoundingBox
from app.schemas.zones import NormPoint, ZoneInput, ZoneRecord
from app.services.geometry import point_in_polygon, validate_polygon
from app.services.zones import associate_tracks, choose_zone, occupancy_at
from tests.conftest import mp4_bytes

SQUARE = [
    {"x": 0.1, "y": 0.1},
    {"x": 0.9, "y": 0.1},
    {"x": 0.9, "y": 0.9},
    {"x": 0.1, "y": 0.9},
]


def _point(x: float, y: float) -> NormPoint:
    return NormPoint(x=x, y=y)


def _zone(zone_id: str, zone_type: str, vertices: list[tuple[float, float]], **extra) -> ZoneRecord:
    name = extra.pop("name", zone_id)
    return ZoneRecord(
        id=zone_id,
        name=name,
        zone_type=zone_type,
        vertices=[_point(x, y) for x, y in vertices],
        **extra,
    )


def _track(track_id: str, frame: int, box: tuple[float, float, float, float], timestamp: float | None = None) -> TrackObservation:
    return TrackObservation(
        track_id=track_id,
        frame_index=frame,
        timestamp_sec=frame / 10 if timestamp is None else timestamp,
        bbox=BoundingBox(x1=box[0], y1=box[1], x2=box[2], y2=box[3]),
        confidence=0.9,
        class_name="airplane",
        source="tracker",
        status="tracked",
    )


def _job(upload_id: str, **extra) -> AnalysisJob:
    payload = dict(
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
        frame_width=640,
        frame_height=480,
        fps=10,
        frames_read=10,
        processed_frames=10,
        total_frames=10,
    )
    payload.update(extra)
    return AnalysisJob(**payload)


def _square_record() -> ZoneRecord:
    return _zone("runway", "RUNWAY", [(0.1, 0.1), (0.9, 0.1), (0.9, 0.9), (0.1, 0.9)], name="Runway 09")


def test_containment_boundary_and_validation():
    vertices = [_point(x, y) for x, y in [(0.1, 0.1), (0.9, 0.1), (0.9, 0.9), (0.1, 0.9)]]
    assert point_in_polygon(_point(0.5, 0.5), vertices)
    assert point_in_polygon(_point(0.5, 0.1), vertices)
    assert not point_in_polygon(_point(0.5, 0.05), vertices)
    assert validate_polygon(vertices) == []
    bowtie = [_point(x, y) for x, y in [(0, 0), (1, 1), (0, 1), (1, 0)]]
    assert any("crosses itself" in error for error in validate_polygon(bowtie))
    flat = [_point(x, y) for x, y in [(0.1, 0.2), (0.8, 0.2), (0.4, 0.2)]]
    assert any("too small" in error for error in validate_polygon(flat))


def test_overlap_priority_and_normalized_anchor():
    runway = _square_record()
    taxiway = _zone("taxi", "TAXIWAY", [(0, 0.4), (1, 0.4), (1, 1), (0, 1)])
    chosen = choose_zone(_point(0.5, 0.5), [taxiway, runway])
    assert chosen is not None and chosen.id == "runway"
    small = _zone("pad", "OTHER", [(0.4, 0.4), (0.6, 0.4), (0.6, 0.6), (0.4, 0.6)], priority=100)
    assert choose_zone(_point(0.5, 0.5), [runway, small]).id == "pad"
    hidden = runway.model_copy(update={"visible": False})
    assert choose_zone(_point(0.5, 0.5), [hidden, taxiway]).id == "taxi"
    tracks = [_track("6", 0, (280, 100, 360, 240))]
    result = associate_tracks(tracks, [runway], frame_width=640, frame_height=480, hysteresis_hits=1, static_motion_threshold=0.02)
    assert result.associations[0].anchor_x == 0.5
    assert result.associations[0].anchor_y == 0.5
    wide = associate_tracks(
        [_track("6", 0, (40, 10, 60, 50))],
        [runway],
        frame_width=100,
        frame_height=100,
        hysteresis_hits=1,
        static_motion_threshold=0.02,
    )
    assert wide.associations[0].anchor_x == 0.5
    assert wide.associations[0].anchor_y == 0.5
    assert wide.associations[0].zone_id == "runway"


def test_hysteresis_entry_exit_and_track_identity():
    runway = _square_record()
    inside = (280, 100, 360, 240)
    outside = (280, 0, 360, 20)
    tracks = [
        _track("1", 0, inside, 0.0),
        _track("1", 1, inside, 0.1),
        _track("1", 2, inside, 0.2),
        _track("1", 3, outside, 0.3),
        _track("1", 4, outside, 0.4),
        _track("1", 5, outside, 0.5),
        _track("9", 2, inside, 0.2),
        _track("9", 3, inside, 0.3),
        _track("9", 4, inside, 0.4),
    ]
    result = associate_tracks(tracks, [runway], frame_width=640, frame_height=480, hysteresis_hits=3, static_motion_threshold=0.02)
    track_one = [item for item in result.associations if item.track_id == "1"]
    assert [item.zone_id for item in track_one] == [None, None, "runway", "runway", "runway", None]
    assert [item.timestamp_sec for item in result.transitions if item.track_id == "1"] == [0.2, 0.5]
    assert result.transitions[0].from_zone_id is None
    assert result.transitions[0].to_zone_id == "runway"
    assert result.transitions[1].to_zone_id is None
    track_nine = [item.zone_id for item in result.associations if item.track_id == "9"]
    assert track_nine == [None, None, "runway"]
    assert {item.track_id for item in result.intervals} == {"1", "9"}


def test_occupancy_clear_unknown_and_static_track():
    runway = _square_record()
    upload_id = str(uuid4())
    moving = associate_tracks(
        [_track("6", 0, (280, 100, 360, 240)), _track("6", 1, (280, 200, 360, 400))],
        [runway],
        frame_width=640,
        frame_height=480,
        hysteresis_hits=1,
        static_motion_threshold=0.02,
    )
    job = _job(upload_id)
    occupied = occupancy_at(job, [runway], moving, 0)
    assert occupied.covered is True
    assert occupied.zones[0].status == "occupied"
    assert occupied.zones[0].occupying_track_ids == ["6"]
    assert occupied.source == "camera-zone"
    static = associate_tracks(
        [_track("15", 0, (280, 100, 360, 240)), _track("15", 1, (281, 100, 361, 241))],
        [runway],
        frame_width=640,
        frame_height=480,
        hysteresis_hits=1,
        static_motion_threshold=0.02,
    )
    assert occupancy_at(job, [runway], static, 0).zones[0].status == "unknown"
    assert occupancy_at(job, [runway], static, 0).zones[0].evidence == "static-track"
    empty = associate_tracks([], [runway], frame_width=640, frame_height=480, hysteresis_hits=1, static_motion_threshold=0.02)
    assert occupancy_at(job, [runway], empty, 0).zones[0].status == "unknown"
    gapped = associate_tracks(
        [_track("6", 0, (280, 100, 360, 240)), _track("6", 2, (200, 180, 280, 360))],
        [runway],
        frame_width=640,
        frame_height=480,
        hysteresis_hits=1,
        static_motion_threshold=0.02,
    )
    assert occupancy_at(job, [runway], gapped, 0.1).zones[0].status == "unknown"
    assert occupancy_at(job, [runway], gapped, 0.1).zones[0].evidence == "tracking-gap"
    assert occupancy_at(job, [runway], empty, 50).zones[0].status == "unknown"
    assert occupancy_at(job, [runway], empty, 50).covered is False
    cancelled = _job(upload_id, status="cancelled", frames_read=0, processed_frames=0)
    assert occupancy_at(cancelled, [runway], empty, 0).zones[0].status == "unknown"
    outside = associate_tracks(
        [_track("4", 0, (10, 0, 30, 20)), _track("4", 1, (400, 0, 500, 20))],
        [runway],
        frame_width=640,
        frame_height=480,
        hysteresis_hits=1,
        static_motion_threshold=0.02,
    )
    assert all(item.zone_id is None for item in outside.associations)
    assert occupancy_at(job, [runway], outside, 0).zones[0].status == "clear"


def _upload(client) -> str:
    response = client.post("/api/uploads", files={"file": ("clip.mp4", mp4_bytes(), "video/mp4")})
    assert response.status_code == 201
    return response.json()["id"]


def _store_job(tmp_path, upload_id: str, tracks: list[TrackObservation], **extra) -> str:
    job = _job(upload_id, **extra)
    path = tmp_path / "analyses" / f"{job.id}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(StoredAnalysis(job=job, detections=[], tracks=tracks).model_dump_json(by_alias=True), encoding="utf-8")
    return job.id


def test_zone_api_persists_and_rejects_bad_geometry(client, tmp_path):
    upload_id = _upload(client)
    saved = client.put(
        f"/api/uploads/{upload_id}/zones",
        json={
            "hysteresisHits": 1,
            "staticMotionThreshold": 0.02,
            "zones": [{"id": "runway", "name": "Runway 09", "zoneType": "RUNWAY", "vertices": SQUARE}],
        },
    )
    assert saved.status_code == 200
    assert saved.json()["source"] == "camera-zone"
    again = client.get(f"/api/uploads/{upload_id}/zones")
    assert again.json()["zones"][0]["name"] == "Runway 09"
    on_disk = (tmp_path / "zones" / f"{upload_id}.json").read_text(encoding="utf-8")
    assert "Runway 09" in on_disk
    crossed = client.post(
        f"/api/uploads/{upload_id}/zones",
        json={
            "name": "Bad",
            "zoneType": "TAXIWAY",
            "vertices": [{"x": 0, "y": 0}, {"x": 1, "y": 1}, {"x": 0, "y": 1}, {"x": 1, "y": 0}],
        },
    )
    assert crossed.status_code == 422
    (tmp_path / "zones" / f"{upload_id}.json").write_text("{", encoding="utf-8")
    assert client.get(f"/api/uploads/{upload_id}/zones").status_code == 422
    state = client.get("/api/simulation/state", params={"t": 0})
    assert state.status_code == 200
    assert state.json()["source"] == "simulation"


def test_analysis_zone_endpoints_and_calibration_stay_per_upload(client, tmp_path):
    upload_id = _upload(client)
    other_id = _upload(client)
    client.put(
        f"/api/uploads/{upload_id}/zones",
        json={"hysteresisHits": 1, "zones": [{"id": "runway", "name": "Runway 09", "zoneType": "RUNWAY", "vertices": SQUARE}]},
    )
    job_id = _store_job(
        tmp_path,
        upload_id,
        [_track("6", 0, (280, 100, 360, 240)), _track("6", 1, (280, 200, 360, 400))],
    )
    associations = client.get(f"/api/analysis/{job_id}/zones/associations")
    assert associations.status_code == 200
    body = associations.json()
    assert body["associations"][0]["zoneId"] == "runway"
    assert body["associations"][0]["source"] == "camera-zone"
    assert body["associations"][0]["anchorX"] == 0.5
    transitions = client.get(f"/api/analysis/{job_id}/zones/transitions")
    assert transitions.json()["transitions"][0]["toZoneName"] == "Runway 09"
    occupancy = client.get(f"/api/analysis/{job_id}/zones/occupancy", params={"at": 0})
    assert occupancy.json()["zones"][0]["status"] == "occupied"
    timeline = client.get(f"/api/analysis/{job_id}/zones/occupancy/timeline")
    assert timeline.json()["entries"][0]["trackId"] == "6"
    assert timeline.json()["entries"][0]["countsAsAircraft"] is True
    renamed = client.patch(f"/api/uploads/{upload_id}/zones/runway", json={"name": "Runway 27"})
    assert renamed.status_code == 200
    assert client.get(f"/api/analysis/{job_id}/zones/associations").json()["associations"][0]["zoneName"] == "Runway 27"
    removed = client.delete(f"/api/uploads/{upload_id}/zones/runway")
    assert removed.json()["zones"] == []
    assert client.get(f"/api/analysis/{job_id}/zones/associations").json()["associations"][0]["zoneId"] is None
    points = [
        {"image": {"x": 0.1, "y": 0.1}, "schematic": {"x": 0.0, "y": 0.2}},
        {"image": {"x": 0.9, "y": 0.1}, "schematic": {"x": 1.0, "y": 0.2}},
        {"image": {"x": 0.9, "y": 0.8}, "schematic": {"x": 1.0, "y": 0.8}},
        {"image": {"x": 0.1, "y": 0.8}, "schematic": {"x": 0.0, "y": 0.8}},
    ]
    draft = client.put(f"/api/uploads/{upload_id}/calibration", json={"points": points})
    assert draft.status_code == 200
    calibration = draft.json()
    assert calibration["status"] == "ready_for_estimation"
    assert calibration["projectionActive"] is False
    assert calibration["homographyVerified"] is False
    assert calibration["matrix"] is None
    short = client.put(f"/api/uploads/{upload_id}/calibration", json={"points": points[:2]})
    assert short.json()["status"] == "insufficient"
    collinear = [
        {"image": {"x": 0.1, "y": 0.2}, "schematic": {"x": 0.1, "y": 0.2}},
        {"image": {"x": 0.3, "y": 0.2}, "schematic": {"x": 0.3, "y": 0.2}},
        {"image": {"x": 0.5, "y": 0.2}, "schematic": {"x": 0.5, "y": 0.2}},
        {"image": {"x": 0.7, "y": 0.2}, "schematic": {"x": 0.7, "y": 0.2}},
    ]
    assert client.put(f"/api/uploads/{upload_id}/calibration", json={"points": collinear}).json()["status"] == "invalid"
    other = client.get(f"/api/uploads/{other_id}/calibration")
    assert other.json()["status"] == "unset"
    assert other.json()["pointCount"] == 0
    assert "not executed" in client.get("/api/pipeline/contract").json()["note"]


def test_zone_input_round_trip_model():
    zone = ZoneInput(name="Apron A", zone_type="APRON", vertices=[NormPoint(x=0, y=0), NormPoint(x=1, y=0), NormPoint(x=0, y=1)])
    assert zone.zone_type == "APRON"
