from uuid import uuid4

import pytest

from app.schemas.analysis import AnalysisJob, StoredAnalysis, TrackObservation
from app.schemas.pipeline import BoundingBox
from app.services.activity_classifier import commit_labels
from app.services.activity_eval import development_examples, score_labels
from app.services.activity_features import extract_motions
from tests.conftest import mp4_bytes

WIDTH = 640
HEIGHT = 480


def test_variable_timestamps_drive_speed_and_smoothing_ignores_a_spike():
    tracks = [
        _obs("1", 0, 0.0, (100, 200, 140, 260)),
        _obs("1", 1, 0.35, (132, 200, 172, 260)),
        _obs("1", 2, 0.35, (132, 200, 172, 260)),
        _obs("1", 3, 0.70, (164, 200, 204, 260)),
        _obs("1", 4, 2.70, (400, 200, 440, 260)),
    ]
    motion = extract_motions(tracks, [], frame_width=WIDTH, frame_height=HEIGHT)[0]
    first = motion.steps[0]
    assert first.dt_sec == 0.35
    assert first.pixel_speed == pytest.approx(32 / 0.35)
    assert abs(first.norm_speed - (32 / WIDTH) / 0.35) < 1e-9
    assert motion.steps[1].dt_sec is None
    assert motion.samples[1].smoothed_speed is not None
    assert motion.fragmented is True
    assert len(motion.segments) == 2


def test_a_speed_spike_is_smoothed_and_labels_do_not_flicker():
    tracks = [
        _obs("1", 0, 0.0, (10, 10, 40, 40)),
        _obs("1", 1, 1.0, (42, 10, 72, 40)),
        _obs("1", 2, 2.0, (1322, 10, 1352, 40)),
        _obs("1", 3, 3.0, (1354, 10, 1384, 40)),
    ]
    motion = extract_motions(tracks, [], frame_width=WIDTH, frame_height=HEIGHT)[0]
    assert motion.steps[1].norm_speed > motion.samples[2].smoothed_speed
    assert commit_labels(["parked", "taxiing", "parked", "parked", "parked"], 3) == [
        "unknown",
        "unknown",
        "unknown",
        "unknown",
        "parked",
    ]


def test_rules_require_several_cues_and_abstain_otherwise():
    from app.services.activity_classifier import ActivityThresholds, RuleActivityClassifier

    classifier = RuleActivityClassifier()
    stand = [_zone("stand", "STAND", 0.0, 0.2, 0.6, 0.9)]
    taxiway = [_zone("taxi", "TAXIWAY", 0.0, 0.2, 0.9, 0.9)]
    runway = [_zone("runway", "RUNWAY", 0.0, 0.2, 0.9, 0.9)]

    parked = _series("p", 11, 0.25, lambda index: (100, 200, 180, 280))
    confirmed, events = classifier.classify(extract_motions(parked, stand, frame_width=WIDTH, frame_height=HEIGHT), "job")
    assert confirmed[0].activity == "parked"
    assert confirmed[0].status == "confirmed"
    assert confirmed[0].evidence_score > 0.75
    assert confirmed[0].evidence_kind == "evidence-score"
    assert confirmed[0].ground_contact_evidence == "supporting"
    assert events[0].event_type == "PARKING_OBSERVED"
    assert events[0].counts_as_operation is False

    bare, bare_events = classifier.classify(extract_motions(parked, [], frame_width=WIDTH, frame_height=HEIGHT), "job")
    assert bare[0].activity == "unknown"
    assert "PARKING_OBSERVED" not in {item.event_type for item in bare_events}

    runway_still, _ = classifier.classify(extract_motions(parked, runway, frame_width=WIDTH, frame_height=HEIGHT), "job")
    assert runway_still[0].activity == "unknown"

    taxi = _series("t", 9, 0.25, lambda index: (40 + index * 30, 200, 100 + index * 30, 260))
    taxi_labels, taxi_events = classifier.classify(extract_motions(taxi, taxiway, frame_width=WIDTH, frame_height=HEIGHT), "job")
    assert taxi_labels[0].activity == "taxiing"
    assert taxi_labels[0].status == "confirmed"
    assert taxi_events[0].event_type == "TAXIING_OBSERVED"

    def growing(index: int) -> tuple[float, float, float, float]:
        return (80 + index * 15, 180, 120 + index * 23, 210 + index * 6)

    takeoff, takeoff_events = classifier.classify(
        extract_motions(_series("o", 9, 0.2, growing), runway, frame_width=WIDTH, frame_height=HEIGHT),
        "job",
    )
    assert takeoff[0].activity == "takeoff"
    assert takeoff_events[0].event_type == "TAKEOFF_CANDIDATE"
    assert takeoff[0].ground_contact_evidence == "insufficient"
    assert any("not a verified" in warning for warning in takeoff[0].warnings)

    def shrinking(index: int) -> tuple[float, float, float, float]:
        return (60 + index * 12, 150, 180 + index * 4, 240 - index * 5)

    landing, landing_events = classifier.classify(
        extract_motions(_series("l", 9, 0.2, shrinking), runway, frame_width=WIDTH, frame_height=HEIGHT),
        "job",
    )
    assert landing[0].activity == "landing"
    assert landing_events[0].event_type == "LANDING_CANDIDATE"
    assert landing[0].ground_contact_evidence == "insufficient"

    grown = extract_motions(_series("g", 9, 0.2, growing), [], frame_width=WIDTH, frame_height=HEIGHT)
    assert classifier.classify(grown, "job")[0][0].activity == "unknown"
    shrunk = extract_motions(_series("s", 9, 0.2, shrinking), [], frame_width=WIDTH, frame_height=HEIGHT)
    assert classifier.classify(shrunk, "job")[0][0].activity == "unknown"

    left = _series("a", 8, 0.25, lambda index: (20 + index * 40, 100, 80 + index * 40, 160))
    right = _series("b", 8, 0.25, lambda index: (20 + index * 40, 300, 80 + index * 40, 360))
    camera, _ = classifier.classify(extract_motions(left + right, taxiway, frame_width=WIDTH, frame_height=HEIGHT), "job")
    assert {item.activity for item in camera} == {"unknown"}
    assert any("camera" in warning.lower() for item in camera for warning in item.warnings)

    short, _ = classifier.classify(extract_motions(parked[:2], stand, frame_width=WIDTH, frame_height=HEIGHT), "job")
    assert short[0].activity == "unknown"
    car = [_obs("c", index, index * 0.25, (100, 200, 180, 280), class_name="car") for index in range(11)]
    assert classifier.classify(extract_motions(car, stand, frame_width=WIDTH, frame_height=HEIGHT), "job")[0][0].activity == "unknown"
    quiet = [_obs("q", index, index * 0.25, (100, 200, 180, 280), confidence=0.05) for index in range(11)]
    assert classifier.classify(extract_motions(quiet, stand, frame_width=WIDTH, frame_height=HEIGHT), "job")[0][0].activity == "unknown"

    gap = _series("gap", 6, 0.25, lambda index: (100, 200, 180, 280))
    gap += _series("gap", 6, 0.25, lambda index: (100, 200, 180, 280), start=4.0, frame=20)
    pieces, _ = classifier.classify(extract_motions(gap, stand, frame_width=WIDTH, frame_height=HEIGHT), "job", ActivityThresholds())
    assert len(pieces) == 2
    assert pieces[0].end_timestamp_sec < pieces[1].start_timestamp_sec
    assert pieces[0].track_id == pieces[1].track_id == "gap"

    empty, empty_events = classifier.classify([], "job")
    assert empty == []
    assert empty_events == []


def test_development_scores_do_not_establish_accuracy():
    scored = score_labels(development_examples(), split="development")
    assert scored["accuracy_established"] is False
    assert scored["per_class"]["parked"]["precision"] == 1
    assert scored["abstention_rate"] == 1 / 3
    rows = [
        {"predicted": "parked", "truth": "parked", "origin": "validation", "real_video": False, "independent_label": False}
        for _ in range(20)
    ]
    assert score_labels(rows, split="validation")["accuracy_established"] is False


def test_activity_api_filters_events_and_leaves_homography_closed(client, tmp_path):
    upload_id = _upload(client)
    tracks = _series("6", 11, 0.25, lambda index: (100, 200, 180, 280))
    job_id = _store_job(tmp_path, upload_id, tracks)
    saved = client.put(
        f"/api/uploads/{upload_id}/zones",
        json={
            "zones": [
                {
                    "id": "stand",
                    "name": "Stand 1",
                    "zoneType": "STAND",
                    "vertices": [{"x": 0, "y": 0.2}, {"x": 0.6, "y": 0.2}, {"x": 0.6, "y": 0.9}, {"x": 0, "y": 0.9}],
                }
            ]
        },
    )
    assert saved.status_code == 200
    body = client.get(f"/api/analysis/{job_id}/activities").json()
    assert body["source"] == "activity-classifier"
    assert body["activities"][0]["activity"] == "parked"
    assert body["activities"][0]["status"] == "confirmed"
    assert "probability" not in body["activities"][0]
    at = client.get(f"/api/analysis/{job_id}/activities", params={"at": 1.0, "trackId": "6"})
    assert at.status_code == 200
    assert len(at.json()["activities"]) == 1
    assert client.get(f"/api/analysis/{job_id}/activities", params={"at": 9}).json()["activities"] == []
    timeline = client.get(f"/api/analysis/{job_id}/activities/timeline").json()
    assert timeline["entries"][0]["startTimestampSec"] <= 1 <= timeline["entries"][0]["endTimestampSec"]
    stats = client.get(f"/api/analysis/{job_id}/activities/statistics").json()
    assert stats["abstentionRate"] == 0
    assert stats["accuracyEstablished"] is False
    assert stats["classificationMs"] >= 0
    assert "not ground speed" in stats["limitation"]
    events = client.get(f"/api/analysis/{job_id}/activity-events").json()
    assert events["events"][0]["eventType"] == "PARKING_OBSERVED"
    assert events["events"][0]["countsAsOperation"] is False
    keys = [(item["trackId"], item["eventType"], item["timestampSec"]) for item in events["events"]]
    assert len(keys) == len(set(keys))

    cleared = client.put(f"/api/uploads/{upload_id}/zones", json={"zones": []})
    assert cleared.status_code == 200
    again = client.get(f"/api/analysis/{job_id}/activities").json()
    assert again["activities"][0]["activity"] == "unknown"

    projections = client.get(f"/api/analysis/{job_id}/projections").json()
    assert projections["source"] == "homography"
    assert projections["observations"]
    assert {item["projectionStatus"] for item in projections["observations"]} == {"unavailable"}
    homography = client.get(f"/api/uploads/{upload_id}/homography").json()
    assert homography["state"] == "unconfigured"
    assert homography["overrides"] == []
    assert client.get("/api/simulation/state", params={"t": 1}).json()["source"] == "simulation"


def test_temporal_rules_output_is_archived_and_not_returned_as_scene_intelligence(client, tmp_path):
    from app.config import get_settings
    from app.schemas.activity import ActivityReport
    from app.schemas.analysis import StoredAnalysis
    from app.services.activity_jobs import activity_report

    upload_id = _upload(client)
    job_id = _store_job(tmp_path, upload_id, [])
    settings = get_settings()
    current = settings.activity_path / f"{job_id}.json"
    current.parent.mkdir(parents=True, exist_ok=True)
    current.write_text(
        '{"statistics": {"classifierVersion": "temporal-rules-1"}, "fingerprint": "old"}',
        encoding="utf-8",
    )
    stored = StoredAnalysis.model_validate_json((tmp_path / "analyses" / f"{job_id}.json").read_text(encoding="utf-8"))
    report = activity_report(settings, stored.job, stored.tracks)
    assert report.statistics.classifier_version == "scene-intelligence-1.1"
    assert report.statistics.trajectory_estimator == "theil-sen"
    assert report.statistics.activity_state == "completed"
    archive = settings.activity_path / f"{job_id}.temporal-rules-1.json"
    assert archive.is_file()
    assert "temporal-rules-1" in archive.read_text(encoding="utf-8")
    reloaded = ActivityReport.model_validate_json(current.read_text(encoding="utf-8"))
    assert reloaded.statistics.classifier_version == "scene-intelligence-1.1"
    assert reloaded.fingerprint == report.fingerprint
    assert "temporal-rules-1" not in current.read_text(encoding="utf-8")


def _zone(zone_id: str, zone_type: str, x1: float, y1: float, x2: float, y2: float):
    from app.schemas.zones import NormPoint, ZoneRecord

    return ZoneRecord(
        id=zone_id,
        name=zone_id,
        zone_type=zone_type,
        vertices=[NormPoint(x=x1, y=y1), NormPoint(x=x2, y=y1), NormPoint(x=x2, y=y2), NormPoint(x=x1, y=y2)],
    )


def _series(track_id, count, step, box_at, *, start=0.0, frame=0, **extra):
    return [_obs(track_id, frame + index, start + index * step, box_at(index), **extra) for index in range(count)]


def _obs(track_id, frame, timestamp, box, *, class_name="airplane", confidence=0.9):
    return TrackObservation(
        track_id=track_id,
        frame_index=frame,
        timestamp_sec=timestamp,
        bbox=BoundingBox(x1=box[0], y1=box[1], x2=box[2], y2=box[3]),
        confidence=confidence,
        class_name=class_name,
        source="tracker",
        status="tracked",
    )


def _upload(client) -> str:
    response = client.post("/api/uploads", files={"file": ("clip.mp4", mp4_bytes(), "video/mp4")})
    assert response.status_code == 201
    return response.json()["id"]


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
        started_at="2026-01-01T00:00:01+00:00",
        finished_at="2026-01-01T00:00:02+00:00",
        frame_width=WIDTH,
        frame_height=HEIGHT,
        fps=4,
        frames_read=11,
        processed_frames=11,
        total_frames=11,
    )
    path = tmp_path / "analyses" / f"{job.id}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(StoredAnalysis(job=job, detections=[], tracks=tracks).model_dump_json(by_alias=True), encoding="utf-8")
    return job.id
