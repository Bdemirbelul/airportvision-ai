import hashlib
import json

from app.services.evaluation_engine import Span, failure_records, metrics_for, threshold_snapshot
from tests.test_evaluation import _store_job, _track, _upload


def test_failure_categories_keep_detection_separate_from_activity():
    truth = Span("clip", "6", 0.0, 3.0, "parked", "label", "label-1", True, True, True, "runway")
    ambiguous = Span("clip", "6", 4.0, 5.0, "ambiguous", "label", "label-2", True, True)
    empty = Span("clip", "9", 6.0, 7.0, "taxiing", "label", "label-3", True, True, False, None)
    unlabeled_visibility = Span("clip", "8", 8.0, 9.0, "landing", "label", "label-4", True, True, None, None)
    prediction = Span("clip", "6", 0.1, 2.8, "taxiing", "confirmed")
    metrics, errors = metrics_for([prediction], [truth, ambiguous, empty, unlabeled_visibility])
    records, counts = failure_records(
        errors,
        [truth, ambiguous, empty, unlabeled_visibility],
        detection_times=[6.2],
        track_times=[("6", 0.0), ("6", 2.4)],
        zone_hits=[("6", 1.0, "apron")],
        camera_motion=True,
    )
    categories = {item.category for item in records}
    assert "incorrect-activity" in categories
    assert "missed-detection" in categories
    assert "false-positive-detection" in categories
    assert "track-fragmentation" in categories
    assert "incorrect-zone" in categories
    assert "ambiguous-ground-truth" in categories
    assert "camera-motion" in categories
    assert counts["missed-detection"] == 1
    hidden = [item.category for item in records if item.annotation_id == "label-4"]
    assert "missed-detection" not in hidden
    assert "false-positive-detection" not in hidden
    assert metrics.per_class["landing"].support == 1
    assert metrics.per_class["takeoff"].support == 0
    assert metrics.per_class["takeoff"].precision is None
    assert metrics.per_class["takeoff"].f1 is None
    assert metrics.withheld_ambiguous == 1
    assert metrics.confusion["parked"]["taxiing"] == 1


def test_sources_import_queue_and_reproducible_report(client, tmp_path, monkeypatch):
    def fail_classifier(*_args, **_kwargs):
        raise AssertionError("import must not run the classifier")

    monkeypatch.setattr("app.services.activity_jobs.activity_report", fail_classifier)
    before = threshold_snapshot()
    sources = client.get("/api/dataset-sources")
    assert sources.status_code == 200
    catalog = sources.json()
    assert catalog["importedMedia"] is False
    assert {item["id"] for item in catalog["sources"]} == {"tartanaviation", "mendeley-ga-frames", "agvs-t24"}
    assert all(item["downloaded"] is False for item in catalog["sources"])
    mendeley = next(item for item in catalog["sources"] if item["id"] == "mendeley-ga-frames")
    assert mendeley["files"][0]["byteCount"] == 5069517117
    agvs = next(item for item in catalog["sources"] if item["id"] == "agvs-t24")
    assert agvs["license"].startswith("Not stated")

    created = client.post("/api/datasets", json={"id": "bench", "name": "Bench", "split": "test"})
    assert created.status_code == 201
    media = tmp_path / "imports" / "media"
    media.mkdir(parents=True, exist_ok=True)
    payload = b"not-a-downloaded-dataset"
    (media / "clip.bin").write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()
    video = {
        "videoId": "agc-1",
        "sessionId": "session-1",
        "provenance": "File placed in the import directory by the operator. No public archive was fetched.",
        "license": "unspecified",
        "durationSec": 12,
        "frameRate": 10,
        "contentSha256": digest,
        "byteCount": len(payload),
        "mediaName": "clip.bin",
        "annotationVersion": 1,
    }
    boxes = client.post("/api/datasets/bench/imports", json={"videos": [{**video, "boxes": [{"x1": 1, "y1": 2, "x2": 3, "y2": 4}]}]})
    assert boxes.status_code == 422
    assert "Detection annotations are not activity labels" in boxes.text
    unresolved = client.post(
        "/api/datasets/bench/imports",
        json={
            "videos": [
                {
                    **video,
                    "labels": [
                        _label("parked", 0, 2),
                        _label("taxiing", 2, 4),
                    ],
                }
            ]
        },
    )
    assert unresolved.status_code == 422
    assert client.get("/api/datasets/bench").json()["videos"] == []

    reviewed = _label("taxiing", 2, 4)
    reviewed["transitionReviewed"] = True
    first = client.post("/api/datasets/bench/imports", json={"videos": [{**video, "labels": [_label("parked", 0, 2), reviewed]}]})
    assert first.status_code == 200
    body = first.json()
    assert body["predictionsWritten"] is False
    assert body["receipts"][0]["mediaStatus"] == "checksum-verified"
    manifest = body["receipts"][0]["manifestSha256"]
    assert manifest == client.get("/api/datasets/bench/imports").json()["receipts"][0]["manifestSha256"]
    repeat = client.post("/api/datasets/bench/imports", json={"videos": [video]})
    assert repeat.status_code == 409
    outside = client.post(
        "/api/datasets/bench/imports",
        json={"videos": [{**video, "videoId": "other", "sessionId": "session-path", "contentSha256": "ab" * 32, "mediaName": "../clip.bin"}]},
    )
    assert outside.status_code == 400
    mismatch = client.post(
        "/api/datasets/bench/imports",
        json={"videos": [{**video, "videoId": "other", "contentSha256": "0" * 64, "sessionId": "session-2"}]},
    )
    assert mismatch.status_code == 422
    assert threshold_snapshot() == before
    assert before["window_sec"] == 2.0

    labels = client.get("/api/datasets/bench/annotations").json()
    assert labels["includesPredictions"] is False
    assert labels["source"] == "human"
    assert labels["classDistribution"]["parked"] == 1
    assert labels["classDistribution"]["taxiing"] == 1
    assert "evidenceScore" not in json.dumps(labels)
    queue = client.get("/api/datasets/bench/annotation-queue").json()
    assert queue["predictionsIncluded"] is False
    assert queue["milestoneMet"] is False
    assert queue["statisticallyMeaningful"] is False
    assert queue["independentLabelCount"] == 2
    assert queue["items"][0]["annotationStatus"] == "partial"
    assert queue["items"][0]["labelCount"] == 2

    other = client.post("/api/datasets", json={"id": "held", "name": "Held", "split": "development"})
    assert other.status_code == 201
    leaked = client.post(
        "/api/datasets/held/imports",
        json={"videos": [{**video, "videoId": "agc-2", "contentSha256": None, "mediaName": None, "byteCount": None}]},
    )
    assert leaked.status_code == 409

    monkeypatch.undo()
    upload_id = _upload(client)
    tracks = [_track("6", index, index * 0.25, 100) for index in range(11)]
    job_id = _store_job(tmp_path, upload_id, tracks)
    client.post(
        "/api/datasets/bench/videos",
        json={
            "videoId": "clip-eval",
            "uploadId": upload_id,
            "analysisId": job_id,
            "provenance": "Stored upload opened for the baseline. No new footage was downloaded.",
            "license": "unspecified",
            "sessionId": "session-eval",
        },
    )
    client.post(
        "/api/datasets/bench/annotations",
        json={
            "videoId": "clip-eval",
            "annotatorId": "reviewer",
            "startTimestampSec": 0,
            "endTimestampSec": 2,
            "activity": "unknown",
            "license": "unspecified",
            "aircraftVisible": True,
        },
    )
    left = client.post("/api/datasets/bench/evaluations", json={"analysisId": job_id, "videoId": "clip-eval", "includeCameraDiagnostics": True})
    right = client.post("/api/datasets/bench/evaluations", json={"analysisId": job_id, "videoId": "clip-eval", "includeCameraDiagnostics": True})
    assert left.status_code == 201
    assert right.status_code == 201
    left_report = left.json()["report"]
    right_report = right.json()["report"]
    assert left_report["fingerprint"] == right_report["fingerprint"]
    assert left_report["accuracyEstablished"] is False
    assert left_report["statisticallyMeaningful"] is False
    assert left_report["combined"]["perClass"]["takeoff"]["f1"] is None
    assert left_report["classificationThresholds"]["window_sec"] == 2.0
    assert left_report["classifierVersion"] == "scene-intelligence-1.1"
    assert "missed-detection" in left_report["failureCounts"]
    text = client.get(f"/api/evaluations/{left_report['id']}/report.txt")
    assert "Accuracy established: false" in text.text
    assert "Failure counts:" in text.text
    compared = client.get("/api/evaluations/compare", params={"left": left_report["id"], "right": right_report["id"]})
    assert compared.status_code == 200
    assert compared.json()["sameFingerprint"] is True
    assert compared.json()["sameThresholds"] is True
    assert compared.json()["statisticallyMeaningful"] is False
    assert len(manifest) == 64


def _label(activity: str, start: float, end: float) -> dict:
    return {
        "annotatorId": "reviewer",
        "startTimestampSec": start,
        "endTimestampSec": end,
        "activity": activity,
        "trackId": "t1",
        "aircraftIdentity": "N123",
        "license": "unspecified",
        "notes": "Human note for this interval.",
        "source": "human",
    }
