import numpy as np

from app.schemas.analysis import TrackObservation
from app.services.tracker import (
    ByteTrackAircraftTracker,
    DetectionBatch,
    empty_detections,
    parse_track_rows,
)

NAMES = {4: "airplane", 0: "person"}
ALLOWED = {"airplane"}


def batch(*boxes: tuple[float, float, float, float], conf: float = 0.9) -> DetectionBatch:
    xyxy = [[x, y, x + w, y + h] for x, y, w, h in boxes]
    return DetectionBatch(np.asarray(xyxy), np.full(len(boxes), conf), np.full(len(boxes), 4))


def update(tracker: ByteTrackAircraftTracker, detections: DetectionBatch, frame_index: int):
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    return tracker.update(detections, frame, frame_index, frame_index / 30, NAMES, ALLOWED, 640, 480)


def test_bytetrack_keeps_one_id_across_consecutive_frames_and_a_missed_frame():
    tracker = ByteTrackAircraftTracker(buffer=30)
    first = update(tracker, batch((100, 120, 48, 32)), 0)
    second = update(tracker, batch((108, 120, 48, 32)), 1)
    missed = update(tracker, empty_detections(), 2)
    resumed = update(tracker, batch((120, 122, 48, 32)), 3)
    assert [item.track_id for item in first] == ["1"]
    assert first[0].status == "new"
    assert first[0].source == "tracker"
    assert second[0].track_id == "1"
    assert second[0].status == "tracked"
    assert missed == []
    assert resumed[0].track_id == "1"
    assert [item.frame_index for item in (first[0], second[0], resumed[0])] == [0, 1, 3]


def test_bytetrack_assigns_distinct_ids_to_two_aircraft():
    tracker = ByteTrackAircraftTracker()
    both = update(tracker, batch((20, 30, 40, 24), (300, 40, 50, 28)), 0)
    later = update(tracker, batch((28, 30, 40, 24), (308, 44, 50, 28)), 1)
    assert {item.track_id for item in both} == {"1", "2"}
    assert {item.track_id for item in later} == {"1", "2"}
    assert all(item.class_name == "airplane" and item.source == "tracker" for item in both + later)


def test_bytetrack_emits_nothing_for_an_empty_frame_or_a_non_aircraft_class():
    tracker = ByteTrackAircraftTracker()
    assert update(tracker, empty_detections(), 0) == []
    assert update(tracker, batch((10, 10, 20, 20), conf=0.01), 1) == []
    rows = np.array([[10, 10, 40, 40, 3, 0.9, 0, 0]], dtype=np.float32)
    assert parse_track_rows(rows, NAMES, 0, 0, 100, 100, ALLOWED, set()) == []


def test_tracker_reset_restarts_ids_for_the_next_job():
    tracker = ByteTrackAircraftTracker()
    update(tracker, batch((100, 100, 40, 30)), 0)
    update(tracker, batch((400, 100, 40, 30)), 1)
    tracker.reset()
    restarted = update(tracker, batch((100, 100, 40, 30)), 0)
    assert restarted[0].track_id == "1"
    assert restarted[0].status == "new"


def test_track_observation_serializes_tracker_source_and_original_coordinates():
    tracker = ByteTrackAircraftTracker()
    found = update(tracker, batch((12, 18, 30, 16)), 4)
    payload = found[0].model_dump(by_alias=True)
    assert payload["source"] == "tracker"
    assert payload["trackId"] == "1"
    assert payload["frameIndex"] == 4
    assert payload["bbox"]["x1"] == 12
    restored = TrackObservation.model_validate(payload)
    assert restored.source == "tracker"
    assert restored.bbox.y1 == 18
