"""Persist camera zones and associate ByteTrack anchors with them.

Overlapping polygons use a fixed order: explicit priority, then zone type
(RUNWAY, TAXIWAY, STAND, APRON, OTHER), then the smaller area, then the zone id.
Hidden zones are ignored. A point outside every polygon has no zone.
"""

from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from fastapi import HTTPException
from pydantic import ValidationError

from app.config import Settings
from app.schemas.analysis import AnalysisJob, TrackObservation
from app.schemas.zones import (
    LIMITATION,
    TYPE_PRIORITY,
    CalibrationDraft,
    CalibrationInput,
    CalibrationStatus,
    CorrespondencePoint,
    OccupancyReport,
    OccupancyTimeline,
    ZoneAssociation,
    ZoneAssociationList,
    ZoneConfiguration,
    ZoneConfigurationInput,
    ZoneInput,
    ZoneOccupancy,
    ZonePatch,
    ZoneRecord,
    ZoneTimelineEntry,
    ZoneTransition,
    ZoneTransitionList,
)
from app.schemas.zones import NormPoint
from app.services.geometry import point_in_polygon, points_collinear, polygon_area, validate_polygon
from app.services.uploads import UUID_RE

ZONE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


class ZoneNotReady(Exception):
    """The job cannot be associated yet."""


@dataclass
class SpatialResult:
    associations: list[ZoneAssociation]
    transitions: list[ZoneTransition]
    intervals: list[ZoneTimelineEntry]


def require_upload_id(upload_id: str) -> None:
    if not UUID_RE.fullmatch(upload_id):
        raise HTTPException(status_code=400, detail="Upload id must be a UUID")


def _bounded_path(root: Path, upload_id: str) -> Path:
    require_upload_id(upload_id)
    base = root.resolve()
    path = (base / f"{upload_id}.json").resolve()
    if path.parent != base:
        raise HTTPException(status_code=400, detail="Invalid configuration path")
    return path


def _require_upload_file(settings: Settings, upload_id: str) -> None:
    from app.services.analysis_jobs import upload_video_path

    upload_video_path(settings, upload_id)


def _write_model(path: Path, payload: ZoneConfiguration | CalibrationDraft) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(payload.model_dump_json(by_alias=True), encoding="utf-8")
    temporary.replace(path)


def _read_model(path: Path, model: type[ZoneConfiguration] | type[CalibrationDraft], label: str):
    try:
        return model.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, ValidationError) as exc:
        raise HTTPException(status_code=422, detail=f"{label} file is unreadable") from exc


def _new_id(existing: set[str]) -> str:
    while True:
        candidate = str(uuid4())
        if candidate not in existing:
            return candidate


def _accept_id(raw: str | None, existing: set[str]) -> str:
    if raw is None or not raw.strip():
        return _new_id(existing)
    zone_id = raw.strip()
    if not ZONE_ID_RE.fullmatch(zone_id):
        raise HTTPException(status_code=422, detail="Zone id must use letters, numbers, '_' or '-'.")
    if zone_id in existing:
        raise HTTPException(status_code=422, detail=f"Zone id {zone_id} is already used.")
    return zone_id


def _checked_zone(body: ZoneInput, zone_id: str) -> ZoneRecord:
    errors = validate_polygon(body.vertices)
    if errors:
        raise HTTPException(status_code=422, detail=" ".join(errors))
    name = body.name.strip()
    if not name:
        raise HTTPException(status_code=422, detail="Zone name is required.")
    return ZoneRecord(
        id=zone_id,
        name=name,
        zone_type=body.zone_type,
        vertices=body.vertices,
        visible=body.visible,
        priority=body.priority,
    )


def load_zones(settings: Settings, upload_id: str) -> ZoneConfiguration:
    _require_upload_file(settings, upload_id)
    path = _bounded_path(settings.zones_path, upload_id)
    if not path.is_file():
        return ZoneConfiguration(upload_id=upload_id)
    stored = _read_model(path, ZoneConfiguration, "Zone configuration")
    if stored.upload_id != upload_id:
        raise HTTPException(status_code=422, detail="Zone configuration file is unreadable")
    return stored


def save_zones(settings: Settings, upload_id: str, body: ZoneConfigurationInput) -> ZoneConfiguration:
    _require_upload_file(settings, upload_id)
    existing: set[str] = set()
    zones: list[ZoneRecord] = []
    for item in body.zones:
        zone_id = _accept_id(item.id, existing)
        existing.add(zone_id)
        zones.append(_checked_zone(item, zone_id))
    from app.services.analysis_jobs import now_iso

    stored = ZoneConfiguration(
        upload_id=upload_id,
        zones=zones,
        hysteresis_hits=body.hysteresis_hits,
        static_motion_threshold=body.static_motion_threshold,
        updated_at=now_iso(),
    )
    _write_model(_bounded_path(settings.zones_path, upload_id), stored)
    return stored


def create_zone(settings: Settings, upload_id: str, body: ZoneInput) -> ZoneConfiguration:
    current = load_zones(settings, upload_id)
    zone_id = _accept_id(body.id, {zone.id for zone in current.zones})
    current.zones.append(_checked_zone(body, zone_id))
    return _store_existing(settings, current)


def update_zone(settings: Settings, upload_id: str, zone_id: str, body: ZonePatch) -> ZoneConfiguration:
    current = load_zones(settings, upload_id)
    for index, zone in enumerate(current.zones):
        if zone.id != zone_id:
            continue
        vertices = body.vertices if body.vertices is not None else zone.vertices
        errors = validate_polygon(vertices)
        if errors:
            raise HTTPException(status_code=422, detail=" ".join(errors))
        name = zone.name if body.name is None else body.name.strip()
        if not name:
            raise HTTPException(status_code=422, detail="Zone name is required.")
        current.zones[index] = ZoneRecord(
            id=zone.id,
            name=name,
            zone_type=body.zone_type or zone.zone_type,
            vertices=vertices,
            visible=zone.visible if body.visible is None else body.visible,
            priority=zone.priority if "priority" not in body.model_fields_set else body.priority,
        )
        return _store_existing(settings, current)
    raise HTTPException(status_code=404, detail="Zone not found")


def delete_zone(settings: Settings, upload_id: str, zone_id: str) -> ZoneConfiguration:
    current = load_zones(settings, upload_id)
    kept = [zone for zone in current.zones if zone.id != zone_id]
    if len(kept) == len(current.zones):
        raise HTTPException(status_code=404, detail="Zone not found")
    current.zones = kept
    return _store_existing(settings, current)


def _store_existing(settings: Settings, current: ZoneConfiguration) -> ZoneConfiguration:
    from app.services.analysis_jobs import now_iso

    current.updated_at = now_iso()
    _write_model(_bounded_path(settings.zones_path, current.upload_id), current)
    return current


def _calibration_status(points: list[CorrespondencePoint]) -> tuple[CalibrationStatus, str]:
    if not points:
        return "unset", "No correspondence points stored. Schematic projection is off."
    if len(points) < 4:
        return "insufficient", "A homography needs at least 4 correspondence points. Projection is off."
    images = [point.image for point in points]
    for index, point in enumerate(images):
        for other in images[index + 1 :]:
            if abs(point.x - other.x) <= 1e-6 and abs(point.y - other.y) <= 1e-6:
                return "invalid", "Two image points are the same. Projection is off."
    if points_collinear(images):
        return "invalid", "The image points are collinear. Projection is off."
    return "ready_for_estimation", "Enough points are stored. Homography is not estimated or applied in this sprint."


def load_calibration(settings: Settings, upload_id: str) -> CalibrationDraft:
    _require_upload_file(settings, upload_id)
    path = _bounded_path(settings.calibration_path, upload_id)
    if not path.is_file():
        return CalibrationDraft(
            upload_id=upload_id,
            camera_id=f"upload:{upload_id}",
            status="unset",
            status_reason="No correspondence points stored. Schematic projection is off.",
            point_count=0,
            points=[],
        )
    stored = _read_model(path, CalibrationDraft, "Calibration")
    if stored.upload_id != upload_id or stored.projection_active or stored.matrix is not None:
        raise HTTPException(status_code=422, detail="Calibration file is unreadable")
    return stored


def save_calibration(settings: Settings, upload_id: str, body: CalibrationInput) -> CalibrationDraft:
    _require_upload_file(settings, upload_id)
    existing: set[str] = set()
    points: list[CorrespondencePoint] = []
    for item in body.points:
        point_id = _accept_id(item.id, existing)
        existing.add(point_id)
        points.append(CorrespondencePoint(id=point_id, image=item.image, schematic=item.schematic))
    status, reason = _calibration_status(points)
    from app.services.analysis_jobs import now_iso

    camera_id = (body.camera_id or "").strip() or f"upload:{upload_id}"
    stored = CalibrationDraft(
        upload_id=upload_id,
        camera_id=camera_id,
        status=status,
        status_reason=reason,
        point_count=len(points),
        points=points,
        updated_at=now_iso(),
    )
    _write_model(_bounded_path(settings.calibration_path, upload_id), stored)
    return stored


def zone_sort_key(zone: ZoneRecord) -> tuple[float, float, str]:
    priority = zone.priority if zone.priority is not None else TYPE_PRIORITY[zone.zone_type]
    return (-float(priority), polygon_area(zone.vertices), zone.id)


def choose_zone(point: NormPoint, zones: list[ZoneRecord]) -> ZoneRecord | None:
    hits = [zone for zone in zones if zone.visible and point_in_polygon(point, zone.vertices)]
    if not hits:
        return None
    hits.sort(key=zone_sort_key)
    return hits[0]


def _anchor(track: TrackObservation, width: int, height: int) -> NormPoint:
    # Values may fall outside [0, 1] when the box crosses the frame. Those anchors
    # are outside every stored polygon. model_construct skips the unit-interval check.
    return NormPoint.model_construct(
        x=((track.bbox.x1 + track.bbox.x2) / 2) / width,
        y=track.bbox.y2 / height,
    )


def _motion(anchors: list[NormPoint], threshold: float) -> str:
    if len(anchors) < 2:
        return "unknown"
    origin = anchors[0]
    span = max(math.hypot(point.x - origin.x, point.y - origin.y) for point in anchors)
    return "static" if span < threshold else "moving"


def _names(zones: list[ZoneRecord]) -> dict[str, ZoneRecord]:
    return {zone.id: zone for zone in zones}


def associate_tracks(
    tracks: list[TrackObservation],
    zones: list[ZoneRecord],
    *,
    frame_width: int,
    frame_height: int,
    hysteresis_hits: int,
    static_motion_threshold: float,
) -> SpatialResult:
    if frame_width <= 0 or frame_height <= 0:
        raise ZoneNotReady("Frame size is not known for this job.")
    hits = max(1, hysteresis_hits)
    grouped: dict[str, list[TrackObservation]] = defaultdict(list)
    for track in tracks:
        if track.source != "tracker":
            continue
        grouped[track.track_id].append(track)
    catalog = _names(zones)
    associations: list[ZoneAssociation] = []
    transitions: list[ZoneTransition] = []
    intervals: list[ZoneTimelineEntry] = []
    for track_id in sorted(grouped):
        ordered = sorted(grouped[track_id], key=lambda item: (item.frame_index, item.timestamp_sec))
        anchors = [_anchor(item, frame_width, frame_height) for item in ordered]
        motion = _motion(anchors, static_motion_threshold)
        raw_ids: list[str | None] = []
        for anchor in anchors:
            chosen = choose_zone(anchor, zones)
            raw_ids.append(chosen.id if chosen else None)
        committed = _commit(raw_ids, hits)
        _append_track(
            track_id,
            ordered,
            anchors,
            raw_ids,
            committed,
            motion,
            catalog,
            associations,
            transitions,
            intervals,
        )
    associations.sort(key=lambda item: (item.frame_index, item.track_id))
    return SpatialResult(associations=associations, transitions=transitions, intervals=intervals)


def _commit(raw_ids: list[str | None], hits: int) -> list[str | None]:
    committed: str | None = None
    pending: str | None = None
    count = 0
    result: list[str | None] = []
    for raw in raw_ids:
        if raw == committed:
            pending = None
            count = 0
        else:
            if raw == pending:
                count += 1
            else:
                pending = raw
                count = 1
            if count >= hits:
                committed = pending
                pending = None
                count = 0
        result.append(committed)
    return result


def _append_track(
    track_id: str,
    ordered: list[TrackObservation],
    anchors: list[NormPoint],
    raw_ids: list[str | None],
    committed: list[str | None],
    motion: str,
    catalog: dict[str, ZoneRecord],
    associations: list[ZoneAssociation],
    transitions: list[ZoneTransition],
    intervals: list[ZoneTimelineEntry],
) -> None:
    previous: str | None = None
    seen = False
    open_zone: str | None = None
    open_start = 0.0
    open_end = 0.0
    open_count = 0
    for index, track in enumerate(ordered):
        zone_id = committed[index]
        changed = zone_id != previous if seen else zone_id is not None
        if changed:
            transitions.append(
                ZoneTransition(
                    track_id=track_id,
                    from_zone_id=previous if seen else None,
                    to_zone_id=zone_id,
                    from_zone_name=_zone_name(catalog, previous if seen else None),
                    to_zone_name=_zone_name(catalog, zone_id),
                    frame_index=track.frame_index,
                    timestamp_sec=track.timestamp_sec,
                )
            )
        if zone_id != open_zone:
            _close_interval(intervals, track_id, open_zone, open_start, open_end, open_count, motion, catalog)
            open_zone = zone_id
            open_start = track.timestamp_sec
            open_count = 0
        open_end = track.timestamp_sec
        open_count += 1
        zone = catalog.get(zone_id) if zone_id else None
        associations.append(
            ZoneAssociation(
                track_id=track_id,
                frame_index=track.frame_index,
                timestamp_sec=track.timestamp_sec,
                anchor_x=anchors[index].x,
                anchor_y=anchors[index].y,
                raw_zone_id=raw_ids[index],
                zone_id=zone.id if zone else None,
                zone_name=zone.name if zone else None,
                zone_type=zone.zone_type if zone else None,
                transition=changed,
                motion=motion,  # type: ignore[arg-type]
            )
        )
        previous = zone_id
        seen = True
    _close_interval(intervals, track_id, open_zone, open_start, open_end, open_count, motion, catalog)


def _zone_name(catalog: dict[str, ZoneRecord], zone_id: str | None) -> str | None:
    if zone_id is None:
        return None
    zone = catalog.get(zone_id)
    return zone.name if zone else None


def _close_interval(
    intervals: list[ZoneTimelineEntry],
    track_id: str,
    zone_id: str | None,
    start: float,
    end: float,
    count: int,
    motion: str,
    catalog: dict[str, ZoneRecord],
) -> None:
    if zone_id is None or count <= 0:
        return
    zone = catalog.get(zone_id)
    if zone is None:
        return
    intervals.append(
        ZoneTimelineEntry(
            zone_id=zone.id,
            zone_name=zone.name,
            zone_type=zone.zone_type,
            track_id=track_id,
            motion=motion,  # type: ignore[arg-type]
            start_sec=start,
            end_sec=end,
            observation_count=count,
            counts_as_aircraft=motion == "moving",
        )
    )


def observed_times(job: AnalysisJob) -> list[tuple[int, float]]:
    if not job.fps or job.fps <= 0 or job.frames_read <= 0:
        return []
    if job.status == "queued":
        return []
    stride = max(1, job.frame_stride)
    output = max(1, job.output_stride)
    times: list[tuple[int, float]] = []
    for index in range(job.frames_read):
        if index % stride == 0 and index % output == 0:
            times.append((index, index / job.fps))
    return times


def occupancy_at(job: AnalysisJob, zones: list[ZoneRecord], result: SpatialResult, at: float) -> OccupancyReport:
    visible = [zone for zone in zones if zone.visible]
    times = observed_times(job)
    tolerance = _tolerance(job)
    covered_frame: tuple[int, float] | None = None
    if times and tolerance is not None:
        covered_frame = min(times, key=lambda item: abs(item[1] - at))
        if abs(covered_frame[1] - at) > tolerance:
            covered_frame = None
    buffer = max(1, job.track_buffer) * max(1, job.frame_stride)
    entries = _occupancy_rows(visible, result, covered_frame, buffer)
    return OccupancyReport(
        job_id=job.id,
        upload_id=job.upload_id,
        status=job.status,
        at_sec=at,
        covered=covered_frame is not None,
        zones=entries,
        limitation=LIMITATION,
    )


def _tolerance(job: AnalysisJob) -> float | None:
    if not job.fps or job.fps <= 0:
        return None
    return max(job.frame_stride, job.output_stride) / job.fps


def _in_tracking_gap(result: SpatialResult, zone_id: str, frame_index: int, buffer: int) -> bool:
    frames_by_track: dict[str, list[int]] = {}
    for item in result.associations:
        if item.zone_id == zone_id and item.motion == "moving":
            frames_by_track.setdefault(item.track_id, []).append(item.frame_index)
    for frames in frames_by_track.values():
        previous = max((frame for frame in frames if frame < frame_index), default=None)
        following = min((frame for frame in frames if frame > frame_index), default=None)
        if previous is None or following is None:
            continue
        if frame_index - previous <= buffer and following - frame_index <= buffer:
            return True
    return False


def _occupancy_rows(
    zones: list[ZoneRecord],
    result: SpatialResult,
    covered_frame: tuple[int, float] | None,
    buffer: int,
) -> list[ZoneOccupancy]:
    rows: list[ZoneOccupancy] = []
    for zone in zones:
        committed = [item for item in result.associations if item.zone_id == zone.id]
        first = min((item.timestamp_sec for item in committed), default=None)
        last = max((item.timestamp_sec for item in committed), default=None)
        if covered_frame is None:
            rows.append(_row(zone, "unknown", [], [], first, last, "no-coverage", "This time was not inferred, so the zone is not marked clear."))
            continue
        here = [item for item in result.associations if item.frame_index == covered_frame[0] and item.zone_id == zone.id]
        moving = sorted({item.track_id for item in here if item.motion == "moving"})
        uncertain = sorted({item.track_id for item in here if item.motion != "moving"})
        if moving:
            rows.append(
                _row(
                    zone,
                    "occupied",
                    moving,
                    uncertain,
                    first,
                    last,
                    "moving-track",
                    "A moving track anchor is inside this polygon.",
                )
            )
        elif any(item.motion == "static" for item in here):
            rows.append(
                _row(
                    zone,
                    "unknown",
                    [],
                    uncertain,
                    first,
                    last,
                    "static-track",
                    "Only a low-motion track is inside. That is not treated as an aircraft.",
                )
            )
        elif uncertain:
            rows.append(
                _row(
                    zone,
                    "unknown",
                    [],
                    uncertain,
                    first,
                    last,
                    "single-observation",
                    "One observation is not enough to call this track an aircraft.",
                )
            )
        elif _in_tracking_gap(result, zone.id, covered_frame[0], buffer):
            rows.append(
                _row(
                    zone,
                    "unknown",
                    [],
                    [],
                    first,
                    last,
                    "tracking-gap",
                    "A detection is missing between observations of the same track. The zone is not marked clear.",
                )
            )
        elif not any(item.frame_index == covered_frame[0] for item in result.associations):
            rows.append(
                _row(
                    zone,
                    "unknown",
                    [],
                    [],
                    first,
                    last,
                    "no-track",
                    "This inferred frame has no tracker output, so the zone is not marked clear.",
                )
            )
        else:
            rows.append(
                _row(
                    zone,
                    "clear",
                    [],
                    [],
                    first,
                    last,
                    "no-track",
                    "Tracker output on this frame has no anchor inside the polygon.",
                )
            )
    return rows


def _row(
    zone: ZoneRecord,
    status: str,
    occupying: list[str],
    uncertain: list[str],
    first: float | None,
    last: float | None,
    evidence: str,
    note: str,
) -> ZoneOccupancy:
    return ZoneOccupancy(
        zone_id=zone.id,
        zone_name=zone.name,
        zone_type=zone.zone_type,
        status=status,  # type: ignore[arg-type]
        occupying_track_ids=occupying,
        uncertain_track_ids=uncertain,
        first_entry_sec=first,
        last_observed_sec=last,
        evidence=evidence,  # type: ignore[arg-type]
        note=note,
    )


def association_list(job: AnalysisJob, config: ZoneConfiguration, result: SpatialResult) -> ZoneAssociationList:
    return ZoneAssociationList(
        job_id=job.id,
        upload_id=job.upload_id,
        status=job.status,
        hysteresis_hits=config.hysteresis_hits,
        static_motion_threshold=config.static_motion_threshold,
        associations=result.associations,
    )


def transition_list(job: AnalysisJob, result: SpatialResult) -> ZoneTransitionList:
    return ZoneTransitionList(
        job_id=job.id,
        upload_id=job.upload_id,
        status=job.status,
        transitions=result.transitions,
    )


def timeline_for(job: AnalysisJob, result: SpatialResult) -> OccupancyTimeline:
    return OccupancyTimeline(
        job_id=job.id,
        upload_id=job.upload_id,
        status=job.status,
        entries=result.intervals,
        limitation=LIMITATION,
    )


def spatial_for_job(settings: Settings, job: AnalysisJob, tracks: list[TrackObservation]) -> tuple[ZoneConfiguration, SpatialResult]:
    config = load_zones(settings, job.upload_id)
    try:
        result = associate_tracks(
            tracks,
            config.zones,
            frame_width=job.frame_width or 0,
            frame_height=job.frame_height or 0,
            hysteresis_hits=config.hysteresis_hits,
            static_motion_threshold=config.static_motion_threshold,
        )
    except ZoneNotReady as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return config, result
