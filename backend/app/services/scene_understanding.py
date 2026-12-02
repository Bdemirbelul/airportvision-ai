"""Camera-space scene notes. This module does not segment the image."""

from __future__ import annotations

from app.schemas.analysis import AnalysisJob, TrackObservation
from app.schemas.scene import InventoryEntry, SceneCapabilities, SceneLink, SceneRegion, SceneReport
from app.schemas.zones import ZoneAssociation
from app.services.class_catalog import CATEGORY_ORDER, category_for_class

REGION_REASONS: tuple[tuple[str, str, str], ...] = (
    (
        "runway",
        "Runway",
        "No loaded model class identifies a runway. A RUNWAY polygon is an operator zone, not a model region.",
    ),
    (
        "taxiway",
        "Taxiway",
        "No loaded model class identifies a taxiway. A TAXIWAY polygon is an operator zone, not a model region.",
    ),
    (
        "apron",
        "Apron",
        "No loaded model class identifies an apron. An APRON polygon is an operator zone, not a model region.",
    ),
    (
        "terminal",
        "Terminal",
        "COCO does not provide a terminal class. This category is unsupported until a fine-tuned segmenter exists.",
    ),
    (
        "hangar",
        "Hangar",
        "COCO does not provide a hangar class. This category is unsupported until a fine-tuned segmenter exists.",
    ),
    (
        "aircraft-stand",
        "Aircraft stand",
        "A STAND polygon is drawn by an operator. It is not a detected stand.",
    ),
    (
        "jet-bridge",
        "Jet bridge",
        "No loaded model class identifies a jet bridge. This category is unsupported.",
    ),
    (
        "other",
        "Other / unknown",
        "Pixels outside an operator polygon stay unknown. They are not labeled by a segmentation model.",
    ),
)


def scene_capabilities() -> SceneCapabilities:
    from app.config import get_settings

    models = get_settings().models_path
    v2_checkpoint = models / "airportvision-seg-aeroscapes-v2.pt"
    v1_checkpoint = models / "airportvision-seg-aeroscapes.pt"
    checkpoint = v2_checkpoint if v2_checkpoint.is_file() else v1_checkpoint
    present = checkpoint.is_file()
    version = "v2" if present and checkpoint == v2_checkpoint else "v1"
    note = (
        "Object groups use COCO class names when the selected model contains them. "
        "Airport surfaces are not segmented. Operator polygons stay camera-space zones. "
        "segmentationImplemented stays false because no model class is a runway, apron, or terminal."
    )
    if present:
        note += (
            f" Automatic analysis writes AeroScapes masks from AirportVision-Seg {version} when that checkpoint is "
            "configured. Its classes are background, person, bike, car, drone, boat, animal, obstacle, "
            "construction, vegetation, road, and sky. Those classes are not runway, apron, terminal, aircraft, "
            "or the AVSS research ids."
        )
    return SceneCapabilities(
        object_categories=list(CATEGORY_ORDER),
        regions=[
            SceneRegion(region_id=region_id, label=label, support="unsupported", reason=reason)
            for region_id, label, reason in REGION_REASONS
        ],
        note=note,
        aerial_checkpoint=str(checkpoint) if present else None,
        aerial_classes=[
            "background",
            "person",
            "bike",
            "car",
            "drone",
            "boat",
            "animal",
            "obstacle",
            "construction",
            "vegetation",
            "road",
            "sky",
        ]
        if present
        else [],
    )


def scene_report(
    job: AnalysisJob,
    tracks: list[TrackObservation],
    associations: list[ZoneAssociation],
) -> SceneReport:
    by_track: dict[str, list[TrackObservation]] = {}
    for track in tracks:
        if track.source != "tracker":
            continue
        by_track.setdefault(track.track_id, []).append(track)
    latest_zone = _latest_zones(associations)
    inventory: list[InventoryEntry] = []
    links: list[SceneLink] = []
    for track_id in sorted(by_track, key=lambda value: (len(value), value)):
        ordered = sorted(by_track[track_id], key=lambda item: (item.timestamp_sec, item.frame_index))
        latest = ordered[-1]
        zone = latest_zone.get(track_id)
        region_id = zone.zone_id if zone and zone.zone_id else None
        region_name = zone.zone_name if zone and zone.zone_name else None
        if region_id:
            region_kind = "operator-zone"
            source = "camera-zone"
            evidence = "operator-defined"
        else:
            region_kind = "unknown"
            source = "unassigned"
            evidence = "unknown"
        inventory.append(
            InventoryEntry(
                track_id=track_id,
                class_name=latest.class_name,
                category=category_for_class(latest.class_name),
                max_confidence=max(item.confidence for item in ordered),
                first_timestamp_sec=ordered[0].timestamp_sec,
                latest_timestamp_sec=latest.timestamp_sec,
                region_id=region_id,
                region_name=region_name,
                region_source=source,
                evidence=evidence,
            )
        )
        links.append(
            SceneLink(
                track_id=track_id,
                class_name=latest.class_name,
                category=category_for_class(latest.class_name),
                frame_index=latest.frame_index,
                timestamp_sec=latest.timestamp_sec,
                bbox={
                    "x1": latest.bbox.x1,
                    "y1": latest.bbox.y1,
                    "x2": latest.bbox.x2,
                    "y2": latest.bbox.y2,
                },
                region_id=region_id,
                region_name=region_name,
                region_kind=region_kind,
                source=source,
                evidence=evidence,
                confidence=latest.confidence,
            )
        )
    return SceneReport(
        job_id=job.id,
        upload_id=job.upload_id,
        track_count=len(inventory),
        inventory=inventory,
        links=links,
        capabilities=scene_capabilities(),
        note=(
            "Track count is not a verified count of distinct physical aircraft. "
            "A new track id is not a new aircraft. Region names come from operator polygons "
            "or stay unknown. Distances are not inferred from pixels."
        ),
    )


def _latest_zones(associations: list[ZoneAssociation]) -> dict[str, ZoneAssociation]:
    latest: dict[str, ZoneAssociation] = {}
    for item in associations:
        if item.source != "camera-zone":
            continue
        current = latest.get(item.track_id)
        if current is None or item.timestamp_sec >= current.timestamp_sec:
            latest[item.track_id] = item
    return latest
