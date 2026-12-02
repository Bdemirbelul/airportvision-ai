from fastapi import APIRouter, Depends, HTTPException, Query, Request

from app.config import Settings, get_settings
from app.schemas.zones import (
    CalibrationDraft,
    CalibrationInput,
    OccupancyReport,
    OccupancyTimeline,
    ZoneAssociationList,
    ZoneConfiguration,
    ZoneConfigurationInput,
    ZoneInput,
    ZonePatch,
    ZoneTransitionList,
)
from app.services.zones import (
    association_list,
    create_zone,
    delete_zone,
    load_calibration,
    load_zones,
    occupancy_at,
    save_calibration,
    save_zones,
    spatial_for_job,
    timeline_for,
    transition_list,
    update_zone,
)

router = APIRouter(tags=["zones"])


def get_coordinator(request: Request):
    coordinator = getattr(request.app.state, "coordinator", None)
    if coordinator is None:
        raise HTTPException(status_code=503, detail="Analysis worker is not running")
    return coordinator


@router.get("/uploads/{upload_id}/zones", response_model=ZoneConfiguration)
def read_zones(upload_id: str, settings: Settings = Depends(get_settings)) -> ZoneConfiguration:
    return load_zones(settings, upload_id)


@router.put("/uploads/{upload_id}/zones", response_model=ZoneConfiguration)
def replace_zones(
    upload_id: str,
    body: ZoneConfigurationInput,
    settings: Settings = Depends(get_settings),
) -> ZoneConfiguration:
    return save_zones(settings, upload_id, body)


@router.post("/uploads/{upload_id}/zones", response_model=ZoneConfiguration, status_code=201)
def add_zone(
    upload_id: str,
    body: ZoneInput,
    settings: Settings = Depends(get_settings),
) -> ZoneConfiguration:
    return create_zone(settings, upload_id, body)


@router.patch("/uploads/{upload_id}/zones/{zone_id}", response_model=ZoneConfiguration)
def patch_zone(
    upload_id: str,
    zone_id: str,
    body: ZonePatch,
    settings: Settings = Depends(get_settings),
) -> ZoneConfiguration:
    return update_zone(settings, upload_id, zone_id, body)


@router.delete("/uploads/{upload_id}/zones/{zone_id}", response_model=ZoneConfiguration)
def remove_zone(
    upload_id: str,
    zone_id: str,
    settings: Settings = Depends(get_settings),
) -> ZoneConfiguration:
    return delete_zone(settings, upload_id, zone_id)


@router.get("/uploads/{upload_id}/calibration", response_model=CalibrationDraft)
def read_calibration(upload_id: str, settings: Settings = Depends(get_settings)) -> CalibrationDraft:
    return load_calibration(settings, upload_id)


@router.put("/uploads/{upload_id}/calibration", response_model=CalibrationDraft)
def replace_calibration(
    upload_id: str,
    body: CalibrationInput,
    settings: Settings = Depends(get_settings),
) -> CalibrationDraft:
    return save_calibration(settings, upload_id, body)


@router.get("/analysis/{job_id}/zones/associations", response_model=ZoneAssociationList)
def read_associations(job_id: str, request: Request) -> ZoneAssociationList:
    stored = get_coordinator(request).get(job_id)
    config, result = spatial_for_job(_settings(request), stored.job, stored.tracks)
    return association_list(stored.job, config, result)


def _settings(request: Request) -> Settings:
    return get_coordinator(request).settings


@router.get("/analysis/{job_id}/zones/transitions", response_model=ZoneTransitionList)
def read_transitions(job_id: str, request: Request) -> ZoneTransitionList:
    stored = get_coordinator(request).get(job_id)
    _config, result = spatial_for_job(_settings(request), stored.job, stored.tracks)
    return transition_list(stored.job, result)


@router.get("/analysis/{job_id}/zones/occupancy", response_model=OccupancyReport)
def read_occupancy(
    job_id: str,
    request: Request,
    at: float = Query(default=0, ge=0),
) -> OccupancyReport:
    stored = get_coordinator(request).get(job_id)
    config, result = spatial_for_job(_settings(request), stored.job, stored.tracks)
    return occupancy_at(stored.job, config.zones, result, at)


@router.get("/analysis/{job_id}/zones/occupancy/timeline", response_model=OccupancyTimeline)
def read_timeline(job_id: str, request: Request) -> OccupancyTimeline:
    stored = get_coordinator(request).get(job_id)
    _config, result = spatial_for_job(_settings(request), stored.job, stored.tracks)
    return timeline_for(stored.job, result)
