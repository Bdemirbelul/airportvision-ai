from fastapi import APIRouter, HTTPException, Request

from app.schemas.scene import SceneCapabilities, SceneReport
from app.services.scene_understanding import scene_capabilities, scene_report
from app.services.zones import ZoneNotReady, associate_tracks, load_zones

router = APIRouter(tags=["scene"])


def _coordinator(request: Request):
    coordinator = getattr(request.app.state, "coordinator", None)
    if coordinator is None:
        raise HTTPException(status_code=503, detail="Analysis worker is not running")
    return coordinator


@router.get("/scene/capabilities", response_model=SceneCapabilities)
def read_scene_capabilities() -> SceneCapabilities:
    return scene_capabilities()


@router.get("/analysis/{job_id}/scene", response_model=SceneReport)
def read_scene(job_id: str, request: Request) -> SceneReport:
    coordinator = _coordinator(request)
    stored = coordinator.get(job_id)
    associations = []
    width = stored.job.frame_width or 0
    height = stored.job.frame_height or 0
    if width > 0 and height > 0:
        try:
            zones = load_zones(coordinator.settings, stored.job.upload_id)
        except HTTPException:
            zones = None
        if zones is not None and zones.zones:
            try:
                spatial = associate_tracks(
                    stored.tracks,
                    zones.zones,
                    frame_width=width,
                    frame_height=height,
                    hysteresis_hits=zones.hysteresis_hits,
                    static_motion_threshold=zones.static_motion_threshold,
                )
                associations = spatial.associations
            except ZoneNotReady:
                associations = []
    return scene_report(stored.job, stored.tracks, associations)
