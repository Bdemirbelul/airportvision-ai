"""Reference maps, calibration verification, and gated projection."""

from fastapi import APIRouter, File, Form, HTTPException, Query, Request, Response

from app.config import Settings, get_settings
from app.schemas.homography import (
    EligibilityInput,
    HomographyInput,
    HomographySession,
    InvalidateInput,
    ProjectedTrackList,
    ProjectionStatusReport,
    ReferenceMap,
    ReferenceMapList,
    VerifyInput,
)
from app.services.homography import (
    add_override,
    delete_override,
    estimate_session,
    invalidate_session,
    load_session,
    project_tracks,
    projection_status,
    save_session,
    verify_session,
)
from app.services.reference_maps import delete_map, get_map, list_maps, map_image, store_map

router = APIRouter(tags=["homography"])


def _settings(request: Request) -> Settings:
    coordinator = getattr(request.app.state, "coordinator", None)
    if coordinator is not None:
        return coordinator.settings
    return get_settings()


def _job(request: Request, job_id: str):
    coordinator = getattr(request.app.state, "coordinator", None)
    if coordinator is None:
        raise HTTPException(status_code=503, detail="Analysis worker is not running")
    return coordinator.get(job_id)


@router.get("/reference-maps", response_model=ReferenceMapList)
def read_maps(request: Request) -> ReferenceMapList:
    return list_maps(_settings(request))


@router.post("/reference-maps", response_model=ReferenceMap, status_code=201)
async def create_map(
    request: Request,
    file: bytes = File(),
    name: str = Form(),
    meters_per_pixel: float | None = Form(default=None),
) -> ReferenceMap:
    return store_map(_settings(request), name, file, meters_per_pixel)


@router.get("/reference-maps/{map_id}", response_model=ReferenceMap)
def read_map(map_id: str, request: Request) -> ReferenceMap:
    return get_map(_settings(request), map_id)


@router.get("/reference-maps/{map_id}/image")
def read_map_image(map_id: str, request: Request) -> Response:
    payload, media_type = map_image(_settings(request), map_id)
    return Response(
        content=payload,
        media_type=media_type,
        headers={
            "X-Content-Type-Options": "nosniff",
            "Content-Security-Policy": "default-src 'none'; sandbox",
            "Cache-Control": "no-store",
        },
    )


@router.delete("/reference-maps/{map_id}", status_code=204)
def remove_map(map_id: str, request: Request) -> Response:
    delete_map(_settings(request), map_id)
    return Response(status_code=204)


@router.get("/uploads/{upload_id}/homography", response_model=HomographySession)
def read_homography(upload_id: str, request: Request) -> HomographySession:
    return load_session(_settings(request), upload_id)


@router.put("/uploads/{upload_id}/homography", response_model=HomographySession)
def replace_homography(upload_id: str, body: HomographyInput, request: Request) -> HomographySession:
    return save_session(_settings(request), upload_id, body)


@router.post("/uploads/{upload_id}/homography/estimate", response_model=HomographySession)
def estimate_homography_route(upload_id: str, request: Request) -> HomographySession:
    return estimate_session(_settings(request), upload_id)


@router.get("/uploads/{upload_id}/homography/diagnostics", response_model=HomographySession)
def read_diagnostics(upload_id: str, request: Request) -> HomographySession:
    return load_session(_settings(request), upload_id)


@router.post("/uploads/{upload_id}/homography/verify", response_model=HomographySession)
def verify_homography(upload_id: str, body: VerifyInput, request: Request) -> HomographySession:
    return verify_session(_settings(request), upload_id)


@router.post("/uploads/{upload_id}/homography/invalidate", response_model=HomographySession)
def invalidate_homography(upload_id: str, body: InvalidateInput, request: Request) -> HomographySession:
    return invalidate_session(_settings(request), upload_id, body)


@router.post("/uploads/{upload_id}/homography/eligibility", response_model=HomographySession)
def create_eligibility(upload_id: str, body: EligibilityInput, request: Request) -> HomographySession:
    return add_override(_settings(request), upload_id, body)


@router.delete("/uploads/{upload_id}/homography/eligibility/{override_id}", response_model=HomographySession)
def remove_eligibility(upload_id: str, override_id: str, request: Request) -> HomographySession:
    return delete_override(_settings(request), upload_id, override_id)


@router.get("/analysis/{job_id}/projections", response_model=ProjectedTrackList)
def read_projections(
    job_id: str,
    request: Request,
    at: float | None = Query(default=None, ge=0),
) -> ProjectedTrackList:
    stored = _job(request, job_id)
    listed = project_tracks(_settings(request), stored.job, stored.tracks)
    if at is None:
        return listed
    fps = stored.job.fps or 0
    stride = max(stored.job.frame_stride, stored.job.output_stride)
    tolerance = stride / fps if fps > 0 else 0.5
    kept = [item for item in listed.observations if abs(item.timestamp_sec - at) <= tolerance]
    return listed.model_copy(update={"observations": kept})


@router.get("/analysis/{job_id}/projections/status", response_model=ProjectionStatusReport)
def read_projection_status(job_id: str, request: Request) -> ProjectionStatusReport:
    stored = _job(request, job_id)
    return projection_status(_settings(request), stored.job, stored.tracks)
