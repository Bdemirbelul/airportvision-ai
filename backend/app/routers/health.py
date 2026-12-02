from datetime import datetime, timezone

from fastapi import APIRouter, Depends

from app import __version__
from app.config import Settings, get_settings
from app.schemas.upload import HealthResponse
from app.services.runtime_report import build_runtime

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
def health(settings: Settings = Depends(get_settings)) -> HealthResponse:
    runtime = build_runtime(settings)
    return HealthResponse(
        status="ok",
        service="airportvision-api",
        version=__version__,
        mode="analysis",
        pipeline_implemented=True,
        simulation_available=True,
        detector_implemented=True,
        tracker_implemented=True,
        zones_implemented=True,
        max_upload_bytes=settings.max_upload_bytes,
        time=datetime.now(timezone.utc).isoformat(),
        runtime=runtime,
    )
