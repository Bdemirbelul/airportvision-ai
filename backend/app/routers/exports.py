from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse

from app.schemas.export import ExportJob, ExportRequest
from app.services.export_jobs import ExportCoordinator

router = APIRouter(tags=["export"])


def get_exports(request: Request) -> ExportCoordinator:
    coordinator = getattr(request.app.state, "exports", None)
    if coordinator is None:
        raise HTTPException(status_code=503, detail="Export worker is not running")
    return coordinator


@router.post("/analysis/{job_id}/export", response_model=ExportJob, status_code=202)
def start_export(job_id: str, request: Request, body: ExportRequest | None = None) -> ExportJob:
    mode = body.mode if body is not None else "tracks"
    include_zones = bool(body.include_zones) if body is not None else False
    opacity = body.opacity if body is not None else 0.45
    return get_exports(request).submit(job_id, mode, include_zones, opacity)


@router.get("/exports/{export_id}", response_model=ExportJob)
def read_export(export_id: str, request: Request) -> ExportJob:
    return get_exports(request).get(export_id)


@router.get("/exports/{export_id}/file")
def download_export(export_id: str, request: Request) -> FileResponse:
    path, filename = get_exports(request).file(export_id)
    return FileResponse(path, media_type="video/mp4", filename=filename)
