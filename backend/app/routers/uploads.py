from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse

from app.config import Settings, get_settings
from app.routers.analysis import get_coordinator
from app.schemas.upload import UploadResponse
from app.services.uploads import UUID_RE, store_upload

router = APIRouter(prefix="/uploads", tags=["uploads"])


@router.post("", response_model=UploadResponse, status_code=201)
async def create_upload(
    request: Request,
    file: UploadFile = File(...),
    settings: Settings = Depends(get_settings),
) -> UploadResponse:
    stored = await store_upload(file, settings)
    if not settings.airportvision_auto_analyze:
        return stored
    job = get_coordinator(request).submit(stored.id, None)
    return stored.model_copy(
        update={
            "analysis_id": job.id,
            "analysis_status": job.status,
            "message": "Upload stored. Analysis was queued from the server configuration.",
        }
    )


@router.get("/{upload_id}")
def read_upload(upload_id: str, settings: Settings = Depends(get_settings)) -> FileResponse:
    if not UUID_RE.fullmatch(upload_id):
        raise HTTPException(status_code=400, detail="Upload id must be a UUID")
    path = settings.upload_path / f"{upload_id}.mp4"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Upload not found")
    return FileResponse(path, media_type="video/mp4", filename=f"{upload_id}.mp4")
