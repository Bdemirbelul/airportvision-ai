import re
from datetime import datetime, timezone
from uuid import uuid4

from fastapi import HTTPException, UploadFile

from app.config import Settings
from app.schemas.upload import UploadResponse
from app.services.video_probe import probe_video

ALLOWED_TYPES = {"video/mp4", "application/mp4", "application/octet-stream", ""}
UUID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$", re.IGNORECASE)
STORED_MESSAGE = "Upload stored. Sprint 1 does not analyze this video."


def safe_filename(name: str | None) -> str:
    base = (name or "upload.mp4").replace("\\", "/").split("/")[-1]
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", base).strip("._")
    return cleaned or "upload.mp4"


async def store_upload(upload: UploadFile, settings: Settings) -> UploadResponse:
    filename = safe_filename(upload.filename)
    if not filename.lower().endswith(".mp4"):
        raise HTTPException(status_code=400, detail="Only .mp4 files are accepted")

    content_type = (upload.content_type or "").split(";")[0].strip().lower()
    if content_type not in ALLOWED_TYPES:
        raise HTTPException(status_code=400, detail="Content type must be video/mp4")

    header = await upload.read(32)
    if len(header) < 12 or header[4:8] != b"ftyp":
        raise HTTPException(status_code=400, detail="File is not a valid MP4 (missing ftyp box)")

    upload_id = str(uuid4())
    destination = settings.upload_path / f"{upload_id}.mp4"
    destination.parent.mkdir(parents=True, exist_ok=True)
    size = 0
    try:
        with destination.open("wb") as handle:
            handle.write(header)
            size += len(header)
            while True:
                chunk = await upload.read(1024 * 1024)
                if not chunk:
                    break
                size += len(chunk)
                if size > settings.max_upload_bytes:
                    raise HTTPException(status_code=413, detail="File exceeds the maximum upload size")
                handle.write(chunk)
    except Exception:
        destination.unlink(missing_ok=True)
        raise

    if size <= 0:
        destination.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="The file is empty")

    probe, warning = probe_video(destination)
    return UploadResponse(
        id=upload_id,
        filename=filename,
        size_bytes=size,
        content_type=content_type or "video/mp4",
        created_at=datetime.now(timezone.utc).isoformat(),
        message=STORED_MESSAGE,
        probe=probe,
        probe_warning=warning,
    )
