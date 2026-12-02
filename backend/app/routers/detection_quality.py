"""Operator aircraft boxes for a few frames. Scoring waits until every frame is reviewed."""

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import Field

from app.config import Settings
from app.schemas.common import ApiModel
from app.schemas.detection_quality import QualityBox, QualityFrameUpdate, QualityManifest, QualityScore
from app.services.detection_quality import (
    build_recall_dataset,
    create_manifest,
    frame_image,
    get_manifest,
    recommended_tiling,
    score_manifest,
    update_frame,
    validation_readiness,
)

router = APIRouter(prefix="/detection-quality", tags=["detection-quality"])


class ManifestCreate(ApiModel):
    upload_id: str


class ScoreRequest(ApiModel):
    frames: dict[str, list[QualityBox]] = Field(default_factory=dict)


def _settings(request: Request) -> Settings:
    coordinator = getattr(request.app.state, "coordinator", None)
    if coordinator is not None:
        return coordinator.settings
    from app.config import get_settings

    return get_settings()


@router.post("/recall-dataset", status_code=201)
def post_recall_dataset(body: ManifestCreate, request: Request) -> dict[str, object]:
    settings = _settings(request)
    dataset_id = build_recall_dataset(settings, body.upload_id)
    return {
        "datasetId": dataset_id,
        "readiness": validation_readiness(settings),
        "recommendation": recommended_tiling(settings),
    }


@router.get("/recommendation")
def read_recommendation(request: Request) -> dict[str, object]:
    settings = _settings(request)
    return {"readiness": validation_readiness(settings), "recommendation": recommended_tiling(settings)}


@router.post("", response_model=QualityManifest, status_code=201)
def post_manifest(body: ManifestCreate, request: Request) -> QualityManifest:
    return create_manifest(_settings(request), body.upload_id)


@router.get("/{manifest_id}", response_model=QualityManifest)
def read_manifest(manifest_id: str, request: Request) -> QualityManifest:
    return get_manifest(_settings(request), manifest_id)


@router.get("/{manifest_id}/frames/{frame_index}")
def read_frame(manifest_id: str, frame_index: int, request: Request) -> FileResponse:
    path = frame_image(_settings(request), manifest_id, frame_index)
    return FileResponse(path, media_type="image/jpeg")


@router.patch("/{manifest_id}/frames/{frame_index}", response_model=QualityManifest)
def patch_frame(manifest_id: str, frame_index: int, body: QualityFrameUpdate, request: Request) -> QualityManifest:
    return update_frame(_settings(request), manifest_id, frame_index, body)


@router.post("/{manifest_id}/score", response_model=QualityScore)
def post_score(manifest_id: str, body: ScoreRequest, request: Request) -> QualityScore:
    manifest = get_manifest(_settings(request), manifest_id)
    try:
        predictions = {int(key): value for key, value in body.frames.items()}
    except ValueError as exc:
        raise HTTPException(status_code=422, detail="Frame keys must be integers.") from exc
    return score_manifest(manifest, predictions)
