"""Aircraft detection labels. These routes do not read or write activity intervals."""

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse, Response

from app.config import Settings, get_settings
from app.schemas.detection_dataset import (
    DetectionDatasetError,
    LabelWrite,
    ReviewWrite,
    PrelabelResult,
    StudioDatasetDetail,
    StudioDatasetList,
    StudioProgress,
    StudioSampleDetail,
    SuggestionResult,
    ValidationReport,
)
from app.services.detection_science import export_coco
from app.services.detection_studio import (
    approve_evaluation,
    list_studio_datasets,
    prelabel_recall,
    mark_needs_review,
    mark_verified_empty,
    run_studio_validation,
    sample_airplane_mask,
    sample_image_path,
    sample_semantic_mask,
    save_boxes,
    studio_dataset,
    studio_progress,
    studio_sample,
    suggest_aircraft_boxes,
)

router = APIRouter(prefix="/detection-datasets", tags=["detection-dataset"])


def _settings(request: Request) -> Settings:
    coordinator = getattr(request.app.state, "coordinator", None)
    if coordinator is not None:
        return coordinator.settings
    return get_settings()


def _call(action):
    try:
        return action()
    except DetectionDatasetError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc


@router.get("", response_model=StudioDatasetList)
def read_detection_datasets(request: Request) -> StudioDatasetList:
    return _call(lambda: list_studio_datasets(_settings(request)))


@router.get("/{dataset_id}", response_model=StudioDatasetDetail)
def read_detection_dataset(dataset_id: str, request: Request) -> StudioDatasetDetail:
    return _call(lambda: studio_dataset(_settings(request), dataset_id))


@router.get("/{dataset_id}/progress", response_model=StudioProgress)
def read_detection_progress(dataset_id: str, request: Request) -> StudioProgress:
    return _call(lambda: studio_progress(_settings(request), dataset_id))


@router.post("/{dataset_id}/validate", response_model=ValidationReport)
def post_detection_validation(dataset_id: str, request: Request) -> ValidationReport:
    return _call(lambda: run_studio_validation(_settings(request), dataset_id))


@router.get("/{dataset_id}/samples/{sample_id}", response_model=StudioSampleDetail)
def read_detection_sample(dataset_id: str, sample_id: str, request: Request) -> StudioSampleDetail:
    return _call(lambda: studio_sample(_settings(request), dataset_id, sample_id))


@router.get("/{dataset_id}/samples/{sample_id}/semantic-mask")
def read_semantic_mask(dataset_id: str, sample_id: str, request: Request) -> Response:
    payload = _call(lambda: sample_semantic_mask(_settings(request), dataset_id, sample_id))
    return Response(content=payload, media_type="image/png")


@router.get("/{dataset_id}/samples/{sample_id}/airplane-mask")
def read_airplane_mask(dataset_id: str, sample_id: str, request: Request) -> Response:
    payload = _call(lambda: sample_airplane_mask(_settings(request), dataset_id, sample_id))
    return Response(content=payload, media_type="image/png")


@router.get("/{dataset_id}/samples/{sample_id}/image")
def read_detection_image(dataset_id: str, sample_id: str, request: Request) -> FileResponse:
    path = _call(lambda: sample_image_path(_settings(request), dataset_id, sample_id))
    return FileResponse(path, media_type="image/jpeg", filename=path.name)


@router.put("/{dataset_id}/samples/{sample_id}/labels", response_model=StudioSampleDetail)
def put_detection_labels(
    dataset_id: str,
    sample_id: str,
    body: LabelWrite,
    request: Request,
) -> StudioSampleDetail:
    return _call(lambda: save_boxes(_settings(request), dataset_id, sample_id, body))


@router.post("/{dataset_id}/samples/{sample_id}/verified-empty", response_model=StudioSampleDetail)
def post_verified_empty(
    dataset_id: str,
    sample_id: str,
    request: Request,
    body: ReviewWrite | None = None,
) -> StudioSampleDetail:
    return _call(lambda: mark_verified_empty(_settings(request), dataset_id, sample_id, body or ReviewWrite()))


@router.post("/{dataset_id}/samples/{sample_id}/needs-review", response_model=StudioSampleDetail)
def post_needs_review(
    dataset_id: str,
    sample_id: str,
    request: Request,
    body: ReviewWrite | None = None,
) -> StudioSampleDetail:
    return _call(lambda: mark_needs_review(_settings(request), dataset_id, sample_id, body or ReviewWrite()))


@router.post("/{dataset_id}/samples/{sample_id}/approve", response_model=StudioSampleDetail)
def post_approve(
    dataset_id: str,
    sample_id: str,
    request: Request,
    body: ReviewWrite | None = None,
) -> StudioSampleDetail:
    return _call(lambda: approve_evaluation(_settings(request), dataset_id, sample_id, body or ReviewWrite()))


@router.post("/{dataset_id}/prelabel", response_model=PrelabelResult)
def post_prelabel(dataset_id: str, request: Request) -> PrelabelResult:
    return _call(lambda: prelabel_recall(_settings(request), dataset_id))


@router.post("/{dataset_id}/export-coco")
def post_coco(dataset_id: str, request: Request) -> dict[str, object]:
    return _call(lambda: export_coco(_settings(request), dataset_id))


@router.post("/{dataset_id}/samples/{sample_id}/suggestions", response_model=SuggestionResult)
def post_suggestions(dataset_id: str, sample_id: str, request: Request) -> SuggestionResult:
    return _call(lambda: suggest_aircraft_boxes(_settings(request), dataset_id, sample_id))
