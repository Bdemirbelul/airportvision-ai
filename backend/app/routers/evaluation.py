"""Dataset, annotation, and evaluation routes. Labels are not predictions."""

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import PlainTextResponse

from app.config import Settings, get_settings
from app.schemas.evaluation import (
    AnnotationInput,
    AnnotationList,
    AnnotationPatch,
    AnnotationRecord,
    CameraDiagnostic,
    DatasetCreate,
    DatasetList,
    DatasetRecord,
    DatasetVideoInput,
    DatasetImport,
    DatasetSourceList,
    EvaluationCreated,
    EvaluationReport,
    EvaluationRequest,
    ExperimentComparison,
    ImportLedger,
    AnnotationQueue,
)
from app.services.datasets import (
    add_annotation,
    add_video,
    annotation_queue,
    camera_for_job,
    compare_evaluations,
    create_dataset,
    evaluation_text,
    get_dataset,
    get_evaluation,
    list_annotations,
    list_datasets,
    patch_annotation,
    run_evaluation,
)
from app.services.dataset_import import get_ledger, import_videos
from app.services.dataset_sources import list_sources

router = APIRouter(tags=["evaluation"])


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


@router.get("/dataset-sources", response_model=DatasetSourceList)
def read_dataset_sources() -> DatasetSourceList:
    return list_sources()


@router.get("/datasets", response_model=DatasetList)
def read_datasets(request: Request) -> DatasetList:
    return list_datasets(_settings(request))


@router.post("/datasets", response_model=DatasetRecord, status_code=201)
def post_dataset(body: DatasetCreate, request: Request) -> DatasetRecord:
    return create_dataset(_settings(request), body)


@router.get("/datasets/{dataset_id}", response_model=DatasetRecord)
def read_dataset(dataset_id: str, request: Request) -> DatasetRecord:
    return get_dataset(_settings(request), dataset_id)


@router.post("/datasets/{dataset_id}/imports", response_model=ImportLedger)
def post_import(dataset_id: str, body: DatasetImport, request: Request) -> ImportLedger:
    return import_videos(_settings(request), dataset_id, body)


@router.get("/datasets/{dataset_id}/imports", response_model=ImportLedger)
def read_import(dataset_id: str, request: Request) -> ImportLedger:
    return get_ledger(_settings(request), dataset_id)


@router.get("/datasets/{dataset_id}/annotation-queue", response_model=AnnotationQueue)
def read_queue(dataset_id: str, request: Request) -> AnnotationQueue:
    return annotation_queue(_settings(request), dataset_id)


@router.post("/datasets/{dataset_id}/videos", response_model=DatasetRecord)
def post_video(dataset_id: str, body: DatasetVideoInput, request: Request) -> DatasetRecord:
    return add_video(_settings(request), dataset_id, body)


@router.get("/datasets/{dataset_id}/annotations", response_model=AnnotationList)
def read_annotations(dataset_id: str, request: Request) -> AnnotationList:
    return list_annotations(_settings(request), dataset_id)


@router.post("/datasets/{dataset_id}/annotations", response_model=AnnotationRecord, status_code=201)
def post_annotation(dataset_id: str, body: AnnotationInput, request: Request) -> AnnotationRecord:
    return add_annotation(_settings(request), dataset_id, body)


@router.patch("/datasets/{dataset_id}/annotations/{annotation_id}", response_model=AnnotationRecord)
def update_annotation(dataset_id: str, annotation_id: str, body: AnnotationPatch, request: Request) -> AnnotationRecord:
    return patch_annotation(_settings(request), dataset_id, annotation_id, body)


@router.post("/datasets/{dataset_id}/evaluations", response_model=EvaluationCreated, status_code=201)
def post_evaluation(dataset_id: str, body: EvaluationRequest, request: Request) -> EvaluationCreated:
    settings = _settings(request)
    stored = _job(request, body.analysis_id)
    upload_path = settings.upload_path / f"{stored.job.upload_id}.mp4"
    report = run_evaluation(
        settings,
        dataset_id,
        body,
        stored.job,
        stored.tracks,
        real_video=upload_path.is_file(),
        detection_times=[item.timestamp_sec for item in stored.detections],
    )
    return EvaluationCreated(report=report)


@router.get("/evaluations/compare", response_model=ExperimentComparison)
def read_comparison(left: str, right: str, request: Request) -> ExperimentComparison:
    return compare_evaluations(_settings(request), left, right)


@router.get("/evaluations/{evaluation_id}", response_model=EvaluationReport)
def read_evaluation(evaluation_id: str, request: Request) -> EvaluationReport:
    return get_evaluation(_settings(request), evaluation_id)


@router.get("/evaluations/{evaluation_id}/report.json", response_model=EvaluationReport)
def read_evaluation_json(evaluation_id: str, request: Request) -> EvaluationReport:
    return get_evaluation(_settings(request), evaluation_id)


@router.get("/evaluations/{evaluation_id}/report.txt", response_class=PlainTextResponse)
def read_evaluation_text(evaluation_id: str, request: Request) -> PlainTextResponse:
    return PlainTextResponse(evaluation_text(_settings(request), evaluation_id))


@router.get("/analysis/{job_id}/camera-diagnostics", response_model=CameraDiagnostic)
def read_camera_diagnostics(job_id: str, request: Request) -> CameraDiagnostic:
    settings = _settings(request)
    stored = _job(request, job_id)
    return camera_for_job(settings, stored.job, stored.tracks)
