from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import Response

from app.schemas.analysis import (
    AnalysisCatalog,
    AnalysisJob,
    AnalysisRequest,
    ContinuityReport,
    DetectionList,
    DetectionStatistics,
    TrackHistory,
    TrackList,
    TrackStatistics,
)
from app.services.aerial_segmentation import color_png, mask_directory, read_index, read_mask
from app.services.analysis_jobs import statistics_for, track_history_for, track_statistics_for, tracks_at_time
from app.services.detection_continuity import continuity_for

router = APIRouter(tags=["analysis"])


def get_coordinator(request: Request):
    coordinator = getattr(request.app.state, "coordinator", None)
    if coordinator is None:
        raise HTTPException(status_code=503, detail="Analysis worker is not running")
    return coordinator


@router.get("/analyses", response_model=AnalysisCatalog)
def list_analyses(request: Request) -> AnalysisCatalog:
    return AnalysisCatalog(jobs=get_coordinator(request).list_jobs())


@router.post("/uploads/{upload_id}/analysis", response_model=AnalysisJob, status_code=202)
def start_analysis(
    upload_id: str,
    request: Request,
    body: AnalysisRequest | None = None,
) -> AnalysisJob:
    return get_coordinator(request).submit(upload_id, body)


@router.get("/analysis/{job_id}", response_model=AnalysisJob)
def read_analysis(job_id: str, request: Request) -> AnalysisJob:
    return get_coordinator(request).get(job_id).job


@router.get("/analysis/{job_id}/detections", response_model=DetectionList)
def read_detections(job_id: str, request: Request) -> DetectionList:
    stored = get_coordinator(request).get(job_id)
    return DetectionList(
        job_id=stored.job.id,
        upload_id=stored.job.upload_id,
        status=stored.job.status,
        detections=stored.detections,
    )


@router.get("/analysis/{job_id}/statistics", response_model=DetectionStatistics)
def read_statistics(job_id: str, request: Request) -> DetectionStatistics:
    stored = get_coordinator(request).get(job_id)
    return statistics_for(stored.job, stored.detections)


@router.get("/analysis/{job_id}/continuity", response_model=ContinuityReport)
def read_continuity(job_id: str, request: Request) -> ContinuityReport:
    stored = get_coordinator(request).get(job_id)
    return continuity_for(stored.job, stored.detections, stored.tracks)


@router.get("/analysis/{job_id}/tracks/history", response_model=TrackHistory)
def read_track_history(job_id: str, request: Request) -> TrackHistory:
    stored = get_coordinator(request).get(job_id)
    return track_history_for(stored.job, stored.tracks)


@router.get("/analysis/{job_id}/tracks/statistics", response_model=TrackStatistics)
def read_track_statistics(job_id: str, request: Request) -> TrackStatistics:
    stored = get_coordinator(request).get(job_id)
    return track_statistics_for(stored.job, stored.tracks)


@router.get("/analysis/{job_id}/tracks", response_model=TrackList)
def read_tracks(job_id: str, request: Request, at: float | None = None) -> TrackList:
    stored = get_coordinator(request).get(job_id)
    return TrackList(
        job_id=stored.job.id,
        upload_id=stored.job.upload_id,
        status=stored.job.status,
        tracks=tracks_at_time(stored.job, stored.tracks, at),
    )


@router.get("/analysis/{job_id}/segmentation")
def read_segmentation(job_id: str, request: Request) -> dict[str, object]:
    coordinator = get_coordinator(request)
    stored = coordinator.get(job_id)
    if stored.job.segmentation_frames <= 0:
        raise HTTPException(status_code=404, detail="This analysis has no AeroScapes segmentation.")
    index = read_index(mask_directory(coordinator.settings.analysis_path, job_id))
    if index is None:
        raise HTTPException(status_code=404, detail="The segmentation index is missing.")
    return index


@router.get("/analysis/{job_id}/segmentation/{frame_index}")
def read_segmentation_frame(job_id: str, frame_index: int, request: Request) -> Response:
    coordinator = get_coordinator(request)
    stored = coordinator.get(job_id)
    if stored.job.segmentation_frames <= 0:
        raise HTTPException(status_code=404, detail="This analysis has no AeroScapes segmentation.")
    directory = mask_directory(coordinator.settings.analysis_path, job_id)
    try:
        labels, confidence = read_mask(directory, frame_index)
    except RuntimeError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return Response(content=color_png(labels, confidence), media_type="image/png")


@router.post("/analysis/{job_id}/cancel", response_model=AnalysisJob)
def cancel_analysis(job_id: str, request: Request) -> AnalysisJob:
    return get_coordinator(request).cancel(job_id)


@router.post("/analysis/{job_id}/retry", response_model=AnalysisJob, status_code=202)
def retry_analysis(job_id: str, request: Request) -> AnalysisJob:
    return get_coordinator(request).retry(job_id)
