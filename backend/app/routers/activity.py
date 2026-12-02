"""Read activity estimates for one analysis job."""

from fastapi import APIRouter, HTTPException, Query, Request

from app.config import Settings, get_settings
from app.schemas.activity import ActivityEventList, ActivityList, ActivityStatistics, ActivityTimeline
from app.services.activity_jobs import activity_events, activity_list, activity_report, activity_timeline

router = APIRouter(tags=["activity"])


def _settings(request: Request) -> Settings:
    coordinator = getattr(request.app.state, "coordinator", None)
    if coordinator is not None:
        return coordinator.settings
    return get_settings()


def _stored(request: Request, job_id: str):
    coordinator = getattr(request.app.state, "coordinator", None)
    if coordinator is None:
        raise HTTPException(status_code=503, detail="Analysis worker is not running")
    return coordinator.get(job_id)


def _report(request: Request, job_id: str):
    stored = _stored(request, job_id)
    try:
        return activity_report(_settings(request), stored.job, stored.tracks)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Activity processing failed: {exc}") from exc


@router.get("/analysis/{job_id}/activities", response_model=ActivityList)
def read_activities(
    job_id: str,
    request: Request,
    track_id: str | None = Query(default=None, alias="trackId"),
    at: float | None = Query(default=None, ge=0),
) -> ActivityList:
    report = _report(request, job_id)
    return activity_list(report, track_id, at)


@router.get("/analysis/{job_id}/activities/timeline", response_model=ActivityTimeline)
def read_activity_timeline(
    job_id: str,
    request: Request,
    track_id: str | None = Query(default=None, alias="trackId"),
) -> ActivityTimeline:
    report = _report(request, job_id)
    return activity_timeline(report, track_id)


@router.get("/analysis/{job_id}/activities/statistics", response_model=ActivityStatistics)
def read_activity_statistics(job_id: str, request: Request) -> ActivityStatistics:
    return _report(request, job_id).statistics


@router.get("/analysis/{job_id}/activity-events", response_model=ActivityEventList)
def read_activity_events(
    job_id: str,
    request: Request,
    track_id: str | None = Query(default=None, alias="trackId"),
) -> ActivityEventList:
    report = _report(request, job_id)
    return activity_events(report, track_id)
