from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app import __version__
from app.config import get_settings
from app.routers import (
    activity,
    analysis,
    detection,
    detection_quality,
    evaluation,
    exports,
    health,
    homography,
    pipeline,
    research,
    scene,
    simulation,
    uploads,
    zones,
)
from app.services.analysis_jobs import AnalysisCoordinator
from app.services.export_jobs import ExportCoordinator
from app.services.reference_maps import ensure_synthetic_map
from app.services.scenario_loader import load_scenario


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    settings.upload_path.mkdir(parents=True, exist_ok=True)
    settings.analysis_path.mkdir(parents=True, exist_ok=True)
    settings.models_path.mkdir(parents=True, exist_ok=True)
    settings.zones_path.mkdir(parents=True, exist_ok=True)
    settings.calibration_path.mkdir(parents=True, exist_ok=True)
    settings.reference_map_path.mkdir(parents=True, exist_ok=True)
    settings.activity_path.mkdir(parents=True, exist_ok=True)
    settings.dataset_path.mkdir(parents=True, exist_ok=True)
    settings.detection_dataset_path.mkdir(parents=True, exist_ok=True)
    settings.annotation_path.mkdir(parents=True, exist_ok=True)
    settings.evaluation_path.mkdir(parents=True, exist_ok=True)
    settings.import_path.mkdir(parents=True, exist_ok=True)
    settings.import_media_path.mkdir(parents=True, exist_ok=True)
    settings.export_path.mkdir(parents=True, exist_ok=True)
    ensure_synthetic_map(settings)
    load_scenario(str(settings.scenario_file))
    coordinator = AnalysisCoordinator(settings)
    exports_worker = ExportCoordinator(settings, coordinator)
    coordinator.attach_exports(exports_worker)
    coordinator.start()
    exports_worker.start()
    coordinator.resume_exports()
    app.state.coordinator = coordinator
    app.state.exports = exports_worker
    yield
    exports_worker.stop()
    coordinator.stop()


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title=settings.app_name,
        version=__version__,
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(health.router, prefix="/api")
    app.include_router(uploads.router, prefix="/api")
    app.include_router(analysis.router, prefix="/api")
    app.include_router(exports.router, prefix="/api")
    app.include_router(scene.router, prefix="/api")
    app.include_router(simulation.router, prefix="/api")
    app.include_router(pipeline.router, prefix="/api")
    app.include_router(zones.router, prefix="/api")
    app.include_router(homography.router, prefix="/api")
    app.include_router(activity.router, prefix="/api")
    app.include_router(evaluation.router, prefix="/api")
    app.include_router(detection.router, prefix="/api")
    app.include_router(detection_quality.router, prefix="/api")
    app.include_router(research.router, prefix="/api")

    @app.get("/")
    def root() -> dict[str, str | bool]:
        return {
            "service": "airportvision-api",
            "mode": "analysis",
            "simulationAvailable": True,
            "health": "/api/health",
            "docs": "/docs",
        }

    return app


app = create_app()
