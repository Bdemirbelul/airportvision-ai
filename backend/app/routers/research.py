"""Research baseline and detection-evaluation status.

These routes do not change the production detector and do not start training.
"""

from fastapi import APIRouter, HTTPException, Request

from app.config import Settings, get_settings
from app.research.detection.baseline import baseline_report
from app.research.detection.ontology import SOURCE_MAPPINGS, ambiguous_mappings
from app.schemas.detection_dataset import DetectionDatasetError
from app.services.detection_science import dataset_inventory, detection_readiness, split_report

router = APIRouter(prefix="/research", tags=["research"])


def _settings(request: Request) -> Settings:
    coordinator = getattr(request.app.state, "coordinator", None)
    if coordinator is not None:
        return coordinator.settings
    return get_settings()


@router.get("/baseline")
def get_baseline(request: Request) -> dict[str, object]:
    return baseline_report(_settings(request))


@router.get("/detection-evaluation")
def get_detection_evaluation(request: Request, dataset_id: str = "airport-recall-eval") -> dict[str, object]:
    report = detection_readiness(_settings(request), dataset_id)
    report["activeModel"] = "yolo11m.pt"
    report["researchBaseline"] = "yolo11m-960-v1"
    report["airportVisionNet"] = "not-trained"
    return report


@router.get("/dataset-inventory")
def get_inventory(request: Request) -> dict[str, object]:
    return dataset_inventory(_settings(request))


@router.get("/ontology")
def get_ontology() -> dict[str, object]:
    return {
        "detectionClasses": [
            "aircraft",
            "person",
            "passenger-bus",
            "car",
            "truck",
            "tug",
            "baggage-cart",
            "ground-support-vehicle",
            "emergency-vehicle",
        ],
        "backgroundIsDetectionClass": False,
        "mappings": [dict(row) for row in SOURCE_MAPPINGS],
        "ambiguous": ambiguous_mappings(),
    }


@router.get("/splits/{dataset_id}")
def get_splits(dataset_id: str, request: Request) -> dict[str, object]:
    try:
        return split_report(_settings(request), dataset_id)
    except DetectionDatasetError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc
