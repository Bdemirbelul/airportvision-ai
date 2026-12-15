"""Research baseline and detection-evaluation status.

These routes do not change the production detector and do not start training.
"""

import json
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import Response

from app.config import Settings, get_settings
from app.research.detection.baseline import baseline_report
from app.research.detection.ontology import SOURCE_MAPPINGS, ambiguous_mappings
from app.schemas.detection_dataset import DetectionDatasetError
from app.research.unified.readiness import experiment_readiness
from app.research.unified.review import review_crop, review_rows
from app.schemas.research_v1 import ResearchArchitecture, ResearchFixture, ResearchReadiness, research_architecture, research_fixture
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


@router.get("/unified-readiness")
def get_unified_readiness(request: Request) -> dict[str, object]:
    return experiment_readiness(_settings(request))


@router.get("/avss-review")
def get_avss_review() -> dict[str, object]:
    return review_rows()


@router.get("/avss-review/crop")
def get_avss_crop(label: str) -> Response:
    return Response(content=review_crop(label), media_type="image/png")


@router.get("/v1/architecture", response_model=ResearchArchitecture)
def get_v1_architecture() -> ResearchArchitecture:
    return research_architecture()


@router.get("/v1/readiness", response_model=ResearchReadiness)
def get_v1_readiness() -> ResearchReadiness:
    return ResearchReadiness()


@router.get("/v1/fixture", response_model=ResearchFixture)
def get_v1_fixture() -> ResearchFixture:
    return research_fixture()


@router.get("/multiclass-review")
def get_multiclass_review(offset: int = 0, limit: int = 24) -> dict[str, object]:
    from app.research.airportvisionnet.v1.class_review import quarantine_queue
    from app.research.unified import UNIFIED_RELEASE

    manifest = Path(__file__).resolve().parents[2] / "data" / "external" / "unified" / UNIFIED_RELEASE / "manifest.json"
    if not manifest.is_file():
        raise HTTPException(status_code=404, detail="The unified manifest is not on this machine.")
    return quarantine_queue(manifest, offset=max(0, offset), limit=min(100, max(1, limit)))


@router.get("/multiclass-review/image")
def get_multiclass_image(id: str) -> Response:
    from fastapi.responses import FileResponse

    from app.research.airportvisionnet.v1.class_review import train_image_path
    from app.research.unified import UNIFIED_RELEASE

    manifest = Path(__file__).resolve().parents[2] / "data" / "external" / "unified" / UNIFIED_RELEASE / "manifest.json"
    try:
        path = train_image_path(manifest, id)
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="That training image is not available.") from exc
    return FileResponse(path)


def _proposal_queues() -> list[Path]:
    root = Path(__file__).resolve().parents[3] / "docs" / "research"
    return [root / "airportvisionnet-proposal-queue.json", root / "airportvisionnet-human-reference-queue.json"]


@router.get("/proposals")
def get_proposals() -> dict[str, object]:
    from app.research.airportvisionnet.v1.open_vocab_teachers import combined_review_items

    queues = _proposal_queues()
    if not queues[0].is_file():
        return {"images": 0, "proposals": 0, "items": [], "accepted_boxes": 0}
    payload = json.loads(queues[0].read_text(encoding="utf-8"))
    human_items = []
    if queues[1].is_file():
        human_items = list(json.loads(queues[1].read_text(encoding="utf-8")).get("items") or [])
    items = []
    for item in combined_review_items(list(payload.get("items") or []), human_items):
        items.append(
            {
                "id": item.get("id"),
                "sha256": item.get("sha256"),
                "source": item.get("source"),
                "width": item.get("width"),
                "height": item.get("height"),
                "proposals": item.get("proposals", []),
            }
        )
    return {
        "images": len(items),
        "proposals": sum(len(item["proposals"]) for item in items),
        "accepted_boxes": payload.get("accepted_boxes", 0),
        "class_counts": payload.get("class_counts", {}),
        "model_status": payload.get("model_status", {}),
        "items": items,
    }


@router.get("/proposals/image")
def get_proposal_image(id: str) -> Response:
    from fastapi.responses import FileResponse

    from app.research.airportvisionnet.v1.assist import proposal_image

    sources = Path(__file__).resolve().parents[2] / "data" / "external" / "sources"
    missing: FileNotFoundError | None = None
    path = None
    for queue in _proposal_queues():
        if not queue.is_file():
            continue
        try:
            path = proposal_image(queue, id, sources)
            break
        except FileNotFoundError as exc:
            missing = exc
    if path is None:
        raise HTTPException(status_code=404, detail="That proposal image is not available.") from missing
    return FileResponse(path)


@router.post("/multiclass-review/import")
def import_multiclass_review(payload: dict[str, object]) -> dict[str, object]:
    from app.research.airportvisionnet.v1.class_review import write_successor
    from app.research.unified import UNIFIED_RELEASE

    root = Path(__file__).resolve().parents[2] / "data" / "external" / "unified"
    source = root / UNIFIED_RELEASE / "manifest.json"
    destination = root / "airport-unified-v2.0.0" / "manifest.json"
    if not source.is_file():
        raise HTTPException(status_code=404, detail="The unified manifest is not on this machine.")
    try:
        return write_successor(source, destination, payload)
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get("/splits/{dataset_id}")
def get_splits(dataset_id: str, request: Request) -> dict[str, object]:
    try:
        return split_report(_settings(request), dataset_id)
    except DetectionDatasetError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc
