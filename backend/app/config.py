import os
from functools import lru_cache
from pathlib import Path

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = BACKEND_ROOT.parent
_ENV_FILE = BACKEND_ROOT / ".env"


def to_camel(name: str) -> str:
    head, *tail = name.split("_")
    return head + "".join(part.capitalize() for part in tail)


KNOWN_AIRPORTVISION_SETTINGS = {
    "AIRPORTVISION_AUTO_ANALYZE",
    "AIRPORTVISION_AUTO_EXPORT",
    "AIRPORTVISION_ANALYSIS_MODE",
    "AIRPORTVISION_DETECTION_MODEL",
    "AIRPORTVISION_DETECTION_IMGSZ",
    "AIRPORTVISION_DETECTION_CONF",
    "AIRPORTVISION_DETECTION_IOU",
    "AIRPORTVISION_DETECTION_MAX_DET",
    "AIRPORTVISION_ENABLE_TRACKING",
    "AIRPORTVISION_TRACKER",
    "AIRPORTVISION_TRACK_BUFFER",
    "AIRPORTVISION_ENABLE_SEGMENTATION",
    "AIRPORTVISION_SEGMENTATION_MODEL",
    "AIRPORTVISION_SEGMENTATION_STRIDE",
    "AIRPORTVISION_SEGMENTATION_OPACITY",
    "AIRPORTVISION_ENABLE_TILING",
    "AIRPORTVISION_TILING_POLICY",
    "AIRPORTVISION_TILING_INTERVAL",
    "AIRPORTVISION_TILING_ROI",
    "AIRPORTVISION_TILING_CONTRAST_MAX",
    "AIRPORTVISION_PROFILE",
    "AIRPORTVISION_ENABLE_ACTIVITY_INFERENCE",
    "AIRPORTVISION_USE_CUDA",
    "AIRPORTVISION_USE_AMP",
    "AIRPORTVISION_FRAME_BATCH_SIZE",
    "AIRPORTVISION_MAX_CONCURRENT_JOBS",
    "AIRPORTVISION_AUTO_EXPORT_FORMAT",
}


def _airportvision_keys() -> set[str]:
    keys = {key for key in os.environ if key.startswith("AIRPORTVISION_")}
    if _ENV_FILE.is_file():
        for line in _ENV_FILE.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or "=" not in stripped:
                continue
            key = stripped.split("=", 1)[0].strip()
            if key.startswith("AIRPORTVISION_"):
                keys.add(key)
    return keys


def _choice(value: object, allowed: set[object]) -> bool:
    return value in allowed


def _require(ok: bool, name: str) -> None:
    if not ok:
        raise ValueError(f"{name} is not a supported value.")


class Settings(BaseSettings):
    app_name: str = "AirportVision AI"
    api_host: str = "127.0.0.1"
    api_port: int = 8000
    cors_origins: str = (
        "http://localhost:5173,http://127.0.0.1:5173,"
        "http://localhost:4173,http://127.0.0.1:4173"
    )
    upload_dir: str = "data/uploads"
    analysis_dir: str = "data/analyses"
    zones_dir: str = "data/zones"
    calibration_dir: str = "data/calibrations"
    reference_maps_dir: str = "data/reference-maps"
    activities_dir: str = "data/activities"
    datasets_dir: str = "data/datasets"
    detection_datasets_dir: str = "data/detection-datasets"
    segmentation_datasets_dir: str = "data/segmentation-datasets"
    annotations_dir: str = "data/annotations"
    evaluations_dir: str = "data/evaluations"
    imports_dir: str = "data/imports"
    exports_dir: str = "data/exports"
    models_dir: str = "data/models"
    max_upload_bytes: int = 209_715_200
    scenario_path: str = str(REPO_ROOT / "shared" / "scenario.json")
    yolo_weights: str = "yolo11n.pt"
    yolo_device: str = "auto"
    yolo_confidence: float = 0.25
    yolo_iou: float = 0.45
    yolo_image_size: int = 640
    yolo_frame_stride: int = 1
    yolo_output_stride: int = 1
    yolo_class_names: str = "airplane,aircraft,plane"
    track_high_thresh: float = 0.25
    track_low_thresh: float = 0.1
    track_new_thresh: float = 0.25
    track_buffer: int = 30
    track_match_thresh: float = 0.8
    track_fuse_score: bool = True
    airportvision_auto_analyze: bool = True
    airportvision_auto_export: bool = True
    airportvision_analysis_mode: str = "combined"
    airportvision_detection_model: str = "yolo11m.pt"
    airportvision_detection_imgsz: int = 960
    airportvision_detection_conf: float = 0.20
    airportvision_detection_iou: float = 0.50
    airportvision_detection_max_det: int = 300
    airportvision_enable_tracking: bool = True
    airportvision_tracker: str = "bytetrack"
    airportvision_track_buffer: int = 60
    airportvision_enable_segmentation: bool = True
    airportvision_segmentation_model: str = "data/models/airportvision-seg-aeroscapes-v2.pt"
    airportvision_segmentation_stride: int = 4
    airportvision_segmentation_opacity: float = 0.45
    airportvision_enable_tiling: bool = False
    airportvision_tiling_policy: str = "off"
    airportvision_tiling_interval: int = 8
    airportvision_tiling_roi: str = ""
    airportvision_tiling_contrast_max: float = 28.0
    airportvision_profile: bool = False
    airportvision_enable_activity_inference: bool = True
    airportvision_use_cuda: bool = True
    airportvision_use_amp: bool = True
    airportvision_frame_batch_size: int = 2
    airportvision_max_concurrent_jobs: int = Field(default=1, ge=1, le=2)
    airportvision_auto_export_format: str = "mp4"

    model_config = SettingsConfigDict(
        env_file=str(_ENV_FILE) if _ENV_FILE.is_file() else None,
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @model_validator(mode="after")
    def validate_pipeline(self) -> "Settings":
        unknown = sorted(_airportvision_keys() - KNOWN_AIRPORTVISION_SETTINGS)
        if unknown:
            joined = ", ".join(unknown)
            raise ValueError(f"Unknown AirportVision setting(s): {joined}. Remove them or add them to the configuration module.")
        _require(_choice(self.airportvision_analysis_mode, {"detection", "segmentation", "combined"}), "AIRPORTVISION_ANALYSIS_MODE")
        _require(_choice(self.airportvision_detection_model, {"yolo11n.pt", "yolo11s.pt", "yolo11m.pt"}), "AIRPORTVISION_DETECTION_MODEL")
        _require(_choice(self.airportvision_detection_imgsz, {640, 960}), "AIRPORTVISION_DETECTION_IMGSZ")
        _require(0.05 <= self.airportvision_detection_conf <= 0.95, "AIRPORTVISION_DETECTION_CONF")
        _require(0.1 <= self.airportvision_detection_iou <= 0.95, "AIRPORTVISION_DETECTION_IOU")
        _require(1 <= self.airportvision_detection_max_det <= 1000, "AIRPORTVISION_DETECTION_MAX_DET")
        _require(_choice(self.airportvision_tracker, {"bytetrack"}), "AIRPORTVISION_TRACKER")
        _require(1 <= self.airportvision_track_buffer <= 300, "AIRPORTVISION_TRACK_BUFFER")
        _require(1 <= self.airportvision_segmentation_stride <= 60, "AIRPORTVISION_SEGMENTATION_STRIDE")
        _require(0.05 <= self.airportvision_segmentation_opacity <= 0.9, "AIRPORTVISION_SEGMENTATION_OPACITY")
        _require(
            _choice(self.airportvision_tiling_policy, {"off", "2x2", "scheduled", "roi", "adaptive"}),
            "AIRPORTVISION_TILING_POLICY",
        )
        _require(1 <= self.airportvision_tiling_interval <= 120, "AIRPORTVISION_TILING_INTERVAL")
        _require(0 <= self.airportvision_tiling_contrast_max <= 80, "AIRPORTVISION_TILING_CONTRAST_MAX")
        from app.services.tiling import parse_rois

        parse_rois(self.airportvision_tiling_roi)
        _require(1 <= self.airportvision_frame_batch_size <= 4, "AIRPORTVISION_FRAME_BATCH_SIZE")
        _require(_choice(self.airportvision_auto_export_format, {"mp4"}), "AIRPORTVISION_AUTO_EXPORT_FORMAT")
        checkpoint_name = Path(self.airportvision_segmentation_model).name
        if checkpoint_name != "airportvision-seg-aeroscapes-v2.pt":
            raise ValueError(
                "AIRPORTVISION_SEGMENTATION_MODEL must be the AirportVision-Seg v2 AeroScapes checkpoint. "
                "That model was not trained to label runway, apron, terminal, or aircraft."
            )
        if self.airportvision_enable_tiling and self.airportvision_tiling_policy == "off":
            raise ValueError("AIRPORTVISION_ENABLE_TILING is true while AIRPORTVISION_TILING_POLICY is off.")
        if not self.airportvision_enable_tiling and self.airportvision_tiling_policy != "off":
            raise ValueError(
                "AIRPORTVISION_TILING_POLICY is set while AIRPORTVISION_ENABLE_TILING is false. "
                "Set the policy to off, or enable tiling."
            )
        if self.airportvision_analysis_mode in {"segmentation", "combined"} and not self.airportvision_enable_segmentation:
            raise ValueError(
                "AIRPORTVISION_ANALYSIS_MODE requires segmentation, but AIRPORTVISION_ENABLE_SEGMENTATION is false."
            )
        return self

    @property
    def effective_tiling(self) -> str:
        if not self.airportvision_enable_tiling:
            return "off"
        return self.airportvision_tiling_policy

    @property
    def tiling_rois(self) -> list[tuple[float, float, float, float]]:
        from app.services.tiling import parse_rois

        return parse_rois(self.airportvision_tiling_roi)

    def pipeline_device(self, override: str | None = None) -> str:
        if override:
            return override
        if self.airportvision_use_cuda:
            return "cuda"
        if self.yolo_device in {"auto", "cpu", "cuda"}:
            return self.yolo_device
        return "cpu"

    def tracker_high(self, detection_confidence: float) -> float:
        return min(self.track_high_thresh, detection_confidence)

    def tracker_low(self, detection_confidence: float) -> float:
        return min(self.track_low_thresh, detection_confidence)

    def tracker_new(self, detection_confidence: float) -> float:
        return min(self.track_new_thresh, detection_confidence)

    @property
    def cors_origin_list(self) -> list[str]:
        return [item.strip() for item in self.cors_origins.split(",") if item.strip()]

    @property
    def class_name_list(self) -> list[str]:
        return [item.strip() for item in self.yolo_class_names.split(",") if item.strip()]

    def _resolve_dir(self, value: str) -> Path:
        path = Path(value)
        if not path.is_absolute():
            path = BACKEND_ROOT / path
        return path

    @property
    def upload_path(self) -> Path:
        return self._resolve_dir(self.upload_dir)

    @property
    def analysis_path(self) -> Path:
        return self._resolve_dir(self.analysis_dir)

    @property
    def models_path(self) -> Path:
        return self._resolve_dir(self.models_dir)

    @property
    def zones_path(self) -> Path:
        return self._resolve_dir(self.zones_dir)

    @property
    def calibration_path(self) -> Path:
        return self._resolve_dir(self.calibration_dir)

    @property
    def reference_map_path(self) -> Path:
        return self._resolve_dir(self.reference_maps_dir)

    @property
    def activity_path(self) -> Path:
        return self._resolve_dir(self.activities_dir)

    @property
    def dataset_path(self) -> Path:
        return self._resolve_dir(self.datasets_dir)

    @property
    def detection_dataset_path(self) -> Path:
        return self._resolve_dir(self.detection_datasets_dir)

    @property
    def segmentation_dataset_path(self) -> Path:
        return self._resolve_dir(self.segmentation_datasets_dir)

    @property
    def annotation_path(self) -> Path:
        return self._resolve_dir(self.annotations_dir)

    @property
    def evaluation_path(self) -> Path:
        return self._resolve_dir(self.evaluations_dir)

    @property
    def import_path(self) -> Path:
        return self._resolve_dir(self.imports_dir)

    @property
    def export_path(self) -> Path:
        return self._resolve_dir(self.exports_dir)

    @property
    def import_media_path(self) -> Path:
        return self.import_path / "media"

    @property
    def scenario_file(self) -> Path:
        path = Path(self.scenario_path)
        if not path.is_absolute():
            path = (BACKEND_ROOT / path).resolve()
        return path


@lru_cache
def get_settings() -> Settings:
    return Settings()
