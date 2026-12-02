"""One resolved description of the automatic analysis pipeline.

Health, the pipeline contract, and the runtime endpoint all call these builders.
A field that is not used by a job is not reported as if it were.
"""

from __future__ import annotations

from pathlib import Path

from app.config import Settings, get_settings
from app.research.robust_trajectory import PRODUCTION_ESTIMATOR
from app.research.scene_parameters import DEFAULT_SCENE_PARAMETERS, SCENE_VERSION
from app.schemas.activity import BASELINE_CLASSIFIER_VERSION
from app.schemas.pipeline import (
    ActivityClassifierConfig,
    CameraCalibration,
    DetectorConfig,
    PipelineContract,
    RuntimeConfig,
    TrackerConfig,
)
from app.services.aerial_segmentation import AEROSCAPES_CLASSES, CHECKPOINT_NAME


def build_runtime(settings: Settings | None = None) -> RuntimeConfig:
    current = settings or get_settings()
    confidence = current.airportvision_detection_conf
    checkpoint = Path(current.airportvision_segmentation_model).name
    if checkpoint != CHECKPOINT_NAME:
        raise ValueError(
            "AIRPORTVISION_SEGMENTATION_MODEL must be the AirportVision-Seg v2 AeroScapes checkpoint."
        )
    parameters = DEFAULT_SCENE_PARAMETERS
    return RuntimeConfig(
        auto_analyze=current.airportvision_auto_analyze,
        auto_export=current.airportvision_auto_export,
        export_format=current.airportvision_auto_export_format,
        analysis_mode=current.airportvision_analysis_mode,
        detection_model=current.airportvision_detection_model,
        image_size=current.airportvision_detection_imgsz,
        confidence=confidence,
        iou=current.airportvision_detection_iou,
        max_det=current.airportvision_detection_max_det,
        device=current.pipeline_device(),
        class_names=current.class_name_list,
        tracker="bytetrack",
        track_buffer=current.airportvision_track_buffer,
        track_high_thresh=current.tracker_high(confidence),
        track_low_thresh=current.tracker_low(confidence),
        track_new_thresh=current.tracker_new(confidence),
        track_match_thresh=current.track_match_thresh,
        track_fuse_score=current.track_fuse_score,
        tiling_policy=current.effective_tiling,
        tiling_interval=current.airportvision_tiling_interval,
        segmentation_model=checkpoint,
        segmentation_classes=list(AEROSCAPES_CLASSES),
        segmentation_stride=current.airportvision_segmentation_stride,
        segmentation_opacity=current.airportvision_segmentation_opacity,
        activity_inference=current.airportvision_enable_activity_inference,
        activity_engine=SCENE_VERSION,
        trajectory_estimator=PRODUCTION_ESTIMATOR,
        baseline_activity_engine=BASELINE_CLASSIFIER_VERSION,
        activity_window_sec=parameters.window_sec,
        parked_threshold=parameters.parked_threshold,
        taxi_threshold=parameters.taxi_threshold,
        runway_threshold=parameters.runway_threshold,
        camera_pair_cap=parameters.max_camera_pairs,
        frame_batch_size=current.airportvision_frame_batch_size,
        use_cuda=current.airportvision_use_cuda,
        use_amp=current.airportvision_use_amp,
    )


def build_contract(settings: object | None = None) -> PipelineContract:
    current = settings if isinstance(settings, Settings) else get_settings()
    runtime = build_runtime(current)
    return PipelineContract(
        version="8.0.0",
        stages=["detect", "track", "segment", "classify_activity"],
        detector=DetectorConfig(
            model_name=runtime.detection_model,
            confidence=runtime.confidence,
            iou=runtime.iou,
            image_size=runtime.image_size,
            classes=runtime.class_names,
            device=runtime.device,
        ),
        tracker=TrackerConfig(
            algorithm="bytetrack",
            track_high_thresh=runtime.track_high_thresh,
            track_low_thresh=runtime.track_low_thresh,
            new_track_thresh=runtime.track_new_thresh,
            track_buffer=runtime.track_buffer,
            match_thresh=runtime.track_match_thresh,
            fuse_score=runtime.track_fuse_score,
        ),
        activity=ActivityClassifierConfig(
            engine=runtime.activity_engine,
            trajectory_estimator=runtime.trajectory_estimator,
            baseline_engine=runtime.baseline_activity_engine,
            window_sec=runtime.activity_window_sec,
            parked_threshold=runtime.parked_threshold,
            taxi_threshold=runtime.taxi_threshold,
            runway_threshold=runtime.runway_threshold,
        ),
        segmentation_model=runtime.segmentation_model,
        segmentation_classes=runtime.segmentation_classes,
        calibration=CameraCalibration(
            camera_id="unset",
            method="unset",
            image_width=1,
            image_height=1,
            matrix=None,
        ),
        note=(
            "Automatic upload analysis runs the resolved detector, ByteTrack, AirportVision-Seg v2, "
            "and Scene Intelligence. The scripted Harborfield simulation is a separate view and does not "
            "analyze an uploaded video. Homography projection is not an automatic stage. It runs only after "
            "a verified homography and a manual ground-contact approval. No camera calibration is active "
            "until that upload has one. AeroScapes classes are not runway, apron, terminal, or aircraft. "
            "Activity scores are evidence scores. UNKNOWN is a completed abstention, not a fabricated label. "
            "The historical rule baseline is temporal-rules-1 and is not the production engine. "
            "BoT-SORT is not executed."
        ),
    )
