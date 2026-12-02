def test_pipeline_contract_matches_the_resolved_runtime(client):
    response = client.get("/api/pipeline/contract")
    assert response.status_code == 200
    body = response.json()
    runtime = client.get("/api/pipeline/runtime").json()
    assert body["implemented"] is True
    assert body["simulationAvailable"] is True
    assert body["detector"]["family"] == "ultralytics_yolo"
    assert body["detector"]["modelName"] == runtime["detectionModel"]
    assert body["detector"]["imageSize"] == runtime["imageSize"]
    assert body["detector"]["confidence"] == runtime["confidence"]
    assert body["tracker"]["algorithm"] == "bytetrack"
    assert body["tracker"]["trackBuffer"] == runtime["trackBuffer"]
    assert body["activity"]["engine"] == "scene-intelligence-1.1"
    assert body["activity"]["trajectoryEstimator"] == "theil-sen"
    assert body["activity"]["baselineEngine"] == "temporal-rules-1"
    assert body["activity"]["speedUnit"] == "frame-widths-per-second"
    assert "minTaxiSpeedKts" not in body["activity"]
    assert body["segmentationModel"] == "airportvision-seg-aeroscapes-v2.pt"
    assert body["segmentationClasses"][0] == "background"
    assert "aircraft" not in body["segmentationClasses"]
    assert body["calibration"]["method"] == "unset"
    assert body["calibration"]["cameraId"] == "unset"
    assert body["calibration"]["matrix"] is None
    assert body["stages"] == ["detect", "track", "segment", "classify_activity"]
    assert "BoT-SORT is not executed." in body["note"]
    schema = client.get("/openapi.json")
    assert schema.status_code == 200
    tracker = schema.json()["components"]["schemas"]["TrackerConfig"]["properties"]["algorithm"]
    assert "botsort" not in str(tracker)


def test_production_defaults_resolve_to_the_automatic_pipeline(monkeypatch):
    from app.config import get_settings
    from app.services.runtime_report import build_runtime

    for name in (
        "AIRPORTVISION_DETECTION_MODEL",
        "AIRPORTVISION_DETECTION_IMGSZ",
        "AIRPORTVISION_DETECTION_CONF",
        "AIRPORTVISION_TRACK_BUFFER",
        "AIRPORTVISION_ANALYSIS_MODE",
        "AIRPORTVISION_AUTO_ANALYZE",
        "AIRPORTVISION_AUTO_EXPORT",
        "AIRPORTVISION_USE_CUDA",
        "AIRPORTVISION_USE_AMP",
    ):
        monkeypatch.delenv(name, raising=False)
    get_settings.cache_clear()
    runtime = build_runtime(get_settings())
    assert runtime.detection_model == "yolo11m.pt"
    assert runtime.image_size == 960
    assert runtime.confidence == 0.20
    assert runtime.iou == 0.50
    assert runtime.tracker == "bytetrack"
    assert runtime.track_buffer == 60
    assert runtime.analysis_mode == "combined"
    assert runtime.segmentation_model == "airportvision-seg-aeroscapes-v2.pt"
    assert runtime.segmentation_stride == 4
    assert runtime.activity_engine == "scene-intelligence-1.1"
    assert runtime.trajectory_estimator == "theil-sen"
    assert runtime.baseline_activity_engine == "temporal-rules-1"
    assert runtime.auto_analyze is True
    assert runtime.auto_export is True
    assert runtime.use_cuda is True
    assert runtime.use_amp is True
    assert runtime.simulation_available is True
    get_settings.cache_clear()
