def test_health_reports_the_resolved_analysis_runtime(client):
    response = client.get("/api/health")
    assert response.status_code == 200
    body = response.json()
    runtime = client.get("/api/pipeline/runtime").json()
    contract = client.get("/api/pipeline/contract").json()
    assert body["status"] == "ok"
    assert body["service"] == "airportvision-api"
    assert body["mode"] == "analysis"
    assert body["pipelineImplemented"] is True
    assert body["simulationAvailable"] is True
    assert body["maxUploadBytes"] == 209715200
    assert "time" in body
    assert body["runtime"] == runtime
    assert runtime["detectionModel"] == contract["detector"]["modelName"]
    assert runtime["imageSize"] == contract["detector"]["imageSize"]
    assert runtime["confidence"] == contract["detector"]["confidence"]
    assert runtime["tracker"] == contract["tracker"]["algorithm"]
    assert runtime["trackBuffer"] == contract["tracker"]["trackBuffer"]
    assert runtime["segmentationModel"] == contract["segmentationModel"]
    assert runtime["segmentationClasses"] == contract["segmentationClasses"]
    assert runtime["activityEngine"] == contract["activity"]["engine"]
    assert runtime["trajectoryEstimator"] == contract["activity"]["trajectoryEstimator"]


def test_root_identifies_analysis_and_keeps_simulation_separate(client):
    response = client.get("/")
    assert response.status_code == 200
    body = response.json()
    assert body["health"] == "/api/health"
    assert body["mode"] == "analysis"
    assert body["simulationAvailable"] is True
