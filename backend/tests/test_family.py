"""Capacity-family accounting. The default detector stays Nano."""

from app.research.airportvisionnet.model import AirportVisionNet
from app.research.airportvisionnet.v2.context import CAMERA_OR_SCENE, SINGLE_IMAGE
from app.research.airportvisionnet.v2.family import NANO_PARAMETERS, build, component_counts, family_report
from app.research.airportvisionnet.v2.model import AirportVisionNetV2


def test_default_model_is_nano() -> None:
    model = AirportVisionNetV2()
    assert model.parameter_count() == NANO_PARAMETERS
    counts = component_counts(model)
    assert counts["total"] == NANO_PARAMETERS
    assert counts["classHead"] == 128 * 19 + 19
    assert counts["queryEmbed"] == 64 * 128
    named = build("nano")
    assert named.parameter_count() == NANO_PARAMETERS
    production = AirportVisionNet()
    assert len(production.detection_heads) == 3
    assert production.segmentation_head is not None


def test_family_keeps_query_and_resolution_budget() -> None:
    report = family_report()
    assert report["nano"]["parameters"] == NANO_PARAMETERS
    for name in ("small", "medium", "s1-classifier-small", "s2-visual-small"):
        assert report[name]["queries"] == 64
        assert report[name]["parameters"] > NANO_PARAMETERS
        assert report[name]["mac"]["tokens"] == 8400
    assert 1_500_000 < report["small"]["parameters"] < 2_500_000
    assert 4_000_000 < report["medium"]["parameters"] < 6_500_000
    assert report["s1-classifier-small"]["fusedChannels"] == 32
    assert report["s2-visual-small"]["decoderDim"] == 128
    assert "normalized_center_x" in SINGLE_IMAGE
    assert "relative_object_size" in SINGLE_IMAGE
    assert "predicted_equipment_to_aircraft" in SINGLE_IMAGE
    assert "camera_perspective" in CAMERA_OR_SCENE
