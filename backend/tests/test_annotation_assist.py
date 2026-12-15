"""Proposal rules. No model download and no optimizer."""

from app.research.airportvisionnet.v1.class_prompts import apply_connection_rule, guide_for_phrase, official_names
from app.research.airportvisionnet.v1.proposals import compare_detections, diverse_indexes, license_allows_propagation, path_is_blocked


def test_catalog_matches_the_eighteen_classes():
    assert len(official_names()) == 18
    assert guide_for_phrase("belt loader") is None
    assert guide_for_phrase("truck") is None
    assert guide_for_phrase("baggage truck").name == "baggage-truck"
    assert guide_for_phrase("baggage container") is None
    assert guide_for_phrase("mobile passenger stairs").name == "rolling-stairway"
    assert apply_connection_rule("connected-catering-truck", False) == "catering-truck"
    assert apply_connection_rule("connected-catering-truck", True) == "connected-catering-truck"


def test_model_agreement_is_not_verification():
    left = {"className": "ground-power-unit", "cx": 0.5, "cy": 0.5, "width": 0.2, "height": 0.2, "score": 0.4, "model": "grounding-dino-tiny"}
    right = {"className": "ground-power-unit", "cx": 0.51, "cy": 0.5, "width": 0.2, "height": 0.2, "score": 0.6, "model": "florence-2-base"}
    other = {"className": "fuel-truck", "cx": 0.5, "cy": 0.5, "width": 0.22, "height": 0.22, "score": 0.7, "model": "grounding-dino-tiny"}
    agreed = compare_detections([left, right])
    assert agreed[0]["agreement"] == "multi-model"
    assert agreed[0]["verified"] is False
    conflict = compare_detections([left, other])
    assert all(item["agreement"] == "conflict" for item in conflict)
    assert path_is_blocked("sources/nagano-real1-v2/train/a.jpg")
    assert path_is_blocked("sources/airplane-turnaround-9740/train/a.jpg")
    assert not path_is_blocked("sources/airport-ground-vehicles-v2/train/images/a.jpg")
    assert diverse_indexes(10, 3) == [0, 4, 9]
    assert diverse_indexes(10, 1) == [5]
    assert license_allows_propagation("CC BY 4.0")
    assert not license_allows_propagation("CC BY-NC 4.0")
