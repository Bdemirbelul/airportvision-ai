"""Proposal rules. No model download and no optimizer."""

from app.research.airportvisionnet.v1.class_prompts import apply_connection_rule, guide_for_phrase, official_names
from app.research.airportvisionnet.v1.commons import license_bucket
from app.research.airportvisionnet.v1.expansion import class_rows, future_update_budget, size_bucket, summarize_boxes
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
    assert license_bucket("CC BY 4.0") == "commercial-eligible"
    assert license_bucket("CC BY-NC 4.0") == "research-only"
    assert license_bucket("All rights reserved") is None
    ramp = next(row for row in class_rows() if row["class"] == "ramp-loader")
    assert ramp["accepted_boxes"] == 4
    assert ramp["minimum_deficit"] == 996
    plan = future_update_budget(6825)
    assert plan["training_authorized"] is False
    assert plan["executes"] is False
    assert plan["updates_per_epoch"] == 854
    assert size_bucket(0.4) == "unusable"
    assert size_bucket(12) == "small"
    summary = summarize_boxes(
        [
            {
                "split": "train",
                "detection_supervision": "available",
                "source": "ground",
                "width": 640,
                "height": 640,
                "sha256": "a",
                "sequence_id": "s",
                "detection_boxes": [{"className": "ramp-loader", "width": 0.001, "height": 0.001}],
            }
        ]
    )
    ramp = next(row for row in summary["classes"] if row["class"] == "ramp-loader")
    assert ramp["unusable_sub_2px"] == 1
    assert ramp["accepted_boxes"] == 1
    assert license_allows_propagation("CC BY 4.0")
    assert not license_allows_propagation("CC BY-NC 4.0")
