from app.research.airportvisionnet.v1.gold_silver import admit, match_counts, official_from_coco, split_role, tier_for_box, wilson_lower


def test_coco_mapping_keeps_equipment_unmapped():
    assert official_from_coco("airplane") == "aircraft"
    assert official_from_coco("person") is None
    assert official_from_coco("truck") is None


def test_gold_requires_a_verified_publisher_source():
    assert tier_for_box("diploma-2", "verified") == "gold"
    assert tier_for_box("airport-ground-operations", "verified") == "gold"
    assert tier_for_box("aircraft-turnaround", "unset") == "historical"
    assert tier_for_box("diploma-2", "unset") == "historical"


def test_audit_split_is_separate_from_threshold_selection():
    assert split_role("00" + "ab" * 30) == "fit"
    assert split_role("01" + "ab" * 30) == "audit"


def test_small_perfect_sample_is_not_admitted():
    metrics = match_counts(
        [{"cx": 0.5, "cy": 0.5, "width": 0.2, "height": 0.2, "score": 0.9}],
        [{"cx": 0.5, "cy": 0.5, "width": 0.2, "height": 0.2}],
    )
    assert metrics["precision"] == 1
    assert admit(metrics) is False
    assert wilson_lower(10, 10) < 0.95


def test_unmatched_prediction_lowers_precision():
    metrics = match_counts(
        [
            {"cx": 0.5, "cy": 0.5, "width": 0.2, "height": 0.2, "score": 0.9},
            {"cx": 0.1, "cy": 0.1, "width": 0.05, "height": 0.05, "score": 0.4},
        ],
        [{"cx": 0.5, "cy": 0.5, "width": 0.2, "height": 0.2}],
    )
    assert metrics["matches"] == 1
    assert metrics["precision"] == 0.5
