from app.research.airportvisionnet.v1.open_vocab_teachers import (
    TEXT_CLASSES,
    UNDERREPRESENTED,
    combined_review_items,
    partition_visual_prompt,
    pixel_xyxy,
    prioritize_review,
    reference_gap,
    sam_refinement_applies,
    score_partitions,
    silver_authorized,
    suppress_duplicates,
    text_prompts,
    tile_windows,
)


def test_text_prompts_stay_on_the_nine_gold_equipment_classes():
    prompts = dict(text_prompts())
    assert list(prompts) == list(TEXT_CLASSES)
    assert len(UNDERREPRESENTED) == 13
    assert prompts["ramp-loader"] == "cargo high loader"
    assert prompts["baggage-truck"] == "baggage truck"
    assert "belt" not in prompts["ramp-loader"]
    assert "connected-pushback-tug" not in prompts
    assert "aircraft" not in prompts


def test_visual_exemplar_is_held_out_by_sequence():
    samples = [
        {"sha256": "00" + "ab" * 31, "sequence_id": "ref", "gold_boxes": [{"width": 0.8, "height": 0.8}]},
        {"sha256": "00" + "cd" * 31, "sequence_id": "other", "gold_boxes": [{"width": 0.2, "height": 0.2}]},
        {"sha256": "01" + "ef" * 31, "sequence_id": "other", "gold_boxes": [{"width": 0.2, "height": 0.2}]},
    ]
    partition = partition_visual_prompt(samples)
    assert partition["status"] == "separated"
    assert partition["reference_sequence"] == "ref"
    assert partition["reference"]["sequence_id"] == "ref"
    assert {row["sequence_id"] for row in partition["fit"] + partition["audit"]} == {"other"}
    assert [row["sha256"][:2] for row in partition["fit"]] == ["00"]
    assert [row["sha256"][:2] for row in partition["audit"]] == ["01"]


def test_one_sequence_cannot_audit_a_visual_prompt():
    samples = [{"sha256": "00" + "ab" * 31, "sequence_id": "only", "gold_boxes": [{"width": 0.5, "height": 0.5}]}]
    assert partition_visual_prompt(samples)["status"] == "single-sequence"
    assert partition_visual_prompt([])["status"] == "no-gold-reference"


def test_pixel_box_uses_the_source_frame():
    box = pixel_xyxy({"cx": 0.5, "cy": 0.5, "width": 0.2, "height": 0.4}, 100, 50)
    assert box == [40.0, 15.0, 60.0, 35.0]


def test_tiles_cover_the_frame_and_duplicates_collapse():
    windows = tile_windows(100, 80)
    assert len(windows) == 4
    assert windows[0][0] == 0 and windows[0][1] == 0
    assert windows[-1][2] == 100 and windows[-1][3] == 80
    kept = suppress_duplicates(
        [
            {"className": "cone", "score": 0.4, "cx": 0.5, "cy": 0.5, "width": 0.2, "height": 0.2},
            {"className": "cone", "score": 0.9, "cx": 0.5, "cy": 0.5, "width": 0.2, "height": 0.2},
            {"className": "tug", "score": 0.2, "cx": 0.5, "cy": 0.5, "width": 0.2, "height": 0.2},
        ]
    )
    assert len(kept) == 2
    assert kept[0]["className"] == "cone" and kept[0]["score"] == 0.9


def test_threshold_is_not_chosen_on_the_audit_split():
    image = {
        "sha256": "ignored",
        "gold_boxes": [{"className": "fuel-truck", "cx": 0.5, "cy": 0.5, "width": 0.2, "height": 0.2}],
    }
    predictions = {"fit-sha": [{"className": "fuel-truck", "score": 0.2, "cx": 0.5, "cy": 0.5, "width": 0.2, "height": 0.2}]}
    fit = [{**image, "sha256": "fit-sha"}]
    audit = [{**image, "sha256": "audit-sha"}]
    scored = score_partitions(predictions, fit, audit, "fuel-truck")
    assert scored["threshold_source"] == "fit"
    assert scored["audit"]["predictions"] == 0
    assert scored["admitted"] is False
    assert scored["silver_boxes"] == 0


def test_silver_requires_an_unlabeled_same_source_pool():
    assert silver_authorized({"admitted": True}, 0) is False
    assert silver_authorized({"admitted": False}, 12) is False
    assert silver_authorized({"admitted": True}, 12) is True


def test_reference_gap_and_review_cap():
    gap = reference_gap(4, 1)
    assert gap["additional_audit_references_required"] == 29
    assert gap["suggested_new_verified_boxes"] == 58
    candidates = [
        {
            "className": "ramp-loader",
            "score": score,
            "sha256": f"{index:064x}",
            "source": "airport-ground-vehicles",
            "relativePath": "airport-ground-vehicles-v2/train/images/a.jpg",
            "width": 64,
            "height": 64,
            "cx": 0.5,
            "cy": 0.5,
            "width_box": 0.2,
            "height_box": 0.2,
        }
        for index, score in enumerate((0.4, 0.9, 0.8, 0.7, 0.6))
    ]
    queue = prioritize_review(candidates, limit=2)
    assert len(queue) == 2
    assert queue[0]["verified"] is False
    assert queue[0]["proposals"][0]["tier"] == "quarantine"
    merged = combined_review_items([{"id": queue[0]["id"]}], queue)
    assert len(merged) == 2


def test_sam_does_not_run_for_a_wrong_class():
    assert sam_refinement_applies({"predictions": 80, "references": 40, "precision": 0.4, "median_iou": 0.5}) is False
    assert sam_refinement_applies({"predictions": 80, "references": 40, "precision": 0.97, "median_iou": 0.7}) is True


def test_teacher_module_does_not_load_the_student():
    from pathlib import Path

    text = Path("app/research/airportvisionnet/v1/open_vocab_teachers.py").read_text(encoding="utf-8")
    assert "v1.train" not in text
    assert "v1.model" not in text
