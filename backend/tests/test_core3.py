import torch

from app.research.airportvisionnet.v1.core3 import (
    airport_records,
    coco_license_name,
    core3_config,
    core_from_airport_name,
    core_from_coco,
    future_plan,
    interpret_record,
    select_coco,
    sequence_split,
)
from app.research.airportvisionnet.v1.gold_silver import official_from_coco
from app.research.airportvisionnet.v1.learning_core import v15_large_config
from app.research.airportvisionnet.v1.model import AirportVisionNetV1, parameter_count


def test_frozen_map_does_not_gain_person_or_truck():
    assert official_from_coco("airplane") == "aircraft"
    assert official_from_coco("person") is None
    assert official_from_coco("truck") is None
    assert core_from_coco("airplane") == "aircraft"
    assert core_from_coco("person") == "person"
    assert core_from_coco("truck") == "truck"
    assert core_from_airport_name("worker") is None
    assert core_from_airport_name("fuel-truck") is None
    assert core_from_airport_name("baggage-truck") is None
    assert core_from_airport_name("tug") is None
    assert core_from_airport_name("aircraft") == "aircraft"


def test_only_the_class_count_changes_and_the_frozen_count_stays():
    frozen = v15_large_config()
    core = core3_config()
    assert frozen.num_classes == 18
    assert core.num_classes == 3
    assert parameter_count(AirportVisionNetV1(frozen)) == 23_450_241
    core_count = parameter_count(AirportVisionNetV1(core))
    assert core_count != 23_450_241
    assert 23_000_000 < core_count < 23_450_241


def test_three_class_forward_has_three_logits_and_no_optimizer():
    model = AirportVisionNetV1(core3_config())
    output = model(torch.zeros(1, 3, 64, 64))
    logits = output["cls_logits"][0]
    assert logits.shape[1] == 3
    logits.sum().backward()
    assert model.heads.cls.weight.grad is not None
    assert model.heads.cls.weight.shape[0] == 3


def test_airport_records_keep_aircraft_and_leave_person_unsupervised():
    samples = [
        {
            "split": "train",
            "source": "airport-ground-operations",
            "sha256": "aa" * 32,
            "image": "frame.jpg",
            "width": 10,
            "height": 10,
            "sequence_id": "stand-1",
            "license": "CC BY 4.0",
            "detection_supervision": "available",
            "detection_boxes": [
                {"className": "aircraft", "verification": "verified", "cx": 0.5, "cy": 0.5, "width": 0.2, "height": 0.2},
                {"className": "worker", "verification": "verified", "cx": 0.1, "cy": 0.1, "width": 0.05, "height": 0.1},
                {"className": "fuel-truck", "verification": "verified", "cx": 0.2, "cy": 0.2, "width": 0.1, "height": 0.1},
            ],
        },
        {
            "split": "val",
            "source": "airport-ground-operations",
            "sha256": "bb" * 32,
            "image": "locked.jpg",
            "width": 10,
            "height": 10,
            "sequence_id": "locked",
            "detection_boxes": [
                {"className": "aircraft", "verification": "verified", "cx": 0.5, "cy": 0.5, "width": 0.2, "height": 0.2},
            ],
        },
    ]
    records = airport_records(samples, {"bb" * 32})
    assert len(records) == 1
    assert records[0]["class_supervision"] == {"aircraft": True, "person": False, "truck": False}
    assert [box["className"] for box in records[0]["detection_boxes"]] == ["aircraft"]
    interpreted = interpret_record(records[0])
    assert interpreted["labels"] == [0]
    assert interpreted["class_supervision"] == [True, False, False]
    assert sequence_split("stand-1") == records[0]["split"]


def test_coco_selection_refuses_noncommercial_and_prefers_airplanes():
    licenses = [
        {"id": 1, "name": "Attribution-NonCommercial-ShareAlike License"},
        {"id": 4, "name": "Attribution License"},
    ]
    images = [
        {"id": 1, "license": 1, "file_name": "nc.jpg"},
        {"id": 2, "license": 4, "file_name": "plane.jpg"},
        {"id": 3, "license": 4, "file_name": "truck.jpg"},
        {"id": 4, "license": 4, "file_name": "empty.jpg"},
    ]
    counts = {2: {"aircraft": 1}, 3: {"truck": 2}}
    chosen = select_coco(images, counts, licenses, max_images=10, person_box_target=0, truck_box_target=1, background_images=1)
    assert [row["id"] for row in chosen] == [2, 3, 4]
    assert coco_license_name(licenses, 1) is None
    assert coco_license_name(licenses, 4) == "Attribution License"


def test_plan_stays_locked():
    plan = future_plan(80, 23_400_000, 0)
    assert plan["executes"] is False
    assert plan["training_authorized"] is False
    assert plan["optimizer_updates"] == 0
    assert plan["updates_per_epoch"] == 10
    assert plan["protocols_are_distinct"] is True
    assert plan["ap50_validated"] is False
