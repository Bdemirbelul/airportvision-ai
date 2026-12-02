import json
from pathlib import Path

import numpy as np
import torch

from app.research.segmentation.errors import SegmentationDataError
from app.research.segmentation.experiment import TrainConfig, train_experiment
from app.research.segmentation.io import write_image
from app.research.segmentation.prepare_aeroscapes import sequence_key
from app.research.segmentation.supervised import resize_pair


def test_sequence_key_groups_a_video_prefix():
    assert sequence_key("0420_0007") == "0420"
    assert sequence_key("clip-3") == "clip"


def test_resize_keeps_ignore_and_class_ids():
    image = torch.zeros(3, 8, 8)
    labels = torch.full((8, 8), 255)
    labels[:4, :] = 1
    labels[4:, :4] = 0
    scaled_image, scaled_labels = resize_pair(image, labels, 4)
    values = set(int(value) for value in scaled_labels.unique().tolist())
    assert scaled_image.shape == (3, 4, 4)
    assert values <= {0, 1, 255}


def test_batched_training_writes_a_checkpoint_from_real_masks(tmp_path: Path):
    images = tmp_path / "images"
    masks = tmp_path / "masks"
    images.mkdir()
    masks.mkdir()
    lines = []
    layout = [("a_0", "train"), ("a_1", "train"), ("b_0", "val"), ("c_0", "test")]
    for stem, split in layout:
        image = np.zeros((16, 16, 3), dtype=np.uint8)
        image[:, :] = (30, 40, 50)
        mask = np.zeros((16, 16), dtype=np.uint8)
        mask[:, 8:] = 1
        write_image(images / f"{stem}.png", image)
        write_image(masks / f"{stem}.png", mask)
        lines.append(
            json.dumps(
                {
                    "sampleId": stem,
                    "status": "written",
                    "split": split,
                    "sequenceId": stem.split("_")[0],
                    "image": str(images / f"{stem}.png"),
                    "imageName": f"{stem}.png",
                    "mask": str(masks / f"{stem}.png"),
                    "width": 16,
                    "height": 16,
                }
            )
        )
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    (dataset / "samples.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (dataset / "dataset.json").write_text(
        json.dumps(
            {
                "datasetId": "tiny-seg",
                "source": "tiny",
                "trainingUse": "allowed",
                "trainingBlocked": False,
                "license": "test-license",
                "mappingVerified": True,
                "groupsConfirmed": True,
                "numClasses": 2,
                "classNames": ["background", "foreground"],
                "ignoreIndex": 255,
                "sourceRoots": [str(images)],
            }
        ),
        encoding="utf-8",
    )
    output = tmp_path / "run"
    report = train_experiment(
        TrainConfig(
            experiment="avseg",
            dataset=str(dataset),
            epochs=1,
            patience=1,
            batch_size=2,
            learning_rate=0.0003,
            weight_decay=0.01,
            optimizer_name="adamw",
            image_size=16,
            amp=False,
            num_classes=2,
            seed=4101,
        ),
        output,
        smoke=False,
    )
    checkpoint = torch.load(output / "best.pt", map_location="cpu", weights_only=False)
    evaluation = json.loads((output / "evaluation.json").read_text(encoding="utf-8"))

    assert report["source"] == "tiny"
    assert report["device"] in {"cuda", "cpu"}
    assert report["bestValMiou"] is not None
    assert checkpoint["model"]
    assert evaluation["split"] == "test"
    assert evaluation["miou"] is not None
    assert evaluation["frames"] == 1
    assert (output / "last.pt").is_file()
    assert (output / "training-history.json").is_file()


def test_unresolved_header_still_refuses_training(tmp_path: Path):
    blocked = tmp_path / "blocked"
    blocked.mkdir()
    (blocked / "dataset.json").write_text(
        json.dumps({"source": "avss", "trainingUse": "unresolved", "trainingBlocked": True, "mappingVerified": False, "groupsConfirmed": False}),
        encoding="utf-8",
    )
    try:
        train_experiment(
            TrainConfig(experiment="avseg", dataset=str(blocked), image_size=16, num_classes=2),
            tmp_path / "out",
            smoke=False,
        )
    except SegmentationDataError as exc:
        assert "refused" in exc.message
    else:
        raise AssertionError("A blocked dataset was trained.")
