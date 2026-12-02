import json
from pathlib import Path

import numpy as np
import torch

from app.cli.segmentation_v2_study import _select
from app.research.segmentation.avseg_v2 import ARCHITECTURE, AirportVisionSegV2, parameter_count
from app.research.segmentation.class_balance import class_weights_from_counts, image_sampling_weights
from app.research.segmentation.experiment import TrainConfig, segmentation_loss, train_experiment
from app.research.segmentation.io import write_image
from app.research.segmentation.supervised import resize_pair


def test_selection_breaks_a_close_validation_tie_toward_rare_classes():
    tied = [
        {"id": "common", "bestValMiou": 0.20, "rareValIou": 0.01},
        {"id": "rare", "bestValMiou": 0.198, "rareValIou": 0.05},
    ]
    separated = [
        {"id": "strong", "bestValMiou": 0.30, "rareValIou": 0.01},
        {"id": "rare", "bestValMiou": 0.20, "rareValIou": 0.90},
    ]

    assert _select(tied)["id"] == "rare"
    assert _select(separated)["id"] == "strong"


def test_v2_keeps_the_input_resolution_and_records_its_design():
    model = AirportVisionSegV2(12)
    logits = model(torch.zeros(1, 3, 32, 48))
    count = parameter_count(model)

    assert logits.shape == (1, 12, 32, 48)
    assert count > 35_116
    assert ARCHITECTURE["pretrained"] is False
    assert "concatenat" in ARCHITECTURE["skips"].lower()
    assert "dilation" in ARCHITECTURE["multiScale"].lower()


def test_resize_uses_nearest_labels_and_keeps_a_one_pixel_class():
    image = torch.zeros(3, 8, 8)
    labels = torch.zeros(8, 8, dtype=torch.long)
    labels[:, 1::2] = 1
    labels[2:6, 2:6] = 4
    labels[0:2, 0:2] = 255
    _, scaled = resize_pair(image, labels, 4)
    values = {int(value) for value in scaled.unique().tolist()}

    assert scaled.dtype == torch.long
    assert values <= {0, 1, 4, 255}
    assert 4 in values
    assert 255 in values


def test_ignore_pixels_do_not_contribute_and_rare_classes_get_larger_weights():
    logits = torch.zeros(1, 3, 2, 2)
    ignored = torch.full((1, 2, 2), 255)
    assert float(segmentation_loss(logits, ignored, class_weights=torch.tensor([1.0, 2.0, 3.0]), dice=False)) == 0.0

    weights = class_weights_from_counts(np.array([1000, 10, 1], dtype=np.float64))
    assert weights[2] > weights[0]
    presence = np.array([[1, 0, 0], [0, 0, 1]], dtype=np.float64)
    sampled = image_sampling_weights(presence, weights)
    assert sampled[1] > sampled[0]


def test_v2_tiny_training_writes_a_checkpoint(tmp_path: Path):
    images = tmp_path / "images"
    masks = tmp_path / "masks"
    images.mkdir()
    masks.mkdir()
    lines = []
    layout = [("a_0", "train"), ("a_1", "train"), ("b_0", "val"), ("c_0", "test")]
    for stem, split in layout:
        image = np.zeros((16, 16, 3), dtype=np.uint8)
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
            experiment="avseg-v2",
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
            dice=True,
            score_test=True,
            seed=4101,
        ),
        output,
        smoke=False,
    )
    checkpoint = torch.load(output / "best.pt", map_location="cpu", weights_only=False)
    config = json.loads((output / "training-config.json").read_text(encoding="utf-8"))

    assert report["parameterCount"] == parameter_count(AirportVisionSegV2(2))
    assert report["testMiou"] is not None
    assert checkpoint["experiment"] == "avseg-v2"
    assert config["architecture"]["name"] == "AirportVision-Seg v2"
    assert config["parameterCount"] == report["parameterCount"]
