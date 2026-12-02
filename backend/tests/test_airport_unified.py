"""Safe archives, verified class mappings, and masked-loss readiness."""

import zipfile
from pathlib import Path

import pytest
import torch

from app.research.unified.archive import ArchiveError, extract_zip
from app.research.unified.airport_v1 import diploma_sequence, ground_sequence
from app.research.unified.ontology import mapping_for
from app.research.unified.probe import ReadinessProbe, masked_task_loss


def test_zip_extraction_rejects_path_traversal(tmp_path: Path):
    archive_path = tmp_path / "bad.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("../escape.txt", "no")
    with pytest.raises(ArchiveError):
        extract_zip(archive_path, tmp_path / "out")


def test_zip_extraction_is_idempotent(tmp_path: Path):
    archive_path = tmp_path / "ok.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("train/a.txt", "box")
    first = extract_zip(archive_path, tmp_path / "out")
    second = extract_zip(archive_path, tmp_path / "out")
    assert first["extracted"] is True
    assert second["extracted"] is False
    assert (tmp_path / "out" / "train" / "a.txt").read_text(encoding="utf-8") == "box"


def test_worker_is_not_person_and_equipment_is_not_a_vehicle():
    worker = mapping_for("airport-ground-operations", "worker")
    vest = mapping_for("airport-ground-operations", "safety vest")
    equipment = mapping_for("airport-ground-operations", "ground support equipment")
    person = mapping_for("diploma-2", "person")
    assert worker is not None and worker.canonical == "worker" and worker.verification == "verified"
    assert vest is not None and vest.canonical == "safety-vest"
    assert equipment is not None and equipment.verification == "ambiguous" and equipment.canonical is None
    assert person is not None and person.verification == "ambiguous"


def test_sequence_names_keep_a_video_together():
    assert ground_sequence("03_sample_000211_jpg.rf.abc.jpg") == ground_sequence("03_sample_000664_jpg.rf.def.jpg")
    assert diploma_sequence("Ryanair-turnaround-Bratislava_mp4-7_jpg.rf.aaa.jpg") == diploma_sequence(
        "Ryanair-turnaround-Bratislava_mp4-9_jpg.rf.bbb.jpg"
    )


def test_missing_segmentation_does_not_add_a_loss():
    detection = torch.tensor(2.0, requires_grad=True)
    segmentation = torch.tensor(5.0, requires_grad=True)
    loss = masked_task_loss(detection, segmentation, torch.tensor(1), torch.tensor(0))
    loss.backward()
    assert float(loss.detach()) == pytest.approx(2.0)
    assert segmentation.grad == pytest.approx(0.0)


def test_probe_backward_on_cuda_when_present():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ReadinessProbe().to(device)
    images = torch.rand(2, 3, 32, 32, device=device)
    loss = masked_task_loss(model(images), torch.zeros((), device=device), torch.tensor(1, device=device), torch.tensor(0, device=device))
    loss.backward()
    assert model.features.weight.grad is not None
    assert float(model.features.weight.grad.abs().sum()) > 0
