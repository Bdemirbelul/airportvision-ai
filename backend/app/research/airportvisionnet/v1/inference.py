"""Checkpoint-backed research inference.

An initialized or architecture-only checkpoint is not decoded into boxes.
A future trained-unvalidated checkpoint would run in inference mode and be
labelled unvalidated. This module does not write that checkpoint and does not
read airport images.
"""

from __future__ import annotations

from pathlib import Path

import torch

from app.research.airportvisionnet.v1.checkpoints import load_research_checkpoint
from app.research.airportvisionnet.v1.decode import decode_detections, evaluation_decode_config
from app.research.airportvisionnet.v1.multitask import MultiTaskModel, TaskRequest
from app.research.airportvisionnet.v1.preprocessing import Letterbox, restore_segmentation
from app.research.airportvisionnet.vocabulary import DETECTION_CLASSES

CLASS_NAME = {index: name for index, (_canonical, name) in enumerate(DETECTION_CLASSES)}
WITHHELD = frozenset({"architecture-only", "initialized"})


def inference_action(readiness: str) -> str:
    if readiness in WITHHELD:
        return "withhold"
    if readiness == "trained-unvalidated":
        return "run-unvalidated"
    if readiness == "evaluated":
        return "run-evaluated"
    if readiness == "research-approved":
        return "run-approved"
    raise ValueError(f"Unknown readiness {readiness!r}.")


class ResearchPredictor:
    def __init__(self, model: torch.nn.Module | None, readiness: str, profile: str = "toy") -> None:
        self.model = model
        self.readiness = readiness
        self.profile = profile
        self.action = inference_action(readiness)
        self.forward_calls = 0
        self.last_evidence = None
        self.requested_temporal = False
        self.requested_spatial = False

    @classmethod
    def from_checkpoint(cls, path: str | Path, model: torch.nn.Module | None = None) -> "ResearchPredictor":
        payload = load_research_checkpoint(path)
        readiness = str(payload.get("readiness"))
        predictor = cls(model if readiness not in WITHHELD else None, readiness, str(payload.get("profile") or "unknown"))
        if readiness not in WITHHELD and model is not None and isinstance(payload.get("state_dict"), dict):
            model.load_state_dict(payload["state_dict"])
        return predictor

    def predict(
        self,
        images: torch.Tensor,
        letterbox: Letterbox | None = None,
        evidence: dict | None = None,
        stream_id: str = "default",
        timestamp: float = 0.0,
        temporal: bool = False,
        spatial: bool = False,
    ) -> dict[str, object]:
        self.last_evidence = evidence
        self.requested_temporal = temporal
        self.requested_spatial = spatial
        if self.action == "withhold" or self.model is None:
            return {
                "detections": None,
                "segmentation": None,
                "validated": False,
                "provenance": self.readiness,
                "executed_forward": False,
                "temporal_ran": False,
                "reason": "Untrained weights are not decoded into airport objects.",
            }
        provenance = {
            "run-unvalidated": "unvalidated-checkpoint",
            "run-evaluated": "evaluated-research",
            "run-approved": "research-approved",
        }[self.action]
        return self._forward(
            images,
            letterbox,
            provenance,
            validated=self.action == "run-approved",
            evidence=evidence,
            stream_id=stream_id,
            timestamp=timestamp,
            temporal=temporal,
            spatial=spatial,
        )

    def predict_diagnostic(self, images: torch.Tensor, letterbox: Letterbox | None = None) -> dict[str, object]:
        """Run the decode path on a caller-supplied model. The label is synthetic, not a trained checkpoint."""
        if self.model is None:
            raise RuntimeError("A diagnostic forward needs a model instance.")
        return self._forward(images, letterbox, "synthetic-diagnostic", validated=False)

    def _forward(
        self,
        images: torch.Tensor,
        letterbox: Letterbox | None,
        provenance: str,
        *,
        validated: bool,
        evidence: dict | None = None,
        stream_id: str = "default",
        timestamp: float = 0.0,
        temporal: bool = False,
        spatial: bool = False,
    ) -> dict[str, object]:
        self.forward_calls += 1
        config_owner = self.model
        segmentation_logits = None
        temporal_ran = False
        with torch.inference_mode():
            if isinstance(self.model, MultiTaskModel):
                request = TaskRequest(
                    detection=True,
                    segmentation=self.model.segmentation is not None,
                    temporal=temporal and self.model.temporal is not None,
                    spatial_evidence=spatial and self.model.adapter is not None and evidence is not None,
                )
                task_outputs = self.model.forward_tasks(
                    images,
                    request,
                    evidence=evidence if request.spatial_evidence else None,
                    temporal_valid=False,
                    timestamp=timestamp,
                    stream_id=stream_id,
                )
                outputs = task_outputs["detections"]
                segmentation_logits = None if not isinstance(task_outputs["segmentation"], dict) else task_outputs["segmentation"].get("logits")
                temporal_ran = request.temporal
                config_owner = self.model.detector
            else:
                outputs = self.model(images)
        if not isinstance(outputs, dict) or "cls_logits" not in outputs:
            return {
                "detections": [],
                "segmentation": None,
                "validated": False,
                "provenance": provenance,
                "executed_forward": True,
                "temporal_ran": temporal_ran,
                "reason": "The checkpoint has no detection head.",
            }
        reg_max = int(getattr(getattr(config_owner, "config", None), "reg_max", 8))
        decoded = decode_detections(
            outputs,
            image_size=(int(images.shape[-2]), int(images.shape[-1])),
            reg_max=reg_max,
            letterbox=letterbox,
            config=evaluation_decode_config(),
        )
        detections = []
        for image in decoded:
            boxes = image["boxes"]
            labels = image["labels"]
            scores = image["scores"]
            for index in range(int(boxes.shape[0])):
                class_index = int(labels[index])
                detections.append(
                    {
                        "class_index": class_index,
                        "class_name": CLASS_NAME.get(class_index, "unknown"),
                        "confidence": float(scores[index]),
                        "box": [float(value) for value in boxes[index].tolist()],
                        "source": provenance,
                        "validated": validated,
                        "coordinate_system": "source" if letterbox is not None else "canvas",
                    }
                )
        segmentation = None
        segmentation_reason = "segmentation branch is absent"
        if isinstance(segmentation_logits, torch.Tensor):
            labels = segmentation_logits.argmax(dim=1)
            segmentation = restore_segmentation(labels, letterbox) if letterbox is not None else labels
            segmentation_reason = None
        return {
            "detections": detections,
            "segmentation": segmentation,
            "segmentation_reason": segmentation_reason,
            "validated": validated,
            "provenance": provenance,
            "executed_forward": True,
            "temporal_ran": temporal_ran,
            "coordinate_system": "source" if letterbox is not None else "canvas",
        }
