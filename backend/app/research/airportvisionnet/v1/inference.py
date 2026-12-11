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
from app.research.airportvisionnet.v1.preprocessing import Letterbox, invert_letterbox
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

    @classmethod
    def from_checkpoint(cls, path: str | Path, model: torch.nn.Module | None = None) -> "ResearchPredictor":
        payload = load_research_checkpoint(path)
        readiness = str(payload.get("readiness"))
        predictor = cls(model if readiness not in WITHHELD else None, readiness, str(payload.get("profile") or "unknown"))
        if readiness not in WITHHELD and model is not None and isinstance(payload.get("state_dict"), dict):
            model.load_state_dict(payload["state_dict"])
        return predictor

    def predict(self, images: torch.Tensor, letterbox: Letterbox | None = None) -> dict[str, object]:
        if self.action == "withhold" or self.model is None:
            return {
                "detections": None,
                "segmentation": None,
                "validated": False,
                "provenance": self.readiness,
                "executed_forward": False,
                "reason": "Untrained weights are not decoded into airport objects.",
            }
        provenance = {
            "run-unvalidated": "unvalidated-checkpoint",
            "run-evaluated": "evaluated-research",
            "run-approved": "research-approved",
        }[self.action]
        return self._forward(images, letterbox, provenance, validated=self.action == "run-approved")

    def predict_diagnostic(self, images: torch.Tensor, letterbox: Letterbox | None = None) -> dict[str, object]:
        """Run the decode path on a caller-supplied model. The label is synthetic, not a trained checkpoint."""
        if self.model is None:
            raise RuntimeError("A diagnostic forward needs a model instance.")
        return self._forward(images, letterbox, "synthetic-diagnostic", validated=False)

    def _forward(self, images: torch.Tensor, letterbox: Letterbox | None, provenance: str, *, validated: bool) -> dict[str, object]:
        self.forward_calls += 1
        with torch.inference_mode():
            outputs = self.model(images)
        if not isinstance(outputs, dict) or "cls_logits" not in outputs:
            return {"detections": [], "segmentation": None, "validated": False, "provenance": provenance, "executed_forward": True}
        reg_max = int(getattr(getattr(self.model, "config", None), "reg_max", 8))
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
            if letterbox is not None and boxes.numel():
                boxes = invert_letterbox(boxes, letterbox)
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
                    }
                )
        return {
            "detections": detections,
            "segmentation": None,
            "validated": validated,
            "provenance": provenance,
            "executed_forward": True,
            "coordinate_system": "source" if letterbox is not None else "canvas",
        }
