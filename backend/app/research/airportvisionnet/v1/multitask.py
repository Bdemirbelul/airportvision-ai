"""Optional multi-task wrapper around the RGB detector.

The detector, segmentation decoder, evidence adapter, and temporal module are
independent. ``forward_tasks`` runs the backbone once. ``AirportVisionNetV1.forward``
remains the RGB-only path and does not call this wrapper.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from app.research.airportvisionnet.v1.adapters import EvidenceAdapter
from app.research.airportvisionnet.v1.model import AirportVisionNetV1, parameter_count
from app.research.airportvisionnet.v1.segmentation import SegmentationDecoder
from app.research.airportvisionnet.v1.temporal_runtime import MultiScaleTemporal


@dataclass(frozen=True)
class TaskRequest:
    detection: bool = True
    segmentation: bool = False
    temporal: bool = False
    spatial_evidence: bool = False


class MultiTaskModel(nn.Module):
    def __init__(
        self,
        detector: AirportVisionNetV1,
        segmentation: SegmentationDecoder | None = None,
        adapter: EvidenceAdapter | None = None,
        temporal: MultiScaleTemporal | None = None,
    ) -> None:
        super().__init__()
        self.detector = detector
        self.segmentation = segmentation
        self.adapter = adapter
        self.temporal = temporal

    def component_counts(self) -> dict[str, int]:
        segmentation = parameter_count(self.segmentation) if self.segmentation is not None else 0
        adapter = parameter_count(self.adapter) if self.adapter is not None else 0
        temporal = parameter_count(self.temporal) if self.temporal is not None else 0
        detector = parameter_count(self.detector)
        return {
            "detector": detector,
            "segmentation": segmentation,
            "adapter": adapter,
            "temporal": temporal,
            "total": detector + segmentation + adapter + temporal,
        }

    def apply_spatial_evidence(self, fused: tuple[torch.Tensor, ...], evidence: dict[str, torch.Tensor] | None) -> tuple[torch.Tensor, ...]:
        if self.adapter is None or evidence is None:
            return fused
        return tuple(self.adapter(level, evidence) for level in fused)

    def apply_temporal_features(
        self,
        fused: tuple[torch.Tensor, ...],
        stream_id: str,
        flows: tuple[torch.Tensor | None, ...] | None,
        valid: bool,
        timestamp: float,
        motions: tuple[torch.Tensor | None, ...] | None = None,
        confidence: tuple[torch.Tensor | None, ...] | None = None,
    ) -> tuple[torch.Tensor, ...]:
        if self.temporal is None:
            return fused
        return self.temporal.step(stream_id, fused, timestamp, flows=flows, motions=motions, confidence=confidence, valid=valid)

    def predict_segmentation(self, fused: tuple[torch.Tensor, ...], output_size: tuple[int, int]):
        if self.segmentation is None:
            raise RuntimeError("Segmentation was not configured.")
        return self.segmentation(fused, output_size)

    def forward_tasks(
        self,
        images: torch.Tensor,
        request: TaskRequest,
        *,
        evidence: dict[str, torch.Tensor] | None = None,
        stream_id: str = "default",
        flows: tuple[torch.Tensor | None, ...] | None = None,
        motions: tuple[torch.Tensor | None, ...] | None = None,
        confidence: tuple[torch.Tensor | None, ...] | None = None,
        temporal_valid: bool = False,
        timestamp: float = 0.0,
    ) -> dict[str, object]:
        features = self.detector.extract_features(images)
        fused = self.detector.fuse_features(features)
        if request.spatial_evidence:
            fused = self.apply_spatial_evidence(fused, evidence)
        if request.temporal:
            fused = self.apply_temporal_features(fused, stream_id, flows, temporal_valid, timestamp, motions, confidence)
        detections = self.detector.predict_detections(fused) if request.detection else None
        segmentation = self.predict_segmentation(fused, (int(images.shape[-2]), int(images.shape[-1]))) if request.segmentation else None
        return {"features": features, "fused": fused, "detections": detections, "segmentation": segmentation}
