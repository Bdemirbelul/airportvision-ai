"""Load a trained AirportVision-Seg checkpoint and segment one image."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from app.research.segmentation.experiment import build_model


def load_segmenter(checkpoint: Path, num_classes: int, device: torch.device | None = None) -> torch.nn.Module:
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    payload = torch.load(checkpoint, map_location=device, weights_only=False)
    experiment = str(payload.get("experiment") or "avseg")
    model = build_model(experiment, num_classes, pretrained=False).to(device)
    model.load_state_dict(payload["model"])
    model.eval()
    return model


def segment_bgr(model: torch.nn.Module, image_bgr: np.ndarray, size: int = 512) -> np.ndarray:
    """Return a class-id map at the original height and width."""

    device = next(model.parameters()).device
    rgb = image_bgr[:, :, ::-1].copy()
    tensor = torch.from_numpy(rgb).permute(2, 0, 1).contiguous().float().div(255.0).unsqueeze(0).to(device)
    scaled = F.interpolate(tensor, size=(size, size), mode="bilinear", align_corners=False)
    with torch.no_grad():
        logits = model(scaled)
        prediction = torch.argmax(logits, dim=1)
        restored = F.interpolate(prediction.unsqueeze(1).float(), size=image_bgr.shape[:2], mode="nearest")
    return restored.squeeze().to(dtype=torch.long).cpu().numpy()
