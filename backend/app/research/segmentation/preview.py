"""Colorized previews. The palette is for display and is not an AVSS class encoding."""

from __future__ import annotations

import colorsys
import json
from pathlib import Path

import cv2
import numpy as np

from app.research.segmentation import IGNORE_INDEX
from app.research.segmentation.io import write_image
from app.research.segmentation.mapping import SemanticClassMap
from app.research.segmentation.raster import round_pixel


def class_color(class_id: int) -> tuple[int, int, int]:
    """Deterministic RGB. The same id always returns the same color."""

    hue = (class_id * 137.508) % 360
    red, green, blue = colorsys.hsv_to_rgb(hue / 360.0, 0.65, 0.95)
    return int(red * 255), int(green * 255), int(blue * 255)


def colorize_mask(mask: np.ndarray, mapping: SemanticClassMap) -> np.ndarray:
    table = np.zeros((256, 3), dtype=np.uint8)
    table[mapping.ignore_index] = (40, 40, 40)
    for item in mapping.classes:
        table[item.id] = class_color(item.id)
    return table[mask]


def overlay_image(image_rgb: np.ndarray, color_mask: np.ndarray) -> np.ndarray:
    if image_rgb.shape[:2] != color_mask.shape[:2]:
        raise ValueError("Preview image and mask have different spatial sizes.")
    image = image_rgb.astype(np.float32)
    color = color_mask.astype(np.float32)
    blended = image * 0.55 + color * 0.45
    return np.clip(blended, 0, 255).astype(np.uint8)


def legend(mapping: SemanticClassMap) -> list[dict[str, object]]:
    rows = [
        {
            "classId": item.id,
            "name": item.name,
            "rgb": list(class_color(item.id)),
            "status": item.status,
            "note": "Visualization color only. This is not an official AVSS class id or mask color.",
        }
        for item in mapping.classes
    ]
    rows.append(
        {
            "classId": mapping.ignore_index,
            "name": "ignore",
            "rgb": [40, 40, 40],
            "status": "ignore-index",
            "note": "Unpainted, unmapped, or ambiguous pixels. The gray value is for display.",
        }
    )
    return rows


def write_repair_preview(
    destination: Path,
    sample_id: str,
    image_bgr: np.ndarray,
    points: list[tuple[float, float]],
    mask: np.ndarray,
    crop: tuple[int, int, int, int],
) -> str:
    """Side-by-side crop: raw ring, then the repair candidate. Ignore stays unpainted."""

    x0, y0, width, height = crop
    y1 = min(image_bgr.shape[0], y0 + height)
    x1 = min(image_bgr.shape[1], x0 + width)
    image = image_bgr[y0:y1, x0:x1]
    if image.size == 0 or mask.size == 0:
        raise ValueError("Repair preview crop is empty.")
    fitted = mask[: image.shape[0], : image.shape[1]]
    before = image.copy()
    contour = np.array([[round_pixel(x - x0), round_pixel(y - y0)] for x, y in points], dtype=np.int32)
    if len(contour) >= 2:
        cv2.polylines(before, [contour], True, (0, 255, 255), 1)
    after = image.copy()
    painted = fitted != IGNORE_INDEX
    after[painted] = (0, 0, 255)
    side = np.concatenate([before, after], axis=1)
    path = destination / f"{sample_id}.png"
    destination.mkdir(parents=True, exist_ok=True)
    if not write_image(path, side):
        raise ValueError(f"Could not write {path.name}.")
    return str(path)


def write_boundary_preview(
    destination: Path,
    sample_id: str,
    image_bgr: np.ndarray,
    points: list[tuple[float, float]],
) -> str:
    """Crop around a ring that crosses the frame. The source image is not modified."""

    height, width = image_bgr.shape[:2]
    xs = [point[0] for point in points]
    ys = [point[1] for point in points]
    x0 = max(0, int(min(xs)) - 8)
    y0 = max(0, int(min(ys)) - 8)
    x1 = min(width, int(max(xs)) + 9)
    y1 = min(height, int(max(ys)) + 9)
    if x1 <= x0 or y1 <= y0:
        raise ValueError("Boundary preview crop is empty.")
    crop = image_bgr[y0:y1, x0:x1].copy()
    contour = np.array([[round_pixel(x - x0), round_pixel(y - y0)] for x, y in points], dtype=np.int32)
    if len(contour) >= 2:
        cv2.polylines(crop, [contour], True, (0, 255, 255), 1)
    path = destination / f"{sample_id}.png"
    destination.mkdir(parents=True, exist_ok=True)
    if not write_image(path, crop):
        raise ValueError(f"Could not write {path.name}.")
    return str(path)


def compose_contact_sheet(tiles: list[np.ndarray], columns: int = 2) -> np.ndarray:
    """Pack already-rendered crops into one review image."""

    if not tiles:
        raise ValueError("A contact sheet needs at least one tile.")
    height = 220
    fitted = []
    for tile in tiles:
        scale = height / tile.shape[0]
        width = max(1, int(tile.shape[1] * scale))
        fitted.append(cv2.resize(tile, (width, height), interpolation=cv2.INTER_AREA))
    width = max(tile.shape[1] for tile in fitted)
    canvas_tiles = []
    for tile in fitted:
        if tile.shape[1] == width:
            canvas_tiles.append(tile)
            continue
        padded = np.zeros((height, width, tile.shape[2]), dtype=np.uint8)
        padded[:, : tile.shape[1]] = tile
        canvas_tiles.append(padded)
    rows = []
    for start in range(0, len(canvas_tiles), columns):
        row = canvas_tiles[start : start + columns]
        while len(row) < columns:
            row.append(np.zeros_like(canvas_tiles[0]))
        rows.append(np.concatenate(row, axis=1))
    return np.concatenate(rows, axis=0)


def write_preview(
    destination: Path,
    sample_id: str,
    image_bgr: np.ndarray,
    mask: np.ndarray,
    mapping: SemanticClassMap,
) -> dict[str, str]:
    destination.mkdir(parents=True, exist_ok=True)
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    colored = colorize_mask(mask, mapping)
    blended = overlay_image(image_rgb, colored)
    paths = {
        "image": destination / f"{sample_id}-image.png",
        "mask": destination / f"{sample_id}-mask.png",
        "overlay": destination / f"{sample_id}-overlay.png",
        "legend": destination / f"{sample_id}-legend.json",
    }
    if not write_image(paths["image"], cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)):
        raise ValueError(f"Could not write {paths['image'].name}.")
    if not write_image(paths["mask"], cv2.cvtColor(colored, cv2.COLOR_RGB2BGR)):
        raise ValueError(f"Could not write {paths['mask'].name}.")
    if not write_image(paths["overlay"], cv2.cvtColor(blended, cv2.COLOR_RGB2BGR)):
        raise ValueError(f"Could not write {paths['overlay'].name}.")
    paths["legend"].write_text(json.dumps(legend(mapping), indent=2) + "\n", encoding="utf-8")
    return {key: str(value) for key, value in paths.items()}
