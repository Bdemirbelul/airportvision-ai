"""Image reads and writes that keep working when the path is not ASCII.

OpenCV's imread and imwrite fail on Windows paths such as a Turkish Desktop name.
Decoding from bytes avoids that.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def read_bgr(path: Path) -> np.ndarray | None:
    return _decode(path, cv2.IMREAD_COLOR)


def read_unchanged(path: Path) -> np.ndarray | None:
    return _decode(path, cv2.IMREAD_UNCHANGED)


def write_image(path: Path, image: np.ndarray) -> bool:
    suffix = path.suffix.lower() if path.suffix else ".png"
    ok, encoded = cv2.imencode(suffix, image)
    if not ok:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded.tofile(path)
    return True


def _decode(path: Path, flag: int) -> np.ndarray | None:
    try:
        data = np.fromfile(path, dtype=np.uint8)
    except OSError:
        return None
    if data.size == 0:
        return None
    decoded = cv2.imdecode(data, flag)
    if decoded is None:
        return None
    return decoded
