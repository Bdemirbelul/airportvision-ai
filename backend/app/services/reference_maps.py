"""Airport reference images. Harborfield is not one of these maps."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ElementTree
from uuid import uuid4

import cv2
import numpy as np
from fastapi import HTTPException

from app.config import Settings
from app.schemas.homography import ReferenceMap, ReferenceMapList

MAP_ID_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,63}$")
SYNTHETIC_MAP_ID = "synthetic-grid"
MAX_MAP_BYTES = 8 * 1024 * 1024
_MIN_SIDE = 16
_MAX_SIDE = 8000
_SVG_NS = "http://www.w3.org/2000/svg"
_ALLOWED_TAGS = {
    "svg",
    "g",
    "path",
    "rect",
    "circle",
    "ellipse",
    "line",
    "polyline",
    "polygon",
    "text",
    "tspan",
    "title",
    "desc",
}
_ALLOWED_ATTRS = {
    "id",
    "fill",
    "stroke",
    "stroke-width",
    "stroke-linecap",
    "stroke-linejoin",
    "opacity",
    "fill-opacity",
    "stroke-opacity",
    "x",
    "y",
    "x1",
    "y1",
    "x2",
    "y2",
    "cx",
    "cy",
    "r",
    "rx",
    "ry",
    "width",
    "height",
    "d",
    "points",
    "transform",
    "viewbox",
    "xmlns",
    "font-size",
    "font-family",
    "text-anchor",
}
_BANNED_TEXT = (
    "<!doctype",
    "<!entity",
    "<script",
    "foreignobject",
    "javascript:",
    "file:",
    "data:",
    "href",
    "xlink",
    "<?",
    "<!--",
    "&",
)


def ensure_synthetic_map(settings: Settings) -> ReferenceMap:
    settings.reference_map_path.mkdir(parents=True, exist_ok=True)
    meta = _meta_path(settings, SYNTHETIC_MAP_ID)
    image = _image_path(settings, SYNTHETIC_MAP_ID, "png")
    if meta.is_file() and image.is_file():
        return _read_map(meta)
    payload, width, height = _synthetic_png()
    image.write_bytes(payload)
    record = ReferenceMap(
        id=SYNTHETIC_MAP_ID,
        name="Synthetic calibration grid",
        kind="synthetic",
        media_type="image/png",
        width=width,
        height=height,
        meters_per_pixel=None,
        revision="1",
        disclaimer=(
            "Synthetic grid for mathematical checks. Not a surveyed airport and not the Harborfield simulation."
        ),
    )
    _write_map(meta, record)
    return record


def list_maps(settings: Settings) -> ReferenceMapList:
    ensure_synthetic_map(settings)
    maps: list[ReferenceMap] = []
    for path in sorted(settings.reference_map_path.glob("*.json")):
        if not MAP_ID_RE.fullmatch(path.stem):
            continue
        maps.append(_read_map(path))
    maps.sort(key=lambda item: (item.kind != "synthetic", item.name))
    return ReferenceMapList(maps=maps)


def get_map(settings: Settings, map_id: str) -> ReferenceMap:
    if map_id == SYNTHETIC_MAP_ID:
        return ensure_synthetic_map(settings)
    return _read_map(_meta_path(settings, map_id))


def map_image(settings: Settings, map_id: str) -> tuple[bytes, str]:
    record = get_map(settings, map_id)
    extension = _extension(record.media_type)
    path = _image_path(settings, record.id, extension)
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Reference map image is missing")
    return path.read_bytes(), record.media_type


def store_map(settings: Settings, name: str, payload: bytes, meters_per_pixel: float | None) -> ReferenceMap:
    cleaned = name.strip()
    if not cleaned or len(cleaned) > 80:
        raise HTTPException(status_code=422, detail="Reference map name is required.")
    if len(payload) == 0 or len(payload) > MAX_MAP_BYTES:
        raise HTTPException(status_code=422, detail="Reference map file is empty or too large.")
    if meters_per_pixel is not None and not (0 < meters_per_pixel <= 1000):
        raise HTTPException(status_code=422, detail="Physical scale must be a positive meters-per-pixel value.")
    media, stored, width, height = _validate_image(payload)
    map_id = str(uuid4())
    record = ReferenceMap(
        id=map_id,
        name=cleaned,
        kind="uploaded",
        media_type=media,
        width=width,
        height=height,
        meters_per_pixel=meters_per_pixel,
        revision="1",
        disclaimer=(
            "Uploaded reference image. Positions are fractions of this image. "
            "This sprint does not attach a survey or a geographic datum."
        ),
    )
    settings.reference_map_path.mkdir(parents=True, exist_ok=True)
    _image_path(settings, map_id, _extension(media)).write_bytes(stored)
    _write_map(_meta_path(settings, map_id), record)
    return record


def delete_map(settings: Settings, map_id: str) -> None:
    if map_id == SYNTHETIC_MAP_ID:
        raise HTTPException(status_code=409, detail="The synthetic grid stays available for mathematical checks.")
    record = get_map(settings, map_id)
    _meta_path(settings, map_id).unlink(missing_ok=True)
    _image_path(settings, map_id, _extension(record.media_type)).unlink(missing_ok=True)


def _validate_image(payload: bytes) -> tuple[str, bytes, int, int]:
    if payload.startswith(b"\x89PNG\r\n\x1a\n") or payload.startswith(b"\xff\xd8\xff"):
        array = np.frombuffer(payload, dtype=np.uint8)
        decoded = cv2.imdecode(array, cv2.IMREAD_UNCHANGED)
        if decoded is None or decoded.size == 0:
            raise HTTPException(status_code=422, detail="The image could not be decoded.")
        height, width = decoded.shape[:2]
        _check_sides(width, height)
        extension = ".png" if payload.startswith(b"\x89PNG\r\n\x1a\n") else ".jpg"
        ok, encoded = cv2.imencode(extension, decoded)
        if not ok:
            raise HTTPException(status_code=422, detail="The image could not be stored.")
        media = "image/png" if extension == ".png" else "image/jpeg"
        return media, encoded.tobytes(), int(width), int(height)
    stripped = payload.lstrip()
    if stripped.startswith(b"<svg") or stripped.startswith(b"<?xml"):
        svg, width, height = _sanitize_svg(payload)
        return "image/svg+xml", svg.encode("utf-8"), width, height
    raise HTTPException(status_code=422, detail="Reference maps must be PNG, JPEG, or a restricted SVG.")


def _sanitize_svg(payload: bytes) -> tuple[str, int, int]:
    try:
        text = payload.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise HTTPException(status_code=422, detail="SVG must be UTF-8.") from exc
    lowered = text.lower()
    if any(token in lowered for token in _BANNED_TEXT):
        raise HTTPException(status_code=422, detail="SVG contains external, script, or entity content.")
    try:
        root = ElementTree.fromstring(text)
    except ElementTree.ParseError as exc:
        raise HTTPException(status_code=422, detail="SVG is not well-formed.") from exc
    if _local(root.tag) != "svg":
        raise HTTPException(status_code=422, detail="SVG root must be svg.")
    for element in root.iter():
        tag = _local(element.tag)
        if tag not in _ALLOWED_TAGS:
            raise HTTPException(status_code=422, detail=f"SVG element {tag} is not allowed.")
        for key, value in element.attrib.items():
            attr = _local(key).lower()
            if attr not in _ALLOWED_ATTRS or attr.startswith("on"):
                raise HTTPException(status_code=422, detail=f"SVG attribute {attr} is not allowed.")
            if attr == "xmlns":
                if value != _SVG_NS:
                    raise HTTPException(status_code=422, detail="SVG namespace is not allowed.")
                continue
            if "url(" in value.lower() or "http:" in value.lower() or "https:" in value.lower():
                raise HTTPException(status_code=422, detail="SVG references external content.")
    width, height = _svg_size(root)
    _check_sides(width, height)
    return text, width, height


def _svg_size(root: ElementTree.Element) -> tuple[int, int]:
    view_box = root.attrib.get("viewBox") or root.attrib.get("viewbox")
    if view_box:
        parts = view_box.replace(",", " ").split()
        if len(parts) == 4:
            width = _length(parts[2])
            height = _length(parts[3])
            if width and height:
                return int(round(width)), int(round(height))
    width = _length(root.attrib.get("width", ""))
    height = _length(root.attrib.get("height", ""))
    if width and height:
        return int(round(width)), int(round(height))
    raise HTTPException(status_code=422, detail="SVG needs a viewBox or numeric width and height.")


def _length(value: str) -> float | None:
    text = value.strip().removesuffix("px")
    if not re.fullmatch(r"[0-9]+(\.[0-9]+)?", text):
        return None
    number = float(text)
    if number <= 0:
        return None
    return number


def _check_sides(width: int, height: int) -> None:
    if width < _MIN_SIDE or height < _MIN_SIDE or width > _MAX_SIDE or height > _MAX_SIDE:
        raise HTTPException(status_code=422, detail="Reference map dimensions are outside the supported range.")


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _extension(media_type: str) -> str:
    if media_type == "image/png":
        return "png"
    if media_type == "image/jpeg":
        return "jpg"
    return "svg"


def _meta_path(settings: Settings, map_id: str):
    if not MAP_ID_RE.fullmatch(map_id):
        raise HTTPException(status_code=400, detail="Invalid reference map id")
    base = settings.reference_map_path.resolve()
    path = (base / f"{map_id}.json").resolve()
    if path.parent != base:
        raise HTTPException(status_code=400, detail="Invalid reference map path")
    return path


def _image_path(settings: Settings, map_id: str, extension: str):
    if extension not in {"png", "jpg", "svg"}:
        raise HTTPException(status_code=400, detail="Invalid reference map image")
    base = settings.reference_map_path.resolve()
    path = (base / f"{map_id}.{extension}").resolve()
    if path.parent != base:
        raise HTTPException(status_code=400, detail="Invalid reference map path")
    return path


def _read_map(path) -> ReferenceMap:
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Reference map not found")
    try:
        record = ReferenceMap.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=422, detail="Reference map file is unreadable") from exc
    if record.id != path.stem:
        raise HTTPException(status_code=422, detail="Reference map file is unreadable")
    return record


def _write_map(path, record: ReferenceMap) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(record.model_dump_json(by_alias=True), encoding="utf-8")
    temporary.replace(path)


def _synthetic_png() -> tuple[bytes, int, int]:
    width, height = 640, 360
    image = np.zeros((height, width, 3), dtype=np.uint8)
    image[:] = (38, 28, 18)
    for x in range(0, width, 40):
        cv2.line(image, (x, 0), (x, height - 1), (120, 90, 40), 1)
    for y in range(0, height, 40):
        cv2.line(image, (0, y), (width - 1, y), (120, 90, 40), 1)
    cv2.rectangle(image, (40, 40), (600, 320), (190, 160, 80), 2)
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise HTTPException(status_code=500, detail="Synthetic reference map could not be created")
    return encoded.tobytes(), width, height
