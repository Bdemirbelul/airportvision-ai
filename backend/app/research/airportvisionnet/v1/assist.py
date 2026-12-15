"""Provisional boxes from Grounding DINO, Florence-2, and SAM 2.

Models run one at a time. A proposal is never a verified label.
"""

from __future__ import annotations

import gc
import hashlib
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

from app.research.airportvisionnet.v1.class_prompts import (
    RARE_CLASS_NAMES,
    apply_connection_rule,
    grounding_text,
    guide_for_phrase,
    official_names,
)
from app.research.airportvisionnet.v1.proposals import (
    box_iou,
    compare_detections,
    diverse_indexes,
    license_allows_propagation,
    path_is_blocked,
    touches,
)

DINO_ID = "IDEA-Research/grounding-dino-tiny"
FLORENCE_ID = "microsoft/Florence-2-base"
SAM_ID = "facebook/sam2-hiera-tiny"
PRIORITY_RAW = frozenset(
    {
        "gpu_unit",
        "catering_truck",
        "fuel_tanker",
        "pushback_tractor",
        "fmc_loader",
        "lavatory_truck",
        "water_truck",
        "belt_loader",
        "tow_bar",
    }
)


def _names(path: Path) -> list[str]:
    found = []
    data = path / "data.yaml"
    if not data.is_file():
        return found
    for line in data.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped.startswith("- "):
            found.append(stripped[2:].strip().strip('"'))
    return found


def _black_corners(path: Path) -> float:
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image).convert("RGB")
        width, height = image.size
        span = max(4, min(width, height) // 40)
        boxes = (
            (0, 0, span, span),
            (width - span, 0, width, span),
            (0, height - span, span, height),
            (width - span, height - span, width, height),
        )
        dark = 0
        total = 0
        for box in boxes:
            for pixel in image.crop(box).get_flattened_data():
                channels = pixel if isinstance(pixel, tuple) else (pixel,)
                total += 1
                if sum(channels[:3]) < 36:
                    dark += 1
    return dark / total if total else 1.0


def select_ground_vehicle_images(root: Path, limit: int) -> list[Path]:
    names = _names(root)
    groups: dict[str, list[Path]] = {}
    labels = root / "train" / "labels"
    images = root / "train" / "images"
    if not labels.is_dir():
        return []
    for label in labels.glob("*.txt"):
        wanted = False
        for line in label.read_text(encoding="utf-8").splitlines():
            fields = line.split()
            if not fields or not fields[0].isdigit():
                continue
            class_id = int(fields[0])
            if class_id < len(names) and names[class_id] in PRIORITY_RAW:
                wanted = True
                break
        if not wanted:
            continue
        image = images / f"{label.stem}.jpg"
        if not image.is_file() or path_is_blocked(image.as_posix()):
            continue
        groups.setdefault(label.stem.split(".rf.")[0], []).append(image)
    chosen = []
    for paths in groups.values():
        chosen.append(min(paths, key=_black_corners))
    chosen.sort(key=lambda path: path.name)
    return [chosen[index] for index in diverse_indexes(len(chosen), limit)]


def select_video_frames(manifest_path: Path, count: int = 4) -> list[tuple[str, Path]]:
    """A short licensed video span. Near-duplicate diploma stills are not a video."""
    samples = json.loads(manifest_path.read_text(encoding="utf-8"))["samples"]
    grouped: dict[str, list[dict]] = {}
    for sample in samples:
        if str(sample.get("split")) != "train" or not license_allows_propagation(str(sample.get("license") or "")):
            continue
        sequence = str(sample.get("sequence_id") or "")
        if not sequence.startswith("ground:"):
            continue
        image = Path(str(sample.get("image") or ""))
        if not image.is_file() or path_is_blocked(image.as_posix()):
            continue
        grouped.setdefault(sequence, []).append(sample)
    eligible = {key: rows for key, rows in grouped.items() if len(rows) >= 8}
    if not eligible:
        return []
    sequence = min(eligible, key=lambda key: len(eligible[key]))
    rows = sorted(eligible[sequence], key=lambda row: str(row.get("image")))
    start = max(0, len(rows) // 2 - (count * 4))
    picked = rows[start : start + count * 8 : 8][:count]
    return [(str(row.get("sha256")), Path(str(row.get("image")))) for row in picked]


def select_quarantine_images(manifest_path: Path, limit: int) -> list[tuple[str, Path]]:
    samples = json.loads(manifest_path.read_text(encoding="utf-8"))["samples"]
    grouped: dict[str, list[dict]] = {}
    for sample in samples:
        if str(sample.get("split")) != "train" or not sample.get("quarantined_boxes"):
            continue
        image = Path(str(sample.get("image") or ""))
        if not image.is_file() or path_is_blocked(image.as_posix()):
            continue
        grouped.setdefault(str(sample.get("sequence_id") or ""), []).append(sample)
    picked = []
    for sequence in sorted(grouped):
        rows = grouped[sequence]
        picked.append(rows[len(rows) // 2])
    return [
        (str(picked[index].get("sha256")), Path(str(picked[index].get("image"))))
        for index in diverse_indexes(len(picked), limit)
    ]


def _normalized(box: tuple[float, float, float, float], width: int, height: int) -> dict[str, float] | None:
    x0, y0, x1, y1 = box
    bw = (x1 - x0) / width
    bh = (y1 - y0) / height
    if bw <= 0 or bh <= 0 or bw * width < 2 or bh * height < 2:
        return None
    return {"cx": ((x0 + x1) / 2) / width, "cy": ((y0 + y1) / 2) / height, "width": bw, "height": bh}


def _phrase_box(phrase: str, box: dict[str, float], score: float, model: str, aircraft: list[dict[str, float]]) -> dict[str, object] | None:
    guide = guide_for_phrase(phrase)
    if guide is None:
        return None
    touches_aircraft = any(touches(box, other) for other in aircraft)
    class_name = apply_connection_rule(guide.name, touches_aircraft)
    if class_name is None:
        return None
    return {"className": class_name, "score": score, "model": model, "phrase": phrase, **box}


def _move(batch: object, device: str, dtype: object) -> object:
    import torch

    moved = {}
    for key, value in batch.items():  # type: ignore[attr-defined]
        if isinstance(value, torch.Tensor):
            moved[key] = value.to(device=device, dtype=dtype) if value.is_floating_point() else value.to(device)
        else:
            moved[key] = value
    return moved


def _release() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        return


def detect_grounding_dino(paths: list[Path], device: str) -> dict[str, list[dict[str, object]]]:
    import torch
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

    dtype = torch.float16 if device == "cuda" else torch.float32
    processor = AutoProcessor.from_pretrained(DINO_ID)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(DINO_ID, dtype=dtype).to(device)
    model.eval()
    text = grounding_text()
    found: dict[str, list[dict[str, object]]] = {}
    for path in paths:
        image = Image.open(path).convert("RGB")
        width, height = image.size
        inputs = _move(processor(images=image, text=text, return_tensors="pt"), device, dtype)
        with torch.inference_mode():
            outputs = model(**inputs)
        results = processor.post_process_grounded_object_detection(
            outputs,
            inputs["input_ids"],
            threshold=0.30,
            text_threshold=0.25,
            target_sizes=[(height, width)],
        )[0]
        labels = results["text_labels"] if "text_labels" in results else results["labels"]
        raw = []
        for score, label, xyxy in zip(results["scores"], labels, results["boxes"], strict=False):
            normal = _normalized(tuple(float(value) for value in xyxy.tolist()), width, height)
            if normal is None:
                continue
            raw.append((str(label), normal, float(score)))
        aircraft = []
        pending = []
        for phrase, normal, score in raw:
            guide = guide_for_phrase(phrase)
            if guide is not None and guide.name == "aircraft":
                aircraft.append(normal)
            pending.append((phrase, normal, score))
        detections = []
        for phrase, normal, score in pending:
            parsed = _phrase_box(phrase, normal, score, "grounding-dino-tiny", aircraft)
            if parsed is not None:
                detections.append(parsed)
        found[path.as_posix()] = detections
        image.close()
    del model, processor
    _release()
    return found


def detect_florence(paths: list[Path], device: str) -> dict[str, list[dict[str, object]]]:
    import torch
    from transformers import AutoModelForCausalLM, AutoProcessor

    dtype = torch.float16 if device == "cuda" else torch.float32
    from transformers import PretrainedConfig, PreTrainedTokenizerBase

    if "additional_special_tokens" not in PreTrainedTokenizerBase.__dict__:
        PreTrainedTokenizerBase.additional_special_tokens = property(
            lambda self: list(getattr(self, "extra_special_tokens", []) or [])
        )
    if not getattr(PretrainedConfig, "_airportvision_bos", False):
        original_init = PretrainedConfig.__init__

        def patched_config_init(self, *args, _orig=original_init, **kwargs):
            _orig(self, *args, **kwargs)
            if type(self).__name__ == "Florence2LanguageConfig" and "forced_bos_token_id" not in self.__dict__:
                object.__setattr__(self, "forced_bos_token_id", kwargs.get("forced_bos_token_id"))

        PretrainedConfig.__init__ = patched_config_init
        PretrainedConfig._airportvision_bos = True
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    model_cls = get_class_from_dynamic_module("modeling_florence2.Florence2ForConditionalGeneration", FLORENCE_ID)
    model_cls._supports_sdpa = False
    model_cls._supports_flash_attn = False
    model_cls._supports_flex_attn = False
    processor = AutoProcessor.from_pretrained(FLORENCE_ID, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        FLORENCE_ID,
        trust_remote_code=True,
        dtype=dtype,
        attn_implementation="eager",
    ).to(device)
    model.eval()
    language = getattr(model, "language_model", None)
    if language is not None:
        shared = language.model.shared.weight
        language.model.encoder.embed_tokens.weight = shared
        language.model.decoder.embed_tokens.weight = shared
        language.lm_head.weight = shared
        for config in (model.config, language.config):
            if "forced_bos_token_id" in config.__dict__:
                object.__setattr__(config, "forced_bos_token_id", None)
    prompt = "<OPEN_VOCABULARY_DETECTION>" + grounding_text(RARE_CLASS_NAMES + ("aircraft",))
    found: dict[str, list[dict[str, object]]] = {}
    for path in paths:
        image = Image.open(path).convert("RGB").resize((768, 768))
        width, height = image.size
        batch = processor(text=prompt, images=image, return_tensors="pt")
        original = {key: batch.pop(key) for key in list(batch) if key not in {"input_ids", "pixel_values", "attention_mask"}}
        inputs = _move(batch, device, dtype)
        with torch.inference_mode():
            generated = model.generate(**inputs, max_new_tokens=256)
        decoded = processor.batch_decode(generated, skip_special_tokens=False)[0]
        del original
        parsed = processor.post_process_generation(decoded, task="<OPEN_VOCABULARY_DETECTION>", image_size=(width, height))
        payload = parsed.get("<OPEN_VOCABULARY_DETECTION>", {})
        boxes = payload.get("bboxes", [])
        labels = payload.get("bboxes_labels", payload.get("labels", []))
        pending = []
        aircraft = []
        for label, xyxy in zip(labels, boxes, strict=False):
            normal = _normalized(tuple(float(value) for value in xyxy), width, height)
            if normal is None:
                continue
            guide = guide_for_phrase(str(label))
            if guide is not None and guide.name == "aircraft":
                aircraft.append(normal)
            pending.append((str(label), normal))
        detections = []
        for phrase, normal in pending:
            parsed_box = _phrase_box(phrase, normal, 0.5, "florence-2-base", aircraft)
            if parsed_box is not None:
                detections.append(parsed_box)
        found[path.as_posix()] = detections
        image.close()
    del model, processor
    _release()
    return found


def _xyxy(item: dict[str, object], width: int, height: int) -> list[float]:
    return [
        (float(item["cx"]) - float(item["width"]) / 2) * width,
        (float(item["cy"]) - float(item["height"]) / 2) * height,
        (float(item["cx"]) + float(item["width"]) / 2) * width,
        (float(item["cy"]) + float(item["height"]) / 2) * height,
    ]


def _mask_bounds(mask: object, width: int, height: int) -> dict[str, float] | None:
    import torch

    region = mask
    while getattr(region, "ndim", 0) > 2:
        region = region[0]
    ys, xs = torch.where(region > 0)
    if len(xs) == 0:
        return None
    return _normalized((float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())), width, height)


def _load_sam(device: str):
    import torch
    from transformers import Sam2VideoModel, Sam2VideoProcessor

    dtype = torch.float16 if device == "cuda" else torch.float32
    processor = Sam2VideoProcessor.from_pretrained(SAM_ID)
    model = Sam2VideoModel.from_pretrained(SAM_ID, dtype=dtype).to(device)
    model.eval()
    return processor, model, dtype


def _track(processor: object, model: object, frames: list[Image.Image], boxes: list[list[float]], device: str, dtype: object) -> list[list[object]]:
    session = processor.init_video_session(video=frames, inference_device=device, dtype=dtype)  # type: ignore[attr-defined]
    processor.add_inputs_to_inference_session(  # type: ignore[attr-defined]
        session,
        frame_idx=0,
        obj_ids=list(range(len(boxes))),
        input_boxes=[boxes],
    )
    tracked: list[list[object]] = []
    sizes = [(int(session.video_height), int(session.video_width))]
    for output in model.propagate_in_video_iterator(session, start_frame_idx=0, max_frame_num_to_track=len(frames)):  # type: ignore[attr-defined]
        pred = output.pred_masks
        if pred is None:
            tracked.append([])
            continue
        pred = pred.detach().float().cpu()
        if pred.ndim == 3:
            pred = pred.unsqueeze(1)
        if pred.ndim == 4:
            pred = pred.unsqueeze(0)
        masks = processor.post_process_masks(pred, sizes)  # type: ignore[attr-defined]
        tracked.append(list(masks[0]))
    return tracked


def refine_sam2(paths: list[Path], proposals: dict[str, list[dict[str, object]]], device: str) -> None:
    processor, model, dtype = _load_sam(device)
    for path in paths:
        boxes = [item for item in proposals.get(path.as_posix(), []) if item["agreement"] != "conflict"]
        if not boxes:
            continue
        image = Image.open(path).convert("RGB")
        width, height = image.size
        tracked = _track(processor, model, [image], [_xyxy(item, width, height) for item in boxes], device, dtype)
        masks = tracked[0] if tracked else []
        for item, mask in zip(boxes, masks, strict=False):
            refined = _mask_bounds(mask, width, height)
            if refined is None:
                item["boundary"] = "empty-mask"
                continue
            if box_iou(item, refined) < 0.3:  # type: ignore[arg-type]
                item["boundary"] = "disagrees-with-mask"
                continue
            item.update(refined)
            item["boundary"] = "sam2"
            item["models"] = sorted(set(item["models"]) | {"sam2-hiera-tiny"})  # type: ignore[arg-type]
        image.close()
    del model, processor
    _release()


def propagate_sequence(frames: list[Path], proposals: dict[str, list[dict[str, object]]], device: str) -> int:
    """Carry detector seeds across a licensed frame span. The copies stay unverified."""
    if len(frames) < 2:
        return 0
    seeds = [
        item
        for item in proposals.get(frames[0].as_posix(), [])
        if item["agreement"] in {"multi-model", "single-model"} and item["className"] in RARE_CLASS_NAMES
    ][:3]
    if not seeds:
        return 0
    processor, model, dtype = _load_sam(device)
    images = [Image.open(frame).convert("RGB") for frame in frames]
    width, height = images[0].size
    tracked = _track(processor, model, images, [_xyxy(item, width, height) for item in seeds], device, dtype)
    written = 0
    for frame, image, masks in zip(frames[1:], images[1:], tracked[1:], strict=False):
        for seed, mask in zip(seeds, masks, strict=False):
            refined = _mask_bounds(mask, image.width, image.height)
            if refined is None or box_iou(seed, refined) < 0.2:  # type: ignore[arg-type]
                continue
            proposals.setdefault(frame.as_posix(), []).append(
                {
                    **refined,
                    "className": seed["className"],
                    "score": float(seed["score"]) * 0.5,
                    "models": ["sam2-hiera-tiny"],
                    "agreement": "propagated",
                    "origin": "detector",
                    "verified": False,
                    "propagated": True,
                    "boundary": "sam2-propagated",
                }
            )
            written += 1
    for image in images:
        image.close()
    del model, processor
    _release()
    return written


def _contact_sheet(items: list[tuple[Path, list[dict[str, object]]]], destination: Path) -> None:
    if not items:
        return
    tile = 320
    columns = 4
    rows = (len(items) + columns - 1) // columns
    canvas = Image.new("RGB", (columns * tile, rows * tile), (12, 18, 32))
    for index, (path, boxes) in enumerate(items[: columns * rows]):
        with Image.open(path) as image:
            frame = ImageOps.exif_transpose(image).convert("RGB")
            frame.thumbnail((tile, tile))
            draw = ImageDraw.Draw(frame)
            scale_x = frame.width / image.width
            scale_y = frame.height / image.height
            for box in boxes[:4]:
                x0 = (float(box["cx"]) - float(box["width"]) / 2) * image.width * scale_x
                y0 = (float(box["cy"]) - float(box["height"]) / 2) * image.height * scale_y
                x1 = (float(box["cx"]) + float(box["width"]) / 2) * image.width * scale_x
                y1 = (float(box["cy"]) + float(box["height"]) / 2) * image.height * scale_y
                draw.rectangle((x0, y0, x1, y1), outline=(250, 204, 21), width=2)
            left = (index % columns) * tile
            top = (index // columns) * tile
            canvas.paste(frame, (left, top))
    destination.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(destination, quality=70)


def build_queue(
    records: list[tuple[str, str, Path]],
    proposals: dict[str, list[dict[str, object]]],
    sources_root: Path,
) -> dict[str, object]:
    items = []
    counts: dict[str, int] = {name: 0 for name in official_names()}
    root = sources_root.resolve()
    for image_id, source, path in records:
        boxes = proposals.get(path.as_posix(), [])
        resolved = path.resolve()
        relative = resolved.relative_to(root).as_posix()
        if path_is_blocked(relative):
            raise RuntimeError(f"{relative} is not an annotation source.")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        with Image.open(path) as image:
            width, height = image.size
        kept = []
        for box in boxes:
            name = str(box["className"])
            if name not in counts:
                continue
            counts[name] += 1
            kept.append(box)
        items.append(
            {
                "id": image_id or digest,
                "sha256": digest,
                "source": source,
                "relativePath": relative,
                "width": width,
                "height": height,
                "proposals": kept,
                "verified": False,
            }
        )
    return {
        "verified_labels": 0,
        "accepted_boxes": 0,
        "images": len(items),
        "proposals": sum(len(item["proposals"]) for item in items),
        "class_counts": counts,
        "items": items,
    }


def _write_report(path: Path, queue: dict[str, object]) -> None:
    agreements: dict[str, int] = {}
    boundaries: dict[str, int] = {}
    for item in queue["items"]:  # type: ignore[index]
        for box in item["proposals"]:
            agreement = str(box.get("agreement") or "unknown")
            boundary = str(box.get("boundary") or "box-only")
            agreements[agreement] = agreements.get(agreement, 0) + 1
            boundaries[boundary] = boundaries.get(boundary, 0) + 1
    counts = queue["class_counts"]  # type: ignore[assignment]
    lines = [
        "# Annotation assistants",
        "",
        "Detector boxes in this file are provisional. Model agreement is not a reviewed label, and no successor training manifest was created.",
        "",
        f"- Images processed: {queue['images']}",
        f"- Proposals: {queue['proposals']}",
        f"- Accepted boxes: {queue['accepted_boxes']}",
        f"- Successor manifest: {queue['successor_manifest']}",
        f"- Training: locked",
        "",
        "## Agreement",
        "",
    ]
    for name, count in sorted(agreements.items()):
        lines.append(f"- {name}: {count}")
    lines.extend(["", "## Boundaries", ""])
    for name, count in sorted(boundaries.items()):
        lines.append(f"- {name}: {count}")
    lines.extend(["", "## Class counts", ""])
    for name, count in counts.items():
        if count:
            lines.append(f"- {name}: {count}")
    lines.extend(["", "## Model status", "", "```json", json.dumps(queue["model_status"], indent=2), "```", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def run(ground_limit: int = 24, quarantine_limit: int = 12) -> dict[str, object]:
    import torch

    backend = Path(__file__).resolve().parents[4]
    sources = backend / "data" / "external" / "sources"
    manifest = backend / "data" / "external" / "unified" / "airport-unified-v1.0.0" / "manifest.json"
    repo = backend.parent
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ground = select_ground_vehicle_images(sources / "airport-ground-vehicles-v2", ground_limit)
    quarantine = select_quarantine_images(manifest, quarantine_limit)
    video = select_video_frames(manifest)
    records = [(path.stem.split(".rf.")[0], "airport-ground-vehicles", path) for path in ground]
    records.extend((image_id, "quarantine-train", path) for image_id, path in quarantine)
    seen = {path.resolve() for _image_id, _source, path in records}
    for image_id, path in video:
        if path.resolve() not in seen:
            records.append((image_id, "licensed-video-span", path))
            seen.add(path.resolve())
    paths = [path for _image_id, _source, path in records]
    status: dict[str, object] = {
        "device": device,
        "images": len(paths),
        "licenses": {
            "IDEA-Research/grounding-dino-tiny": "Apache-2.0",
            "microsoft/Florence-2-base": "MIT",
            "facebook/sam2-hiera-tiny": "Apache-2.0",
        },
        "precision": "float16" if device == "cuda" else "float32",
        "vram_policy": "one model resident at a time",
    }
    proposals: dict[str, list[dict[str, object]]] = {path.as_posix(): [] for path in paths}
    try:
        dino = detect_grounding_dino(paths, device)
        status["grounding_dino"] = "ran"
    except Exception as exc:  # noqa: BLE001
        dino = {}
        status["grounding_dino"] = f"failed: {exc.__class__.__name__}: {exc}"
    try:
        florence = detect_florence(paths, device)
        status["florence"] = "ran"
    except Exception as exc:  # noqa: BLE001
        florence = {}
        status["florence"] = f"failed: {exc.__class__.__name__}: {exc}"
    for path in paths:
        key = path.as_posix()
        proposals[key] = compare_detections([*dino.get(key, []), *florence.get(key, [])])
    try:
        refine_sam2(paths, proposals, device)
        status["sam2"] = "ran"
    except Exception as exc:  # noqa: BLE001
        status["sam2"] = f"failed: {exc.__class__.__name__}: {exc}"
    sequence = [path for _image_id, source, path in records if source == "licensed-video-span"]
    if len(sequence) >= 2 and status.get("sam2") == "ran":
        try:
            status["propagated_boxes"] = propagate_sequence(sequence, proposals, device)
            status["propagation"] = "ran"
        except Exception as exc:  # noqa: BLE001
            status["propagation"] = f"failed: {exc.__class__.__name__}: {exc}"
    else:
        status["propagation"] = "skipped"
    queue = build_queue(records, proposals, sources)
    queue["model_status"] = status
    queue["training_authorized"] = False
    queue["successor_manifest"] = "not-created"
    destination = repo / "docs" / "research"
    (destination / "airportvisionnet-proposal-queue.json").write_text(json.dumps(queue), encoding="utf-8")
    _write_report(destination / "airportvisionnet-annotation-assist.md", queue)
    sheet_items = [(path, proposals.get(path.as_posix(), [])) for _image_id, _source, path in records if proposals.get(path.as_posix())]
    _contact_sheet(sheet_items[:12], destination / "airportvisionnet-proposal-contacts" / "assistants.jpg")
    print(json.dumps({"images": queue["images"], "proposals": queue["proposals"], "status": status, "classes": queue["class_counts"]}))
    return queue


def extend_sources(records: list[tuple[str, str, Path]]) -> dict[str, object]:
    """Run the assistants on new files and append provisional boxes to the queue."""
    import torch

    backend = Path(__file__).resolve().parents[4]
    sources = backend / "data" / "external" / "sources"
    repo = backend.parent
    destination = repo / "docs" / "research"
    queue_path = destination / "airportvisionnet-proposal-queue.json"
    existing = json.loads(queue_path.read_text(encoding="utf-8")) if queue_path.is_file() else {"items": []}
    known = {str(item.get("sha256")) for item in existing.get("items", [])}
    manifest = backend / "data" / "external" / "unified" / "airport-unified-v1.0.0" / "manifest.json"
    occupied: set[str] = set()
    if manifest.is_file():
        occupied = {str(sample.get("sha256")) for sample in json.loads(manifest.read_text(encoding="utf-8"))["samples"]}
    fresh: list[tuple[str, str, Path]] = []
    skipped_overlap = 0
    for image_id, source, path in records:
        if not path.is_file() or path_is_blocked(path.as_posix()):
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest in occupied:
            skipped_overlap += 1
            continue
        if digest in known:
            continue
        known.add(digest)
        fresh.append((image_id, source, path))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    status: dict[str, object] = {"device": device, "new_images": len(fresh), "skipped_existing_hash": skipped_overlap}
    proposals: dict[str, list[dict[str, object]]] = {path.as_posix(): [] for _image_id, _source, path in fresh}
    paths = [path for _image_id, _source, path in fresh]
    if paths:
        try:
            dino = detect_grounding_dino(paths, device)
            status["grounding_dino"] = "ran"
        except Exception as exc:  # noqa: BLE001
            dino = {}
            status["grounding_dino"] = f"failed: {exc.__class__.__name__}: {exc}"
        try:
            florence = detect_florence(paths, device)
            status["florence"] = "ran"
        except Exception as exc:  # noqa: BLE001
            florence = {}
            status["florence"] = f"failed: {exc.__class__.__name__}: {exc}"
        for path in paths:
            key = path.as_posix()
            proposals[key] = compare_detections([*dino.get(key, []), *florence.get(key, [])])
        try:
            refine_sam2(paths, proposals, device)
            status["sam2"] = "ran"
        except Exception as exc:  # noqa: BLE001
            status["sam2"] = f"failed: {exc.__class__.__name__}: {exc}"
    added = build_queue(fresh, proposals, sources) if fresh else {"items": []}
    items = [*existing.get("items", []), *added.get("items", [])]
    counts = {name: 0 for name in official_names()}
    for item in items:
        for box in item.get("proposals", []):
            name = str(box.get("className"))
            if name in counts:
                counts[name] += 1
    queue = {
        "verified_labels": 0,
        "accepted_boxes": 0,
        "images": len(items),
        "proposals": sum(len(item.get("proposals", [])) for item in items),
        "class_counts": counts,
        "items": items,
        "model_status": {**existing.get("model_status", {}), "extension": status},
        "training_authorized": False,
        "successor_manifest": "not-created",
    }
    queue_path.write_text(json.dumps(queue), encoding="utf-8")
    sheet = [(path, proposals.get(path.as_posix(), [])) for _image_id, _source, path in fresh if proposals.get(path.as_posix())]
    _contact_sheet(sheet[:12], destination / "airportvisionnet-proposal-contacts" / "commons.jpg")
    print(json.dumps({"images": queue["images"], "proposals": queue["proposals"], "extension": status}))
    return queue


def proposal_image(queue_path: Path, image_id: str, sources_root: Path) -> Path:
    queue = json.loads(queue_path.read_text(encoding="utf-8"))
    match = next((item for item in queue["items"] if item["id"] == image_id or item["sha256"] == image_id), None)
    if match is None:
        raise FileNotFoundError(image_id)
    path = (sources_root / str(match["relativePath"])).resolve()
    root = sources_root.resolve()
    if root not in path.parents or path_is_blocked(path.as_posix()) or not path.is_file():
        raise FileNotFoundError(image_id)
    return path


if __name__ == "__main__":
    run()
