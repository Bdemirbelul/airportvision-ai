"""Build the three-class dataset and calibrate YOLO11m.

This command downloads licensed COCO images, keeps verified airport aircraft
boxes, and writes a manifest. It does not train and does not alter the locked
18-class split.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from app.research.airportvisionnet.v1.calibrate import audit_at, choose_threshold
from app.research.airportvisionnet.v1.core3 import (
    CORE_NAMES,
    airport_records,
    calibration_role,
    coco_supervision,
    core3_config,
    core_from_coco,
    future_plan,
    interpret_record,
    select_coco,
    summarize,
)
from app.research.airportvisionnet.v1.learning_core import v15_large_config
from app.research.airportvisionnet.v1.model import AirportVisionNetV1, parameter_count

TRAIN_IMAGE_CAP = 22_000
VAL_IMAGE_CAP = 1_000
# images.cocodataset.org presents a certificate for a different hostname.
# The same official bucket is available over HTTPS at the S3 path-style URL.
# The Hugging Face file is a byte mirror used only if that bucket throttles the zip.
ANNOTATION_URLS = (
    "https://s3.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip",
    "https://huggingface.co/datasets/pcuenq/coco-2017-mirror/resolve/main/annotations_trainval2017.zip",
)


def _coco_https(url: str) -> str:
    parsed = urllib.parse.urlparse(url)
    if parsed.netloc.endswith("images.cocodataset.org"):
        return f"https://s3.amazonaws.com/images.cocodataset.org{parsed.path}"
    return url


def _request(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".partial")
    delay = 2.0
    last: Exception | None = None
    for _attempt in range(6):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "AirportVisionResearch/1.0 (dataset study; local research client)"})
            with urllib.request.urlopen(request, timeout=60) as response, temporary.open("wb") as handle:
                while True:
                    chunk = response.read(1 << 20)
                    if not chunk:
                        break
                    handle.write(chunk)
            temporary.replace(destination)
            return
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as exc:
            last = exc
            if isinstance(exc, urllib.error.HTTPError) and exc.code not in {429, 500, 503}:
                break
            time.sleep(delay)
            delay = min(delay * 2, 30)
        finally:
            if temporary.is_file() and not destination.is_file():
                temporary.unlink(missing_ok=True)
    if last is not None:
        raise last
    raise RuntimeError(f"Download failed for {url}")


def ensure_annotations(root: Path) -> tuple[Path, Path]:
    folder = root / "annotations"
    train = folder / "instances_train2017.json"
    val = folder / "instances_val2017.json"
    if train.is_file() and val.is_file():
        return train, val
    archive = root / "annotations_trainval2017.zip"
    if not archive.is_file():
        print(json.dumps({"stage": "coco-annotations"}), flush=True)
        last: Exception | None = None
        for url in ANNOTATION_URLS:
            try:
                _request(url, archive)
                last = None
                break
            except Exception as exc:  # noqa: BLE001
                last = exc
                print(json.dumps({"annotation_url_failed": url, "error": exc.__class__.__name__}), flush=True)
        if last is not None or not archive.is_file():
            raise last or RuntimeError("COCO annotations were not downloaded.")
    with zipfile.ZipFile(archive) as handle:
        for name in ("annotations/instances_train2017.json", "annotations/instances_val2017.json"):
            handle.extract(name, root)
    if not train.is_file():
        extracted = root / "annotations" / "instances_train2017.json"
        if extracted.is_file():
            return extracted, root / "annotations" / "instances_val2017.json"
    return train, val


def _indexed(payload: dict) -> tuple[list[dict], dict[int, dict[str, int]], dict[int, list[dict]], list[dict]]:
    categories = {}
    for row in payload["categories"]:
        mapped = core_from_coco(str(row.get("name") or ""))
        if mapped:
            categories[int(row["id"])] = mapped
    counts: dict[int, dict[str, int]] = defaultdict(lambda: {name: 0 for name in CORE_NAMES})
    geometry: dict[int, list[dict]] = defaultdict(list)
    images = {int(row["id"]): row for row in payload["images"]}
    for annotation in payload["annotations"]:
        name = categories.get(int(annotation.get("category_id") or -1))
        if name is None:
            continue
        image_id = int(annotation["image_id"])
        image = images.get(image_id)
        if image is None:
            continue
        width = float(image.get("width") or 0)
        height = float(image.get("height") or 0)
        bbox = annotation.get("bbox") or [0, 0, 0, 0]
        box_width = float(bbox[2])
        box_height = float(bbox[3])
        if width <= 1 or height <= 1 or box_width < 2 or box_height < 2:
            continue
        counts[image_id][name] += 1
        geometry[image_id].append(
            {
                "className": name,
                "classIndex": CORE_NAMES.index(name),
                "cx": (float(bbox[0]) + box_width / 2) / width,
                "cy": (float(bbox[1]) + box_height / 2) / height,
                "width": box_width / width,
                "height": box_height / height,
                "tier": "gold",
                "provenance": "coco-2017",
                "verified": True,
            }
        )
    present = {image_id: {name: count for name, count in rows.items() if count} for image_id, rows in counts.items()}
    return list(images.values()), present, geometry, list(payload["licenses"])


def _download_one(image: dict, folder: Path) -> dict | None:
    import hashlib

    name = str(image.get("file_name") or "")
    url = _coco_https(str(image.get("coco_url") or ""))
    if not name or not url:
        return None
    destination = folder / name
    if not destination.is_file() or destination.stat().st_size < 1000:
        try:
            _request(url, destination)
        except Exception as exc:  # noqa: BLE001
            print(json.dumps({"download_failed": name, "error": exc.__class__.__name__}), flush=True)
            return None
    digest = hashlib.sha256(destination.read_bytes()).hexdigest()
    return {**image, "path": str(destination), "sha256": digest}


def _download_images(chosen: list[dict], folder: Path) -> list[dict]:
    folder.mkdir(parents=True, exist_ok=True)
    saved = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for index, result in enumerate(pool.map(lambda image: _download_one(image, folder), chosen)):
            if result is not None:
                saved.append(result)
            if index == 0 or (index + 1) % 100 == 0:
                print(json.dumps({"downloaded": len(saved), "attempted": index + 1, "selected": len(chosen)}), flush=True)
    return saved


def coco_records(saved: list[dict], geometry: dict[int, list[dict]], split: str) -> list[dict]:
    records = []
    for image in saved:
        image_id = int(image["id"])
        boxes = list(geometry.get(image_id) or [])
        records.append(
            {
                "sha256": image["sha256"],
                "image": image["path"],
                "width": int(image.get("width") or 0),
                "height": int(image.get("height") or 0),
                "source": "coco-2017",
                "license": image["license_name"],
                "coco_id": image_id,
                "split": split,
                "sequence_id": f"coco-{split}-{image_id}",
                "domain": "general",
                "detection_supervision": "available" if boxes else "verified-empty",
                "class_supervision": coco_supervision(),
                "detection_boxes": boxes,
            }
        )
    return records


def _predict(paths: list[str], weights: Path) -> dict[str, list[dict]]:
    from ultralytics import YOLO

    model = YOLO(str(weights))
    names = {int(key): str(value) for key, value in dict(model.names).items()}
    wanted = {index: core_from_coco(name) for index, name in names.items() if core_from_coco(name)}
    predictions: dict[str, list[dict]] = {}
    results = []
    for start in range(0, len(paths), 4):
        chunk = paths[start : start + 4]
        try:
            results.extend(model.predict(chunk, imgsz=640, conf=0.15, device=0, batch=1, verbose=False, half=True, classes=list(wanted) or None))
        except RuntimeError:
            results.extend(model.predict(chunk, imgsz=640, conf=0.15, device=0, batch=1, verbose=False, half=False, classes=list(wanted) or None))
    for path, result in zip(paths, results, strict=False):
        boxes = []
        if result.boxes is not None:
            height, width = result.orig_shape
            for xyxy, score, cls in zip(result.boxes.xyxy.tolist(), result.boxes.conf.tolist(), result.boxes.cls.tolist(), strict=False):
                name = wanted.get(int(cls))
                if name is None:
                    continue
                x0, y0, x1, y1 = xyxy
                if x1 - x0 < 2 or y1 - y0 < 2:
                    continue
                boxes.append(
                    {
                        "className": name,
                        "score": float(score),
                        "cx": ((x0 + x1) / 2) / width,
                        "cy": ((y0 + y1) / 2) / height,
                        "width": (x1 - x0) / width,
                        "height": (y1 - y0) / height,
                    }
                )
        predictions[path] = boxes
    del model
    return predictions


def _calibrate(records: list[dict], weights: Path, *, source: str, class_name: str, limit: int = 160) -> dict[str, object]:
    pool = []
    for record in records:
        if record.get("source") != source or record.get("split") != "train":
            continue
        if not record["class_supervision"].get(class_name):
            continue
        boxes = [box for box in record["detection_boxes"] if box["className"] == class_name]
        if class_name != "aircraft" and not boxes:
            continue
        if not Path(str(record["image"])).is_file():
            continue
        role = calibration_role(str(record["sha256"]), "train")
        if role is None:
            continue
        pool.append({**record, "gold_boxes": boxes, "role": role})
    chosen = {"fit": [], "audit": []}
    for role in ("fit", "audit"):
        positives = [row for row in pool if row["role"] == role and row["gold_boxes"]]
        negatives = [row for row in pool if row["role"] == role and not row["gold_boxes"]]
        chosen[role] = (positives[:50] + negatives[:30])[: limit // 2]
    rows = [*chosen["fit"], *chosen["audit"]]
    if not rows or not weights.is_file():
        return {"class": class_name, "source": source, "images": 0, "admitted": False, "silver_boxes": 0}
    predictions = _predict([str(row["image"]) for row in rows], weights)
    by_hash = {str(row["sha256"]): predictions.get(str(row["image"]), []) for row in rows}
    fit = choose_threshold(by_hash, chosen["fit"], class_name)
    audited = audit_at(by_hash, chosen["audit"], class_name, float(fit["threshold"]))
    return {
        "class": class_name,
        "source": source,
        "images": len(rows),
        "fit": fit,
        "audit": audited,
        "admitted": bool(audited["admitted"]),
        "silver_boxes": 0,
        "unlabeled_same_source": 0,
    }


def _render(payload: dict) -> str:
    summary = payload["summary"]
    lines = [
        "# Three-class core dataset",
        "",
        "AirportVisionNet v1.5 Large remains the frozen 18-class detector. The three-class config changes the classification outputs only. Three-class AP50 is a separate protocol from the locked 18-class AP50.",
        "",
        f"- Images: {summary['images']}",
        f"- Training images: {summary['splits'].get('train', 0)} (target 25,000–30,000)",
        f"- Splits: {summary['splits']}",
        f"- Domains: {summary['domains']}",
        f"- Sequences: {summary['sequences']}",
        f"- Frozen parameters: {payload['frozen_parameters']}",
        f"- Three-class parameters: {payload['parameters']}",
        f"- Silver boxes: {payload['silver_boxes']}",
        f"- Training: locked",
        "",
        "## Boxes",
        "",
        "| Class | Gold | Silver | Images supervising the class |",
        "|---|---:|---:|---:|",
    ]
    for name in CORE_NAMES:
        boxes = summary["boxes"][name]
        lines.append(f"| {name} | {boxes['gold']} | {boxes['silver']} | {summary['images_supervising'][name]} |")
    lines.extend(["", "## Teacher audit", ""])
    for row in payload["calibration"]:
        audit = row.get("audit") or {}
        lines.append(
            f"- {row['class']} on {row['source']}: predictions {audit.get('predictions', 0)}, references {audit.get('references', 0)}, precision {float(audit.get('precision') or 0):.3f}, recall {float(audit.get('recall') or 0):.3f}, median IoU {float(audit.get('median_iou') or 0):.3f}, admitted {row.get('admitted')}"
        )
    deficits = payload.get("deficits") or {}
    lines.extend(["", "## Deficits", ""])
    for key, value in deficits.items():
        lines.append(f"- {key}: {value}")
    loader = payload.get("loader_test") or {}
    lines.extend(["", "## Loader", "", f"- Records interpreted: {loader.get('checked', 0)}", f"- Failures: {loader.get('failures', 0)}", "", payload["limitation"], "", "## Decisions", ""])
    for key, value in payload["decisions"].items():
        lines.append(f"- {key}: {value}")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    import torch

    backend = Path(__file__).resolve().parents[4]
    repo = backend.parent
    unified = backend / "data" / "external" / "unified" / "airport-unified-v1.0.0" / "manifest.json"
    manifest_payload = json.loads(unified.read_text(encoding="utf-8"))
    locked = {str(row.get("sha256")) for row in manifest_payload["samples"] if str(row.get("split")) in {"val", "test"}}
    airport = [row for row in airport_records(manifest_payload["samples"], locked) if Path(str(row["image"])).is_file()]
    print(json.dumps({"stage": "airport", "records": len(airport)}), flush=True)
    coco_root = backend / "data" / "external" / "sources" / "coco-2017"
    train_json, val_json = ensure_annotations(coco_root)
    print(json.dumps({"stage": "index-train"}), flush=True)
    train_images, train_counts, train_geometry, licenses = _indexed(json.loads(train_json.read_text(encoding="utf-8")))
    print(json.dumps({"stage": "index-val"}), flush=True)
    val_images, val_counts, val_geometry, _val_licenses = _indexed(json.loads(val_json.read_text(encoding="utf-8")))
    print(json.dumps({"licenses": [{"id": row.get("id"), "name": row.get("name")} for row in licenses]}), flush=True)
    train_chosen = select_coco(train_images, train_counts, licenses, max_images=TRAIN_IMAGE_CAP)
    val_chosen = select_coco(val_images, val_counts, licenses, max_images=VAL_IMAGE_CAP, person_box_target=2_000, truck_box_target=2_000, background_images=200)
    train_ids = {int(image["id"]) for image in train_chosen}
    val_ids = {int(image["id"]) for image in val_chosen}
    train_geometry = {key: value for key, value in train_geometry.items() if key in train_ids}
    val_geometry = {key: value for key, value in val_geometry.items() if key in val_ids}
    print(json.dumps({"stage": "download", "train": len(train_chosen), "val": len(val_chosen)}), flush=True)
    train_saved = _download_images(train_chosen, coco_root / "train2017")
    val_saved = _download_images(val_chosen, coco_root / "val2017")
    coco = []
    for row in coco_records(train_saved, train_geometry, "train") + coco_records(val_saved, val_geometry, "val"):
        if row["sha256"] in locked:
            continue
        coco.append(row)
    records = airport + coco
    summary = summarize(records)
    loader_failures = 0
    for record in records:
        try:
            interpreted = interpret_record(record)
        except (RuntimeError, ValueError):
            loader_failures += 1
            continue
        if interpreted["labels"] != [CORE_NAMES.index(str(box["className"])) for box in interpreted["boxes"]]:
            loader_failures += 1
    train_images = int(summary["splits"].get("train") or 0)
    deficits = {
        "training_images": max(0, 25_000 - train_images),
        "aircraft_gold": max(0, 10_000 - int(summary["boxes"]["aircraft"]["gold"])),
        "person_gold": max(0, 10_000 - int(summary["boxes"]["person"]["gold"])),
        "truck_gold": max(0, 10_000 - int(summary["boxes"]["truck"]["gold"])),
    }
    weights = backend / "data" / "models" / "yolo11m.pt"
    calibration = []
    if torch.cuda.is_available() and weights.is_file():
        print(json.dumps({"stage": "calibrate"}), flush=True)
        calibration.append(_calibrate(records, weights, source="airport-ground-operations", class_name="aircraft"))
        calibration.append(_calibrate(records, weights, source="coco-2017", class_name="person"))
        calibration.append(_calibrate(records, weights, source="coco-2017", class_name="truck"))
        calibration.append(_calibrate(records, weights, source="coco-2017", class_name="aircraft"))
    else:
        calibration.append({"class": "aircraft", "source": "unavailable", "images": 0, "admitted": False, "silver_boxes": 0})
    parameters = parameter_count(AirportVisionNetV1(core3_config()))
    frozen = parameter_count(AirportVisionNetV1(v15_large_config()))
    plan = future_plan(int(summary["splits"].get("train") or 0), parameters, 0)
    admitted = [row["class"] for row in calibration if row.get("admitted")]
    limitation = (
        "Worker annotations were not converted into person supervision. Specialist airport vehicles were not converted into trucks. "
        "Airport images supervise aircraft only, so missing person and truck boxes on those images are unlabeled, not verified background. "
        "COCO images supervise all three classes because the publisher annotated them. "
        "Silver boxes stay at zero when the audit fails or the measured images are already labeled. "
        "A three-class AP50, if one is later measured, is not an 18-class AP50."
    )
    payload = {
        "summary": summary,
        "parameters": parameters,
        "frozen_parameters": frozen,
        "silver_boxes": 0,
        "new_gold_boxes": sum(summary["boxes"][name]["gold"] for name in CORE_NAMES),
        "calibration": calibration,
        "admitted_classes": admitted,
        "plan": plan,
        "limitation": limitation,
        "deficits": deficits,
        "loader_test": {"checked": len(records), "failures": loader_failures},
        "acquisition": {
            "annotation_urls": list(ANNOTATION_URLS),
            "image_host": "https://s3.amazonaws.com/images.cocodataset.org",
            "reason": "images.cocodataset.org fails TLS hostname verification. Images come from the official bucket over the S3 HTTPS path.",
        },
        "validation_and_test_locked_18_used": False,
        "decisions": {
            "architecture_18_class": "FROZEN",
            "core3_parameters": parameters,
            "yolo_teacher": "READY" if any(row.get("images") for row in calibration) else "NOT READY",
            "automatic_silver": "NOT READY" if not admitted else "AUDIT PASSED, SILVER BOXES 0",
            "dataset": "NOT CREATED" if not records else "CREATED" if train_images >= 25_000 and not any(deficits.values()) else "PARTIAL",
            "training_readiness": "NO-GO",
            "training_authorization": "LOCKED",
            "production_promotion": "NO-GO",
            "three_class_ap50": "NOT YET VALIDATED",
            "eighteen_class_ap50": "UNCHANGED AND NOT CLAIMED",
        },
    }
    destination = backend / "data" / "external" / "core3" / "airportvision-core3-v1.0.0"
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "manifest.json").write_text(json.dumps({"version": "airportvision-core3-v1.0.0", "classes": list(CORE_NAMES), "samples": records}), encoding="utf-8")
    docs = repo / "docs" / "research"
    (docs / "airportvisionnet-core3.json").write_text(json.dumps(payload), encoding="utf-8")
    (docs / "airportvisionnet-core3.md").write_text(_render(payload), encoding="utf-8")
    print(json.dumps({"images": summary["images"], "splits": summary["splits"], "boxes": summary["boxes"], "parameters": parameters, "silver": 0, "admitted": admitted}))


if __name__ == "__main__":
    main()
