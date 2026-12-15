"""Wikimedia Commons originals for provisional annotation.

Images stay outside git. A downloaded file is not a verified label.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from html.parser import HTMLParser
from pathlib import Path

API = "https://commons.wikimedia.org/w/api.php"
USER_AGENT = "AirportVisionResearch/1.0 (dataset study; local research client)"
CANDIDATE_CATEGORIES = (
    "Ground_support_equipment",
    "Airport_vehicles",
    "Jet_bridges",
    "Pushback_tractors",
    "Aircraft_stairs",
    "Self-propelled_passenger_stairs",
    "Aircraft_cargo_loaders",
    "Ground_power_units",
    "Airport_fuel_trucks",
    "Aircraft_fuel_tankers",
    "Aircraft_fueling",
    "Airport_catering_trucks",
    "Baggage_tractors",
    "Baggage_trucks",
    "Aircraft_belt_loaders",
)
ALLOWED_MIME = {"image/jpeg", "image/png", "image/webp"}


class _Text(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []

    def handle_data(self, data: str) -> None:
        self.parts.append(data)


def plain_text(value: str) -> str:
    parser = _Text()
    parser.feed(value or "")
    return " ".join("".join(parser.parts).split())


def license_bucket(name: str) -> str | None:
    """Split a Commons license name. Unknown and non-free licenses are refused."""
    text = " ".join(name.casefold().replace("_", " ").split())
    if not text:
        return None
    if any(token in text for token in ("noncommercial", "non-commercial", " by-nc", " by nc")):
        return "research-only"
    commercial = ("cc0", "public domain", "pdm", "cc by-sa", "cc by sa")
    if any(token in text for token in commercial) or text.startswith("cc by ") or text == "cc by":
        return "commercial-eligible"
    return None


def _get(params: dict[str, str]) -> dict:
    params = {**params, "maxlag": "5"}
    query = urllib.parse.urlencode(params)
    request = urllib.request.Request(f"{API}?{query}", headers={"User-Agent": USER_AGENT})
    delay = 2.0
    for attempt in range(6):
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                payload = json.loads(response.read().decode("utf-8"))
            time.sleep(1.1)
            return payload
        except urllib.error.HTTPError as exc:
            if exc.code not in {429, 503} or attempt == 5:
                raise
            retry_after = exc.headers.get("Retry-After") if exc.headers else None
            time.sleep(float(retry_after) if retry_after and retry_after.isdigit() else delay)
            delay = min(delay * 2, 60)
    raise RuntimeError("Commons did not answer.")


def existing_categories(names: tuple[str, ...] = CANDIDATE_CATEGORIES) -> list[str]:
    titles = "|".join(f"Category:{name}" for name in names)
    payload = _get({"action": "query", "titles": titles, "format": "json"})
    found = []
    for page in payload.get("query", {}).get("pages", {}).values():
        if "missing" in page:
            continue
        title = str(page.get("title") or "")
        if title.startswith("Category:"):
            found.append(title.removeprefix("Category:").replace(" ", "_"))
    return found


def _members(category: str, limit: int) -> list[dict[str, object]]:
    collected: list[dict[str, object]] = []
    token = None
    while len(collected) < limit:
        params = {
            "action": "query",
            "list": "categorymembers",
            "cmtitle": f"Category:{category}",
            "cmtype": "file",
            "cmlimit": str(min(50, limit - len(collected))),
            "format": "json",
        }
        if token:
            params["cmcontinue"] = token
        payload = _get(params)
        collected.extend(payload.get("query", {}).get("categorymembers", []))
        token = payload.get("continue", {}).get("cmcontinue")
        if not token:
            break
    return collected[:limit]


def _imageinfo(page_ids: list[int]) -> dict[int, dict]:
    details: dict[int, dict] = {}
    for start in range(0, len(page_ids), 20):
        chunk = page_ids[start : start + 20]
        payload = _get(
            {
                "action": "query",
                "pageids": "|".join(str(page_id) for page_id in chunk),
                "prop": "imageinfo",
                "iiprop": "url|size|mime|extmetadata",
                "iiurlwidth": "960",
                "format": "json",
            }
        )
        for page_id, page in payload.get("query", {}).get("pages", {}).items():
            info = (page.get("imageinfo") or [None])[0]
            if info:
                details[int(page_id)] = {"title": page.get("title"), **info}
    return details


def _download(url: str, destination: Path) -> None:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    delay = 2.0
    for attempt in range(5):
        try:
            with urllib.request.urlopen(request, timeout=25) as response:
                destination.write_bytes(response.read())
            time.sleep(0.8)
            return
        except urllib.error.HTTPError as exc:
            if exc.code not in {429, 503} or attempt == 4:
                raise
            time.sleep(delay)
            delay = min(delay * 2, 60)


def acquire(destination: Path, *, per_category: int = 20, byte_cap: int = 12_000_000) -> dict[str, object]:
    destination.mkdir(parents=True, exist_ok=True)
    images = destination / "images"
    images.mkdir(exist_ok=True)
    categories = existing_categories()
    print({"categories": categories}, flush=True)
    prior_path = destination / "manifest.json"
    records = []
    seen_urls: set[str] = set()
    if prior_path.is_file():
        prior = json.loads(prior_path.read_text(encoding="utf-8"))
        records = list(prior.get("records") or [])
        seen_urls = {str(row.get("fileUrl")) for row in records if row.get("fileUrl")}
    known_pages = {int(row["pageId"]) for row in records}
    prior_count = len(records)
    refused = {"missing-category": len(CANDIDATE_CATEGORIES) - len(categories), "license": 0, "mime": 0, "size": 0, "download": 0}
    if prior_path.is_file():
        previous = json.loads(prior_path.read_text(encoding="utf-8")).get("refused") or {}
        for key in ("license", "mime", "size", "download"):
            refused[key] += int(previous.get(key) or 0)
    manifest = {"source": "wikimedia-commons", "images": 0, "refused": refused, "categories": categories, "records": records}
    for category in categories:
        members = _members(category, per_category * 8)
        info = _imageinfo([int(item["pageid"]) for item in members if "pageid" in item])
        kept = sum(1 for row in records if row.get("category") == category)
        for page_id, row in info.items():
            if kept >= per_category:
                break
            if page_id in known_pages:
                continue
            url = str(row.get("url") or "")
            if not url or url in seen_urls:
                continue
            mime = str(row.get("mime") or "")
            if mime not in ALLOWED_MIME:
                refused["mime"] += 1
                continue
            if int(row.get("size") or 0) > byte_cap or int(row.get("width") or 0) < 480:
                refused["size"] += 1
                continue
            metadata = row.get("extmetadata") or {}
            license_name = plain_text(str((metadata.get("LicenseShortName") or {}).get("value") or ""))
            bucket = license_bucket(license_name)
            if bucket is None:
                refused["license"] += 1
                continue
            download_url = url
            if row.get("thumburl"):
                download_url = str(row["thumburl"])
                mime = "image/jpeg"
            suffix = ".jpg" if mime == "image/jpeg" else ".png" if mime == "image/png" else ".webp"
            path = images / f"{page_id}{suffix}"
            if not path.is_file():
                try:
                    _download(download_url, path)
                except Exception:
                    refused["download"] += 1
                    continue
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            seen_urls.add(url)
            known_pages.add(page_id)
            kept += 1
            records.append(
                {
                    "pageId": page_id,
                    "title": row.get("title"),
                    "category": category,
                    "sha256": digest,
                    "relativePath": path.relative_to(destination.parent).as_posix(),
                    "sourceUrl": f"https://commons.wikimedia.org/wiki/{urllib.parse.quote(str(row.get('title') or '').replace(' ', '_'))}",
                    "fileUrl": url,
                    "license": license_name,
                    "bucket": bucket,
                    "artist": plain_text(str((metadata.get("Artist") or {}).get("value") or ""))[:240],
                    "width": row.get("width"),
                    "height": row.get("height"),
                    "verified": False,
                }
            )
            print({"kept": len(records), "category": category, "pageId": page_id, "license": license_name}, flush=True)
        if len(records) < prior_count:
            raise RuntimeError("Refusing to shrink the Commons manifest.")
        manifest = {"source": "wikimedia-commons", "images": len(records), "refused": refused, "categories": categories, "records": records}
        (destination / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return manifest


def rebuild_manifest(destination: Path, registry_path: Path) -> dict[str, object]:
    """Restore records from the committed registry, then describe files it does not list."""
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    by_id = {int(row["pageId"]): row for row in registry["records"]}
    records = []
    orphans: list[int] = []
    for path in sorted((destination / "images").glob("*")):
        if not path.is_file():
            continue
        page_id = int(path.stem)
        known = by_id.get(page_id)
        relative = path.relative_to(destination.parent).as_posix()
        if known is None:
            orphans.append(page_id)
            continue
        records.append({**known, "relativePath": relative, "verified": False, "fileUrl": known.get("sourceUrl")})
    info = _imageinfo(orphans) if orphans else {}
    refused = {"license": 0, "mime": 0, "size": 0}
    for page_id in orphans:
        row = info.get(page_id)
        if not row:
            continue
        mime = str(row.get("mime") or "")
        if mime not in ALLOWED_MIME and not row.get("thumburl"):
            refused["mime"] += 1
            continue
        metadata = row.get("extmetadata") or {}
        license_name = plain_text(str((metadata.get("LicenseShortName") or {}).get("value") or ""))
        bucket = license_bucket(license_name)
        if bucket is None:
            refused["license"] += 1
            continue
        path = next((destination / "images").glob(f"{page_id}.*"))
        records.append(
            {
                "pageId": page_id,
                "title": row.get("title"),
                "category": "recovered",
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "relativePath": path.relative_to(destination.parent).as_posix(),
                "sourceUrl": f"https://commons.wikimedia.org/wiki/{urllib.parse.quote(str(row.get('title') or '').replace(' ', '_'))}",
                "fileUrl": row.get("url"),
                "license": license_name,
                "bucket": bucket,
                "artist": plain_text(str((metadata.get("Artist") or {}).get("value") or ""))[:240],
                "width": row.get("width"),
                "height": row.get("height"),
                "verified": False,
            }
        )
    manifest = {
        "source": "wikimedia-commons",
        "images": len(records),
        "refused": refused,
        "categories": sorted({str(row.get("category")) for row in records}),
        "records": records,
    }
    (destination / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return manifest


def publish_registry(destination: Path, docs_path: Path) -> dict[str, object]:
    """Write a provenance registry. Image bytes stay outside git."""
    manifest = json.loads((destination / "manifest.json").read_text(encoding="utf-8"))
    fields = ("pageId", "title", "category", "sha256", "sourceUrl", "license", "bucket", "artist", "width", "height", "verified")
    records = [{field: row.get(field) for field in fields} for row in manifest["records"]]
    payload = {
        "source": "wikimedia-commons",
        "downloaded_images": manifest["images"],
        "categories_present": manifest["categories"],
        "categories_missing": [name for name in CANDIDATE_CATEGORIES if name not in manifest["categories"]],
        "refused": manifest["refused"],
        "commercial_eligible": sum(1 for row in records if row["bucket"] == "commercial-eligible"),
        "research_only": sum(1 for row in records if row["bucket"] == "research-only"),
        "verified_labels": 0,
        "note": "A Commons file is not an accepted training box. Aircraft belt-loader photographs are not ramp-loader labels.",
        "records": records,
    }
    docs_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def quarantine_hash_collisions(destination: Path, leakage_path: Path) -> list[int]:
    """Keep average-hash collisions with locked splits out of proposal inference.

    SHA-256 did not overlap. Hamming 0 is still quarantined because the images
    were not visually cleared. A stored Hamming-2 pair against val or test is
    quarantined too. That sample is capped and is not a complete search.
    """
    leakage = json.loads(leakage_path.read_text(encoding="utf-8"))
    pages: set[int] = set()
    for pair in leakage.get("exact_ahash_pairs") or []:
        if str(pair.get("split")) in {"val", "test"}:
            pages.add(int(pair["pageId"]))
    for pair in leakage.get("ahash_hamming_at_most_2_sample") or []:
        if str(pair.get("split")) in {"val", "test"}:
            pages.add(int(pair["pageId"]))
    manifest_path = destination / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for row in manifest["records"]:
        if int(row["pageId"]) in pages:
            row["bucket"] = "excluded-leakage"
            row["verified"] = False
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    queue_path = Path(__file__).resolve().parents[5] / "docs" / "research" / "airportvisionnet-proposal-queue.json"
    if queue_path.is_file():
        from app.research.airportvisionnet.v1.class_prompts import official_names

        queue = json.loads(queue_path.read_text(encoding="utf-8"))
        blocked = {f"commons-{page_id}" for page_id in pages}
        queue["items"] = [item for item in queue.get("items", []) if str(item.get("id")) not in blocked]
        counts = {name: 0 for name in official_names()}
        for item in queue["items"]:
            for box in item.get("proposals", []):
                name = str(box.get("className"))
                if name in counts:
                    counts[name] += 1
        queue["class_counts"] = counts
        queue["images"] = len(queue["items"])
        queue["proposals"] = sum(len(item.get("proposals", [])) for item in queue["items"])
        queue["accepted_boxes"] = 0
        queue["verified_labels"] = 0
        queue_path.write_text(json.dumps(queue), encoding="utf-8")
    return sorted(pages)


def load_records(destination: Path) -> list[tuple[str, str, Path]]:
    manifest = json.loads((destination / "manifest.json").read_text(encoding="utf-8"))
    sources = destination.parent
    return [
        (f"commons-{row['pageId']}", f"wikimedia-{row['bucket']}", sources / str(row["relativePath"]))
        for row in manifest["records"]
        if row.get("bucket") != "excluded-leakage"
    ]


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[4] / "data" / "external" / "sources" / "wikimedia-commons"
    if len(sys.argv) > 1 and sys.argv[1] == "rebuild":
        registry = Path(__file__).resolve().parents[5] / "docs" / "research" / "airportvisionnet-commons-registry.json"
        restored = rebuild_manifest(root, registry)
        print(json.dumps({"images": restored["images"], "categories": restored["categories"]}))
    elif len(sys.argv) > 1 and sys.argv[1] == "quarantine":
        leakage = Path(__file__).resolve().parents[5] / "docs" / "research" / "airportvisionnet-commons-leakage.json"
        print(json.dumps({"quarantined_pages": quarantine_hash_collisions(root, leakage)}))
    elif len(sys.argv) > 1 and sys.argv[1] == "annotate":
        from app.research.airportvisionnet.v1.assist import extend_sources

        extend_sources(load_records(root))
    else:
        result = acquire(root, per_category=8)
        print(json.dumps({"images": result["images"], "categories": result["categories"], "refused": result["refused"]}))
