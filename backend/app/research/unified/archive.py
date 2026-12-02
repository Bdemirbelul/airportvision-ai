"""Safe, resumable extraction of a COCO zip.

The original archive is only read. A path that escapes the destination is
rejected before any file is written. A completed extraction with the same
SHA-256 is left in place.
"""

from __future__ import annotations

import hashlib
import zipfile
from pathlib import Path


class ArchiveError(ValueError):
    """The archive cannot be extracted safely."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inspect_zip(path: Path) -> dict[str, object]:
    path = Path(path)
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        unsafe = [name for name in names if _escapes(name)]
    return {
        "name": path.name,
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
        "entries": len(names),
        "unsafePaths": unsafe,
    }


def extract_zip(path: Path, destination: Path) -> dict[str, object]:
    """Extract path into destination once.

    A second call with the same checksum returns the existing directory.
    A different checksum already present at destination is an error.
    """
    path = Path(path)
    destination = Path(destination)
    info = inspect_zip(path)
    if info["unsafePaths"]:
        raise ArchiveError(f"{path.name} contains a path that leaves the destination.")
    marker = destination / ".sha256"
    if marker.is_file():
        recorded = marker.read_text(encoding="utf-8").strip()
        if recorded == info["sha256"]:
            info["extracted"] = False
            info["destination"] = str(destination)
            return info
        raise ArchiveError(f"{destination} already holds a different archive.")
    destination.mkdir(parents=True, exist_ok=True)
    root = destination.resolve()
    with zipfile.ZipFile(path) as archive:
        for member in archive.infolist():
            if member.is_dir() or _escapes(member.filename):
                continue
            target = (destination / member.filename).resolve()
            if root not in target.parents and target != root:
                raise ArchiveError(f"Refusing to write {member.filename}.")
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(member) as source, target.open("wb") as output:
                output.write(source.read())
    marker.write_text(str(info["sha256"]) + "\n", encoding="utf-8")
    info["extracted"] = True
    info["destination"] = str(destination)
    return info


def _escapes(name: str) -> bool:
    if not name or name.startswith(("/", "\\")):
        return True
    parts = Path(name).parts
    return any(part == ".." for part in parts)
