"""Create a short H.264 test pattern for the dashboard player.

This is not surveillance footage. The API does not need this script.
Install the generator dependency once if it is missing:

    .\\.venv\\Scripts\\python -m pip install imageio-ffmpeg
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "frontend" / "public" / "samples" / "test-pattern.mp4"


def main() -> None:
    try:
        import imageio_ffmpeg
    except ImportError as exc:
        raise SystemExit("Install imageio-ffmpeg in the backend virtual environment first.") from exc

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    command = [
        ffmpeg,
        "-y",
        "-f",
        "lavfi",
        "-i",
        "testsrc=size=640x360:rate=24",
        "-t",
        "12",
        "-pix_fmt",
        "yuv420p",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "28",
        "-movflags",
        "+faststart",
        str(OUTPUT),
    ]
    completed = subprocess.run(command, check=False)
    if completed.returncode != 0:
        raise SystemExit(f"ffmpeg exited with {completed.returncode}")
    data = OUTPUT.read_bytes()
    if len(data) < 12 or data[4:8] != b"ftyp":
        raise SystemExit("Generated file is missing an ftyp box")
    print(f"Wrote {OUTPUT} ({len(data)} bytes)")


if __name__ == "__main__":
    main()
