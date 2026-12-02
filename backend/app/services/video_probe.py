from pathlib import Path

from app.schemas.upload import VideoProbe


def probe_video(path: Path) -> tuple[VideoProbe | None, str | None]:
    """Read container metadata with OpenCV. Failure does not reject the upload."""
    import cv2

    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            return None, "OpenCV could not open this MP4. The file was stored anyway and was not analyzed."
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0)
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    finally:
        capture.release()

    if width <= 0 or height <= 0:
        return None, "OpenCV could not read a video frame size. The file was stored anyway and was not analyzed."

    duration = frame_count / fps if fps > 0 and frame_count > 0 else None
    return (
        VideoProbe(width=width, height=height, fps=fps, frame_count=frame_count, duration_sec=duration),
        None,
    )
