"""Measure Track 6 heading instability. Prints numbers. Does not change a threshold."""

from __future__ import annotations

import json
import math
from pathlib import Path

from app.research.formulas import compensate_motion, motion_consistency
from app.research.scene_engine import cameras_for_tracks
from app.schemas.analysis import StoredAnalysis

ROOT = Path(__file__).resolve().parents[1] / "data"
ANALYSIS = "d7296e71-372f-4271-8c63-fe25e380f9b3"


def _median(values: list[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[len(ordered) // 2]


def _mad(values: list[float]) -> float | None:
    center = _median(values)
    if center is None:
        return None
    return _median([abs(value - center) for value in values])


def _resultant(steps: list[tuple[float, float]], weights: list[float] | None = None) -> float | None:
    usable = []
    for index, (dx, dy) in enumerate(steps):
        speed = math.hypot(dx, dy)
        if speed <= 1e-6:
            continue
        weight = 1.0 if weights is None else weights[index]
        if weight <= 0:
            continue
        usable.append((dx / speed * weight, dy / speed * weight, weight))
    if len(usable) < 3:
        return None
    total_w = sum(item[2] for item in usable)
    return math.hypot(sum(item[0] for item in usable), sum(item[1] for item in usable)) / total_w


def main() -> None:
    stored = StoredAnalysis.model_validate_json((ROOT / "analyses" / f"{ANALYSIS}.json").read_text(encoding="utf-8"))
    width = stored.job.frame_width or 0
    height = stored.job.frame_height or 0
    tracks = [item for item in stored.tracks if item.track_id == "6"]
    tracks.sort(key=lambda item: (item.timestamp_sec, item.frame_index))
    cameras = cameras_for_tracks(ROOT / "uploads" / f"{stored.job.upload_id}.mp4", stored.tracks)
    centers = []
    feet = []
    boxes = []
    for item in tracks:
        cx = (item.bbox.x1 + item.bbox.x2) / 2
        cy = (item.bbox.y1 + item.bbox.y2) / 2
        centers.append((item.frame_index, item.timestamp_sec, cx, cy))
        feet.append((item.frame_index, item.timestamp_sec, cx, item.bbox.y2))
        boxes.append((item.bbox.x2 - item.bbox.x1, item.bbox.y2 - item.bbox.y1))
    dts = [centers[i][1] - centers[i - 1][1] for i in range(1, len(centers))]
    positive = [dt for dt in dts if dt > 1e-6]
    median_dt = _median(positive) or 0.0
    gaps = [dt for dt in positive if dt > 2 * median_dt]
    print(json.dumps({
        "samples": len(tracks),
        "duration_sec": centers[-1][1] - centers[0][1],
        "median_dt": median_dt,
        "min_dt": min(dts),
        "max_dt": max(dts),
        "nonpositive_dt": sum(dt <= 1e-6 for dt in dts),
        "gaps_over_twice_median": len(gaps),
        "median_box_w": _median([box[0] for box in boxes]),
        "median_box_h": _median([box[1] for box in boxes]),
        "frame": [width, height],
    }, indent=2))

    def series(points: list[tuple[int, float, float, float]], name: str) -> None:
        raw_steps = []
        comp_steps = []
        raw_disp = []
        comp_disp = []
        camera_shift = []
        residuals = []
        second_raw = []
        statuses: dict[str, int] = {}
        rms = []
        reliab = []
        for index in range(1, len(points)):
            dt = points[index][1] - points[index - 1][1]
            if dt <= 1e-6:
                continue
            dx = points[index][2] - points[index - 1][2]
            dy = points[index][3] - points[index - 1][3]
            raw_steps.append((dx / dt, dy / dt))
            raw_disp.append((dx, dy))
            camera = cameras.get(points[index][0])
            status = "unavailable" if camera is None else camera.status
            statuses[status] = statuses.get(status, 0) + 1
            if camera is not None and camera.status == "estimated" and camera.homography is not None:
                motion = compensate_motion(
                    (points[index - 1][2], points[index - 1][3]),
                    (points[index][2], points[index][3]),
                    camera,
                    dt,
                    width,
                    height,
                )
                if motion.compensated_velocity_px_s is not None:
                    vx, vy = motion.compensated_velocity_px_s
                    comp_steps.append((vx, vy))
                    comp_disp.append((vx * dt, vy * dt))
                    residuals.append(math.hypot(vx * dt, vy * dt))
                if camera.rms_residual_px is not None:
                    rms.append(camera.rms_residual_px)
                mapped = _map(camera.homography, (points[index - 1][2], points[index - 1][3]))
                if mapped is not None:
                    camera_shift.append(math.hypot(mapped[0] - points[index - 1][2], mapped[1] - points[index - 1][3]))
            if index >= 2:
                prev_dx = points[index - 1][2] - points[index - 2][2]
                prev_dy = points[index - 1][3] - points[index - 2][3]
                second_raw.append(math.hypot(dx - prev_dx, dy - prev_dy))
        net_raw = (sum(item[0] for item in raw_disp), sum(item[1] for item in raw_disp))
        net_comp = (sum(item[0] for item in comp_disp), sum(item[1] for item in comp_disp)) if comp_disp else (0.0, 0.0)
        path_raw = sum(math.hypot(*item) for item in raw_disp)
        path_comp = sum(math.hypot(*item) for item in comp_disp)
        mags = [math.hypot(*item) for item in comp_disp] or [math.hypot(*item) for item in raw_disp]
        noise = _mad(second_raw) or 0.0
        large = [(dx, dy) for dx, dy in comp_disp if math.hypot(dx, dy) > max(noise, 1.0)]
        weights = [math.hypot(*item) for item in comp_disp]
        consistency = motion_consistency(comp_steps if comp_steps else raw_steps)
        print(json.dumps({
            "anchor": name,
            "camera_status": statuses,
            "median_camera_shift_px": _median(camera_shift),
            "median_camera_rms_px": _median(rms),
            "second_difference_mad_px": noise,
            "raw_step_median_px": _median([math.hypot(*item) for item in raw_disp]),
            "comp_step_median_px": _median(mags),
            "comp_step_p10_px": sorted(mags)[max(0, len(mags) // 10)] if mags else None,
            "comp_step_p90_px": sorted(mags)[min(len(mags) - 1, (9 * len(mags)) // 10)] if mags else None,
            "net_raw_px": [round(net_raw[0], 1), round(net_raw[1], 1)],
            "net_comp_px": [round(net_comp[0], 1), round(net_comp[1], 1)],
            "path_over_net_raw": path_raw / max(math.hypot(*net_raw), 1e-6),
            "path_over_net_comp": path_comp / max(math.hypot(*net_comp), 1e-6),
            "unweighted_resultant": _resultant(comp_disp or raw_disp),
            "displacement_weighted_resultant": _resultant(comp_disp, weights) if comp_disp else None,
            "steps_above_jitter_resultant": _resultant(large),
            "steps_above_jitter": len(large),
            "comp_steps": len(comp_disp),
            "formula_consistency": consistency[0],
            "formula_resultant": consistency[1],
            "formula_speed_cv": consistency[2],
        }, indent=2))

    series(centers, "center")
    series(feet, "bottom-center")


def _map(matrix: list[list[float]], point: tuple[float, float]) -> tuple[float, float] | None:
    x_coord, y_coord = point
    denominator = matrix[2][0] * x_coord + matrix[2][1] * y_coord + matrix[2][2]
    if abs(denominator) <= 1e-12:
        return None
    return (
        (matrix[0][0] * x_coord + matrix[0][1] * y_coord + matrix[0][2]) / denominator,
        (matrix[1][0] * x_coord + matrix[1][1] * y_coord + matrix[1][2]) / denominator,
    )


if __name__ == "__main__":
    main()
