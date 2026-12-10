"""Research tracker.

This is not the production ByteTrack integration. Tracks carry image-plane
velocity from the Kalman state. ``world_velocity`` stays ``None`` unless the
caller passes a homography. Occluded tracks are predicted until ``max_missed``
and can be recovered by a later association.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from app.research.airportvisionnet.v1.geometry import aligned_iou
from app.research.airportvisionnet.v1.scene.zones import apply_homography
from app.research.airportvisionnet.v1.tracking.associate import linear_sum_assignment
from app.research.airportvisionnet.v1.tracking.kalman import KalmanCV


@dataclass
class Track:
    track_id: int
    box: torch.Tensor
    score: float
    label: int
    timestamp: float
    hits: int
    missed: int
    state: str
    image_velocity: torch.Tensor
    world_velocity: torch.Tensor | None
    history: list[tuple[float, torch.Tensor]] = field(default_factory=list)
    kalman: KalmanCV | None = None
    width: float = 0.0
    height: float = 0.0


def _box_from_state(track: Track) -> torch.Tensor:
    assert track.kalman is not None
    cx, cy = track.kalman.position.tolist()
    return torch.tensor(
        [cx - track.width * 0.5, cy - track.height * 0.5, cx + track.width * 0.5, cy + track.height * 0.5],
        dtype=torch.float32,
    )


class ResearchTracker:
    def __init__(self, iou_weight: float = 1.0, motion_weight: float = 0.02, gate_px: float = 80.0, max_missed: int = 5, min_hits: int = 2) -> None:
        self.iou_weight = iou_weight
        self.motion_weight = motion_weight
        self.gate_px = gate_px
        self.max_missed = max_missed
        self.min_hits = min_hits
        self.tracks: list[Track] = []
        self._next_id = 1
        self.last_timestamp: float | None = None

    def update(
        self,
        boxes: torch.Tensor,
        scores: torch.Tensor,
        labels: torch.Tensor,
        timestamp: float,
        homography: torch.Tensor | None = None,
    ) -> list[Track]:
        boxes = boxes.float()
        dt = 1.0 if self.last_timestamp is None else max(timestamp - self.last_timestamp, 1.0e-3)
        for track in self.tracks:
            assert track.kalman is not None
            track.kalman.predict(dt)
            track.box = _box_from_state(track)
            track.image_velocity = track.kalman.image_velocity.float() / 1.0
        matched_tracks: set[int] = set()
        matched_detections: set[int] = set()
        if self.tracks and boxes.numel():
            cost = self._cost(boxes)
            rows, cols = linear_sum_assignment(cost)
            for row, col in zip(rows.tolist(), cols.tolist()):
                if float(cost[row, col]) >= 1.0e5:
                    continue
                self._update_track(self.tracks[row], boxes[col], float(scores[col]), int(labels[col]), timestamp, homography, dt)
                matched_tracks.add(row)
                matched_detections.add(col)
        for index, track in enumerate(self.tracks):
            if index in matched_tracks:
                continue
            track.missed += 1
            track.state = "lost"
            track.timestamp = timestamp
            track.world_velocity = None
        for index in range(boxes.shape[0]):
            if index in matched_detections:
                continue
            self._start(boxes[index], float(scores[index]), int(labels[index]), timestamp)
        self.tracks = [track for track in self.tracks if track.missed <= self.max_missed]
        self.last_timestamp = timestamp
        return [track for track in self.tracks if track.state != "deleted"]

    def _cost(self, boxes: torch.Tensor) -> torch.Tensor:
        track_boxes = torch.stack([track.box for track in self.tracks])
        iou = aligned_iou_matrix(track_boxes, boxes)
        track_centers = torch.stack([track.kalman.position.float() for track in self.tracks])  # type: ignore[union-attr]
        det_centers = torch.stack(((boxes[:, 0] + boxes[:, 2]) * 0.5, (boxes[:, 1] + boxes[:, 3]) * 0.5), dim=1)
        distance = (track_centers[:, None, :] - det_centers[None, :, :]).norm(dim=-1)
        cost = self.iou_weight * (1.0 - iou) + self.motion_weight * distance
        return torch.where((iou <= 0) & (distance > self.gate_px), torch.full_like(cost, 1.0e6), cost)

    def _update_track(self, track: Track, box: torch.Tensor, score: float, label: int, timestamp: float, homography: torch.Tensor | None, dt: float) -> None:
        assert track.kalman is not None
        previous = track.kalman.position.clone()
        cx = float((box[0] + box[2]) * 0.5)
        cy = float((box[1] + box[3]) * 0.5)
        track.kalman.update(cx, cy)
        track.width = float(box[2] - box[0])
        track.height = float(box[3] - box[1])
        track.box = box.detach().float().clone()
        track.score = score
        track.label = label
        track.timestamp = timestamp
        track.hits += 1
        track.missed = 0
        track.state = "confirmed" if track.hits >= self.min_hits else "tentative"
        track.image_velocity = track.kalman.image_velocity.float()
        track.world_velocity = None if homography is None else (apply_homography(track.kalman.position.float().view(1, 2), homography)[0] - apply_homography(previous.float().view(1, 2), homography)[0]) / dt
        track.history.append((timestamp, track.box.clone()))

    def _start(self, box: torch.Tensor, score: float, label: int, timestamp: float) -> None:
        cx = float((box[0] + box[2]) * 0.5)
        cy = float((box[1] + box[3]) * 0.5)
        kalman = KalmanCV(cx, cy)
        track = Track(
            track_id=self._next_id,
            box=box.detach().float().clone(),
            score=score,
            label=label,
            timestamp=timestamp,
            hits=1,
            missed=0,
            state="tentative",
            image_velocity=torch.zeros(2),
            world_velocity=None,
            history=[(timestamp, box.detach().float().clone())],
            kalman=kalman,
            width=float(box[2] - box[0]),
            height=float(box[3] - box[1]),
        )
        self._next_id += 1
        self.tracks.append(track)


def aligned_iou_matrix(first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
    if first.numel() == 0 or second.numel() == 0:
        return first.new_zeros((first.shape[0], second.shape[0]))
    lt = torch.maximum(first[:, None, :2], second[None, :, :2])
    rb = torch.minimum(first[:, None, 2:], second[None, :, 2:])
    inter = (rb - lt).clamp(min=0).prod(dim=-1)
    area_first = (first[:, 2] - first[:, 0]).clamp(min=0) * (first[:, 3] - first[:, 1]).clamp(min=0)
    area_second = (second[:, 2] - second[:, 0]).clamp(min=0) * (second[:, 3] - second[:, 1]).clamp(min=0)
    return inter / (area_first[:, None] + area_second[None, :] - inter).clamp(min=1e-6)


def motion_association_demo(first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
    """IoU of paired boxes. Exposed for tests that check the overlap term directly."""
    return aligned_iou(first, second)
