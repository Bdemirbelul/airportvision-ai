"""Per-level, per-stream temporal memory.

Stored features are detached by default, so a backward pass does not travel
through earlier frames. A future trainer can set ``detach_memory=False`` to
keep a one-step graph. Memory holds one previous map per level, so it does
not grow with the length of the video. Streams do not share that map.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn

from app.research.airportvisionnet.v1.temporal import TemporalFusion


@dataclass
class LevelMemory:
    features: torch.Tensor
    timestamp: float
    shape: tuple[int, ...]


class MultiScaleTemporal(nn.Module):
    def __init__(self, channels: int, max_streams: int = 8, max_gap_s: float = 2.0, detach_memory: bool = True) -> None:
        super().__init__()
        if max_streams < 1 or max_gap_s <= 0:
            raise ValueError("Stream capacity and the time gap must be positive.")
        self.fusion = TemporalFusion(channels)
        self.max_streams = max_streams
        self.max_gap_s = max_gap_s
        self.min_confidence = 0.0
        self.detach_memory = detach_memory
        self.streams: dict[str, dict[int, LevelMemory]] = {}
        self.order: list[str] = []

    def reset(self, stream_id: str | None = None) -> None:
        if stream_id is None:
            self.streams.clear()
            self.order.clear()
            return
        self.streams.pop(stream_id, None)
        self.order = [name for name in self.order if name != stream_id]

    def memory_frames(self, stream_id: str) -> int:
        """Number of stored frames for a stream. The cap is one."""
        levels = self.streams.get(stream_id)
        if not levels:
            return 0
        return 1

    def step(
        self,
        stream_id: str,
        features: tuple[torch.Tensor, ...],
        timestamp: float,
        *,
        flows: tuple[torch.Tensor | None, ...] | None = None,
        motions: tuple[torch.Tensor | None, ...] | None = None,
        confidence: tuple[torch.Tensor | None, ...] | None = None,
        valid: bool = True,
    ) -> tuple[torch.Tensor, ...]:
        if not math.isfinite(timestamp):
            raise ValueError("A temporal step requires a finite timestamp.")
        if stream_id not in self.streams:
            if len(self.streams) >= self.max_streams:
                oldest = self.order.pop(0)
                self.streams.pop(oldest, None)
            self.streams[stream_id] = {}
            self.order.append(stream_id)
        stored = self.streams[stream_id]
        outputs: list[torch.Tensor] = []
        for index, level in enumerate(features):
            previous = stored.get(index)
            flow = None if flows is None else flows[index]
            motion = None if motions is None else motions[index]
            level_confidence = None if confidence is None else confidence[index]
            if previous is not None and timestamp < previous.timestamp:
                outputs.append(level)
                continue
            gap_ok = previous is not None and abs(timestamp - previous.timestamp) <= self.max_gap_s
            shape_ok = previous is not None and previous.shape == tuple(level.shape)
            confident = True
            if level_confidence is not None:
                confident = float(level_confidence.detach().float().mean()) >= self.min_confidence
            use_previous = valid and gap_ok and shape_ok and flow is not None and confident
            if use_previous and previous is not None:
                outputs.append(self.fusion(level, previous.features, flow, motion, valid=True))
            else:
                outputs.append(level)
            kept = level.detach() if self.detach_memory else level
            stored[index] = LevelMemory(kept, timestamp, tuple(level.shape))
        return tuple(outputs)
