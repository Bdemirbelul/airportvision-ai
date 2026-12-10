"""Configured airport zones.

Polygons are in the coordinate system the caller supplies. This module does
not invent runway coordinates, camera calibration, or a ground plane. A
homography is applied only when one is passed in.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Zone:
    name: str
    kind: str
    polygon: torch.Tensor


def point_in_polygon(points: torch.Tensor, polygon: torch.Tensor) -> torch.Tensor:
    """Even-odd test. ``points`` is ``(N, 2)`` and ``polygon`` is ``(V, 2)``, both xy."""
    if polygon.shape[0] < 3:
        return torch.zeros(points.shape[0], dtype=torch.bool)
    x = points[:, 0].float()
    y = points[:, 1].float()
    x0 = polygon[:, 0].float()
    y0 = polygon[:, 1].float()
    x1 = torch.roll(x0, shifts=-1)
    y1 = torch.roll(y0, shifts=-1)
    crosses = (y0[None, :] > y[:, None]) != (y1[None, :] > y[:, None])
    denom = y1 - y0
    intersection = torch.where(
        denom.abs() < 1.0e-12,
        torch.full_like(x0, float("inf")),
        (x1 - x0) * (y[:, None] - y0[None, :]) / denom[None, :] + x0[None, :],
    )
    return (crosses & (x[:, None] < intersection)).sum(dim=1) % 2 == 1


def zone_membership(points: torch.Tensor, zones: list[Zone]) -> list[list[str]]:
    membership: list[list[str]] = [[] for _ in range(points.shape[0])]
    for zone in zones:
        inside = point_in_polygon(points, zone.polygon)
        for index in torch.nonzero(inside, as_tuple=False).flatten().tolist():
            membership[int(index)].append(zone.name)
    return membership


def zone_events(previous: torch.Tensor, current: torch.Tensor, zone: Zone) -> list[str]:
    """Entry and exit of a trajectory segment relative to one zone."""
    was = point_in_polygon(previous.view(1, 2), zone.polygon)[0]
    now = point_in_polygon(current.view(1, 2), zone.polygon)[0]
    events: list[str] = []
    if (not bool(was)) and bool(now):
        events.append("entry")
    if bool(was) and (not bool(now)):
        events.append("exit")
    return events


def apply_homography(points: torch.Tensor, matrix: torch.Tensor) -> torch.Tensor:
    """Apply a caller-supplied 3x3 homography. Points are xy."""
    ones = torch.ones(points.shape[0], 1, dtype=torch.float32, device=points.device)
    mapped = torch.cat((points.float(), ones), dim=1) @ matrix.float().transpose(0, 1)
    return mapped[:, :2] / mapped[:, 2:3].clamp(min=1.0e-8)


def direction_alignment(velocity: torch.Tensor, axis: torch.Tensor) -> float:
    """Cosine between an image-plane velocity and a configured axis. Not a heading in degrees."""
    denom = velocity.float().norm() * axis.float().norm()
    if float(denom) < 1.0e-8:
        return 0.0
    return float(torch.dot(velocity.float().reshape(-1), axis.float().reshape(-1)) / denom)
