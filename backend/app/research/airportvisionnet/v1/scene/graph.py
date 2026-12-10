"""Image-plane scene graph.

Distances are pixels in the stated coordinate system. A missing homography
does not become a metre. Candidate pairs come from a coarse grid so the
comparison is not an all-pairs scan of distant objects.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from app.research.airportvisionnet.v1.geometry import aligned_iou
from app.research.airportvisionnet.v1.scene.zones import Zone, point_in_polygon


@dataclass
class SceneNode:
    track_id: int
    class_name: str
    confidence: float
    box: torch.Tensor
    position_xy: torch.Tensor
    velocity_xy: torch.Tensor | None
    motion_uncertainty: float
    visible: bool
    zone_names: tuple[str, ...]
    activity: str
    timestamp: float
    provenance: tuple[str, ...]
    mask_ref: str | None = None


@dataclass
class SceneRelation:
    kind: str
    source_id: int
    target: str
    distance_px: float | None
    coordinate_system: str
    evidence: tuple[str, ...]


@dataclass
class SceneGraph:
    timestamp: float
    coordinate_system: str
    nodes: list[SceneNode] = field(default_factory=list)
    relations: list[SceneRelation] = field(default_factory=list)


def _center(box: torch.Tensor) -> torch.Tensor:
    return torch.stack(((box[0] + box[2]) * 0.5, (box[1] + box[3]) * 0.5))


def _intersects(box: torch.Tensor, zone: Zone) -> bool:
    corners = torch.tensor([[box[0], box[1]], [box[2], box[1]], [box[2], box[3]], [box[0], box[3]]], dtype=torch.float32)
    if bool(point_in_polygon(corners, zone.polygon).any()):
        return True
    return bool(point_in_polygon(_center(box).view(1, 2), zone.polygon)[0])


def build_scene_graph(
    nodes: list[SceneNode],
    zones: list[Zone],
    *,
    near_px: float = 48.0,
    coordinate_system: str = "image",
    timestamp: float = 0.0,
) -> SceneGraph:
    graph = SceneGraph(timestamp=timestamp, coordinate_system=coordinate_system, nodes=list(nodes))
    cell = max(near_px, 1.0)
    buckets: dict[tuple[int, int], list[SceneNode]] = {}
    for node in nodes:
        key = (int(float(node.position_xy[0]) // cell), int(float(node.position_xy[1]) // cell))
        buckets.setdefault(key, []).append(node)
        for zone in zones:
            inside = bool(point_in_polygon(node.position_xy.view(1, 2), zone.polygon)[0])
            if inside:
                graph.relations.append(SceneRelation("inside_zone", node.track_id, zone.name, 0.0, coordinate_system, (zone.kind,)))
                if zone.kind == "stand":
                    graph.relations.append(SceneRelation("associated_stand", node.track_id, zone.name, 0.0, coordinate_system, ("center inside stand",)))
            elif _intersects(node.box, zone):
                graph.relations.append(SceneRelation("intersects_zone", node.track_id, zone.name, None, coordinate_system, (zone.kind,)))
    for node in nodes:
        key = (int(float(node.position_xy[0]) // cell), int(float(node.position_xy[1]) // cell))
        neighbors: list[SceneNode] = []
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                neighbors.extend(buckets.get((key[0] + dx, key[1] + dy), []))
        for other in neighbors:
            if other.track_id <= node.track_id:
                continue
            delta = other.position_xy.float() - node.position_xy.float()
            distance = float(delta.norm())
            if distance > near_px * 1.5:
                continue
            overlap = float(aligned_iou(node.box.view(1, 4), other.box.view(1, 4))[0])
            if overlap > 0:
                graph.relations.append(SceneRelation("overlapping", node.track_id, str(other.track_id), distance, coordinate_system, ("box overlap",)))
            if distance <= near_px:
                graph.relations.append(SceneRelation("near_object", node.track_id, str(other.track_id), distance, coordinate_system, ("image-plane distance",)))
                if node.velocity_xy is not None:
                    toward = float(torch.dot(node.velocity_xy.float(), delta))
                    kind = "moving_toward" if toward > 0 else "moving_away"
                    graph.relations.append(SceneRelation(kind, node.track_id, str(other.track_id), distance, coordinate_system, ("image-plane velocity",)))
                if node.velocity_xy is not None and float(node.velocity_xy.norm()) < 0.5 and distance <= near_px:
                    graph.relations.append(SceneRelation("stationary_near", node.track_id, str(other.track_id), distance, coordinate_system, ("low image speed",)))
    return graph
