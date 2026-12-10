"""Connected components on a binary mask.

Connectivity is 4-neighborhood. The routine returns area, centroid, and
bounding box for each component. A component is a region of the mask, not an
aircraft, a vehicle, or any other class.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Component:
    label: int
    area: int
    centroid_xy: tuple[float, float]
    bbox_xyxy: tuple[float, float, float, float]


def connected_components(mask: torch.Tensor) -> list[Component]:
    """Label foreground pixels of a 2-D boolean or numeric mask."""
    binary = mask.detach()
    if binary.ndim != 2:
        raise ValueError("Connected components expects one 2-D mask.")
    foreground = binary > 0
    height, width = foreground.shape
    parent = list(range(height * width))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(left: int, right: int) -> None:
        root_left, root_right = find(left), find(right)
        if root_left != root_right:
            parent[root_right] = root_left

    flags = foreground.reshape(-1).cpu().tolist()
    for row in range(height):
        for col in range(width):
            current = row * width + col
            if not flags[current]:
                continue
            if col > 0 and flags[current - 1]:
                union(current, current - 1)
            if row > 0 and flags[current - width]:
                union(current, current - width)
    groups: dict[int, list[tuple[int, int]]] = {}
    for row in range(height):
        for col in range(width):
            current = row * width + col
            if not flags[current]:
                continue
            groups.setdefault(find(current), []).append((col, row))
    components: list[Component] = []
    for label, pixels in enumerate(sorted(groups.values(), key=lambda item: (item[0][1], item[0][0]))):
        xs = [pixel[0] for pixel in pixels]
        ys = [pixel[1] for pixel in pixels]
        components.append(
            Component(
                label=label,
                area=len(pixels),
                centroid_xy=(sum(xs) / len(xs), sum(ys) / len(ys)),
                bbox_xyxy=(float(min(xs)), float(min(ys)), float(max(xs) + 1), float(max(ys) + 1)),
            )
        )
    return components
