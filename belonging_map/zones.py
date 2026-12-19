"""Zones are named polygons drawn on a school floor plan (image coordinates)."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional, Sequence


@dataclass(frozen=True)
class Zone:
    name: str
    polygon: tuple  # ((x, y), ...) with at least three vertices

    def __post_init__(self):
        if len(self.polygon) < 3:
            raise ValueError(f"zone {self.name!r} needs at least 3 vertices")

    def contains(self, x: float, y: float) -> bool:
        """Ray-casting point-in-polygon test. Points on an edge count as inside."""
        pts = self.polygon
        inside = False
        n = len(pts)
        for i in range(n):
            x1, y1 = pts[i]
            x2, y2 = pts[(i + 1) % n]
            # on-edge check: collinear and within the segment's bounding box
            cross = (x - x1) * (y2 - y1) - (y - y1) * (x2 - x1)
            if abs(cross) < 1e-9 and min(x1, x2) <= x <= max(x1, x2) and min(y1, y2) <= y <= max(y1, y2):
                return True
            if (y1 > y) != (y2 > y):
                x_at_y = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
                if x < x_at_y:
                    inside = not inside
        return inside


def load_zones(path: str | Path) -> list[Zone]:
    """Read zones from JSON: {"zones": [{"name": ..., "polygon": [[x, y], ...]}, ...]}."""
    raw = json.loads(Path(path).read_text())
    zones = [Zone(z["name"], tuple(tuple(p) for p in z["polygon"])) for z in raw["zones"]]
    names = [z.name for z in zones]
    if len(names) != len(set(names)):
        raise ValueError("zone names must be unique")
    return zones


def assign_zone(x: float, y: float, zones: Sequence[Zone]) -> Optional[str]:
    """Name of the first zone containing the point, or None if it falls outside every zone."""
    for zone in zones:
        if zone.contains(x, y):
            return zone.name
    return None


def assign_all(points: Iterable[tuple], zones: Sequence[Zone]) -> list[Optional[str]]:
    return [assign_zone(x, y, zones) for x, y in points]
