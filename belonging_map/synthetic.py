"""Generate made-up survey data so the pipeline can be run and tested without real students."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .zones import Zone

DEMO_ZONES = [
    Zone("Cafeteria", ((0, 0), (40, 0), (40, 30), (0, 30))),
    Zone("Library", ((45, 0), (80, 0), (80, 30), (45, 30))),
    Zone("Main office", ((85, 0), (100, 0), (100, 20), (85, 20))),
    Zone("Gym", ((0, 35), (35, 35), (35, 70), (0, 70))),
    Zone("Classroom wing", ((40, 35), (100, 35), (100, 70), (40, 70))),
]


def _point_in(zone: Zone, rng) -> tuple:
    xs = [p[0] for p in zone.polygon]
    ys = [p[1] for p in zone.polygon]
    return rng.uniform(min(xs), max(xs)), rng.uniform(min(ys), max(ys))


def make_synthetic(n_students: int = 300, seed: int = 7, office_gap: float = 0.20) -> pd.DataFrame:
    """Random pins for two invented groups, "A" and "B".

    Group A is `office_gap` more likely to mark the main office as a place of exclusion, so
    the analysis has a known effect to recover. Every value here is fabricated.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for sid in range(n_students):
        group = "A" if rng.random() < 0.4 else "B"
        for zone in DEMO_ZONES:
            p_belong, p_exclude = 0.35, 0.08
            if zone.name == "Main office":
                p_belong, p_exclude = 0.05, 0.06 + (office_gap if group == "A" else 0.0)
            for pin_type, prob in (("belong", p_belong), ("exclude", p_exclude)):
                if rng.random() < prob:
                    x, y = _point_in(zone, rng)
                    rows.append({"student_id": f"S{sid:04d}", "group": group,
                                 "x": round(x, 2), "y": round(y, 2), "pin_type": pin_type})
    return pd.DataFrame(rows)
