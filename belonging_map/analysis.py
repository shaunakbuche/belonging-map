"""Rates and group gaps for pin surveys.

The unit of analysis is the student, not the pin: a student who drops five pins on one
zone counts once for that zone. This keeps a few heavy pinners from driving a result.
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np
import pandas as pd

from .zones import Zone, assign_all

REQUIRED = {"student_id", "x", "y", "pin_type"}

# Everything zone_rates and group_gap derive from student answers. Counts and p-values are
# here too: a blank rate is no protection if n_marked / n_students still gives it away.
SENSITIVE_COLS = ("n_marked", "rate", "rate_a", "rate_b", "gap", "ci_low", "ci_high",
                  "p_value", "p_holm")


def _check(pins: pd.DataFrame) -> None:
    missing = REQUIRED - set(pins.columns)
    if missing:
        raise ValueError(f"pins is missing columns: {sorted(missing)}")


def tag_zones(pins: pd.DataFrame, zones: Sequence[Zone]) -> pd.DataFrame:
    """Return a copy of pins with a `zone` column (None when a pin is outside every zone)."""
    _check(pins)
    out = pins.copy()
    out["zone"] = assign_all(zip(out["x"], out["y"]), zones)
    return out


def zone_rates(pins: pd.DataFrame, zones: Sequence[Zone], pin_type: str, group_col: str) -> pd.DataFrame:
    """Share of students in each group who placed at least one `pin_type` pin in each zone.

    Returns one row per (zone, group) with columns: n_students, n_marked, rate.
    """
    tagged = tag_zones(pins, zones)
    if group_col not in tagged.columns:
        raise ValueError(f"no column {group_col!r} in pins")
    group_sizes = tagged.groupby(group_col)["student_id"].nunique()
    marked = (
        tagged[(tagged["pin_type"] == pin_type) & tagged["zone"].notna()]
        .groupby(["zone", group_col])["student_id"].nunique()
    )
    rows = []
    for zone in (z.name for z in zones):
        for group, n in group_sizes.items():
            k = int(marked.get((zone, group), 0))
            rows.append({"zone": zone, group_col: group, "n_students": int(n),
                         "n_marked": k, "rate": k / n if n else float("nan")})
    return pd.DataFrame(rows)


def _two_proportion_p(k1: int, n1: int, k2: int, n2: int) -> float:
    """Two-sided p-value for a difference in proportions (pooled z-test)."""
    if min(n1, n2) == 0:
        return float("nan")
    pooled = (k1 + k2) / (n1 + n2)
    se = math.sqrt(pooled * (1 - pooled) * (1 / n1 + 1 / n2))
    if se == 0:
        return 1.0
    z = (k1 / n1 - k2 / n2) / se
    return math.erfc(abs(z) / math.sqrt(2))


def group_gap(pins: pd.DataFrame, zones: Sequence[Zone], pin_type: str, group_col: str,
              group_a, group_b, n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Gap in marking rate between two groups for every zone.

    gap = rate(group_a) - rate(group_b), with a student-level bootstrap 95% interval and a
    two-proportion p-value. Students are resampled, not pins.
    """
    tagged = tag_zones(pins, zones)
    sub = tagged[tagged[group_col].isin([group_a, group_b])]
    students = sub.groupby("student_id")[group_col].first()
    a_ids = students.index[students == group_a].to_numpy()
    b_ids = students.index[students == group_b].to_numpy()
    rng = np.random.default_rng(seed)
    rows = []
    for zone in (z.name for z in zones):
        hit = set(sub.loc[(sub["zone"] == zone) & (sub["pin_type"] == pin_type), "student_id"])
        a = np.fromiter((i in hit for i in a_ids), dtype=float, count=len(a_ids))
        b = np.fromiter((i in hit for i in b_ids), dtype=float, count=len(b_ids))
        if len(a) == 0 or len(b) == 0:
            rows.append({"zone": zone, "rate_a": np.nan, "rate_b": np.nan, "gap": np.nan,
                         "ci_low": np.nan, "ci_high": np.nan, "p_value": np.nan,
                         "n_a": len(a), "n_b": len(b)})
            continue
        boots = (rng.choice(a, (n_boot, len(a))).mean(axis=1)
                 - rng.choice(b, (n_boot, len(b))).mean(axis=1))
        rows.append({"zone": zone, "rate_a": a.mean(), "rate_b": b.mean(),
                     "gap": a.mean() - b.mean(),
                     "ci_low": float(np.percentile(boots, 2.5)),
                     "ci_high": float(np.percentile(boots, 97.5)),
                     "p_value": _two_proportion_p(int(a.sum()), len(a), int(b.sum()), len(b)),
                     "n_a": len(a), "n_b": len(b)})
    out = pd.DataFrame(rows)
    # Holm correction: one test per zone, so control the family-wise error rate
    out["p_holm"] = _holm(out["p_value"].to_numpy())
    return out.sort_values("gap", key=lambda s: s.abs(), ascending=False).reset_index(drop=True)


def _holm(p: np.ndarray) -> np.ndarray:
    out = np.full(len(p), np.nan)
    idx = [i for i in np.argsort(p) if not np.isnan(p[i])]
    m, running = len(idx), 0.0
    for rank, i in enumerate(idx):
        running = max(running, min(1.0, (m - rank) * p[i]))
        out[i] = running
    return out


def suppress_small_cells(table: pd.DataFrame, n_cols: Sequence[str], min_n: int = 10,
                         value_cols: Sequence[str] = SENSITIVE_COLS) -> pd.DataFrame:
    """Blank out values built on fewer than `min_n` students so no one can be re-identified.

    By default this blanks every column that could be used to work a hidden rate back out.
    Group sizes (`n_cols`) stay visible. Gap tables with a suppressed row are re-sorted by
    zone, because `group_gap` orders rows by gap size and that order is itself a result.

    Apply this before any table leaves the research team.
    """
    out = table.copy()
    small = (out[list(n_cols)] < min_n).any(axis=1)
    for col in value_cols:
        if col in out.columns:
            # nullable Int64 keeps counts printing as 23, not 23.0, next to blanks
            dtype = "Int64" if pd.api.types.is_integer_dtype(out[col]) else float
            out[col] = out[col].astype(dtype).where(~small)
    out["suppressed"] = small
    if small.any() and {"gap", "zone"} <= set(out.columns):
        out = out.sort_values("zone").reset_index(drop=True)
    return out
