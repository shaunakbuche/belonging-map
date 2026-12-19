"""Command line: python -m belonging_map.cli pins.csv zones.json --group group --a A --b B"""
from __future__ import annotations

import argparse

import pandas as pd

from .analysis import group_gap, suppress_small_cells, zone_rates
from .zones import load_zones


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Zone rates and group gaps for pin surveys")
    ap.add_argument("pins", help="CSV with student_id, x, y, pin_type and a group column")
    ap.add_argument("zones", help="JSON file of named polygons")
    ap.add_argument("--pin-type", default="exclude")
    ap.add_argument("--group", required=True, help="column holding the student group")
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--min-n", type=int, default=10, help="suppress cells below this many students")
    args = ap.parse_args(argv)

    pins = pd.read_csv(args.pins)
    zones = load_zones(args.zones)
    rates = suppress_small_cells(zone_rates(pins, zones, args.pin_type, args.group),
                                 ["n_students"], args.min_n)
    gaps = suppress_small_cells(group_gap(pins, zones, args.pin_type, args.group, args.a, args.b),
                                ["n_a", "n_b"], args.min_n,
                                value_cols=("rate_a", "rate_b", "gap", "ci_low", "ci_high"))
    pd.set_option("display.width", 140)
    print(f"\nShare of students marking each zone as '{args.pin_type}':\n")
    print(rates.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\nGap ({args.a} minus {args.b}), bootstrap 95% CI, Holm-adjusted p:\n")
    print(gaps.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
