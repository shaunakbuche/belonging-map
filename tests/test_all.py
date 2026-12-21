import json

import numpy as np
import pandas as pd
import pytest

from belonging_map import Zone, assign_zone, group_gap, load_zones, make_synthetic, suppress_small_cells, zone_rates
from belonging_map.analysis import _holm, _two_proportion_p
from belonging_map.cli import main
from belonging_map.synthetic import DEMO_ZONES

SQUARE = Zone("sq", ((0, 0), (10, 0), (10, 10), (0, 10)))
L_SHAPE = Zone("L", ((0, 0), (10, 0), (10, 4), (4, 4), (4, 10), (0, 10)))


def test_point_inside_outside_and_edge():
    assert SQUARE.contains(5, 5)
    assert not SQUARE.contains(11, 5)
    assert SQUARE.contains(0, 5) and SQUARE.contains(10, 10)


def test_concave_polygon():
    assert L_SHAPE.contains(2, 8) and L_SHAPE.contains(8, 2)
    assert not L_SHAPE.contains(8, 8)


def test_zone_needs_three_vertices():
    with pytest.raises(ValueError):
        Zone("bad", ((0, 0), (1, 1)))


def test_assign_zone_none_when_outside():
    assert assign_zone(500, 500, DEMO_ZONES) is None
    assert assign_zone(90, 10, DEMO_ZONES) == "Main office"


def test_load_zones_rejects_duplicates(tmp_path):
    p = tmp_path / "z.json"
    sq = [[0, 0], [1, 0], [1, 1]]
    p.write_text(json.dumps({"zones": [{"name": "a", "polygon": sq}, {"name": "a", "polygon": sq}]}))
    with pytest.raises(ValueError):
        load_zones(p)


def test_students_counted_once_per_zone():
    pins = pd.DataFrame({"student_id": ["s1"] * 5 + ["s2"], "group": ["A"] * 5 + ["A"],
                         "x": [5] * 5 + [50], "y": [5] * 5 + [50], "pin_type": ["exclude"] * 6})
    r = zone_rates(pins, [SQUARE], "exclude", "group")
    assert r.loc[0, "n_marked"] == 1 and r.loc[0, "rate"] == 0.5


def test_missing_columns_raise():
    with pytest.raises(ValueError):
        zone_rates(pd.DataFrame({"x": [1]}), [SQUARE], "exclude", "group")


def test_recovers_planted_gap():
    pins = make_synthetic(n_students=1500, seed=1, office_gap=0.20)
    gaps = group_gap(pins, DEMO_ZONES, "exclude", "group", "A", "B", n_boot=500)
    top = gaps.iloc[0]
    assert top["zone"] == "Main office"
    assert 0.12 < top["gap"] < 0.28
    assert top["ci_low"] > 0 and top["p_holm"] < 0.01
    others = gaps[gaps["zone"] != "Main office"]
    assert (others["p_holm"] > 0.05).all()


def test_no_gap_when_none_planted():
    pins = make_synthetic(n_students=1500, seed=2, office_gap=0.0)
    gaps = group_gap(pins, DEMO_ZONES, "exclude", "group", "A", "B", n_boot=300)
    assert (gaps["p_holm"] > 0.05).all()


def test_two_proportion_p_known_value():
    assert _two_proportion_p(50, 100, 50, 100) == pytest.approx(1.0)
    assert _two_proportion_p(30, 100, 10, 100) == pytest.approx(0.000407, rel=0.02)


def test_holm_is_monotone_and_bounded():
    adj = _holm(np.array([0.01, 0.04, 0.03, np.nan]))
    assert adj[0] == pytest.approx(0.03) and adj[2] == pytest.approx(0.06) and adj[1] == pytest.approx(0.06)
    assert np.isnan(adj[3])


def test_small_cells_suppressed():
    t = pd.DataFrame({"n_students": [4, 40], "rate": [0.5, 0.25]})
    out = suppress_small_cells(t, ["n_students"], min_n=10)
    assert np.isnan(out.loc[0, "rate"]) and out.loc[1, "rate"] == 0.25
    assert list(out["suppressed"]) == [True, False]


def _pins_with_small_group_a(n_a=6):
    pins = make_synthetic(n_students=300, seed=7)
    keep = sorted(pins.loc[pins["group"] == "A", "student_id"].unique())[:n_a]
    return pins[(pins["group"] == "B") | pins["student_id"].isin(keep)]


def test_suppressed_rate_cannot_be_rebuilt_from_counts():
    rates = zone_rates(_pins_with_small_group_a(), DEMO_ZONES, "exclude", "group")
    out = suppress_small_cells(rates, ["n_students"])
    a, b = out[out["group"] == "A"], out[out["group"] == "B"]
    assert a[["n_marked", "rate"]].isna().all().all()
    expected = rates.loc[rates["group"] == "B", "n_marked"]
    assert list(b["n_marked"]) == list(expected)  # large group is untouched


def test_suppressed_gap_hides_p_values_and_ranking():
    gaps = group_gap(_pins_with_small_group_a(), DEMO_ZONES, "exclude", "group", "A", "B", n_boot=50)
    out = suppress_small_cells(gaps, ["n_a", "n_b"])
    hidden = ["rate_a", "rate_b", "gap", "ci_low", "ci_high", "p_value", "p_holm"]
    assert out[hidden].isna().all().all()
    assert list(out["zone"]) == sorted(out["zone"])


def test_cli_does_not_leak_small_groups(tmp_path, capsys):
    pins, zones = tmp_path / "pins.csv", tmp_path / "zones.json"
    _pins_with_small_group_a().to_csv(pins, index=False)
    zones.write_text(json.dumps({"zones": [{"name": z.name, "polygon": z.polygon} for z in DEMO_ZONES]}))
    main([str(pins), str(zones), "--group", "group", "--a", "A", "--b", "B"])
    rates, gaps = capsys.readouterr().out.split("Gap (A minus B)")
    small = [line.split() for line in rates.splitlines() if " A " in line]
    assert len(small) == len(DEMO_ZONES)
    assert all(row[-4:] == ["6", "<NA>", "NaN", "True"] for row in small)
    assert "0." not in gaps  # no rate, interval or p-value printed
