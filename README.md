# belonging-map

[![tests](https://github.com/shaunakbuche/belonging-map/actions/workflows/tests.yml/badge.svg)](https://github.com/shaunakbuche/belonging-map/actions/workflows/tests.yml)

A small Python toolkit for "place a pin" school-climate surveys: students mark spots on a map of their school where they feel they belong, or don't, and this turns those pins into zone-level rates and tested gaps between student groups.

> **What this is and isn't.** I wrote this in December 2026 as a clean, reusable version of a method I used on a school-climate research team. It is **not** the original study code, and it contains **no study data**. Everything in `examples/` is randomly generated, with invented groups "A" and "B".

![Left: exclude pins on a demo floor plan. Right: gap between two groups by zone with confidence intervals.](examples/demo.png)

<sub>Output on the bundled synthetic data: the planted gap at the main office is the only one flagged. Regenerate with `python -m examples.make_figure` (needs matplotlib).</sub>

## Why

A raw pin map looks striking but can mislead: a handful of students dropping many pins can light up a hallway. This toolkit counts **students, not pins**, tests whether a gap between groups is bigger than chance, and hides any number built on too few students to be safe to share.

## How it works

1. **Zones** — named polygons drawn on the floor plan (`zones.json`). Each pin is assigned to a zone with a ray-casting point-in-polygon test that handles concave shapes and edge points.
2. **Rates** — for each zone and group, the share of students who placed at least one pin of a given type there.
3. **Gaps** — rate difference between two groups per zone, with a student-level bootstrap 95% interval, a two-proportion test, and a Holm correction because every zone is its own test.
4. **Privacy** — `suppress_small_cells` blanks any value based on fewer than 10 students (configurable), including the counts and p-values a hidden rate could be worked back from. Group sizes stay visible.

## Try it

```bash
pip install -r requirements.txt
python -m belonging_map.cli examples/synthetic_pins.csv examples/demo_zones.json --group group --a A --b B
pytest -q
```

The synthetic data plants a 20-point gap at the "Main office" zone. The tests check that the analysis finds that gap, and finds nothing when no gap is planted.

## Input format

`pins.csv`: one row per pin — `student_id, x, y, pin_type` plus any group columns.
`zones.json`: `{"zones": [{"name": "Library", "polygon": [[x, y], ...]}]}` in the same coordinates as the pins.

## Using it with real data

Survey responses from students are protected research data. Keep them out of version control (`.gitignore` already excludes `data/`), follow your IRB protocol, and run `suppress_small_cells` before any table leaves the team.

## Layout

```
belonging_map/   zones.py · analysis.py · synthetic.py · cli.py
tests/           15 tests
examples/        synthetic pins and demo zones
```

## License

MIT
