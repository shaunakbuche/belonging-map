"""Draw the demo figure in the README from the synthetic data: python -m examples.make_figure"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon

from belonging_map import group_gap, make_synthetic
from belonging_map.analysis import tag_zones
from belonging_map.synthetic import DEMO_ZONES

pins = make_synthetic()
gaps = group_gap(pins, DEMO_ZONES, "exclude", "group", "A", "B").set_index("zone")
ex = tag_zones(pins[pins["pin_type"] == "exclude"], DEMO_ZONES)

fig, (ax_map, ax_gap) = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw={"width_ratios": [1.25, 1]})
for z in DEMO_ZONES:
    ax_map.add_patch(Polygon(z.polygon, closed=True, facecolor="#f4f4f1", edgecolor="#8a8a85", lw=1))
    xs = [p[0] for p in z.polygon]; ys = [p[1] for p in z.polygon]
    ax_map.text(min(xs), min(ys) - 0.8, z.name, ha="left", va="bottom", fontsize=8.5, color="#444")
for grp, colour in (("A", "#c2410c"), ("B", "#1d4ed8")):
    d = ex[ex["group"] == grp]
    ax_map.scatter(d["x"], d["y"], s=14, color=colour, alpha=0.75, label=f"Group {grp}", linewidths=0)
ax_map.set_xlim(-3, 103); ax_map.set_ylim(73, -6); ax_map.set_aspect("equal"); ax_map.axis("off")
ax_map.set_title('"Exclude" pins on the demo floor plan', fontsize=10, loc="left", pad=10)
ax_map.legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=2)

order = gaps.sort_values("gap").index
y = range(len(order))
ax_gap.axvline(0, color="#8a8a85", lw=1)
for i, zone in enumerate(order):
    g = gaps.loc[zone]
    sig = g["p_holm"] < 0.05
    ax_gap.plot([g["ci_low"], g["ci_high"]], [i, i], color="#c2410c" if sig else "#9ca3af", lw=2)
    ax_gap.scatter([g["gap"]], [i], color="#c2410c" if sig else "#9ca3af", zorder=3, s=36)
ax_gap.set_yticks(list(y)); ax_gap.set_yticklabels(order, fontsize=9)
ax_gap.set_xlabel("Gap in share of students marking the zone (A minus B), 95% CI", fontsize=8.5)
ax_gap.set_title("Gap by zone; orange = significant after Holm correction", fontsize=10, loc="left")
for side in ("top", "right", "left"):
    ax_gap.spines[side].set_visible(False)
ax_gap.tick_params(axis="y", length=0)
fig.text(0.01, 0.01, "Synthetic data. Groups A and B are invented.", fontsize=7.5, color="#666")
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig("examples/demo.png", dpi=160)
