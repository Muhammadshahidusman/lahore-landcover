"""Figure 8. Confidence of the source models against their accuracy."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd
from style import *

setup()
s = pd.read_csv(DATA / "model_scores.csv"); s["hit"] = s.true == s.predicted
SETS = [("EuroSAT test images", s[s.domain == "EuroSAT"], "#7B5EA7", "s"), ("Lahore, Lahore statistics", s[(s.domain == "Lahore") & (s.norm == "lahore")], TEAL, "o"),
        ("Lahore, EuroSAT statistics", s[(s.domain == "Lahore") & (s.norm == "eurosat")], COLOUR["Other"], "^")]
mean = lambda d, c: 100 * np.average(d[c], weights=d.weight)  # noqa: E731
fig = plt.figure(figsize=(WIDTH, 2.75))
a = fig.add_axes([0.245, 0.215, 0.285, 0.640]); b = fig.add_axes([0.655, 0.215, 0.335, 0.640])

# (a) mean confidence and accuracy
for y, (name, d, col, mk) in zip((2, 1, 0), SETS):
    c, h = mean(d, "confidence"), mean(d, "hit"); print(name, "confidence", round(c, 1), "accuracy", round(h, 1), "n", len(d))
    a.plot([h, c], [y, y], color=col, lw=4, alpha=0.30, solid_capstyle="butt", zorder=1)
    a.scatter(c, y, s=46, marker=mk, fc="white", ec=col, lw=1.6, zorder=2); a.scatter(h, y, s=48, marker=mk, color=col, zorder=3)
    if c - h > 5:
        a.text(h, y + 0.22, f"{h:.0f}", ha="center", va="bottom", fontweight="semibold"); a.text(c, y + 0.22, f"{c:.0f}", ha="center", va="bottom", color=GREY)
    else:
        a.text(h, y + 0.22, f"{h:.0f}", ha="center", va="bottom", fontweight="semibold")
a.set_yticks((2, 1, 0), [n.replace(", ", ",\n") for n, *_ in SETS]); a.set_ylim(-0.45, 2.6); a.set_xlim(20, 106); a.set_xticks([20, 40, 60, 80, 100]); a.spines["left"].set_visible(False)
a.set_xlabel("Per cent"); a.scatter([], [], s=40, color=GREY, label="Accuracy"); a.scatter([], [], s=36, fc="white", ec=GREY, lw=1.5, label="Confidence")
fig.legend(*a.get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(0.245, 0.995), ncol=2, handletextpad=0.1, columnspacing=1.0, borderaxespad=0)

# (b) reliability diagram
b.plot([40, 100], [40, 100], color=GREY, lw=0.9, ls=(0, (1.5, 2)), zorder=1); b.text(52, 57, "Ideal", ha="right", va="bottom", color=GREY)
for name, d, col, mk in SETS:
    g = d.assign(bin=pd.cut(d.confidence, [0, 0.6, 0.8, 0.9, 1.0])).groupby("bin", observed=True)
    r = pd.DataFrame(dict(c=g.apply(mean, "confidence", include_groups=False), h=g.apply(mean, "hit", include_groups=False), n=g.size())); print(name, r.round(1).to_numpy().tolist())
    b.plot(r.c, r.h, color=col, lw=1.8, marker=mk, ms=5.5, mec="white", mew=0.8, zorder=3)
b.set_xlim(45, 102); b.set_ylim(0, 104); b.set_xticks([50, 60, 70, 80, 90, 100]); b.set_yticks([0, 25, 50, 75, 100]); b.grid(axis="y", color=LIGHT, lw=0.6); b.spines["left"].set_visible(False)
b.set_xlabel("Confidence (%)"); b.set_ylabel("Accuracy (%)")
letter(fig, 0.008, 0.995, "a"); letter(fig, 0.578, 0.995, "b")
save(fig, "Figure8_confidence")
