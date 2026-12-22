"""Figure 11. How Dynamic World labelled the 200 tiles of human sample 1."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd
from matplotlib.patches import PathPatch
from matplotlib.path import Path as MPath
from style import *

setup()
s = pd.read_csv(DATA / "tiles.csv").query("human_sample_1.notna()")
order = ["Urban", "Agricultural", "Natural", "Water", "Other", "Mixed"]
m = pd.crosstab(s.human_sample_1, s.dw_label).reindex(index=order, columns=order, fill_value=0)
W6, GAP, W = 5.4, 12, 0.035
fig = plt.figure(figsize=(W6, 3.5))
ax = fig.add_axes([0.215, 0.015, 0.555, 0.885]); ax.axis("off")
tops = lambda t: dict(zip(order, -np.r_[0, np.cumsum(t.to_numpy() + GAP)][:-1]))
L, R = tops(m.sum(axis=1)), tops(m.sum(axis=0)); lo, ro = dict(L), dict(R)
for h in order:
    for w in order:
        n = m.loc[h, w]
        if not n:
            continue
        y0, y1 = lo[h], ro[w]; lo[h] -= n; ro[w] -= n
        key = (h, w) == ("Urban", "Other")
        P = [(W, y0), (0.5, y0), (0.5, y1), (1 - W, y1), (1 - W, y1 - n), (0.5, y1 - n), (0.5, y0 - n), (W, y0 - n), (W, y0)]
        ax.add_patch(PathPatch(MPath(P, [1, 4, 4, 4, 2, 4, 4, 4, 79]), fc=COLOUR["Other"] if key else "#D5D8E0", alpha=0.92 if key else 0.62, ec="none", zorder=3 if key else 2))
        if key:
            ax.text(0.5, (y0 + y1 - n) / 2, f"{n} tiles", ha="center", va="center", color="white", fontweight="bold", fontsize=BASE, rotation=-38, zorder=5)
for top, tot, x, tx, ha in ((L, m.sum(axis=1), 0, -0.03, "right"), (R, m.sum(axis=0), 1 - W, 1.03, "left")):
    for k in order:
        if tot[k]:
            ax.add_patch(Rectangle((x, top[k] - tot[k]), W, tot[k], fc=COLOUR[k], ec="none", zorder=4))
            name = "Other (bare)" if ha == "left" and k == "Other" else k
            ax.text(tx, top[k] - tot[k] / 2, f"{name}  {tot[k]}", ha=ha, va="center")
ax.set_xlim(0, 1); ax.set_ylim(-200 - 5 * GAP - 2, 2)
fig.text(0.215, 0.985, "Human label", fontsize=BASE, fontweight="semibold", ha="left", va="top"); fig.text(0.770, 0.985, "Dynamic World", fontsize=BASE, fontweight="semibold", ha="right", va="top")
save(fig, "Figure11_label_errors")
