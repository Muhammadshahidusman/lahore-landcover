"""Figure 7. Feature space of the source network (t-SNE) for EuroSAT and Lahore tiles."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd
from style import *

setup()
e = pd.read_csv(DATA / "feature_embedding.csv")
K = CLASSES[:4]; MARK = {"Urban": "s", "Agricultural": "o", "Natural": "^", "Water": "D"}
fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.85))
fig.subplots_adjust(left=0.008, right=0.992, top=0.890, bottom=0.115, wspace=0.04)
base = e[e.set == "EuroSAT"]
for ax, l, (name, title) in zip(axes, "abc", (("EuroSAT", "EuroSAT"), ("Lahore, EuroSAT statistics", "Lahore, EuroSAT statistics"), ("Lahore, Lahore statistics", "Lahore, Lahore statistics"))):
    d = e[e.set == name]
    if name != "EuroSAT":
        ax.scatter(base.x, base.y, s=7, color="#DFE2E8", lw=0, zorder=1)
    for k in K:
        q = d[d.label == k]
        ax.scatter(q.x, q.y, s=13, marker=MARK[k], color=COLOUR[k], ec="white", lw=0.3, zorder=2 if k == "Urban" else 3)
    ax.set_xlim(e.x.min() - 4, e.x.max() + 4); ax.set_ylim(e.y.min() - 4, e.y.max() + 4)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True); sp.set_color(LIGHT)
    x = ax.get_position().x0
    letter(fig, x, 0.985, l); fig.text(x + 0.026, 0.977, title, fontsize=BASE, fontweight="medium", va="top")
h = [plt.Line2D([], [], ls="", marker=MARK[k], ms=5, color=COLOUR[k], mec="white", mew=0.3) for k in K] + [plt.Line2D([], [], ls="", marker="o", ms=4.5, color="#CDD1D9", mew=0)]
fig.legend(h, K + ["EuroSAT (all classes)"], loc="lower center", ncol=5, bbox_to_anchor=(0.5, 0.005), handletextpad=0.2, columnspacing=1.6, borderaxespad=0)
save(fig, "Figure7_feature_space")
