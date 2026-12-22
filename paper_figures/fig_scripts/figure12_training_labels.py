"""Figure 12. Accuracy against the number of free training labels."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd
from style import *

setup()
runs = pd.read_csv(DATA / "training_runs.csv")
MODEL = {"scratch": ("Random weights", "#9BA0AC", "^"), "rf": ("Random forest", "#D9822B", "D"),
         "imagenet": ("ImageNet weights", "#7B5EA7", "s"), "eurosat": ("EuroSAT weights", TEAL, "o")}
NO_LABELS = 79.0       # accuracy with Lahore statistics and no labels (Table 2)
fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.85), sharey=True, gridspec_kw=dict(width_ratios=[0.55, 1, 1]))
fig.subplots_adjust(left=0.072, right=0.988, top=0.775, bottom=0.175, wspace=0.13)
for ax, l, (src, title) in zip(axes, "abc", (("osm", "OpenStreetMap"), ("gold", "Dynamic World"), ("dwfix", "Dynamic World, corrected"))):
    for key, (name, col, mk) in MODEL.items():
        g = 100 * runs[(runs.source == src) & (runs.init == key)].groupby("n_train").h_acc4_w.mean()
        ax.plot(g.index, g, color=col, lw=1.8, marker=mk, ms=5, mec="white", mew=0.8, label=name)
    ax.axhline(NO_LABELS, color=INK, lw=0.9, ls=(0, (1.5, 2)), zorder=1)
    ax.set_xscale("log"); ax.minorticks_off()
    t = [100, 285] if src == "osm" else [25, 100, 250, 1000]
    ax.set_xticks(t, [f"{v:,}" for v in t]); ax.set_xlim(t[0] / 1.25, t[-1] * 1.25)
    ax.set_ylim(28, 92); ax.set_yticks([30, 50, 70, 90]); ax.grid(axis="y", color=LIGHT, lw=0.6); ax.spines["left"].set_visible(False)
    x = ax.get_position().x0
    letter(fig, x - 0.002, 0.885, l); fig.text(x + 0.022, 0.878, title, fontsize=BASE, fontweight="medium", va="top")
axes[1].text(1150, NO_LABELS + 1.2, "No labels", ha="right", va="bottom", color=INK)
axes[0].set_ylabel("Accuracy (%)"); axes[1].set_xlabel("Training tiles (log scale)")
h, n = axes[0].get_legend_handles_labels()
fig.legend(h[::-1], n[::-1], loc="upper center", ncol=4, bbox_to_anchor=(0.52, 0.995), handlelength=1.8, columnspacing=1.8, borderaxespad=0)
save(fig, "Figure12_training_labels")
