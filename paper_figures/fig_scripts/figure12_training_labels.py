"""Figure 12. Accuracy against the number of free training labels, in both human samples."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd
from style import *

setup()
first = pd.read_csv(DATA / "training_runs.csv").rename(columns={"h_acc4_w": "acc"})
second = pd.read_csv(DATA / "training_runs_second_sample.csv").rename(columns={"acc4_w": "acc"})
second["n_train"] = second.budget.where(second.source != "osm", second.budget.clip(upper=285))   # 285 tiles were available
MODEL = {"scratch": ("Random weights", "#9BA0AC", "^"), "rf": ("Random forest", "#D9822B", "D"),
         "imagenet": ("ImageNet weights", "#7B5EA7", "s"), "eurosat": ("EuroSAT weights", TEAL, "o")}
ROWS = [("First sample", first, 79.0), ("Second sample", second, 83.7)]   # last value: Lahore statistics, no labels (Table 5)
fig, axes = plt.subplots(2, 3, figsize=(WIDTH, 4.75), sharey=True, gridspec_kw=dict(width_ratios=[0.55, 1, 1]))
fig.subplots_adjust(left=0.088, right=0.988, top=0.862, bottom=0.10, wspace=0.13, hspace=0.36)
for i, (sample, runs, no_labels) in enumerate(ROWS):
    for j, (src, title) in enumerate((("osm", "OpenStreetMap"), ("gold", "Dynamic World"), ("dwfix", "Dynamic World, corrected"))):
        ax = axes[i, j]
        for key, (name, col, mk) in MODEL.items():
            g = 100 * runs[(runs.source == src) & (runs.init == key)].groupby("n_train").acc.mean()
            ax.plot(g.index, g, color=col, lw=1.8, marker=mk, ms=5, mec="white", mew=0.8, label=name)
        ax.axhline(no_labels, color=INK, lw=0.9, ls=(0, (1.5, 2)), zorder=1)
        ax.set_xscale("log"); ax.minorticks_off()
        t = [100, 285] if src == "osm" else [25, 100, 250, 1000]
        ax.set_xticks(t, [f"{v:,}" for v in t]); ax.set_xlim(t[0] / 1.25, t[-1] * 1.25)
        ax.set_ylim(28, 94); ax.set_yticks([30, 50, 70, 90]); ax.grid(axis="y", color=LIGHT, lw=0.6); ax.spines["left"].set_visible(False)
        bb = ax.get_position()
        letter(fig, bb.x0 - 0.002, bb.y1 + 0.056, "abcdef"[3 * i + j]); fig.text(bb.x0 + 0.022, bb.y1 + 0.052, title, fontsize=BASE, fontweight="medium", va="top")
    axes[i, 0].set_ylabel(f"{sample}\nAccuracy (%)")
    axes[i, 1].text(1150, no_labels + 1.2, "No labels", ha="right", va="bottom", color=INK)
axes[1, 1].set_xlabel("Training tiles (log scale)")
h, n = axes[0, 0].get_legend_handles_labels()
fig.legend(h[::-1], n[::-1], loc="upper center", ncol=4, bbox_to_anchor=(0.52, 0.995), handlelength=1.8, columnspacing=1.8, borderaxespad=0)
save(fig, "Figure12_training_labels")
