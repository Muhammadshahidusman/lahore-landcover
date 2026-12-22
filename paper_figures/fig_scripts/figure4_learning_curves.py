"""Figure 4. Learning curves of the source models (a, b) and of the adapted models (c)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd
from style import *

setup()
h = pd.read_csv(DATA / "training_history.csv")
e = h[h.stage == "eurosat"].groupby("epoch")[["train_loss", "val_acc"]].mean()
fig, (a, b, c) = plt.subplots(1, 3, figsize=(WIDTH, 2.45), gridspec_kw=dict(width_ratios=[1, 1, 1.35]))
fig.subplots_adjust(left=0.068, right=0.988, top=0.835, bottom=0.195, wspace=0.36)

for ax, y, name in ((a, e.train_loss, "Training loss"), (b, 100 * e.val_acc, "Validation accuracy (%)")):
    ax.plot(e.index, y, color=TEAL, lw=2, marker="o", ms=5, mec="white", mew=0.8)
    ax.set_xlim(0.7, 6.3); ax.set_xticks(range(1, 7)); ax.set_xlabel("Epoch")
a.set_ylim(0, 0.34); a.set_yticks([0, 0.1, 0.2, 0.3]); b.set_ylim(95, 100); b.set_yticks(range(95, 101))
b.annotate(f"{100 * e.val_acc[6]:.1f}", (6, 100 * e.val_acc[6]), xytext=(0, 6), textcoords="offset points", ha="center", fontweight="semibold", color=TEAL)

w = h[(h.source == "dwfix") & (h.n_train == 1000)].groupby(["init", "epoch"]).train_loss.mean()
for k, (name, col, mk) in {"scratch": ("Random", "#9BA0AC", "^"), "imagenet": ("ImageNet", "#7B5EA7", "s"), "eurosat": ("EuroSAT", TEAL, "o")}.items():
    c.plot(w[k].index, w[k], color=col, lw=1.8, marker=mk, ms=4, mec="white", mew=0.6, label=name)
c.set_yscale("log"); c.minorticks_off(); c.set_ylim(0.001, 1); c.set_yticks([0.001, 0.01, 0.1, 1], ["0.001", "0.01", "0.1", "1"])
c.set_xlim(0.3, 15.7); c.set_xticks([1, 5, 10, 15]); c.set_xlabel("Epoch")
c.legend(loc="lower left", handlelength=1.6, labelspacing=0.3, borderaxespad=0.2)
for ax, l, t in ((a, "a", "Training loss"), (b, "b", "Validation accuracy (%)"), (c, "c", "Training loss, Lahore")):
    ax.grid(axis="y", color=LIGHT, lw=0.6); ax.spines["left"].set_visible(False)
    x = ax.get_position().x0; letter(fig, x - 0.055, 0.985, l); fig.text(x - 0.028, 0.975, t, fontsize=BASE, fontweight="medium", va="top")
save(fig, "Figure4_learning_curves")
