"""Step 9: label-efficiency figure (mean +/- SD over seeds) with zero-shot reference lines.

    uv run python scripts/09_plot_results.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402

from lulc import config as cfg  # noqa: E402

STYLE = {"scratch": ("#8c8c8c", "s"), "imagenet": ("#3b6ea5", "o"),
         "eurosat": ("#b0413e", "^"), "rf": ("#4c9a6a", "D")}


def main() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    df = pd.read_csv(cfg.RESULTS_DIR / "finetune_curves_v2.csv")
    zs_path = cfg.RESULTS_DIR / "zero_shot_summary.csv"
    zs = pd.read_csv(zs_path) if zs_path.exists() else None
    sources = [s for s in ("osm", "gold") if s in set(df.source)]
    fig, axes = plt.subplots(1, len(sources), figsize=(5.5 * len(sources), 4.2), sharey=True, squeeze=False)
    for ax, src in zip(axes[0], sources):
        d = df[df.source == src].groupby(["init", "n_train"])["acc4"].agg(["mean", "std", "count"]).reset_index()
        for init, g in d.groupby("init"):
            col, mk = STYLE.get(init, ("black", "x"))
            ax.errorbar(g.n_train, 100 * g["mean"], yerr=100 * g["std"].fillna(0), color=col, marker=mk,
                        capsize=3, label=init)
        if zs is not None:
            for _, r in zs.iterrows():
                ax.axhline(100 * r.lahore_acc, ls="--" if r.norm == "source" else ":", color="#b0413e", lw=1,
                           label=f"EuroSAT zero-shot ({r.norm} stats)")
        ax.set_xscale("log")
        ax.set_xlabel(f"{'OSM' if src == 'osm' else 'Dynamic World'} labelled tiles used for training")
        ax.set_title(f"Trained on {'OSM labels' if src == 'osm' else 'Dynamic World labels'}")
        ax.grid(alpha=0.3)
    axes[0][0].set_ylabel("Test accuracy, 4 classes (%)")
    axes[0][-1].legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    out = cfg.RESULTS_DIR / "label_efficiency.png"
    fig.savefig(out, dpi=300)
    print(f"Wrote {out}")
    plot_human(plt)


TITLES = {"osm": "OSM labels", "gold": "Dynamic World labels", "dwfix": "Dynamic World, bare -> Urban"}


def plot_human(plt) -> None:
    """Same curves scored against the blind human-labelled test tiles (step 04c)."""
    path = cfg.RESULTS_DIR / "finetune_curves_v2.csv"
    if not path.exists():
        return
    df = pd.read_csv(path)
    if "h_acc4_w" not in df:
        return
    zs_path = cfg.RESULTS_DIR / "dw_check_zero_shot_vs_human.csv"
    zs = pd.read_csv(zs_path).groupby("norm").acc_vs_human.mean() if zs_path.exists() else None
    sources = [s for s in ("osm", "gold", "dwfix") if s in set(df.source)]
    fig, axes = plt.subplots(1, len(sources), figsize=(5 * len(sources), 4.2), sharey=True, squeeze=False)
    for ax, src in zip(axes[0], sources):
        d = df[df.source == src].groupby(["init", "n_train"])["h_acc4_w"].agg(["mean", "std"]).reset_index()
        for init, g in d.groupby("init"):
            col, mk = STYLE.get(init, ("black", "x"))
            ax.errorbar(g.n_train, 100 * g["mean"], yerr=100 * g["std"].fillna(0), color=col, marker=mk,
                        capsize=3, label=init)
        if zs is not None:
            for norm, v in zs.items():
                ax.axhline(100 * v, ls="--" if norm == "source" else ":", color="#b0413e", lw=1,
                           label=f"EuroSAT zero-shot, {norm} stats (4 classes)")
        ax.set_xscale("log")
        ax.set_xlabel("labelled tiles used for training")
        ax.set_title(f"Trained on {TITLES[src]}")
        ax.grid(alpha=0.3)
    axes[0][0].set_ylabel("Accuracy vs human labels, 4 classes, weighted (%)")
    axes[0][-1].legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    out = cfg.RESULTS_DIR / "label_efficiency_human.png"
    fig.savefig(out, dpi=300)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
