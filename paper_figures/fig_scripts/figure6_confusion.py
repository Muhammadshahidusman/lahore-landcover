"""Figure 6. Confusion matrices of the source models and of the final map."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from style import *

setup()
K = CLASSES[:4]
s = pd.read_csv(DATA / "model_scores.csv")
CMAP = LinearSegmentedColormap.from_list("teal", ["#F3F6F7", "#8FC5C0", TEAL, "#064E4B"])


def shares(d):
    """Row percentages, averaged over the three seeds."""
    m = [pd.crosstab(g.true, g.predicted, normalize="index").reindex(index=K, columns=K, fill_value=0) for _, g in d.groupby("seed")]
    return 100 * sum(m) / len(m)


# final map: most common class of the 16 map cells in each tile
with rasterio.open(DATA / "lahore_landcover_160m.tif") as src:
    grid = src.read(1)
final = pd.read_csv(DATA / "tiles.csv"); final = final[final.human_sample_1.isin(K)]
major = [np.bincount(c[c < 5], minlength=5).argmax() for c in (grid[4 * r:4 * r + 4, 4 * c:4 * c + 4] for r, c in zip(final.row, final.col))]
final = pd.DataFrame(dict(true=final.human_sample_1.to_numpy(), predicted=np.array(CLASSES)[major], seed=0))
panels = [("EuroSAT", "test images", s[s.domain == "EuroSAT"]), ("Lahore", "EuroSAT statistics", s[(s.domain == "Lahore") & (s.norm == "eurosat")]),
          ("Lahore", "Lahore statistics", s[(s.domain == "Lahore") & (s.norm == "lahore")]), ("Lahore", "final map", final)]
fig, axes = plt.subplots(1, 4, figsize=(WIDTH, 2.62), sharey=True)
fig.subplots_adjust(left=0.128, right=0.995, top=0.800, bottom=0.235, wspace=0.09)
for ax, l, (t1, t2, d) in zip(axes, "abcd", panels):
    m = shares(d); print(t1, t2, m.round(1).to_numpy().tolist())
    ax.imshow(m, cmap=CMAP, vmin=0, vmax=100)
    for i in range(4):
        for j in range(4):
            v = m.iloc[i, j]
            ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=BASE, color=on(CMAP(v / 100)), fontweight="semibold" if i == j else "normal")
    ax.set_xticks(np.arange(-0.5, 4), minor=True); ax.set_yticks(np.arange(-0.5, 4), minor=True); ax.grid(which="minor", color="white", lw=2); ax.tick_params(which="both", length=0)
    ax.set_xticks(range(4), ["Urban", "Agri.", "Nat.", "Water"]); ax.set_yticks(range(4), ["Urban", "Agricultural", "Natural", "Water"])
    for sp in ax.spines.values():
        sp.set_visible(False)
    x = ax.get_position().x0
    letter(fig, x - 0.002, 0.985, l); fig.text(x + 0.022, 0.978, t1, fontsize=BASE, fontweight="medium", va="top"); fig.text(x + 0.022, 0.905, t2, fontsize=SMALL, color=GREY, va="top")
fig.text(0.006, 0.517, "Reference class", rotation=90, va="center", fontsize=SMALL); fig.text(0.561, 0.035, "Predicted class", ha="center", fontsize=SMALL)
save(fig, "Figure6_confusion")
