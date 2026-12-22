"""Figure 9. Grad-CAM maps of the source network for one Lahore tile of each class."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd
from style import *

setup()
g = np.load(DATA / "gradcam.npz"); info = pd.read_csv(DATA / "gradcam.csv").set_index(["human", "norm"]); K = CLASSES[:4]
SHARED = {"AnnualCrop": "Agricultural", "PermanentCrop": "Agricultural", "Pasture": "Agricultural", "Forest": "Natural", "HerbaceousVegetation": "Natural",
          "Highway": "Urban", "Industrial": "Urban", "Residential": "Urban", "River": "Water", "SeaLake": "Water"}
NAME = {"AnnualCrop": "annual crop", "PermanentCrop": "permanent crop", "HerbaceousVegetation": "herb. vegetation", "SeaLake": "sea or lake"}
fig = plt.figure(figsize=(WIDTH, 5.15)); W = 1.42; H = W / 5.15; W /= WIDTH; x0, gap = 0.112, 0.222
for r, norm in enumerate((None, "eurosat", "lahore")):
    y = 0.682 - r * 0.325 + (0.018 if r else 0)
    fig.text(0.004, y + H / 2, ("Tile", "EuroSAT\nstatistics", "Lahore\nstatistics")[r], va="center", fontsize=BASE, fontweight="medium", linespacing=1.3)
    for c, k in enumerate(K):
        ax = fig.add_axes([x0 + c * gap, y, W, H]); ax.set_xticks([]); ax.set_yticks([])
        im = np.clip(g[f"{k}_tile"] / 255 * 1.35, 0, 1)
        if norm is None:
            ax.imshow(im, extent=(0, 1, 0, 1), interpolation="bilinear"); ax.set_title(k, fontsize=BASE, fontweight="medium", pad=5)
            for sp in ax.spines.values():
                sp.set_visible(False)
            continue
        ax.imshow(im.mean(2), cmap="gray", vmin=0, vmax=1, extent=(0, 1, 0, 1), interpolation="bilinear")
        shown = ax.imshow(g[f"{k}_{norm}"], cmap="inferno", vmin=0, vmax=1, alpha=0.55, extent=(0, 1, 0, 1), interpolation="bilinear")
        p = info.loc[(k, norm)]; good = SHARED[p.predicted] == k
        for sp in ax.spines.values():
            sp.set_visible(True); sp.set_color(TEAL if good else COLOUR["Other"]); sp.set_linewidth(1.6)
        ax.set_xlabel(("✓ " if good else "✗ ") + NAME.get(p.predicted, p.predicted.lower()), fontsize=SMALL, color=TEAL if good else "#B5482A", labelpad=4)
save(fig, "Figure9_gradcam")
