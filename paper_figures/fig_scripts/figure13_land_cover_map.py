"""Figure 13. Final land cover map of Lahore District."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd
from matplotlib.colors import ListedColormap
from style import *

setup()
area = pd.read_csv(DATA / "mapped_area.csv", index_col="class").km2
with rasterio.open(DATA / "lahore_landcover_160m.tif") as src:
    lc, t = np.ma.masked_equal(src.read(1), 255), src.transform
H = 4.35
fig = plt.figure(figsize=(WIDTH, H))
ax = fig.add_axes([0.050, 0.065, 0.670, 0.920])
ax.imshow(lc, cmap=ListedColormap([COLOUR[c] for c in CLASSES]), vmin=-0.5, vmax=4.5, interpolation="nearest",
          extent=(t.c, t.c + lc.shape[1] * t.a, t.f + lc.shape[0] * t.e, t.f))
base_map(ax, pad=900); degree_ticks(ax); north_arrow(ax, y=0.93); scale_bar(ax, 10, x=0.76, y=0.045)
fig.text(0.745, 0.640, "Land cover", fontsize=BASE, fontweight="semibold", va="bottom")
for i, k in enumerate(CLASSES[:4]):
    y = 0.585 - i * 0.075
    fig.add_artist(Rectangle((0.745, y - 0.016), 0.022, 0.022 * WIDTH / H, fc=COLOUR[k], ec="none", transform=fig.transFigure))
    fig.text(0.780, y, k, va="center"); fig.text(0.985, y, f"{area[k]:,.0f} km²", va="center", ha="right", color=GREY)
save(fig, "Figure13_land_cover_map")
