"""Figure 14. Details of the final map along the Ravi River (a, b) and at the urban fringe (c, d)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from matplotlib.colors import ListedColormap
from style import *

setup()
with rasterio.open(DATA / "lahore_landcover_160m.tif") as src:
    lc, t = np.ma.masked_equal(src.read(1), 255), src.transform
S, GAP, SPLIT, H = 1.70, 0.06, 0.24, 2.32
fig = plt.figure(figsize=(WIDTH, H))
x = (WIDTH - 4 * S - 2 * GAP - SPLIT) / 2; n = 0
for name in ("ravi", "fringe"):
    img, e = read_rgb(f"detail_{name}_rgb_10m.tif")
    for kind in ("Satellite image", "Land cover map"):
        ax = fig.add_axes([x / WIDTH, 0.34 / H, S / WIDTH, S / H])
        if kind == "Satellite image":
            ax.imshow(img, extent=e, interpolation="antialiased")
        else:
            ax.imshow(lc, cmap=ListedColormap([COLOUR[c] for c in CLASSES]), vmin=-0.5, vmax=4.5, interpolation="nearest",
                      extent=(t.c, t.c + lc.shape[1] * t.a, t.f + lc.shape[0] * t.e, t.f))
        ax.set_xlim(e[0], e[1]); ax.set_ylim(e[2], e[3]); ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(True); s.set_color("#C9CCD4"); s.set_linewidth(0.6)
        letter(fig, x / WIDTH, 0.990, "abcd"[n]); fig.text((x + 0.17) / WIDTH, 0.975, kind, va="top"); n += 1
        if n == 1:
            scale_bar(ax, 2, x=0.71, y=0.07, box=True)
        x += S + GAP
    x += SPLIT - GAP
swatches(fig, [(k, COLOUR[k]) for k in ("Urban", "Agricultural", "Water")], loc="lower center", bbox_to_anchor=(0.5, 0.015), ncol=3)
save(fig, "Figure14_map_details")
