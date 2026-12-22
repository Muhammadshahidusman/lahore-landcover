"""Figure 10. Tile labels from OpenStreetMap (a), Dynamic World (b) and corrected Dynamic World (c)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd
from style import *

setup()
tiles = pd.read_csv(DATA / "tiles.csv")
tiles["osm_label"] = tiles.osm_label.replace("Unlabeled", "Mixed")
used = tiles.role != "buffer"
fig = plt.figure(figsize=(WIDTH, 2.75))
for i, (col, name) in enumerate((("osm_label", "OpenStreetMap"), ("dw_label", "Dynamic World"), ("dw_corrected", "Dynamic World, corrected"))):
    ax = fig.add_axes([0.004 + i * 0.334, 0.125, 0.324, 0.750])
    img, ext = tile_image(tiles, tiles[col].where(used).map(COLOUR))
    ax.imshow(img, extent=ext, interpolation="nearest"); base_map(ax, pad=400, lw=0.7)
    fig.text(0.030 + i * 0.334, 0.985, name, va="top", fontsize=BASE, fontweight="medium"); letter(fig, 0.008 + i * 0.334, 0.993, "abc"[i])
    if i == 0:
        north_arrow(ax, x=0.09, y=0.90, size=0.12); scale_bar(ax, 15, x=0.68, y=0.05)
swatches(fig, [(k, COLOUR[k]) for k in CLASSES] + [("No single class", COLOUR["Mixed"])], loc="lower center", bbox_to_anchor=(0.5, 0.015), ncol=6)
save(fig, "Figure10_free_label_maps")
