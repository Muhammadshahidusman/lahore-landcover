"""Figure 5. The same land cover classes in EuroSAT and in Lahore."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from PIL import Image
from style import *

setup()
S, GAP, SPLIT, H = 1.06, 0.05, 0.30, 1.60          # image size, gap in a pair, gap between pairs, height (inches)
fig = plt.figure(figsize=(WIDTH, H))
x = (WIDTH - 6 * S - 3 * GAP - 2 * SPLIT) / 2 
for cls, name in (("Urban", "Urban"), ("Agricultural", "Agricultural"), ("Water", "Water")):
    fig.text((x + S + GAP / 2) / WIDTH, 0.99, name, ha="center", va="top", fontsize=BASE, fontweight="semibold")
    for src, ext, label in (("eurosat", "jpg", "EuroSAT"), ("lahore", "png", "Lahore")):
        ax = fig.add_axes([x / WIDTH, 0.27 / H, S / WIDTH, S / H])
        ax.imshow(Image.open(DATA / "example_tiles" / f"{src}_{cls}.{ext}"), interpolation="bicubic")
        ax.axis("off")
        fig.text((x + S / 2) / WIDTH, 0.19 / H, label, ha="center", va="top", color=GREY)
        x += S + GAP
    x += SPLIT - GAP
save(fig, "Figure5_example_tiles")
