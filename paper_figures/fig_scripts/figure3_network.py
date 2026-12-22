"""Figure 3. The ResNet50 network, drawn from the published layer sizes."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from style import *

setup()
fig = plt.figure(figsize=(WIDTH, 2.35)); ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 72); ax.set_ylim(0, 23.5); ax.axis("off")
MID = 12.6


def block(x, h, w, colour, d=1.5):
    """Feature map as a box: h stands for its side in pixels, w for its channels. Returns the right edge."""
    k, y = d * h / 14, MID - h / 2
    ax.add_patch(Polygon([(x, y + h), (x + k, y + h + k), (x + w + k, y + h + k), (x + w, y + h)], fc=colour, ec="white", lw=0.8, alpha=0.65))
    ax.add_patch(Polygon([(x + w, y), (x + w + k, y + k), (x + w + k, y + h + k), (x + w, y + h)], fc=colour, ec="white", lw=0.8, alpha=0.80))
    ax.add_patch(Rectangle((x, y), w, h, fc=colour, ec="white", lw=0.8))
    return x + w + k


def arrow(a, b):
    ax.annotate("", xy=(b, MID), xytext=(a, MID), arrowprops=dict(arrowstyle="-|>,head_width=0.16,head_length=0.32", color=GREY, lw=0.9, shrinkA=0, shrinkB=0))


def label(x, top, bottom):
    ax.text(x, 2.9, top, ha="center", va="center", fontsize=SMALL, fontweight="semibold")
    ax.text(x, 1.0, bottom, ha="center", va="center", fontsize=SMALL, color=GREY)


tile = plt.imread(str(DATA / "example_tiles" / "lahore_Urban.png"))
ax.imshow(tile, extent=(1.2, 12.2, MID - 5.5, MID + 5.5), zorder=3); ax.set_aspect("auto"); ax.set_xlim(0, 72); ax.set_ylim(0, 23.5)
label(6.7, "Input tile", "224 × 224 × 3")
stages = [("Conv 1", "112 × 64", 12.0, 0.9), ("Stage 1", "56 × 256", 9.6, 1.5), ("Stage 2", "28 × 512", 7.4, 2.2), ("Stage 3", "14 × 1024", 5.4, 3.0), ("Stage 4", "7 × 2048", 3.7, 4.0)]
ramp = ["#BFDEDB", "#8FC5C0", "#5CA9A3", "#2C8C86", TEAL]
x, prev = 16.6, 12.6
for (n, s, h, w), c in zip(stages, ramp):
    arrow(prev, x - 0.3); prev = block(x, h, w, c) + 0.3
    label(x + w / 2 + 0.3, n, s); x = prev + 4.0 + (0.8 if n in ("Conv 1", "Stage 1") else 0.6)
arrow(prev, x - 0.3)
ax.add_patch(Rectangle((x, MID - 4.6), 0.9, 9.2, fc="#7B5EA7", ec="none")); label(x + 0.45, "Pooling", "2048"); arrow(x + 1.2, x + 4.4)
for y, n, t in ((MID + 2.6, "10", "EuroSAT\nclasses"), (MID - 2.6, "5", "Lahore\nclasses")):
    ax.text(x + 6.6, y, n, ha="center", va="center", fontsize=BASE + 3, fontweight="semibold", color=TEAL)
    ax.text(x + 8.4, y, t, ha="left", va="center", fontsize=SMALL, linespacing=1.15)
label(x + 8.6, "Output", "softmax")
save(fig, "Figure3_network")
