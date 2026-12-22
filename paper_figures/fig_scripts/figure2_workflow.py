"""Figure 2. Flowchart of the study.

Standard symbols: slanted box = data, rectangle = process, diamond = decision,
filled rounded box = result. The flow runs left to right and no arrows cross.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from matplotlib.patches import FancyBboxPatch
from style import *

setup()
H = 3.35                                        # figure height in inches; all positions are in inches
COL = [0.56 + i * 1.216 for i in range(6)]      # column centres
ROW = [2.95, 2.10, 1.25, 0.35]                  # row centres, top to bottom
W, B = 0.98, 0.46                               # box width and height
DATA_FILL, STEP_FILL, ASK_FILL, RESULT_FILL = "#D5ECEA", "#F1F2F5", "#FBE3DA", COLOUR["Urban"]

fig = plt.figure(figsize=(WIDTH, H))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, WIDTH); ax.set_ylim(0, H); ax.axis("off")


def symbol(kind, x, y, w, h):
    if kind == "data":
        s = 0.15 * h
        ax.add_patch(Polygon([(x - w / 2 + s, y + h / 2), (x + w / 2 + s, y + h / 2), (x + w / 2 - s, y - h / 2), (x - w / 2 - s, y - h / 2)],
                             fc=DATA_FILL, ec=TEAL, lw=1, joinstyle="round", zorder=3))
    elif kind == "decision":
        ax.add_patch(Polygon([(x, y + h / 2), (x + w / 2, y), (x, y - h / 2), (x - w / 2, y)], fc=ASK_FILL, ec=COLOUR["Other"], lw=1, joinstyle="round", zorder=3))
    elif kind == "result":
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle=f"round,pad=0,rounding_size={0.32 * h}", fc=RESULT_FILL, ec=RESULT_FILL, lw=1, zorder=3))
    else:
        ax.add_patch(Rectangle((x - w / 2, y - h / 2), w, h, fc=STEP_FILL, ec="#7B8090", lw=1, zorder=3))


def box(kind, c, r, text):
    w, h = (1.00, 0.74) if kind == "decision" else (W - 0.12 if kind == "data" else W, B)
    symbol(kind, COL[c], ROW[r], w, h)
    ax.text(COL[c], ROW[r], text, ha="center", va="center", linespacing=1.15, zorder=4,
            color="white" if kind == "result" else INK, fontweight="medium")


def arrow(*points):
    """Straight or right-angled arrow through the given points."""
    x, y = zip(*points)
    if len(points) > 2:
        ax.plot(x[:-1], y[:-1], color=INK, lw=1.1, solid_joinstyle="miter", solid_capstyle="projecting", zorder=2)
    ax.annotate("", xy=points[-1], xytext=points[-2], zorder=2,
                arrowprops=dict(arrowstyle="-|>,head_width=0.17,head_length=0.36", color=INK, lw=1.1, shrinkA=0, shrinkB=0))


L, R = lambda c, k=W: COL[c] - k / 2, lambda c, k=W: COL[c] + k / 2
UP, DOWN = lambda r, k=B: ROW[r] + k / 2, lambda r, k=B: ROW[r] - k / 2

# Row 1: transfer of the European model
box("data", 0, 0, "EuroSAT"); box("step", 1, 0, "Train\nResNet50"); box("step", 2, 0, "Apply to\nLahore"); box("result", 3, 0, "Transfer\naccuracy")
arrow((R(0) - 0.06, ROW[0]), (L(1), ROW[0])); arrow((R(1), ROW[0]), (L(2), ROW[0])); arrow((R(2), ROW[0]), (L(3), ROW[0]))
# Row 2: imagery feeds both branches, the first human sample tests both
box("data", 0, 1, "Sentinel-2"); box("step", 1, 1, "Cut into\ntiles"); box("data", 3, 1, "Human\nsample 1")
arrow((R(0) - 0.06, ROW[1]), (L(1), ROW[1]))
ax.plot([R(1), COL[2]], [ROW[1]] * 2, color=INK, lw=1.1, zorder=2)
arrow((COL[2], ROW[1]), (COL[2], DOWN(0))); arrow((COL[2], ROW[1]), (COL[2], UP(2)))
arrow((COL[3], UP(1)), (COL[3], DOWN(0))); arrow((COL[3], DOWN(1)), (COL[3], UP(2, 0.74)))
# Row 3: free labels, check, training and map
box("data", 0, 2, "Free labels"); box("step", 2, 2, "Label tiles"); box("decision", 3, 2, "Labels\ncorrect?"); box("step", 4, 2, "Train\nmodel"); box("result", 5, 2, "Land cover\nmap")
arrow((R(0) - 0.06, ROW[2]), (L(2), ROW[2])); arrow((R(2), ROW[2]), (L(3, 1.00), ROW[2])); arrow((R(3, 1.00), ROW[2]), (L(4), ROW[2])); arrow((R(4), ROW[2]), (L(5), ROW[2]))
# Row 4: correction
box("step", 3, 3, "Correct\nlabels")
arrow((COL[3], DOWN(2, 0.74)), (COL[3], UP(3))); arrow((R(3), ROW[3]), (COL[4], ROW[3]), (COL[4], DOWN(2)))
ax.text(R(3, 1.00) - 0.005, ROW[2] + 0.055, "Yes", ha="left", va="bottom", color=GREY)
ax.text(COL[3] + 0.06, (DOWN(2, 0.74) + UP(3)) / 2 + 0.02, "No", ha="left", va="center", color=GREY)
# Independent test of the map
box("data", 5, 0, "Human\nsample 2"); box("result", 5, 1, "Map\naccuracy")
arrow((COL[5], DOWN(0)), (COL[5], UP(1))); arrow((COL[5], UP(2)), (COL[5], DOWN(1)))

# Key to the symbols
for (x, y), kind, name in zip(((0.24, 0.46), (0.24, 0.20), (1.30, 0.46), (1.30, 0.20)), ("data", "step", "decision", "result"), ("Data", "Process", "Decision", "Result")):
    symbol(kind, x, y, 0.27, 0.17 if kind == "decision" else 0.13)
    ax.text(x + 0.22, y, name, va="center", color=GREY)
save(fig, "Figure2_workflow")
