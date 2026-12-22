"""Shared look of all paper figures: fonts, colours and map elements.

Change a colour, a font size or the output resolution here and every figure follows.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from matplotlib import font_manager
from matplotlib.colors import to_rgb
from matplotlib.patches import Polygon, Rectangle
from rasterio.warp import transform as warp

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
OUT = HERE.parent / "Figures"

WIDTH = 7.2            # inches, full page width
DPI = 500

# One colour per land cover class, used in every figure
CLASSES = ["Urban", "Agricultural", "Natural", "Water", "Other"]
COLOUR = {"Urban": "#34365C", "Agricultural": "#F0C876", "Natural": "#4B9B6E",
          "Water": "#3E9BD6", "Other": "#DE6B48", "Mixed": "#DADCE2"}
INK, GREY, LIGHT = "#22252E", "#666B78", "#E4E6EB"
TEAL = "#0B7A75"

BASE, SMALL = 9, 8     # font sizes in points


def setup():
    for f in (DATA / "fonts").glob("*.otf"):
        font_manager.fontManager.addfont(str(f))
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Inter", "Arial", "DejaVu Sans"],
        "font.size": SMALL, "axes.labelsize": SMALL, "xtick.labelsize": SMALL, "ytick.labelsize": SMALL,
        "legend.fontsize": SMALL, "legend.frameon": False, "text.color": INK, "axes.labelcolor": INK,
        "xtick.color": GREY, "ytick.color": GREY, "xtick.labelcolor": INK, "ytick.labelcolor": INK,
        "axes.edgecolor": "#A9ADB8", "axes.linewidth": 0.7, "axes.spines.top": False, "axes.spines.right": False,
        "xtick.major.width": 0.7, "ytick.major.width": 0.7, "xtick.major.size": 3, "ytick.major.size": 0,
        "axes.axisbelow": True, "figure.facecolor": "white"})


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / f"{name}.png", dpi=DPI)
    print("Saved", OUT / f"{name}.png")


def letter(fig, x, y, s):
    """Bold panel letter at figure coordinates."""
    fig.text(x, y, s, fontsize=BASE + 2, fontweight="bold", ha="left", va="top")


def on(colour):
    """White or dark text, whichever reads better on this colour."""
    r, g, b = (c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in to_rgb(colour))
    lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return "white" if 1.05 / (lum + 0.05) > (lum + 0.05) / 0.066 else INK


# ---------------------------------------------------------------- maps
def read_rgb(name, brighten=True):
    """Satellite image and its extent; pixels without data become white."""
    with rasterio.open(DATA / name) as src:
        a, t = src.read().transpose(1, 2, 0), src.transform
    x = a / 255.0
    if brighten:                       # for display only, the models saw the original values
        x = np.clip(x * 1.55, 0, 1) ** 0.82
    x[a.max(axis=2) == 0] = 1
    return x, (t.c, t.c + a.shape[1] * t.a, t.f + a.shape[0] * t.e, t.f)


def outline():
    g = json.loads((DATA / "district_outline.geojson").read_text())
    return np.array(g["features"][0]["geometry"]["coordinates"][0])


def base_map(ax, pad=1200, edge=INK, lw=0.8):
    """District outline, equal scale and no frame."""
    o = outline()
    ax.add_patch(Polygon(o, closed=True, fill=False, ec=edge, lw=lw, zorder=5, joinstyle="round"))
    ax.set_xlim(o[:, 0].min() - pad, o[:, 0].max() + pad)
    ax.set_ylim(o[:, 1].min() - pad, o[:, 1].max() + pad)
    ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def north_arrow(ax, x=0.06, y=0.95, size=0.085, colour=INK):
    """Plain north arrow; x and y are fractions of the panel."""
    ax.annotate("", xy=(x, y), xytext=(x, y - size), xycoords="axes fraction", textcoords="axes fraction",
                arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.45", color=colour, lw=1.1,
                                shrinkA=0, shrinkB=0), zorder=9)
    ax.text(x, y + 0.008, "N", transform=ax.transAxes, ha="center", va="bottom", fontsize=SMALL,
            fontweight="semibold", color=colour, zorder=9)


def scale_bar(ax, km, x=0.70, y=0.05, colour=INK, box=False):
    """Plain scale bar in true map units; x and y are fractions of the panel."""
    x0, x1 = ax.get_xlim(); y0, y1 = ax.get_ylim()
    a, b = x0 + x * (x1 - x0), y0 + y * (y1 - y0)
    h = 0.012 * (y1 - y0)
    if box:                            # white backing for bars drawn on an image
        ax.add_patch(Rectangle((a - 3 * h, b - 3 * h), km * 1000 + 6 * h, 13 * h, fc="white", ec="none", alpha=0.88, zorder=8))
    ax.plot([a, a, a + km * 1000, a + km * 1000], [b + h, b, b, b + h], color=colour, lw=1.1, zorder=9,
            solid_joinstyle="miter", solid_capstyle="butt")
    ax.text(a + km * 500, b + 1.5 * h, f"{km} km", ha="center", va="bottom", fontsize=SMALL, color=colour, zorder=9)


def degree_ticks(ax, lons=(74.1, 74.3, 74.5), lats=(31.3, 31.4, 31.5, 31.6)):
    """Longitude and latitude ticks for a UTM map (EPSG:32643)."""
    y0, x0 = ax.get_ylim()[0], ax.get_xlim()[0]
    lat0 = warp("EPSG:32643", "EPSG:4326", [x0 + 30000], [y0])[1][0]
    lon0 = warp("EPSG:32643", "EPSG:4326", [x0], [y0 + 27000])[0][0]
    ax.set_xticks([warp("EPSG:4326", "EPSG:32643", [v], [lat0])[0][0] for v in lons], [f"{v:.1f}°E" for v in lons])
    ax.set_yticks([warp("EPSG:4326", "EPSG:32643", [lon0], [v])[1][0] for v in lats], [f"{v:.1f}°N" for v in lats],
                  rotation=90, va="center")
    ax.tick_params(length=3, width=0.7, color="#A9ADB8", labelcolor=GREY)
    for s in ("left", "bottom", "top", "right"):
        ax.spines[s].set_visible(True); ax.spines[s].set_color("#C9CCD4"); ax.spines[s].set_linewidth(0.6)


def split_arrow(ax, x, y, h=0.10, colour=INK):
    """Two-tone north arrow; x, y is the tip as a fraction of the panel, h its height."""
    bb = ax.get_position(); f = ax.figure
    w = 0.27 * h * bb.height * f.get_figheight() / (bb.width * f.get_figwidth())
    for s, c in ((-1, "white"), (1, colour)):
        ax.add_patch(Polygon([(x, y), (x + s * w, y - h), (x, y - 0.70 * h)], closed=True, transform=ax.transAxes, fc=c, ec=colour, lw=0.7, joinstyle="miter", zorder=12))
    ax.text(x, y + 0.01, "N", transform=ax.transAxes, ha="center", va="bottom", fontsize=SMALL, fontweight="bold", color=colour, zorder=12)


def bar_scale(ax, km, x, y, parts=4, h=0.014, colour=INK):
    """Alternating scale bar with 0, half and full length labelled; x, y is its lower left corner."""
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    a, b, step, t = x0 + x * (x1 - x0), y0 + y * (y1 - y0), km * 1000 / parts, h * (y1 - y0)
    for i in range(parts):
        ax.add_patch(Rectangle((a + i * step, b), step, t, fc=colour if i % 2 == 0 else "white", ec=colour, lw=0.7, zorder=12))
    for v in (0, km / 2, km):
        ax.text(a + v * 1000, b + 1.9 * t, f"{v:g}", ha="center", va="bottom", fontsize=SMALL, zorder=12)
    ax.text(a + km * 1000 + 0.022 * (x1 - x0), b + t / 2, "km", ha="left", va="center", fontsize=SMALL, zorder=12)


def geo_path(name, project=None, keep=None):
    """Reads a GeoJSON layer as a list of (properties, matplotlib path)."""
    from matplotlib.path import Path as MPath
    out = []
    for f in json.loads((DATA / f"{name}.geojson").read_text())["features"]:
        g = f["geometry"]
        if g is None or (keep and not keep(f["properties"])):
            continue
        kind, c = g["type"], g["coordinates"]
        lines = {"LineString": [c], "MultiLineString": c, "Polygon": c, "MultiPolygon": [r for q in c for r in q] if kind == "MultiPolygon" else []}.get(kind, [])
        v, codes = [], []
        for ring in lines:
            a = np.array(ring, float)[:, :2]
            if project:
                a = np.column_stack(project(a[:, 0], a[:, 1]))
            v.append(a); codes += [1] + [2] * (len(a) - 1)
        if v:
            out.append((f["properties"], MPath(np.vstack(v), codes)))
    return out


def tile_image(tiles, colours):
    """Turns one colour per tile into an image. `colours` is a Series of hex colours by tile_id."""
    img = np.ones((tiles.row.max() + 1, tiles.col.max() + 1, 4)); img[..., 3] = 0
    for (r, c), v in zip(tiles[["row", "col"]].to_numpy(), colours):
        if isinstance(v, str):
            img[r, c] = (*to_rgb(v), 1)
    x0 = (tiles.x - tiles.col * 640 - 320).iloc[0]; y1 = (tiles.y + tiles.row * 640 + 320).iloc[0]
    return img, (x0, x0 + img.shape[1] * 640, y1 - img.shape[0] * 640, y1)


def swatches(ax_or_fig, items, **kw):
    """Legend made of small squares: items = [(label, colour), ...]."""
    h = [Rectangle((0, 0), 1, 1, fc=c, ec="#A9ADB8" if c in ("#FFFFFF", "white") else "none", lw=0.6) for _, c in items]
    opt = dict(handlelength=0.95, handleheight=0.95, handletextpad=0.5, columnspacing=1.5, borderaxespad=0)
    return ax_or_fig.legend(h, [l for l, _ in items], **{**opt, **kw})
