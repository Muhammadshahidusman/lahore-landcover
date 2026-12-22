"""Shared look for every paper figure: fonts, colours, map furniture, saving.

One place to change the style of all figures. Land-cover colours are the same
in every chart and map so a reader learns them once.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

# ---- colours -------------------------------------------------------------
INK, MUTED, GRID, PAPER = "#1f1f1e", "#6b6a63", "#e6e5df", "#ffffff"
NODATA = "#f2f2f0"
# Land-cover classes (same order as cfg.TAXONOMY). Conventional hues; every use
# also carries a text label, so identity never rests on colour alone.
CLASS_COLORS = {"Urban": "#c8372d", "Agricultural": "#e8c35a", "Natural": "#2f8f46",
                "Water": "#2b6cb0", "Other": "#a39e93", "Mixed": "#d9d6cf", "Unlabelled": "#efeee9"}
# Validated categorical order for non-class series (blue, orange, aqua, yellow).
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
INIT_STYLE = {"eurosat": (SERIES[0], "^", "EuroSAT weights"),
              "imagenet": (SERIES[1], "o", "ImageNet weights"),
              "rf": (SERIES[2], "D", "Random forest (RGB features)"),
              "scratch": (SERIES[3], "s", "ResNet50 from scratch")}
SOURCE_NAME = {"osm": "OpenStreetMap", "gold": "Dynamic World (as published)",
               "dwfix": "Dynamic World, bare → Urban"}

FULL_W = 7.0   # inches, two-column / full page width
HALF_W = 3.4


def setup():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Inter", "DejaVu Sans"],
        "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
        "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
        "text.color": INK, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.spines.top": False, "axes.spines.right": False,
        "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.04,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    })
    return plt


def tidy(ax, grid="y"):
    if grid:
        ax.grid(axis=grid, color=GRID, lw=0.6)
        ax.set_axisbelow(True)
    ax.tick_params(length=2.5, width=0.6)


def panel(ax, letter, x=-0.02, y=1.02):
    ax.text(x, y, f"({letter})", transform=ax.transAxes, fontsize=9.5, fontweight="bold",
            ha="right", va="bottom")


def save(fig, path: Path, formats=("png", "pdf")):
    path.parent.mkdir(parents=True, exist_ok=True)
    for f in formats:
        fig.savefig(path.with_suffix("." + f))
    import matplotlib.pyplot as plt
    plt.close(fig)


# ---- map furniture --------------------------------------------------------
class LonLat:
    """UTM metres <-> lon/lat, fitted on the tile-centre coordinates of the scene.

    A quadratic fit over a ~65 km scene is accurate to well under one pixel
    and avoids a pyproj dependency for drawing tick labels.
    """

    def __init__(self, x, y, lon, lat):
        self.c_ll = [self._fit(x, y, v) for v in (lon, lat)]
        self.c_xy = [self._fit(lon, lat, v) for v in (x, y)]

    @staticmethod
    def _design(a, b):
        a, b = np.asarray(a, float), np.asarray(b, float)
        return np.stack([np.ones_like(a), a, b, a * a, a * b, b * b], axis=-1)

    def _fit(self, a, b, v):
        return np.linalg.lstsq(self._design(a, b), np.asarray(v, float), rcond=None)[0]

    def to_xy(self, lon, lat):
        d = self._design(lon, lat)
        return d @ self.c_xy[0], d @ self.c_xy[1]


def add_lonlat_ticks(ax, ll: LonLat, extent_km, step=0.1):
    """Degree ticks on the bottom and left frame of a map drawn in UTM km."""
    x0, x1, y0, y1 = extent_km
    ymid, xmid = (y0 + y1) / 2 * 1000, (x0 + x1) / 2 * 1000
    lons = np.arange(73.0, 76.0, step)
    lats = np.arange(30.0, 33.0, step)
    xt = [(float(ll.to_xy(lo, _lat_at(ll, xmid, ymid))[0]) / 1000, lo) for lo in lons]
    xt = [(x, lo) for x, lo in xt if x0 < x < x1]
    yt = [(float(ll.to_xy(_lon_at(ll, xmid, ymid), la)[1]) / 1000, la) for la in lats]
    yt = [(y, la) for y, la in yt if y0 < y < y1]
    ax.set_xticks([x for x, _ in xt], [f"{lo:.1f}°E" for _, lo in xt])
    ax.set_yticks([y for y, _ in yt], [f"{la:.1f}°N" for _, la in yt], rotation=90, va="center")
    ax.tick_params(length=2, labelsize=6.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(True)
    for s in ax.spines.values():
        s.set_linewidth(0.6)
        s.set_color(MUTED)


def _lat_at(ll, x, y):
    return float(ll._design(x, y) @ ll.c_ll[1])


def _lon_at(ll, x, y):
    return float(ll._design(x, y) @ ll.c_ll[0])


def add_scalebar(ax, extent_km, length_km=10, loc=(0.05, 0.05), height_frac=0.012, mid_label=True):
    from matplotlib.patches import Rectangle
    x0, x1, y0, y1 = extent_km
    bx = x0 + loc[0] * (x1 - x0)
    by = y0 + loc[1] * (y1 - y0)
    h = height_frac * (y1 - y0)
    half = length_km / 2
    for i, (start, color) in enumerate([(0, INK), (half, "white")]):
        ax.add_patch(Rectangle((bx + start, by), half, h, facecolor=color, edgecolor=INK, lw=0.6, zorder=6))
    marks = ((0, "0"), (half, f"{half:g}"), (length_km, f"{length_km:g} km")) if mid_label else \
        ((0, "0"), (length_km, f"{length_km:g} km"))
    for v, t in marks:
        ax.text(bx + v, by + 1.8 * h, t, ha="center", va="bottom", fontsize=6.5, zorder=6,
                bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none", alpha=0.7))


def add_north_arrow(ax, loc=(0.93, 0.86), size=0.07):
    ax.annotate("N", xy=(loc[0], loc[1] + size), xytext=(loc[0], loc[1]), xycoords="axes fraction",
                ha="center", va="center", fontsize=8, fontweight="bold", zorder=7,
                arrowprops=dict(arrowstyle="-|>,head_width=0.35,head_length=0.6", color=INK, lw=1.2))


def stretch(rgb: np.ndarray, valid: np.ndarray, lo=2, hi=98, gamma=0.9) -> np.ndarray:
    """Per-band percentile stretch for display only (analysis uses the raw values)."""
    out = np.zeros(rgb.shape, dtype=float)
    for b in range(3):
        band = rgb[..., b].astype(float)
        p1, p2 = np.percentile(band[valid], [lo, hi])
        out[..., b] = np.clip((band - p1) / max(p2 - p1, 1e-6), 0, 1) ** gamma
    out[~valid] = 1.0
    return out


def block_mean(a: np.ndarray, f: int) -> np.ndarray:
    h, w = a.shape[0] // f * f, a.shape[1] // f * f
    a = a[:h, :w]
    return a.reshape(h // f, f, w // f, f, *a.shape[2:]).mean(axis=(1, 3))
