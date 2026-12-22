"""Figure 1. Location of Lahore District (a) and the district with test blocks and human samples (b)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import ConnectionPatch, PathPatch
from pyproj import Transformer
from style import *

setup()
RED, BLUE, SEA, SAND, TAN = "#D7301F", "#1F66B0", "#DCE9F4", "#F4E8CF", "#DDBF8B"
H = 4.05
fig = plt.figure(figsize=(WIDTH, H))


def frame(ax):
    for s in ax.spines.values():
        s.set_visible(True); s.set_color(INK); s.set_linewidth(1.1); s.set_zorder(20)
    ax.tick_params(length=3, width=0.8, color=INK, labelcolor=INK, left=True, right=False)


def graticule(ax, to_map, lons, lats, lon_text, lat_text, right=False):
    """Dashed meridians and parallels with tick labels on the frame."""
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    xt, yt = [], []
    for v in lons:
        la = np.linspace(min(lats) - 12, max(lats) + 12, 600); x, y = to_map(np.full_like(la, v), la)
        ax.plot(x, y, color="#8C919D", lw=0.55, ls=(0, (4, 3)), zorder=4); xt.append(np.interp(y0, y, x))
    for v in lats:
        lo = np.linspace(min(lons) - 14, max(lons) + 14, 600); x, y = to_map(lo, np.full_like(lo, v))
        ax.plot(x, y, color="#8C919D", lw=0.55, ls=(0, (4, 3)), zorder=4); yt.append(np.interp(x1 if right else x0, x, y))
    ax.set_xticks(xt, [lon_text(v) for v in lons])
    ax.set_yticks(yt, [lat_text(v) for v in lats], rotation=90, va="center")
    if right:
        ax.yaxis.tick_right()
    ax.set_xlim(x0, x1); ax.set_ylim(y0, y1)


# ------------------------------------------------------------ (a) locator
AW = 2.42
AY = 0.235 + 3.62 - AW * 1.02             # upper edges of both maps are level
a = fig.add_axes([0.048, AY / H, AW / WIDTH, AW * 1.02 / H])
lcc = Transformer.from_crs(4326, "+proj=lcc +lat_0=30 +lon_0=69 +lat_1=25 +lat_2=35 +datum=WGS84", always_xy=True).transform
a.set_facecolor(SEA); a.set_aspect("equal")
a.set_xlim(-1010e3, 1010e3); a.set_ylim(-1000e3, 1060e3)
for _, p in geo_path("locator_countries", lcc):
    a.add_patch(PathPatch(p, fc="white", ec="#9A9EA9", lw=0.6, zorder=1))
for q, p in geo_path("locator_provinces", lcc):
    a.add_patch(PathPatch(p, fc=TAN if q["name"] == "Punjab" else SAND, ec="#B99A62", lw=0.6, zorder=2))
for _, p in geo_path("locator_disputed", lcc):
    a.add_patch(PathPatch(p, fc="#ECECEE", ec="#7F8492", lw=0.7, ls=(0, (2.5, 1.5)), zorder=3))
graticule(a, lcc, (60, 65, 70, 75, 80), (25, 30, 35), lambda v: f"{v}°E", lambda v: f"{v}°N")
utm_to_lcc = Transformer.from_crs(32643, "+proj=lcc +lat_0=30 +lon_0=69 +lat_1=25 +lat_2=35 +datum=WGS84", always_xy=True).transform
o = outline(); d = np.column_stack(utm_to_lcc(o[:, 0], o[:, 1]))
a.add_patch(Polygon(d, fc=INK, ec=INK, lw=0.4, zorder=6))
m = d.mean(axis=0); half = 62e3
zoom = Rectangle((m[0] - half, m[1] - half), 2 * half, 2 * half, fc="none", ec=RED, lw=1.4, zorder=8); a.add_patch(zoom)
for lon, lat, t, kw in ((66.2, 28.2, "PAKISTAN", dict(fontweight="bold")), (66.0, 33.9, "Afghanistan", dict(color=GREY)), (60.3, 28.1, "Iran", dict(color=GREY)),
                        (73.3, 26.4, "India", dict(color=GREY)), (77.0, 38.2, "China", dict(color=GREY)), (71.7, 30.4, "Punjab", {}),
                        (63.7, 23.7, "Arabian Sea", dict(color=BLUE, style="italic")), (74.95, 35.25, "Jammu and\nKashmir", dict(color=GREY, linespacing=1.0))):
    a.text(*lcc(lon, lat), t, ha="center", va="center", zorder=9, **kw)
split_arrow(a, 0.09, 0.90, h=0.13); bar_scale(a, 500, 0.075, 0.045, h=0.016)
frame(a)

# ------------------------------------------------------------ (b) district
BW, BH = 4.02, 3.62
b = fig.add_axes([(WIDTH - BW - 0.24) / WIDTH, 0.235 / H, BW / WIDTH, BH / H])
o = outline(); cx, cy = (o[:, 0].min() + o[:, 0].max()) / 2, (o[:, 1].min() + o[:, 1].max()) / 2
wx = 66500; b.set_xlim(cx - wx / 2, cx + wx / 2); b.set_ylim(cy - wx * BH / BW / 2, cy + wx * BH / BW / 2); b.set_aspect("equal")
img, ext = read_rgb("lahore_rgb_20m.tif")
b.imshow(0.55 * img + 0.45, extent=ext, interpolation="antialiased", zorder=1)
utm = Transformer.from_crs(4326, 32643, always_xy=True).transform
dms = lambda v, s: f"{int(v)}°{round(v % 1 * 60):02d}′{s}"
graticule(b, utm, (74.0, 74.2, 74.4, 74.6), (31.3, 31.4, 31.5, 31.6), lambda v: dms(v, "E"), lambda v: dms(v, "N"), right=True)
plt.rcParams["hatch.linewidth"] = 0.55
for _, p in geo_path("test_blocks"):
    b.add_patch(PathPatch(p, fc="none", ec=BLUE, lw=0.9, hatch="////", zorder=5))
for q, p in geo_path("major_roads"):
    b.add_patch(PathPatch(p, fc="none", ec="#4A4D57", lw=1.0 if q["highway"] in ("motorway", "trunk") else 0.6, zorder=4, capstyle="round"))
clip = Polygon(o, transform=b.transData)
for _, p in geo_path("rivers"):
    b.add_patch(PathPatch(p, fc="none", ec="#3E9BD6", lw=1.5, zorder=3, capstyle="round"))
b.add_patch(Polygon(o, closed=True, fc="none", ec=INK, lw=1.5, joinstyle="round", zorder=7))
t = pd.read_csv(DATA / "tiles.csv")
s1, s2 = t[t.human_sample_1.notna()], t[t.human_sample_2.notna()]
b.scatter(s1.x, s1.y, s=8, c=INK, ec="white", lw=0.3, zorder=8)
b.scatter(s2.x, s2.y, s=10, marker="^", c=RED, ec="white", lw=0.3, zorder=8)
b.scatter(*utm(74.314, 31.565), s=95, marker="*", fc="white", ec=INK, lw=0.9, zorder=10)
b.text(*utm(74.165, 31.505), "Ravi River", color=BLUE, style="italic", rotation=47, ha="center", va="center", zorder=9)
split_arrow(b, 0.055, 0.925, h=0.095); bar_scale(b, 20, 0.13, 0.905)
fig.legend([Line2D([], [], color=INK, lw=1.6), Rectangle((0, 0), 1, 1, fc="none", ec=BLUE, lw=0.9, hatch="////"), Line2D([], [], color="#4A4D57", lw=1),
          Line2D([], [], color="#3E9BD6", lw=1.6), Line2D([], [], ls="", marker="*", ms=8.5, mfc="white", mec=INK, mew=0.8),
          Line2D([], [], ls="", marker="o", ms=3.6, mfc=INK, mec="none"), Line2D([], [], ls="", marker="^", ms=4.2, mfc=RED, mec="none")],
         ["Study area", "Test blocks", "Major roads", "Rivers", "City centre", "Human sample 1", "Human sample 2"],
         loc="lower left", bbox_to_anchor=(0.048, 0.02 / H), ncol=2, borderaxespad=0, handlelength=1.8, handletextpad=0.6, labelspacing=0.45, columnspacing=1.6)
frame(b); b.tick_params(right=True, left=False)

# Lines that connect the red box to the district map
for (x, y), corner in (((m[0] + half, m[1] + half), (0, 1)), ((m[0] + half, m[1] - half), (0, 0))):
    fig.add_artist(ConnectionPatch((x, y), corner, coordsA=a.transData, coordsB=b.transAxes, color=RED, lw=1.1, zorder=30))
letter(fig, 0.048, 0.995, "a"); letter(fig, (WIDTH - BW - 0.24) / WIDTH, 0.995, "b")
save(fig, "Figure1_study_area")
