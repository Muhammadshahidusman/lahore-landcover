"""Step 1: tile grid, spatial blocks and test/pool roles from the Lahore GeoTIFF.

Reads the raster directly (the old 4,481 JPEG patches are no longer used) and
writes work/tile_index.csv, work/tile_meta.json and results/lahore_osm/split_map.png.

    uv run python scripts/01_build_tile_index.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from lulc import config as cfg  # noqa: E402
from lulc.tiles import assign_roles, build_tile_table, read_scene  # noqa: E402

ROLE_CODES = {"invalid": 0, "pool": 1, "buffer": 2, "test": 3}


def plot_split(df, n_rows, n_cols, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    grid = np.zeros((n_rows, n_cols), dtype=int)
    grid[df["row"], df["col"]] = df["role"].map(ROLE_CODES)
    colors = ["#f2f2f2", "#4c9a6a", "#e0b84c", "#b0413e"]
    fig, ax = plt.subplots(figsize=(7, 7 * n_rows / n_cols))
    ax.imshow(grid, cmap=ListedColormap(colors), vmin=0, vmax=3, interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title("Spatial split of Lahore tiles (640 m)")
    ax.legend(handles=[Patch(color=c, label=n) for n, c in zip(ROLE_CODES, colors)],
              loc="lower left", frameon=True, fontsize=8)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tif", type=Path, default=cfg.LAHORE_TIF)
    ap.add_argument("--seed", type=int, default=cfg.SEED)
    args = ap.parse_args()
    cfg.ensure_dirs()
    from rasterio.warp import transform as warp

    rgb, valid, meta = read_scene(args.tif)
    df = assign_roles(build_tile_table(valid), seed=args.seed)

    a, b, c, d, e, f = meta["transform"]
    px = df["col"].to_numpy() * cfg.TILE + cfg.TILE / 2
    py = df["row"].to_numpy() * cfg.TILE + cfg.TILE / 2
    xs = a * px + b * py + c
    ys = d * px + e * py + f
    lon, lat = warp(meta["crs"], "EPSG:4326", xs.tolist(), ys.tolist())
    df["x"], df["y"], df["lon"], df["lat"] = xs, ys, lon, lat

    n_rows, n_cols = int(df["row"].max()) + 1, int(df["col"].max()) + 1
    meta.update({
        "source_tif": args.tif.name, "tile": cfg.TILE, "n_rows": n_rows, "n_cols": n_cols,
        "imagery_window": list(cfg.IMAGERY_WINDOW), "refl_max": cfg.REFL_MAX, "seed": args.seed,
        "block_tiles": cfg.BLOCK_TILES, "buffer_tiles": cfg.BUFFER_TILES,
        "test_block_frac": cfg.TEST_BLOCK_FRAC, "min_valid_frac": cfg.MIN_VALID_FRAC,
    })
    cfg.TILE_META_JSON.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    df.to_csv(cfg.TILE_INDEX_CSV, index=False)
    plot_split(df, n_rows, n_cols, cfg.RESULTS_DIR / "split_map.png")

    print(f"Scene {meta['width']} x {meta['height']} px, CRS {meta['crs']}")
    print(f"Tile grid {n_rows} x {n_cols} = {len(df):,} tiles")
    print(f"  tiles > 50% valid  : {(df.valid_frac > 0.5).sum():,}  (old map script rule)")
    print(f"  tiles >= {cfg.MIN_VALID_FRAC:.0%} valid : {(df.valid_frac >= cfg.MIN_VALID_FRAC).sum():,}  (used in this study)")
    print("Roles:")
    for role, n in df["role"].value_counts().items():
        print(f"  {role:<8} {n:6,d}")
    tb = df.loc[df.role == "test", "block_id"].nunique()
    pb = df.loc[df.role.isin(["pool", "buffer"]), "block_id"].nunique()
    print(f"Blocks: {tb} test, {pb} pool")
    print(f"Wrote {cfg.TILE_INDEX_CSV}, {cfg.TILE_META_JSON}, {cfg.RESULTS_DIR / 'split_map.png'}")


if __name__ == "__main__":
    main()
