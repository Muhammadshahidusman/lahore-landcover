"""Tile grid, spatial blocks and train/test roles for the Lahore scene.

Everything except ``read_scene`` is pure numpy/pandas so it can be unit tested
without rasterio or a GPU.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as cfg


def read_scene(path):
    """Read the 3-band GeoTIFF. Returns (rgb uint8 HxWx3, valid HxW bool, meta dict)."""
    import rasterio

    with rasterio.open(path) as src:
        arr = src.read([1, 2, 3]).astype(np.float32)
        nodata = src.nodata
        meta = {
            "crs": src.crs.to_string(),
            "transform": [float(v) for v in list(src.transform)[:6]],  # a b c d e f
            "width": int(src.width),
            "height": int(src.height),
        }
    valid = np.isfinite(arr).all(axis=0)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    valid &= arr.max(axis=0) > 0                       # all-zero pixels are no-data
    if nodata is not None and np.isfinite(nodata):
        valid &= ~(arr == nodata).all(axis=0)
    rgb = np.clip(arr / cfg.REFL_MAX * 255.0, 0, 255).astype(np.uint8).transpose(1, 2, 0)
    return rgb, valid, meta


def build_tile_table(valid: np.ndarray, tile: int = cfg.TILE) -> pd.DataFrame:
    """One row per non-overlapping tile with the fraction of valid pixels."""
    h, w = valid.shape
    n_rows, n_cols = h // tile, w // tile
    v = valid[: n_rows * tile, : n_cols * tile].reshape(n_rows, tile, n_cols, tile).mean(axis=(1, 3))
    rows, cols = np.indices((n_rows, n_cols))
    return pd.DataFrame({
        "tile_id": (rows * n_cols + cols).ravel(),
        "row": rows.ravel(),
        "col": cols.ravel(),
        "valid_frac": v.ravel(),
    })


def _dilate(grid: np.ndarray, k: int) -> np.ndarray:
    """Chebyshev dilation of a boolean grid by k cells (numpy only)."""
    if k <= 0:
        return grid.copy()
    n_rows, n_cols = grid.shape
    padded = np.pad(grid, k, mode="constant", constant_values=False)
    out = np.zeros_like(grid)
    for dy in range(2 * k + 1):
        for dx in range(2 * k + 1):
            out |= padded[dy:dy + n_rows, dx:dx + n_cols]
    return out


def assign_roles(
    df: pd.DataFrame,
    block_tiles: int = cfg.BLOCK_TILES,
    test_frac: float = cfg.TEST_BLOCK_FRAC,
    buffer_tiles: int = cfg.BUFFER_TILES,
    min_valid: float = cfg.MIN_VALID_FRAC,
    seed: int = cfg.SEED,
) -> pd.DataFrame:
    """Add block_id and role in {invalid, test, pool, buffer}.

    Whole blocks go to test or pool, so test tiles never share a block with
    training tiles. Pool tiles that touch a test tile are dropped (buffer).
    Leakage audit: no tile used for training or label sampling lies within
    ``buffer_tiles`` of any test tile.
    """
    df = df.copy()
    df["block_row"] = df["row"] // block_tiles
    df["block_col"] = df["col"] // block_tiles
    n_block_cols = int(df["block_col"].max()) + 1
    df["block_id"] = df["block_row"] * n_block_cols + df["block_col"]

    ok = (df["valid_frac"] >= min_valid).to_numpy()
    blocks = np.sort(df.loc[ok, "block_id"].unique())
    rng = np.random.RandomState(seed)
    n_test = max(1, int(round(test_frac * len(blocks))))
    test_blocks = set(rng.choice(blocks, n_test, replace=False).tolist())

    in_test_block = df["block_id"].isin(test_blocks).to_numpy()
    role = np.where(ok, np.where(in_test_block, "test", "pool"), "invalid")

    n_rows, n_cols = int(df["row"].max()) + 1, int(df["col"].max()) + 1
    grid = np.zeros((n_rows, n_cols), dtype=bool)
    sel = role == "test"
    grid[df["row"].to_numpy()[sel], df["col"].to_numpy()[sel]] = True
    near = _dilate(grid, buffer_tiles)[df["row"].to_numpy(), df["col"].to_numpy()]
    role = np.where((role == "pool") & near, "buffer", role)
    df["role"] = role
    return df


def crop_tiles(rgb: np.ndarray, rows, cols, tile: int = cfg.TILE) -> np.ndarray:
    """Stack tile crops as an (N, tile, tile, 3) uint8 array."""
    out = np.empty((len(rows), tile, tile, 3), dtype=np.uint8)
    for k, (r, c) in enumerate(zip(rows, cols)):
        out[k] = rgb[r * tile:(r + 1) * tile, c * tile:(c + 1) * tile]
    return out


def channel_stats(tiles: np.ndarray, chunk: int = 1000):
    """Per-channel mean and std of pixel values scaled to [0, 1], in float64."""
    n = 0
    s = np.zeros(3)
    s2 = np.zeros(3)
    for i in range(0, len(tiles), chunk):
        x = tiles[i:i + chunk].astype(np.float64) / 255.0
        s += x.sum(axis=(0, 1, 2))
        s2 += (x ** 2).sum(axis=(0, 1, 2))
        n += x.shape[0] * x.shape[1] * x.shape[2]
    mean = s / n
    std = np.sqrt(np.maximum(s2 / n - mean ** 2, 1e-12))
    return mean, std


def tile_bounds(meta: dict, row: int, col: int, tile: int = cfg.TILE):
    """(minx, miny, maxx, maxy) of a tile in the scene CRS (north-up rasters)."""
    a, _b, c, _d, e, f = meta["transform"]
    x0 = c + col * tile * a
    x1 = x0 + tile * a
    y0 = f + row * tile * e
    y1 = y0 + tile * e
    return (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
