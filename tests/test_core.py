"""Unit tests for the parts that decide split validity, labels and statistics.

Run:  uv run python -m pytest tests -q     (or: uv run python tests/test_core.py)
These need only numpy, pandas and scikit-learn.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from lulc import config as cfg  # noqa: E402
from lulc.features import rgb_features  # noqa: E402
from lulc.metrics import accuracy, cluster_bootstrap, to_bins  # noqa: E402
from lulc.osm import derive_labels  # noqa: E402
from lulc.tiles import _dilate, assign_roles, build_tile_table, channel_stats, crop_tiles, tile_bounds  # noqa: E402


def _scene(h=64 * 40, w=64 * 48):
    valid = np.zeros((h, w), dtype=bool)
    yy, xx = np.ogrid[:h, :w]
    valid[((yy - h / 2) / (h / 2.2)) ** 2 + ((xx - w / 2) / (w / 2.2)) ** 2 < 1] = True   # ellipse "district"
    return valid


def test_tile_table_counts_and_fractions():
    valid = _scene()
    df = build_tile_table(valid)
    assert len(df) == 40 * 48
    assert df.valid_frac.between(0, 1).all()
    r, c = 20, 24                                             # centre tile is fully valid
    assert df.loc[(df.row == r) & (df.col == c), "valid_frac"].item() == 1.0
    assert df.loc[(df.row == 0) & (df.col == 0), "valid_frac"].item() == 0.0


def test_roles_no_pool_tile_touches_test():
    df = assign_roles(build_tile_table(_scene()), block_tiles=8, test_frac=0.3, buffer_tiles=1, seed=1)
    assert set(df.role) <= {"invalid", "test", "pool", "buffer"}
    test = set(zip(df.row[df.role == "test"], df.col[df.role == "test"]))
    for r, c in zip(df.row[df.role == "pool"], df.col[df.role == "pool"]):
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                assert (r + dr, c + dc) not in test
    # whole blocks: no block contains both test and pool tiles
    mixed = df[df.role.isin(["test", "pool"])].groupby("block_id").role.nunique()
    assert (mixed == 1).all()
    assert (df.loc[df.role != "invalid", "valid_frac"] >= cfg.MIN_VALID_FRAC).all()


def test_roles_deterministic():
    t = build_tile_table(_scene())
    a = assign_roles(t, seed=7).role
    b = assign_roles(t, seed=7).role
    assert (a == b).all()


def test_dilate():
    g = np.zeros((5, 5), dtype=bool)
    g[2, 2] = True
    assert _dilate(g, 1).sum() == 9
    assert _dilate(g, 0).sum() == 1


def test_crop_and_stats():
    rgb = np.zeros((128, 128, 3), dtype=np.uint8)
    rgb[64:, 64:] = 255
    t = crop_tiles(rgb, [0, 1], [0, 1])
    assert t.shape == (2, 64, 64, 3) and t[0].max() == 0 and t[1].min() == 255
    mean, std = channel_stats(t, chunk=1)
    assert np.allclose(mean, 0.5) and np.allclose(std, 0.5)


def test_tile_bounds_north_up():
    meta = {"transform": [10.0, 0.0, 1000.0, 0.0, -10.0, 5000.0]}
    assert tile_bounds(meta, 0, 0) == (1000.0, 5000.0 - 640.0, 1640.0, 5000.0)
    assert tile_bounds(meta, 1, 2) == (1000.0 + 1280.0, 5000.0 - 1280.0, 1000.0 + 1920.0, 5000.0 - 640.0)


def test_derive_labels():
    frac = pd.DataFrame([
        {"Urban": 0.7, "Agricultural": 0.2, "Natural": 0, "Water": 0, "Other": 0},
        {"Urban": 0.3, "Agricultural": 0.3, "Natural": 0, "Water": 0, "Other": 0},
        {"Urban": 0, "Agricultural": 0, "Natural": 0, "Water": 0, "Other": 0},
        {"Urban": 0, "Agricultural": 0, "Natural": 0, "Water": 0.6, "Other": 0},
    ])
    lab = derive_labels(frac, 0.6)
    assert lab.osm_label.tolist() == ["Urban", "Unlabeled", "Unlabeled", "Water"]
    assert np.isclose(lab.osm_mapped_frac[0], 0.9)


def test_to_bins_covers_all_classes():
    assert set(to_bins(range(10))) == set(cfg.BINS)
    assert to_bins([7])[0] == "Urban" and to_bins([6])[0] == "Agricultural"


def test_cluster_bootstrap():
    y = np.array(["a"] * 50 + ["b"] * 50, dtype=object)
    g = np.repeat(np.arange(10), 10)
    pt, lo, hi = cluster_bootstrap(y, y, g, accuracy, n_boot=200)
    assert pt == lo == hi == 1.0
    p = y.copy()
    p[g < 3] = "x"                                            # blocks 0-2 entirely wrong
    pt, lo, hi = cluster_bootstrap(y, p, g, accuracy, n_boot=500)
    assert np.isclose(pt, 0.7) and lo < 0.7 < hi


def test_rgb_features_shape():
    x = np.random.RandomState(0).randint(0, 255, (4, 64, 64, 3)).astype(np.uint8)
    f = rgb_features(x)
    assert f.shape == (4, 18) and np.isfinite(f).all()


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print("ok", t.__name__)
    print(f"{len(tests)} tests passed")
