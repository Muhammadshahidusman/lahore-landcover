"""Hand-crafted RGB tile features for the classical baseline (random forest)."""
from __future__ import annotations

import numpy as np


def rgb_features(tiles: np.ndarray) -> np.ndarray:
    """(N, H, W, 3) uint8 -> (N, 18): mean, std, p10/p50/p90 per band, 2 gradients, excess green."""
    x = tiles.astype(np.float32) / 255.0
    mean = x.mean(axis=(1, 2))
    std = x.std(axis=(1, 2))
    q = np.percentile(x, [10, 50, 90], axis=(1, 2))          # (3, N, 3)
    q = q.transpose(1, 0, 2).reshape(len(x), -1)             # (N, 9)
    gray = x.mean(axis=3)
    gx = np.abs(np.diff(gray, axis=2)).mean(axis=(1, 2))
    gy = np.abs(np.diff(gray, axis=1)).mean(axis=(1, 2))
    exg = (2 * x[..., 1] - x[..., 0] - x[..., 2]).mean(axis=(1, 2))
    return np.concatenate([mean, std, q, gx[:, None], gy[:, None], exg[:, None]], axis=1)
