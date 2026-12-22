"""Metrics with spatially honest uncertainty (cluster bootstrap over blocks)."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score, precision_recall_fscore_support

from . import config as cfg


def to_bins(pred_idx) -> np.ndarray:
    """Map EuroSAT 10-class indices to the 4-bin taxonomy (array of names)."""
    return np.array([cfg.EUROSAT_TO_BIN[cfg.EUROSAT_CLASSES[int(i)]] for i in pred_idx], dtype=object)


def macro_f1(y_true, y_pred, labels) -> float:
    return float(f1_score(y_true, y_pred, labels=list(labels), average="macro", zero_division=0))


def accuracy(y_true, y_pred) -> float:
    return float(accuracy_score(y_true, y_pred))


def per_class(y_true, y_pred, labels):
    p, r, f, s = precision_recall_fscore_support(
        y_true, y_pred, labels=list(labels), zero_division=0)
    return [
        {"class": l, "precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(s[i])}
        for i, l in enumerate(labels)
    ]


def cluster_bootstrap(y_true, y_pred, groups, stat_fn, n_boot: int = 2000,
                      seed: int = 0, alpha: float = 0.05):
    """Point estimate and percentile CI, resampling whole spatial blocks.

    Tiles in the same block are spatially correlated, so resampling tiles
    individually would give intervals that are too narrow.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    groups = np.asarray(groups)
    uniq = np.unique(groups)
    idx_by_group = [np.where(groups == g)[0] for g in uniq]
    point = float(stat_fn(y_true, y_pred))
    if len(uniq) < 2:
        return point, float("nan"), float("nan")
    rng = np.random.RandomState(seed)
    vals = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.randint(0, len(uniq), len(uniq))
        idx = np.concatenate([idx_by_group[i] for i in pick])
        vals[b] = stat_fn(y_true[idx], y_pred[idx])
    lo, hi = np.nanpercentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return point, float(lo), float(hi)


def kappa(a, b) -> float:
    return float(cohen_kappa_score(a, b))
