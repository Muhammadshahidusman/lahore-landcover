"""Loads finished results once, so every paper figure and table uses the same numbers.

"Human" means the blind labels of step 04c (200 test tiles). Accuracies against
them are weighted by stratum so they describe the whole test set, because the
200 tiles were sampled with extra weight on rare Dynamic World classes.
"""
from __future__ import annotations

import json
from functools import cached_property

import numpy as np
import pandas as pd

from . import config as cfg

BINS4 = ["Urban", "Agricultural", "Natural", "Water"]
CLASSES = list(cfg.TAXONOMY)            # Urban, Agricultural, Natural, Water, Other


class PaperData:
    R = cfg.RESULTS_DIR

    @cached_property
    def idx(self) -> pd.DataFrame:
        return pd.read_csv(cfg.TILE_INDEX_CSV)

    @cached_property
    def meta(self) -> dict:
        return json.loads(cfg.TILE_META_JSON.read_text(encoding="utf-8"))

    @cached_property
    def osm(self) -> pd.DataFrame:
        return pd.read_csv(cfg.OSM_LABELS_CSV)

    @cached_property
    def dw(self) -> pd.DataFrame:
        return pd.read_csv(cfg.GOLD_LABELS_CSV)

    @cached_property
    def dw_fix(self) -> pd.Series:
        rf = pd.read_csv(cfg.WORK_DIR / "reference_fractions.csv")
        f = pd.DataFrame({"Urban": rf.dw_built + rf.dw_bare, "Agricultural": rf.dw_crops,
                          "Natural": rf.dw_trees + rf.dw_grass + rf.dw_flooded_vegetation + rf.dw_shrub_and_scrub,
                          "Water": rf.dw_water, "Other": rf.dw_snow_and_ice})
        return pd.Series(f.idxmax(axis=1).where(f.max(axis=1) >= cfg.OSM_MIN_FRAC, "Mixed").values,
                         index=rf.tile_id.values)

    @cached_property
    def human(self) -> pd.DataFrame:
        d = cfg.WORK_DIR / "dw_check"
        sheet = pd.read_csv(d / "dw_check_sheet.csv")
        lab = pd.concat([pd.read_csv(f) for f in sorted((d / "returned").glob("*.csv"))], ignore_index=True)
        lab = lab.drop_duplicates("tile_id", keep="last")[["tile_id", "label"]].rename(columns={"label": "human"})
        df = sheet.merge(lab, on="tile_id")
        df = df[df.human != "Unusable"].copy()
        pop = self.dw[self.dw["set"] == "test"].label_final.value_counts(normalize=True)
        df["w"] = df.dw_label.map(pop / df.dw_label.value_counts(normalize=True))
        return df.reset_index(drop=True)

    @cached_property
    def human_share(self) -> pd.Series:
        h = self.human
        return h.groupby("human").w.sum() / h.w.sum()

    @cached_property
    def eurosat(self) -> pd.DataFrame:
        return pd.read_csv(self.R / "eurosat_indomain.csv")

    @cached_property
    def zs_pred(self) -> pd.DataFrame:
        """Zero-shot predictions joined to the human labels."""
        zp = pd.read_csv(self.R / "zero_shot_predictions.csv")
        return zp.merge(self.human[["tile_id", "human", "w", "block_id"]], on="tile_id")

    def zero_shot_vs_human(self) -> pd.DataFrame:
        rows = []
        for (norm, seed), g in self.zs_pred.groupby(["norm", "seed"]):
            m = g[g.human.isin(BINS4)]
            r = {"norm": norm, "seed": seed, "acc4_w": float(np.average(m.pred_bin == m.human, weights=m.w))}
            for c in BINS4:
                s = m[m.human == c]
                r[f"recall_{c}"] = float((s.pred_bin == c).mean()) if len(s) else np.nan
            rows.append(r)
        return pd.DataFrame(rows)

    @cached_property
    def zs_summary(self) -> pd.DataFrame:
        return pd.read_csv(self.R / "zero_shot_summary.csv").set_index("norm")

    @cached_property
    def ft(self) -> pd.DataFrame:
        return pd.read_csv(self.R / "finetune_curves_v2.csv")

    @cached_property
    def osm_quality(self) -> pd.DataFrame:
        return pd.read_csv(self.R / "osm_label_quality.csv")

    @cached_property
    def osm_coverage(self) -> pd.DataFrame:
        return pd.read_csv(self.R / "osm_coverage_by_gold_class.csv")

    @cached_property
    def map_summary(self) -> dict:
        return json.loads((self.R / "map" / "map_summary.json").read_text(encoding="utf-8"))

    @cached_property
    def area(self) -> pd.DataFrame:
        return pd.read_csv(self.R / "map" / "area_by_class.csv")

    @cached_property
    def landcover(self) -> np.ndarray:
        return _read_band(self.R / "map" / "lahore_landcover.tif")

    @cached_property
    def confidence(self) -> np.ndarray:
        return _read_band(self.R / "map" / "lahore_confidence.tif")

    @property
    def stride(self) -> int:
        return int(self.map_summary["stride_px"])

    def map_at_human(self) -> pd.DataFrame:
        """Majority map class inside each human-labelled tile (as in step 10)."""
        k = cfg.TILE // self.stride
        lc = self.landcover
        h = self.human.merge(self.idx[["tile_id", "row", "col"]], on="tile_id", suffixes=("", "_i"))
        out = []
        for r, c in zip(h.row, h.col):
            b = lc[r * k:(r + 1) * k, c * k:(c + 1) * k].ravel()
            b = b[b != 255]
            out.append(CLASSES[int(np.bincount(b, minlength=len(CLASSES)).argmax())] if len(b) else "No data")
        h["map_class"] = out
        return h

    def rgb(self, factor: int = 2):
        """Display RGB (block-averaged) and valid mask, or (None, None) without rasterio."""
        try:
            from .tiles import read_scene
            rgb, valid, _ = read_scene(cfg.LAHORE_TIF)
        except Exception as exc:  # noqa: BLE001
            print(f"  RGB image not available here ({type(exc).__name__}); RGB panels are placeholders")
            return None, None
        from .paperstyle import block_mean
        return block_mean(rgb.astype(np.float32), factor), block_mean(valid.astype(np.float32), factor) > 0.5


def _read_band(path) -> np.ndarray:
    try:
        import rasterio
        with rasterio.open(path) as src:
            return src.read(1)
    except ImportError:
        from PIL import Image
        return np.array(Image.open(path))


def weighted_acc(y, p, w) -> float:
    y, p, w = np.asarray(y), np.asarray(p), np.asarray(w, float)
    return float(np.average(y == p, weights=w)) if len(y) else float("nan")
