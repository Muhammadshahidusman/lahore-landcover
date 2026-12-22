"""Turn OpenStreetMap features into per-tile class fractions and weak labels.

Geometry functions import geopandas/shapely lazily so ``derive_labels`` can be
tested without them.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as cfg


def _col(gdf, name):
    return gdf[name] if name in gdf.columns else pd.Series([None] * len(gdf), index=gdf.index)


def build_class_geoms(layers: dict, crs: str) -> dict:
    """Map OSM layers to {class: numpy array of shapely polygons} in the tile CRS.

    ``layers`` maps layer name -> GeoDataFrame (any CRS), as written by
    scripts/02_download_osm.py. Missing layers are skipped.
    """
    import geopandas as gpd

    parts = {c: [] for c in cfg.TAXONOMY}

    def proj(name):
        g = layers.get(name)
        if g is None or len(g) == 0:
            return None
        return g.to_crs(crs)

    lu = proj("landuse")
    if lu is not None:
        vals = _col(lu, "landuse")
        for cls, allowed in cfg.LANDUSE_RULES.items():
            parts[cls].append(lu.geometry[vals.isin(allowed)])

    for name in ("natural", "water"):
        g = proj(name)
        if g is None:
            continue
        nat = _col(g, "natural")
        for cls, allowed in cfg.NATURAL_RULES.items():
            parts[cls].append(g.geometry[nat.isin(allowed)])
        if name == "water":                           # any water=* polygon is water
            parts["Water"].append(g.geometry[_col(g, "water").notna()])

    le = proj("leisure")
    if le is not None:
        parts["Natural"].append(le.geometry[_col(le, "leisure").isin(cfg.LEISURE_NATURAL)])

    bd = proj("buildings")
    if bd is not None:
        parts["Urban"].append(bd.geometry.buffer(cfg.BUILDING_BUFFER_M))

    rd = proj("roads")
    if rd is not None:
        w = _col(rd, "highway").map(cfg.ROAD_WIDTH_M)
        keep = w.notna()
        parts["Urban"].append(rd.geometry[keep].buffer(w[keep].astype(float) / 2.0))

    ww = proj("waterways")
    if ww is not None:
        w = _col(ww, "waterway").map(cfg.WATERWAY_WIDTH_M)
        keep = w.notna()
        parts["Water"].append(ww.geometry[keep].buffer(w[keep].astype(float) / 2.0))

    out = {}
    for cls, lst in parts.items():
        lst = [s for s in lst if s is not None and len(s)]
        if not lst:
            out[cls] = np.array([], dtype=object)
            continue
        s = gpd.GeoSeries(pd.concat(lst, ignore_index=True), crs=crs)
        s = s[s.notna() & ~s.is_empty].make_valid()
        s = s[s.geom_type.isin(["Polygon", "MultiPolygon", "GeometryCollection"])]
        out[cls] = s.to_numpy()
    return out


def tile_fractions(tile_polys, class_geoms: dict, priority=cfg.PRIORITY) -> pd.DataFrame:
    """Area fraction of each class per tile, resolving overlaps by ``priority``."""
    import shapely
    from shapely.strtree import STRtree

    trees = {c: STRtree(g) for c, g in class_geoms.items() if len(g)}
    rows = []
    for poly in tile_polys:
        remaining = poly
        total = poly.area
        rec = {c: 0.0 for c in cfg.TAXONOMY}
        for c in priority:
            if c not in trees or remaining.is_empty:
                continue
            idx = trees[c].query(remaining)
            if len(idx) == 0:
                continue
            inter = shapely.intersection(class_geoms[c][idx], remaining)
            u = shapely.union_all(inter)
            if u.is_empty or u.area <= 0:
                continue
            rec[c] = float(u.area / total)
            remaining = remaining.difference(u)
        rows.append(rec)
    return pd.DataFrame(rows, columns=cfg.TAXONOMY)


def derive_labels(frac: pd.DataFrame, min_frac: float = cfg.OSM_MIN_FRAC,
                  classes=cfg.TAXONOMY) -> pd.DataFrame:
    """Weak label = dominant class if it covers >= min_frac of the tile, else 'Unlabeled'.

    Unmapped land is not evidence of anything, so tiles where OSM is sparse
    stay unlabeled instead of being forced into a class.
    """
    f = frac[list(classes)]
    top = f.idxmax(axis=1)
    topv = f.max(axis=1)
    return pd.DataFrame({
        "osm_label": top.where(topv >= min_frac, "Unlabeled"),
        "osm_top_frac": topv,
        "osm_mapped_frac": f.sum(axis=1).clip(upper=1.0),
    }, index=frac.index)
