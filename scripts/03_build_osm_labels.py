"""Step 3: per-tile OSM class fractions and weak labels.

Writes work/osm_labels.csv with one row per valid tile: frac_<class> for each
taxonomy class, osm_label (dominant class or 'Unlabeled') and coverage.

    uv run python scripts/03_build_osm_labels.py [--min-frac 0.6]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402

from lulc import config as cfg  # noqa: E402
from lulc.osm import build_class_geoms, derive_labels, tile_fractions  # noqa: E402
from lulc.tiles import tile_bounds  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--min-frac", type=float, default=cfg.OSM_MIN_FRAC)
    args = ap.parse_args()

    import geopandas as gpd
    import shapely

    meta = json.loads(cfg.TILE_META_JSON.read_text(encoding="utf-8"))
    idx = pd.read_csv(cfg.TILE_INDEX_CSV)
    tiles = idx[idx.role.isin(["test", "pool", "buffer"])].reset_index(drop=True)

    layers = {}
    for name in cfg.OSM_LAYERS:
        try:
            layers[name] = gpd.read_file(cfg.OSM_GPKG, layer=name)
            print(f"  layer {name:<10} {len(layers[name]):8,d} features")
        except Exception as exc:  # noqa: BLE001
            print(f"  layer {name:<10} missing ({type(exc).__name__}), skipped")

    geoms = build_class_geoms(layers, meta["crs"])
    for c, g in geoms.items():
        print(f"  class {c:<12} {len(g):8,d} polygons")

    polys = [shapely.box(*tile_bounds(meta, r, c)) for r, c in zip(tiles.row, tiles.col)]
    frac = tile_fractions(polys, geoms)
    lab = derive_labels(frac, args.min_frac)
    out = pd.concat([tiles[["tile_id", "role", "block_id"]], frac.add_prefix("frac_"), lab], axis=1)
    out.to_csv(cfg.OSM_LABELS_CSV, index=False)

    print(f"\nWeak labels at min_frac={args.min_frac} (tiles):")
    print(pd.crosstab(out["osm_label"], out["role"], margins=True).to_string())
    unl = (out.osm_label == "Unlabeled").mean()
    print(f"\nUnlabeled share: {unl:.1%}. Check where these tiles are before trusting class balance;"
          " OSM in rural Punjab is often unmapped, so labels are not missing at random.")
    print(f"Wrote {cfg.OSM_LABELS_CSV}")


if __name__ == "__main__":
    main()
