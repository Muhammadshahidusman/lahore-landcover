"""Step 4b: automatic reference labels from Google Dynamic World (no hand labeling).

For every pool/test tile, takes the per-pixel Dynamic World class (mode over the
same Jan-Mar 2026 window as the imagery), counts pixels per class inside the
tile on Earth Engine, maps the 9 DW classes to our taxonomy and keeps the
dominant class when it covers >= min_frac of the tile, else "Mixed".

Writes work/reference_fractions.csv and work/gold_labels.csv. The second file
has the same columns the hand-label merge would write, so steps 06-09 run
unchanged; "gold" now means "Dynamic World reference".

    uv run python scripts/04b_reference_labels.py [--min-frac 0.6]

Needs a working Earth Engine login (GEE_PROJECT_ID in .env). If none is stored
yet, a browser window opens once to sign in.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402

from lulc import config as cfg  # noqa: E402
from lulc.tiles import tile_bounds  # noqa: E402

DW_CLASSES = ["water", "trees", "grass", "flooded_vegetation", "crops",
              "shrub_and_scrub", "built", "bare", "snow_and_ice"]
DW_TO_TAXONOMY = {"water": "Water", "trees": "Natural", "grass": "Natural",
                  "flooded_vegetation": "Natural", "crops": "Agricultural",
                  "shrub_and_scrub": "Natural", "built": "Urban",
                  "bare": "Other", "snow_and_ice": "Other"}
START, END = "2026-01-01", "2026-03-30"      # same window as the Sentinel-2 composite


def init_ee():
    import ee
    try:
        from dotenv import load_dotenv
        load_dotenv(cfg.ROOT / ".env")
    except Exception:  # noqa: BLE001
        pass
    project = os.environ.get("GEE_PROJECT_ID")
    try:
        ee.Initialize(project=project)
    except Exception:  # noqa: BLE001
        ee.Authenticate()
        ee.Initialize(project=project)
    return ee


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--min-frac", type=float, default=cfg.OSM_MIN_FRAC)
    ap.add_argument("--batch", type=int, default=250)
    args = ap.parse_args()
    cfg.ensure_dirs()

    meta = json.loads(cfg.TILE_META_JSON.read_text(encoding="utf-8"))
    idx = pd.read_csv(cfg.TILE_INDEX_CSV)
    tiles = idx[idx.role.isin(["test", "pool"])].reset_index(drop=True)
    print(f"{len(tiles)} tiles to label ({(tiles.role == 'test').sum()} test, {(tiles.role == 'pool').sum()} pool)")

    ee = init_ee()
    dw = (ee.ImageCollection("GOOGLE/DYNAMICWORLD/V1").filterDate(START, END)
          .select("label").mode().rename("label"))
    n_img = ee.ImageCollection("GOOGLE/DYNAMICWORLD/V1").filterDate(START, END).size().getInfo()
    print(f"Dynamic World images in {START}..{END}: {n_img}")

    rows = []
    for s in range(0, len(tiles), args.batch):
        chunk = tiles.iloc[s:s + args.batch]
        feats = []
        for r in chunk.itertuples():
            geom = ee.Geometry.Rectangle(list(tile_bounds(meta, r.row, r.col)), meta["crs"], False)
            feats.append(ee.Feature(geom, {"tile_id": int(r.tile_id)}))
        fc = ee.FeatureCollection(feats)
        red = dw.reduceRegions(collection=fc, reducer=ee.Reducer.frequencyHistogram(),
                               scale=10, crs=meta["crs"])
        for attempt in range(1, 4):
            try:
                out = red.getInfo()["features"]
                break
            except Exception as exc:  # noqa: BLE001
                print(f"  batch {s} attempt {attempt} failed: {str(exc)[:150]}")
                time.sleep(10 * attempt)
        else:
            sys.exit("Earth Engine kept failing; rerun the step.")
        for f in out:
            hist = f["properties"].get("histogram", {}) or {}
            tot = sum(hist.values()) or 1
            rec = {"tile_id": f["properties"]["tile_id"]}
            for i, name in enumerate(DW_CLASSES):
                rec[f"dw_{name}"] = float(hist.get(str(i), 0.0)) / tot
            rows.append(rec)
        print(f"  {min(s + args.batch, len(tiles))}/{len(tiles)} tiles done", flush=True)

    dwf = pd.DataFrame(rows)
    for c in cfg.TAXONOMY:
        dwf[f"ref_{c}"] = sum(dwf[f"dw_{k}"] for k, v in DW_TO_TAXONOMY.items() if v == c)
    dwf = tiles[["tile_id", "role", "block_id"]].merge(dwf, on="tile_id")
    dwf.to_csv(cfg.WORK_DIR / "reference_fractions.csv", index=False)

    ref = dwf[[f"ref_{c}" for c in cfg.TAXONOMY]].set_axis(cfg.TAXONOMY, axis=1)
    top, share = ref.idxmax(axis=1), ref.max(axis=1)
    label = top.where(share >= args.min_frac, "Mixed")
    gold = pd.DataFrame({"tile_id": dwf.tile_id, "set": dwf.role, "double": False,
                         "label_final": label, "n_annotators": 0, "ref_top_frac": share.round(4)})
    gold.to_csv(cfg.GOLD_LABELS_CSV, index=False)

    print(f"\nReference labels (Dynamic World, min_frac={args.min_frac}):")
    print(pd.crosstab(gold.label_final, gold.set, margins=True).to_string())
    print(f"\nWrote {cfg.GOLD_LABELS_CSV}")


if __name__ == "__main__":
    main()
