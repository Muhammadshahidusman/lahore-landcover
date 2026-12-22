"""Step 10: wall-to-wall Lahore land-cover map from free labels only.

Recipe chosen in step 07 (scored against the blind human labels of step 04c):
  * training labels: Dynamic World with 'bare' counted as Urban ("dwfix"),
    every labelled tile in the training pool (no hand labels)
  * ResNet50 from ImageNet weights (EuroSAT weights performed the same)
  * input standardised with Lahore's own channel statistics
Then a 64 x 64 window slides over the scene with a fixed stride; class
probabilities are averaged per stride-sized cell and the most likely class is
written to a GeoTIFF.

Outputs in results/lahore_osm/map/:
  lahore_landcover.tif        class codes 0..4 (see legend), 255 = no data
  lahore_confidence.tif       mean top-class probability x 100
  lahore_landcover.png        RGB image and map side by side
  area_by_class.csv           km2 and share of mapped area per class
  map_summary.json            training set, accuracy vs human and DW labels

    uv run python scripts/10_make_map.py [--stride 16] [--init imagenet]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from lulc import config as cfg  # noqa: E402
from lulc.tiles import channel_stats, crop_tiles, read_scene  # noqa: E402

COLORS = {"Urban": "#c0392b", "Agricultural": "#e9c46a", "Natural": "#2a9d4b",
          "Water": "#2b7bba", "Other": "#9e9e9e"}
MAP_DIR = cfg.RESULTS_DIR / "map"


def step07():
    spec = importlib.util.spec_from_file_location("s07", Path(__file__).with_name("07_finetune_curves.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def window_valid_fraction(valid: np.ndarray, ys, xs, t: int) -> np.ndarray:
    ii = np.pad(valid.astype(np.int64).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    return (ii[ys + t, xs + t] - ii[ys, xs + t] - ii[ys + t, xs] + ii[ys, xs]) / float(t * t)


def write_tif(path, arr, meta, stride, nodata, colormap=None):
    import rasterio
    from rasterio.transform import Affine

    a, b, c, d, e, f = meta["transform"]
    tr = Affine(a * stride, b, c, d, e * stride, f)
    with rasterio.open(path, "w", driver="GTiff", height=arr.shape[0], width=arr.shape[1], count=1,
                       dtype="uint8", crs=meta["crs"], transform=tr, nodata=nodata, compress="lzw") as dst:
        dst.write(arr, 1)
        if colormap:
            dst.write_colormap(1, colormap)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--init", default="imagenet", choices=["imagenet", "eurosat"])
    ap.add_argument("--stride", type=int, default=16, help="pixels; must divide 64. 16 px = 160 m cells")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=cfg.SEED)
    ap.add_argument("--min-valid", type=float, default=0.5, help="skip windows with less valid data")
    args = ap.parse_args()
    T, S = cfg.TILE, args.stride
    assert T % S == 0, "stride must divide the tile size"
    cfg.ensure_dirs()
    MAP_DIR.mkdir(parents=True, exist_ok=True)

    from lulc.models import build_resnet50, fit, get_device, predict_logits
    import torch

    s7 = step07()
    t0 = time.time()
    device = get_device()
    cidx = {c: i for i, c in enumerate(cfg.TAXONOMY)}
    rgb, valid, meta = read_scene(cfg.LAHORE_TIF)
    idx = pd.read_csv(cfg.TILE_INDEX_CSV)
    pool = idx[idx.role == "pool"]
    mean, std = channel_stats(crop_tiles(rgb, pool.row, pool.col))

    # ---- 1. train on free labels only
    lab = s7.dwfix_labels(cfg.OSM_MIN_FRAC)
    lab = lab[(lab.role == "pool") & lab.label.notna()][["tile_id", "label"]].merge(
        idx[["tile_id", "row", "col"]], on="tile_id")
    print(f"Training tiles (Dynamic World, bare->Urban): {len(lab)}  {lab.label.value_counts().to_dict()}")
    ck = cfg.MODELS_DIR / f"eurosat_resnet50_seed{args.seed}.pth"
    model = build_resnet50(len(cfg.TAXONOMY), args.init, eurosat_ckpt=ck if args.init == "eurosat" else None)
    fit(model, crop_tiles(rgb, lab.row, lab.col), lab.label.map(cidx).to_numpy(), epochs=args.epochs,
        lr=args.lr, batch_size=args.batch, seed=args.seed, device=device, mean=mean, std=std)
    torch.save({"model_state": model.state_dict(), "classes": cfg.TAXONOMY, "mean": list(mean),
                "std": list(std), "init": args.init, "labels": "dynamic_world_bare_to_urban",
                "n_train": int(len(lab))}, cfg.MODELS_DIR / "lahore_landcover_final.pth")

    # ---- 2. tile-level accuracy (same protocol as step 07)
    summary = {"n_train": int(len(lab)), "train_classes": lab.label.value_counts().to_dict(),
               "init": args.init, "stride_px": S, "cell_m": float(abs(meta["transform"][0]) * S)}
    human = s7.load_human(idx)
    if len(human):
        ph = predict_logits(model, crop_tiles(rgb, human.row, human.col), device, mean, std).argmax(1)
        summary["tile_vs_human"] = s7.score_h(human, ph)
    ref = pd.read_csv(cfg.GOLD_LABELS_CSV)
    te = ref[(ref["set"] == "test") & ref.label_final.isin(cfg.TAXONOMY)].merge(
        idx[["tile_id", "row", "col"]], on="tile_id")
    pt = predict_logits(model, crop_tiles(rgb, te.row, te.col), device, mean, std).argmax(1)
    summary["tile_vs_dynamic_world"] = s7.score(te.label_final.map(cidx).to_numpy(), pt)
    print("Tile accuracy vs human:", {k: round(v, 3) for k, v in summary.get("tile_vs_human", {}).items()
                                     if k in ("h_acc4_w", "h_acc5_w")})

    # ---- 3. sliding-window map
    H, W = valid.shape
    ys, xs = np.meshgrid(np.arange(0, H - T + 1, S), np.arange(0, W - T + 1, S), indexing="ij")
    ys, xs = ys.ravel(), xs.ravel()
    keep = window_valid_fraction(valid, ys, xs, T) >= args.min_valid
    ys, xs = ys[keep], xs[keep]
    CH, CW = H // S, W // S
    acc = np.zeros((CH, CW, len(cfg.TAXONOMY)), dtype=np.float32)
    cnt = np.zeros((CH, CW), dtype=np.int32)
    k = T // S
    print(f"Mapping {len(ys):,} windows (stride {S} px) ...", flush=True)
    chunk = 2048
    for s in range(0, len(ys), chunk):
        cy, cx = ys[s:s + chunk], xs[s:s + chunk]
        crops = np.stack([rgb[y:y + T, x:x + T] for y, x in zip(cy, cx)])
        p = softmax(predict_logits(model, crops, device, mean, std))
        for (y, x), pr in zip(zip(cy, cx), p):
            acc[y // S:y // S + k, x // S:x // S + k] += pr
            cnt[y // S:y // S + k, x // S:x // S + k] += 1
        if (s // chunk) % 10 == 0:
            print(f"  {min(s + chunk, len(ys)):,}/{len(ys):,}", flush=True)
    cell_valid = valid[:CH * S, :CW * S].reshape(CH, S, CW, S).mean(axis=(1, 3)) >= 0.5
    ok = (cnt > 0) & cell_valid
    cls = np.where(ok, acc.argmax(-1), 255).astype(np.uint8)
    conf = np.where(ok, np.round(100 * acc.max(-1) / np.maximum(cnt, 1)), 255).astype(np.uint8)

    def hex2rgba(h):
        return tuple(int(h[i:i + 2], 16) for i in (1, 3, 5)) + (255,)
    cmap = {i: hex2rgba(COLORS[c]) for i, c in enumerate(cfg.TAXONOMY)}
    cmap[255] = (0, 0, 0, 0)
    write_tif(MAP_DIR / "lahore_landcover.tif", cls, meta, S, 255, cmap)
    write_tif(MAP_DIR / "lahore_confidence.tif", conf, meta, S, 255)

    # ---- 4. area table
    cell_km2 = abs(meta["transform"][0] * meta["transform"][4]) * S * S / 1e6
    counts = pd.Series(cls[ok]).value_counts()
    area = pd.DataFrame({"class": cfg.TAXONOMY,
                         "code": range(len(cfg.TAXONOMY)),
                         "km2": [float(counts.get(i, 0) * cell_km2) for i in range(len(cfg.TAXONOMY))]})
    area["share_pct"] = 100 * area.km2 / area.km2.sum()
    area.round(3).to_csv(MAP_DIR / "area_by_class.csv", index=False)
    print(area.round(2).to_string(index=False))

    # ---- 5. map accuracy on the human tiles (majority class of the map cells inside each tile)
    if len(human):
        names = np.array(cfg.TAXONOMY)
        maj = []
        for r, c in zip(human.row, human.col):
            block = cls[r * k:(r + 1) * k, c * k:(c + 1) * k].ravel()
            block = block[block != 255]
            maj.append(np.bincount(block, minlength=len(names)).argmax() if len(block) else 0)
        summary["map_vs_human"] = s7.score_h(human, np.array(maj))
    summary["area_km2"] = dict(zip(area["class"], area.km2.round(2)))
    summary["mapped_km2"] = float(area.km2.sum())
    summary["runtime_min"] = round((time.time() - t0) / 60, 1)
    (MAP_DIR / "map_summary.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")

    # ---- 6. figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    fig, ax = plt.subplots(1, 2, figsize=(14, 7))
    small = rgb[:CH * S:S, :CW * S:S].astype(float)
    small = np.clip(small / np.percentile(small[cell_valid], 98), 0, 1)
    ax[0].imshow(small)
    ax[0].set_title("Sentinel-2 RGB, Jan-Mar 2026")
    shown = np.ma.masked_equal(cls, 255)
    ax[1].imshow(shown, cmap=ListedColormap([COLORS[c] for c in cfg.TAXONOMY]), vmin=0,
                 vmax=len(cfg.TAXONOMY) - 1, interpolation="nearest")
    h = summary.get("map_vs_human", {})
    sub = f"accuracy vs human labels: {100 * h['h_acc4_w']:.0f}% (4 classes)" if h else ""
    ax[1].set_title(f"Land cover from free labels only, {summary['cell_m']:.0f} m cells\n{sub}")
    ax[1].legend(handles=[Patch(color=COLORS[c], label=f"{c} ({p:.0f}%)")
                          for c, p in zip(area["class"], area.share_pct)],
                 loc="lower left", fontsize=9, framealpha=0.9)
    for a in ax:
        a.set_xticks([])
        a.set_yticks([])
    fig.tight_layout()
    fig.savefig(MAP_DIR / "lahore_landcover.png", dpi=200)
    print(json.dumps({k: v for k, v in summary.items() if k != "tile_vs_dynamic_world"}, indent=2, default=float))
    print(f"Wrote map files to {MAP_DIR}  ({summary['runtime_min']} min)")


if __name__ == "__main__":
    main()
