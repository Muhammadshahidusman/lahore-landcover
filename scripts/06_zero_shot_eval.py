"""Step 6 (RQ1): how much accuracy do EuroSAT models lose on gold-labelled Lahore tiles?

EuroSAT's 10 predicted classes are mapped to the 4 bins and scored on gold test
tiles whose label is one of the 4 bins. Two input normalisations are compared:
  source  EuroSAT channel stats (no adaptation at all)
  target  Lahore channel stats from pool tiles (label-free radiometric adaptation)
The gap between them separates radiometric shift from landscape shift.
CIs come from a cluster bootstrap over 5 km spatial blocks.

    uv run python scripts/06_zero_shot_eval.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from lulc import config as cfg  # noqa: E402
from lulc.metrics import accuracy, cluster_bootstrap, macro_f1, per_class, to_bins  # noqa: E402
from lulc.tiles import channel_stats, crop_tiles, read_scene  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--norms", nargs="+", default=["source", "target"], choices=["source", "target"])
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()
    cfg.ensure_dirs()

    import torch

    from lulc.models import get_device, load_eurosat_resnet50, predict_logits

    ckpts = sorted(cfg.MODELS_DIR.glob("eurosat_resnet50_seed*.pth"))
    if not ckpts:
        sys.exit("No models/eurosat_resnet50_seed*.pth. Run scripts/05_train_eurosat.py first.")
    device = get_device()
    idx = pd.read_csv(cfg.TILE_INDEX_CSV)
    gold = pd.read_csv(cfg.GOLD_LABELS_CSV).merge(idx[["tile_id", "row", "col", "block_id"]], on="tile_id")
    rgb, _, _ = read_scene(cfg.LAHORE_TIF)

    test_all = gold[gold["set"] == "test"]
    test_all["label_final"].value_counts().rename("tiles").to_frame().assign(
        share=lambda d: d.tiles / d.tiles.sum()).to_csv(cfg.RESULTS_DIR / "gold_test_composition.csv")
    scored = test_all[test_all.label_final != "Unusable"].reset_index(drop=True)
    T = crop_tiles(rgb, scored.row, scored.col)
    in_bins = scored.label_final.isin(cfg.BINS).to_numpy()
    y = scored.label_final.to_numpy()
    groups = scored.block_id.to_numpy()

    pool = idx[idx.role == "pool"]
    t_mean, t_std = channel_stats(crop_tiles(rgb, pool.row, pool.col))
    print(f"Gold test tiles: {len(test_all)}; scored on 4 bins: {in_bins.sum()}; device {device}")

    def mf1(a, b):
        return macro_f1(a, b, cfg.BINS)

    summary, perclass, preds, conf = [], [], [], []
    for ck_path in ckpts:
        ck = torch.load(ck_path, map_location="cpu")
        model = load_eurosat_resnet50(ck_path)
        for norm in args.norms:
            mean, std = (ck["mean"], ck["std"]) if norm == "source" else (t_mean, t_std)
            logits = predict_logits(model, T, device, mean, std)
            p10 = logits.argmax(1)
            pb = to_bins(p10)
            acc, alo, ahi = cluster_bootstrap(y[in_bins], pb[in_bins], groups[in_bins], accuracy, args.n_boot)
            f1, flo, fhi = cluster_bootstrap(y[in_bins], pb[in_bins], groups[in_bins], mf1, args.n_boot)
            summary.append({"seed": ck["seed"], "norm": norm, "n": int(in_bins.sum()),
                            "acc": acc, "acc_lo": alo, "acc_hi": ahi,
                            "macro_f1": f1, "macro_f1_lo": flo, "macro_f1_hi": fhi,
                            "eurosat_test_acc": ck.get("test_acc")})
            for r in per_class(y[in_bins], pb[in_bins], cfg.BINS):
                perclass.append({"seed": ck["seed"], "norm": norm, **r})
            p10_names = np.array(cfg.EUROSAT_CLASSES)[p10]
            conf.append(pd.crosstab(pd.Series(y, name="gold"), pd.Series(p10_names, name="pred_eurosat")))
            preds.append(pd.DataFrame({"tile_id": scored.tile_id, "seed": ck["seed"], "norm": norm,
                                       "gold": y, "pred_eurosat": p10_names, "pred_bin": pb,
                                       "confidence": 1.0 / np.exp(logits - logits.max(1, keepdims=True)).sum(1)}))
            print(f"seed {ck['seed']} {norm:<6} acc {acc:.3f} [{alo:.3f}, {ahi:.3f}]  macro-F1 {f1:.3f}")

    s = pd.DataFrame(summary)
    s.to_csv(cfg.RESULTS_DIR / "zero_shot_per_seed.csv", index=False)
    pd.DataFrame(perclass).to_csv(cfg.RESULTS_DIR / "zero_shot_per_class.csv", index=False)
    pd.concat(preds).to_csv(cfg.RESULTS_DIR / "zero_shot_predictions.csv", index=False)
    pd.concat(conf).groupby(level=0).sum().reindex(columns=cfg.EUROSAT_CLASSES, fill_value=0).to_csv(
        cfg.RESULTS_DIR / "zero_shot_confusion_gold_vs_eurosat.csv")
    agg = s.groupby("norm").agg(lahore_acc=("acc", "mean"), lahore_acc_sd=("acc", "std"),
                                lahore_macro_f1=("macro_f1", "mean"), eurosat_acc=("eurosat_test_acc", "mean"),
                                seeds=("seed", "nunique")).reset_index()
    agg["drop_points"] = 100 * (agg.eurosat_acc - agg.lahore_acc)
    agg.to_csv(cfg.RESULTS_DIR / "zero_shot_summary.csv", index=False)
    print("\n" + agg.to_string(index=False))
    other = (test_all.label_final.isin(["Other", "Mixed"])).mean()
    print(f"\nGold test tiles with no EuroSAT-expressible class (Other or Mixed): {other:.1%}")


if __name__ == "__main__":
    main()
