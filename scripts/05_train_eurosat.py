"""Step 5: train the EuroSAT source models (ResNet50 from ImageNet), one per seed.

Each seed gets its own stratified 70/15/15 split. The best-validation weights
are tested once on that seed's test split. EuroSAT has no coordinates, so this
in-domain accuracy is a random-split reference only, not a spatial estimate.

Outputs: models/eurosat_resnet50_seed<S>.pth (weights + EuroSAT channel stats)
         results/lahore_osm/eurosat_indomain.csv

    uv run python scripts/05_train_eurosat.py --seeds 42 43 44
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from lulc import config as cfg  # noqa: E402
from lulc.metrics import accuracy, macro_f1, per_class  # noqa: E402
from lulc.tiles import channel_stats  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch", type=int, default=16, help="16 fits a 4 GB GPU at 224 px")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--max-per-class", type=int, default=None, help="subsample for a quick smoke test")
    args = ap.parse_args()
    cfg.ensure_dirs()

    import torch
    from sklearn.model_selection import train_test_split

    from lulc.data import load_eurosat
    from lulc.models import build_resnet50, fit, get_device, predict_logits

    device = get_device()
    tiles, labels, _ = load_eurosat()
    if args.max_per_class:
        keep = np.concatenate([np.where(labels == k)[0][: args.max_per_class] for k in range(len(cfg.EUROSAT_CLASSES))])
        tiles, labels = tiles[keep], labels[keep]
    print(f"EuroSAT: {len(tiles):,} images, device {device}, torch {torch.__version__}")

    rows = []
    for seed in args.seeds:
        idx = np.arange(len(labels))
        tr, tmp = train_test_split(idx, test_size=0.30, stratify=labels, random_state=seed)
        va, te = train_test_split(tmp, test_size=0.50, stratify=labels[tmp], random_state=seed)
        mean, std = channel_stats(tiles[tr])
        print(f"\n=== seed {seed}: train {len(tr)}, val {len(va)}, test {len(te)} ===")

        model = build_resnet50(len(cfg.EUROSAT_CLASSES), "imagenet")
        hist = fit(model, tiles[tr], labels[tr], epochs=args.epochs, lr=args.lr, batch_size=args.batch,
                   seed=seed, device=device, mean=mean, std=std, val=(tiles[va], labels[va]))
        pred = predict_logits(model, tiles[te], device, mean, std).argmax(1)
        names = np.array(cfg.EUROSAT_CLASSES)
        res = {
            "seed": seed, "epochs": args.epochs, "lr": args.lr, "batch": args.batch,
            "n_train": len(tr), "n_val": len(va), "n_test": len(te),
            "best_val_acc": max(h.get("val_acc", 0) for h in hist),
            "test_acc": accuracy(labels[te], pred),
            "test_macro_f1": macro_f1(names[labels[te]], names[pred], cfg.EUROSAT_CLASSES),
        }
        ckpt = cfg.MODELS_DIR / f"eurosat_resnet50_seed{seed}.pth"
        torch.save({"model_state": model.state_dict(), "classes": cfg.EUROSAT_CLASSES,
                    "mean": mean.tolist(), "std": std.tolist(), "history": hist, **res}, ckpt)
        (cfg.RESULTS_DIR / f"eurosat_indomain_seed{seed}.json").write_text(json.dumps(
            {**res, "per_class": per_class(names[labels[te]], names[pred], cfg.EUROSAT_CLASSES),
             "history": hist}, indent=2), encoding="utf-8")
        print(f"seed {seed}: test acc {res['test_acc']:.4f}, macro F1 {res['test_macro_f1']:.4f} -> {ckpt.name}")
        rows.append(res)

    df = pd.DataFrame(rows)
    df.to_csv(cfg.RESULTS_DIR / "eurosat_indomain.csv", index=False)
    print(f"\nIn-domain test accuracy: {df.test_acc.mean():.4f} +/- {df.test_acc.std(ddof=1) if len(df) > 1 else 0:.4f} "
          f"over {len(df)} seeds")


if __name__ == "__main__":
    main()
