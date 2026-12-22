"""Step 7 (RQ3, RQ4): label-efficiency curves on Lahore.

For each seed, label source (OSM, Dynamic World 'gold', or Dynamic World with bare->Urban 'dwfix'), budget and
starting weights (scratch, imagenet, eurosat), fine-tune a 5-class ResNet50 on
pool tiles and score it on the Dynamic World test set and on the blind human-labelled test tiles (step 04c). A random forest on hand-crafted
RGB features is the classical baseline. Hyperparameters are fixed in advance
(no tuning on the test set). Rows are appended as they finish, so an
interrupted run resumes where it stopped.

    uv run python scripts/07_finetune_curves.py
    uv run python scripts/07_finetune_curves.py --seeds 42 --inits imagenet --osm-budgets 100   # quick check
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from lulc import config as cfg  # noqa: E402
from lulc.metrics import accuracy, macro_f1  # noqa: E402
from lulc.osm import derive_labels  # noqa: E402
from lulc.tiles import channel_stats, crop_tiles, read_scene  # noqa: E402

KEY = ["source", "budget", "init", "seed"]
HUMAN_DIR = cfg.WORK_DIR / "dw_check"


def load_human(idx: pd.DataFrame) -> pd.DataFrame:
    """Blind human labels from step 04c (test tiles only), with stratum weights
    that undo the stratified sampling by Dynamic World class."""
    sheet = pd.read_csv(HUMAN_DIR / "dw_check_sheet.csv")
    files = sorted((HUMAN_DIR / "returned").glob("*.csv"))
    if not files:
        return pd.DataFrame()
    lab = pd.concat([pd.read_csv(f, dtype={"note": str}) for f in files], ignore_index=True)
    lab = lab.drop_duplicates("tile_id", keep="last")[["tile_id", "label"]].rename(columns={"label": "human"})
    df = sheet[["tile_id", "dw_label"]].merge(lab, on="tile_id")
    df = df[df.human != "Unusable"]
    ref = pd.read_csv(cfg.GOLD_LABELS_CSV)
    pop = ref[ref["set"] == "test"].label_final.value_counts(normalize=True)
    df["w"] = df.dw_label.map(pop / df.dw_label.value_counts(normalize=True))
    df = df[df.human.isin(cfg.TAXONOMY)]
    return df.merge(idx[["tile_id", "row", "col", "block_id", "role"]], on="tile_id").reset_index(drop=True)


def dwfix_labels(min_frac: float) -> pd.DataFrame:
    """Dynamic World with 'bare' counted as Urban (the step 04c check showed DW
    calls Lahore's dense brick neighbourhoods bare soil)."""
    rf = pd.read_csv(cfg.WORK_DIR / "reference_fractions.csv")
    frac = pd.DataFrame({"Urban": rf.dw_built + rf.dw_bare,
                         "Agricultural": rf.dw_crops,
                         "Natural": rf.dw_trees + rf.dw_grass + rf.dw_flooded_vegetation + rf.dw_shrub_and_scrub,
                         "Water": rf.dw_water, "Other": rf.dw_snow_and_ice})
    top, share = frac.idxmax(axis=1), frac.max(axis=1)
    return pd.DataFrame({"tile_id": rf.tile_id, "role": rf.role, "label": top.where(share >= min_frac)})


def balanced_order(labels: np.ndarray, rng) -> np.ndarray:
    """Round-robin over classes so every prefix is as class-balanced as possible."""
    per = [rng.permutation(np.where(labels == c)[0]).tolist() for c in np.unique(labels)]
    out = []
    while any(per):
        for p in per:
            if p:
                out.append(p.pop(0))
    return np.array(out, dtype=int)


def score(y_true_idx, y_pred_idx) -> dict:
    names = np.array(cfg.TAXONOMY)
    yt, yp = names[y_true_idx], names[y_pred_idx]
    m4 = yt != "Other"
    out = {"acc5": accuracy(yt, yp), "acc4": accuracy(yt[m4], yp[m4]) if m4.any() else np.nan,
           "macro_f1_5": macro_f1(yt, yp, [c for c in cfg.TAXONOMY if c in set(yt)])}
    for c in cfg.TAXONOMY:
        sel = yt == c
        out[f"recall_{c}"] = float((yp[sel] == c).mean()) if sel.any() else np.nan
    return out


def score_h(h: pd.DataFrame, y_pred_idx) -> dict:
    """Scores against the blind human labels (weighted to the full test set)."""
    if h.empty:
        return {}
    names = np.array(cfg.TAXONOMY)
    yt, yp, w = h.human.to_numpy(), names[y_pred_idx], h.w.to_numpy()
    hit = yt == yp
    m4 = yt != "Other"
    out = {"h_n": int(len(h)), "h_acc5_w": float(np.average(hit, weights=w)),
           "h_acc4_w": float(np.average(hit[m4], weights=w[m4])), "h_acc5": float(hit.mean()),
           "h_macro_f1_5": macro_f1(yt, yp, [c for c in cfg.TAXONOMY if c in set(yt)])}
    for c in cfg.TAXONOMY:
        sel = yt == c
        out[f"h_recall_{c}"] = float(hit[sel].mean()) if sel.any() else np.nan
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--sources", nargs="+", default=["osm", "gold", "dwfix"],
                    choices=["osm", "gold", "dwfix"], help="gold = Dynamic World; dwfix = DW with bare->Urban")
    ap.add_argument("--osm-budgets", type=int, nargs="+", default=[100, 250, 500, 1000, 2000])
    ap.add_argument("--gold-budgets", type=int, nargs="+", default=[25, 50, 100, 200, 300])
    ap.add_argument("--dwfix-budgets", type=int, nargs="+", default=[25, 50, 100, 250, 500, 1000])
    ap.add_argument("--inits", nargs="+", default=["scratch", "imagenet", "eurosat"])
    ap.add_argument("--osm-min-frac", type=float, default=cfg.OSM_MIN_FRAC)
    ap.add_argument("--balanced", action="store_true", help="class-balanced label sampling")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--no-rf", action="store_true")
    ap.add_argument("--out", type=Path, default=cfg.RESULTS_DIR / "finetune_curves_v2.csv")
    ap.add_argument("--save-preds", type=Path, default=None,
                    help="also save each model's class for ALL test tiles, so new labels never need retraining")
    args = ap.parse_args()
    cfg.ensure_dirs()

    from sklearn.ensemble import RandomForestClassifier

    from lulc.features import rgb_features
    from lulc.models import build_resnet50, fit, get_device, predict_logits

    device = get_device()
    cidx = {c: i for i, c in enumerate(cfg.TAXONOMY)}
    idx = pd.read_csv(cfg.TILE_INDEX_CSV)
    pos = idx[["tile_id", "row", "col", "block_id"]]
    gold = pd.read_csv(cfg.GOLD_LABELS_CSV).merge(pos, on="tile_id")
    rgb, _, _ = read_scene(cfg.LAHORE_TIF)

    test = gold[(gold["set"] == "test") & gold.label_final.isin(cfg.TAXONOMY)].reset_index(drop=True)
    Xte = crop_tiles(rgb, test.row, test.col)
    yte = test.label_final.map(cidx).to_numpy()
    pool_all = idx[idx.role == "pool"]
    mean, std = channel_stats(crop_tiles(rgb, pool_all.row, pool_all.col))

    pools = {}
    if "osm" in args.sources:
        osm = pd.read_csv(cfg.OSM_LABELS_CSV)
        frac = osm[[f"frac_{c}" for c in cfg.TAXONOMY]].set_axis(cfg.TAXONOMY, axis=1)
        osm["label"] = derive_labels(frac, args.osm_min_frac)["osm_label"]
        p = osm[(osm.role == "pool") & osm.label.isin(cfg.TAXONOMY)][["tile_id", "label"]]
        pools["osm"] = (p.merge(pos, on="tile_id").reset_index(drop=True), args.osm_budgets)
    if "gold" in args.sources:
        p = gold[(gold["set"] == "pool") & gold.label_final.isin(cfg.TAXONOMY)]
        pools["gold"] = (p.rename(columns={"label_final": "label"}).reset_index(drop=True), args.gold_budgets)
    if "dwfix" in args.sources:
        p = dwfix_labels(cfg.OSM_MIN_FRAC)
        p = p[(p.role == "pool") & p.label.notna()][["tile_id", "label"]]
        pools["dwfix"] = (p.merge(pos, on="tile_id").reset_index(drop=True), args.dwfix_budgets)
    human = load_human(idx)
    assert human.empty or (human.role == "test").all(), "human-labelled tiles must be test tiles"
    Xh = crop_tiles(rgb, human.row, human.col) if len(human) else None
    print(f"Human test: {len(human)} tiles  {human.human.value_counts().to_dict() if len(human) else {}}")
    for s, (p, _) in pools.items():
        print(f"{s} pool: {len(p)} labelled tiles  {p.label.value_counts().to_dict()}")
    print(f"Gold test: {len(test)} tiles  {test.label_final.value_counts().to_dict()}  device {device}")

    done = set()
    if args.out.exists():
        prev = pd.read_csv(args.out)
        done = set(map(tuple, prev[KEY].astype(str).to_numpy()))

    all_test = idx[idx.role == "test"].sort_values("tile_id")
    Xall = crop_tiles(rgb, all_test.row, all_test.col) if args.save_preds else None

    def save_preds(base, init, pred):
        """One row per model: class indices of all test tiles, in tile_id order, as a digit string."""
        row = {"source": base["source"], "budget": base["budget"], "init": init, "seed": base["seed"],
               "pred": "p" + "".join(str(int(i)) for i in pred)}
        pd.DataFrame([row]).to_csv(args.save_preds, mode="a", header=not args.save_preds.exists(), index=False)

    def record(row):
        pd.DataFrame([row]).to_csv(args.out, mode="a", header=not args.out.exists(), index=False)

    eurosat_ckpts = {int(p.stem.split("seed")[-1]): p for p in cfg.MODELS_DIR.glob("eurosat_resnet50_seed*.pth")}
    for seed in args.seeds:
        rng = np.random.RandomState(seed)
        for source, (pool, budgets) in pools.items():
            labels = pool.label.map(cidx).to_numpy()
            order = balanced_order(labels, rng) if args.balanced else rng.permutation(len(pool))
            last_n = -1
            for budget in budgets:
                n = min(budget, len(pool))
                if n == last_n or n == 0:
                    continue                                   # pool exhausted: same run as before
                last_n = n
                sub = pool.iloc[order[:n]]
                Xtr = crop_tiles(rgb, sub.row, sub.col)
                ytr = sub.label.map(cidx).to_numpy()
                base = {"source": source, "budget": budget, "n_train": n, "seed": seed,
                        "osm_min_frac": args.osm_min_frac if source == "osm" else np.nan,
                        "balanced": args.balanced, "n_test": len(test)}
                if not args.no_rf and (source, str(budget), "rf", str(seed)) not in done:
                    rf = RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=-1)
                    rf.fit(rgb_features(Xtr), ytr)
                    hp = score_h(human, rf.predict(rgb_features(Xh))) if Xh is not None else {}
                    if args.save_preds:
                        save_preds(base, "rf", rf.predict(rgb_features(Xall)))
                    record({**base, "init": "rf", **score(yte, rf.predict(rgb_features(Xte))), **hp})
                for init in args.inits:
                    if (source, str(budget), init, str(seed)) in done:
                        continue
                    if init == "eurosat" and not eurosat_ckpts:
                        print("  no EuroSAT checkpoints, skipping init=eurosat")
                        continue
                    ck = eurosat_ckpts.get(seed, next(iter(eurosat_ckpts.values()), None))
                    print(f"[seed {seed}] {source} n={n} init={init}")
                    model = build_resnet50(len(cfg.TAXONOMY), init, eurosat_ckpt=ck)
                    fit(model, Xtr, ytr, epochs=args.epochs, lr=args.lr, batch_size=args.batch,
                        seed=seed, device=device, mean=mean, std=std)
                    pred = predict_logits(model, Xte, device, mean, std).argmax(1)
                    hp = {}
                    if Xh is not None:
                        hp = score_h(human, predict_logits(model, Xh, device, mean, std).argmax(1))
                    if args.save_preds:
                        save_preds(base, init, predict_logits(model, Xall, device, mean, std).argmax(1))
                    row = {**base, "init": init, **score(yte, pred), **hp}
                    record(row)
                    print(f"  vs DW acc5 {row['acc5']:.3f}   vs human acc5(w) {row.get('h_acc5_w', float('nan')):.3f}")
    print(f"Results in {args.out}")


if __name__ == "__main__":
    main()
