"""Step 4c: how accurate is Dynamic World itself in Lahore? (blind spot check)

build  Draws a stratified random sample of TEST tiles by Dynamic World label
       (default 200) and writes blind labeling pages to work/dw_check/.
       The annotator never sees the Dynamic World label.
score  Reads exported CSVs from work/dw_check/returned/ and reports, against
       the human labels: Dynamic World overall accuracy (re-weighted to the
       full test set, because the sample is stratified), per-class user's and
       producer's accuracy, kappa, block-bootstrap 95% CIs, and the EuroSAT
       zero-shot accuracy on the same tiles.

    uv run python scripts/04c_dw_check.py build
    uv run python scripts/04c_dw_check.py score
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from lulc import config as cfg  # noqa: E402
from lulc.metrics import accuracy, cluster_bootstrap, kappa  # noqa: E402

CHECK_DIR = cfg.WORK_DIR / "dw_check"
SHEET = CHECK_DIR / "dw_check_sheet.csv"
RETURNED = CHECK_DIR / "returned"
# Stratified allocation for n=200; rare classes take all their test tiles.
ALLOC = {"Agricultural": 65, "Urban": 55, "Other": 40, "Mixed": 35, "Water": 3, "Natural": 2}


def review_module():
    spec = importlib.util.spec_from_file_location("review", Path(__file__).with_name("04_review_set.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build(args) -> None:
    from lulc.tiles import read_scene

    CHECK_DIR.mkdir(parents=True, exist_ok=True)
    RETURNED.mkdir(parents=True, exist_ok=True)
    if SHEET.exists() and not args.force:
        sys.exit(f"{SHEET} exists; use --force to resample (orphans existing labels).")
    idx = pd.read_csv(cfg.TILE_INDEX_CSV)
    ref = pd.read_csv(cfg.GOLD_LABELS_CSV)
    test = ref[ref["set"] == "test"].merge(idx[["tile_id", "row", "col", "block_id", "lon", "lat"]], on="tile_id")
    rng = np.random.RandomState(args.seed)
    parts = []
    for lab, n in ALLOC.items():
        cand = test[test.label_final == lab]
        parts.append(cand.sample(n=min(n, len(cand)), random_state=rng))
    sheet = pd.concat(parts).sample(frac=1.0, random_state=rng).reset_index(drop=True)
    sheet["maps_url"] = [f"https://www.google.com/maps/@{la:.6f},{lo:.6f},16z/data=!3m1!1e3"
                         for la, lo in zip(sheet.lat, sheet.lon)]
    sheet[["tile_id", "row", "col", "block_id", "lon", "lat", "maps_url", "label_final"]].rename(
        columns={"label_final": "dw_label"}).to_csv(SHEET, index=False)

    mod = review_module()
    mod.HTML = mod.HTML.replace("work/review/returned/", "work/dw_check/returned/")
    mod.cfg.REVIEW_DIR = CHECK_DIR                      # pages go to work/dw_check/
    rgb, _, _ = read_scene(cfg.LAHORE_TIF)
    pages = mod.write_pages(sheet, rgb, "DW", args.batch_size)
    print(f"Sampled {len(sheet)} test tiles: {sheet.label_final.value_counts().to_dict()}")
    print(f"{len(pages)} pages in {CHECK_DIR}: " + ", ".join(p.name for p in pages))
    print(f"Export each page's CSV into {RETURNED}")


def score(args) -> None:
    sheet = pd.read_csv(SHEET)
    files = sorted(RETURNED.glob("*.csv"))
    if not files:
        sys.exit(f"No CSVs in {RETURNED}")
    lab = pd.concat([pd.read_csv(f, dtype={"note": str}) for f in files], ignore_index=True)
    lab = lab.drop_duplicates("tile_id", keep="last")[["tile_id", "label"]].rename(columns={"label": "human"})
    df = sheet.merge(lab, on="tile_id")
    print(f"Human labels: {len(df)} of {len(sheet)} sampled tiles")
    print(f"Unusable: {(df.human == 'Unusable').sum()}")
    df = df[df.human != "Unusable"].reset_index(drop=True)

    # Weights: stratum share in the full test set / stratum share in the sample.
    ref = pd.read_csv(cfg.GOLD_LABELS_CSV)
    pop = ref[ref["set"] == "test"].label_final.value_counts(normalize=True)
    smp = df.dw_label.value_counts(normalize=True)
    df["w"] = df.dw_label.map(pop / smp)

    out = {"n_labelled": int(len(df)), "files": [f.name for f in files]}
    clear = df[df.human.isin(cfg.TAXONOMY) & df.dw_label.isin(cfg.TAXONOMY)].reset_index(drop=True)
    hit = (clear.human == clear.dw_label).to_numpy()
    out["dw_accuracy_sample"] = float(hit.mean())
    out["dw_accuracy_weighted"] = float(np.average(hit, weights=clear.w))
    a, lo, hi = cluster_bootstrap(clear.human.to_numpy(), clear.dw_label.to_numpy(),
                                  clear.block_id.to_numpy(), accuracy)
    out.update({"dw_accuracy_ci_lo": lo, "dw_accuracy_ci_hi": hi, "n_clear": int(len(clear)),
                "dw_kappa": kappa(clear.human, clear.dw_label)})
    out["human_mixed_share"] = float((df.human == "Mixed").mean())
    out["dw_mixed_agreed_by_human"] = float((df[df.dw_label == "Mixed"].human == "Mixed").mean()) \
        if (df.dw_label == "Mixed").any() else float("nan")

    per = []
    for c in cfg.TAXONOMY:
        u = clear[clear.dw_label == c]
        p = clear[clear.human == c]
        per.append({"class": c, "dw_tiles": len(u), "human_tiles": len(p),
                    "users_acc": float((u.human == c).mean()) if len(u) else np.nan,
                    "producers_acc": float((p.dw_label == c).mean()) if len(p) else np.nan})
    per = pd.DataFrame(per)

    conf = pd.crosstab(pd.Series(df.human, name="human"), pd.Series(df.dw_label, name="dynamic_world"))

    # EuroSAT zero-shot vs human labels on the same tiles (4 bins).
    zp_path = cfg.RESULTS_DIR / "zero_shot_predictions.csv"
    if zp_path.exists():
        zp = pd.read_csv(zp_path)
        zs = []
        for (norm, seed), g in zp.groupby(["norm", "seed"]):
            m = g.merge(df[["tile_id", "human", "block_id"]], on="tile_id")
            m = m[m.human.isin(cfg.BINS)]
            zs.append({"norm": norm, "seed": seed, "n": len(m),
                       "acc_vs_human": float((m.pred_bin == m.human).mean()),
                       "acc_vs_dw": float((m.pred_bin == m.gold).mean())})
        zs = pd.DataFrame(zs)
        zs.to_csv(cfg.RESULTS_DIR / "dw_check_zero_shot_vs_human.csv", index=False)
        out["zero_shot_vs_human"] = zs.groupby("norm")[["acc_vs_human", "acc_vs_dw"]].mean().round(4).to_dict()

    per.to_csv(cfg.RESULTS_DIR / "dw_check_per_class.csv", index=False)
    conf.to_csv(cfg.RESULTS_DIR / "dw_check_confusion.csv")
    (cfg.RESULTS_DIR / "dw_check_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    print(per.round(3).to_string(index=False))
    print(conf.to_string())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--seed", type=int, default=cfg.SEED)
    b.add_argument("--batch-size", type=int, default=50)
    b.add_argument("--force", action="store_true")
    sub.add_parser("score")
    args = ap.parse_args()
    cfg.ensure_dirs()
    build(args) if args.cmd == "build" else score(args)


if __name__ == "__main__":
    main()
