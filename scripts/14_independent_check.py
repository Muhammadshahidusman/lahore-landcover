"""Step 14: independent blind check of the 'bare -> Urban' rule on fresh test tiles.

Why: the rule was chosen after inspecting the 200 tiles of step 04c, so results
that depend on it need test tiles that played no part in choosing it.

build  Draws 200 test tiles NOT used in step 04c, stratified by Dynamic World
       label, and writes blind pages: R01-R04 (main labeller, all 200) and
       S01-S02 (second labeller, a random 100 of the same tiles, new order).
score  Reads CSVs from work/independent_check/returned/ and reports labeller
       agreement plus accuracy of Dynamic World (raw and corrected), OSM, the
       zero-shot models and the final map. Partial labelling is refused unless
       --partial is given, so no result is seen before labelling is finished.
curves Scores the step 07 models on the fresh tiles, from the predictions saved
       by batfiles/run_step14_curves.bat (needs the GPU run first).

    uv run python scripts/14_independent_check.py build
    uv run python scripts/14_independent_check.py score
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
from lulc.metrics import kappa  # noqa: E402

OUT = cfg.WORK_DIR / "independent_check"
KEY_DIR = OUT / "answer_key_do_not_open"
SHEET = KEY_DIR / "sheet.csv"
RETURNED = OUT / "returned"
ROUND1 = cfg.WORK_DIR / "dw_check"
# Water and Natural strata (3 + 2 tiles, 0.4% of the test set) were used up in step 04c.
ALLOC = {"Agricultural": 70, "Urban": 55, "Other": 40, "Mixed": 35}
N_SECOND = 100
SEED = 2026


def test_set() -> pd.DataFrame:
    ref = pd.read_csv(cfg.GOLD_LABELS_CSV)
    idx = pd.read_csv(cfg.TILE_INDEX_CSV)
    t = ref[ref["set"] == "test"][["tile_id", "label_final"]].rename(columns={"label_final": "dw_label"})
    t = t.merge(idx[["tile_id", "row", "col", "block_id", "role", "lon", "lat"]], on="tile_id")
    assert (t.role == "test").all()
    return t


def build(args) -> None:
    from lulc.tiles import read_scene

    if SHEET.exists():
        sys.exit(f"{SHEET} exists. The sample is fixed and must not be redrawn.")
    for d in (KEY_DIR, RETURNED):
        d.mkdir(parents=True, exist_ok=True)
    used = set(pd.read_csv(ROUND1 / "dw_check_sheet.csv").tile_id)
    fresh = test_set()
    fresh = fresh[~fresh.tile_id.isin(used)]
    rng = np.random.RandomState(SEED)
    sheet = pd.concat([fresh[fresh.dw_label == c].sample(n=n, random_state=rng) for c, n in ALLOC.items()])
    sheet = sheet.sample(frac=1.0, random_state=rng).reset_index(drop=True)
    sheet["maps_url"] = [f"https://www.google.com/maps/@{la:.6f},{lo:.6f},16z/data=!3m1!1e3"
                         for la, lo in zip(sheet.lat, sheet.lon)]
    second = sheet.sample(n=N_SECOND, random_state=rng)
    sheet["double"] = sheet.tile_id.isin(second.tile_id).astype(int)
    sheet.drop(columns="role").to_csv(SHEET, index=False)

    spec = importlib.util.spec_from_file_location("review", Path(__file__).with_name("04_review_set.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.HTML = mod.HTML.replace("work/review/returned/", "work/independent_check/returned/")
    rgb, _, _ = read_scene(cfg.LAHORE_TIF)
    for prefix, part, folder in (("R", sheet, "1_you"), ("S", second, "2_second_person")):
        mod.cfg.REVIEW_DIR = OUT / folder
        mod.cfg.REVIEW_DIR.mkdir(exist_ok=True)
        print(folder, [p.name for p in mod.write_pages(part, rgb, prefix, 50)])
    print(f"{len(sheet)} fresh tiles, {len(second)} for the second labeller")


def corrected_labels() -> pd.Series:
    rf = pd.read_csv(cfg.WORK_DIR / "reference_fractions.csv")
    f = pd.DataFrame({"Urban": rf.dw_built + rf.dw_bare, "Agricultural": rf.dw_crops,
                      "Natural": rf.dw_trees + rf.dw_grass + rf.dw_flooded_vegetation + rf.dw_shrub_and_scrub,
                      "Water": rf.dw_water, "Other": rf.dw_snow_and_ice})
    return pd.Series(f.idxmax(axis=1).where(f.max(axis=1) >= cfg.OSM_MIN_FRAC, "Mixed").values, index=rf.tile_id)


def map_labels(df: pd.DataFrame) -> list:
    import rasterio

    path = cfg.RESULTS_DIR / "map"
    k = cfg.TILE // int(json.loads((path / "map_summary.json").read_text(encoding="utf-8"))["stride_px"])
    with rasterio.open(path / "lahore_landcover.tif") as src:
        lc = src.read(1)
    out = []
    for r, c in zip(df.row, df.col):
        b = lc[r * k:(r + 1) * k, c * k:(c + 1) * k].ravel()
        b = b[b != 255]
        out.append(cfg.TAXONOMY[int(np.bincount(b, minlength=5).argmax())] if len(b) else "No data")
    return out


def wacc(df: pd.DataFrame, pred: str, classes) -> dict:
    """Weighted accuracy with a block-bootstrap 95% CI, on tiles where both sides give one class."""
    d = df[df.human.isin(classes) & df[pred].isin(cfg.TAXONOMY)]
    if d.empty:
        return {"n": 0}
    g = (pd.DataFrame({"b": d.block_id, "h": (d.human == d[pred]) * d.w, "w": d.w}).groupby("b").sum()).to_numpy()
    pick = np.random.RandomState(0).randint(0, len(g), (2000, len(g)))
    s = g[pick].sum(axis=1)
    lo, hi = np.percentile(s[:, 0] / s[:, 1], [2.5, 97.5])
    return {"n": len(d), "acc_w": g[:, 0].sum() / g[:, 1].sum(), "ci_lo": lo, "ci_hi": hi,
            "kappa": kappa(d.human, d[pred])}


def evaluate(df: pd.DataFrame) -> pd.DataFrame:
    """df needs tile_id, row, col, block_id, dw_label, human."""
    df = df[df.human != "Unusable"].copy()
    pop = test_set().dw_label.value_counts()
    pop = pop[pop.index.isin(df.dw_label.unique())]
    df["w"] = df.dw_label.map((pop / pop.sum()) / df.dw_label.value_counts(normalize=True))
    df["dw_fixed"] = df.tile_id.map(corrected_labels())
    df["osm"] = df.tile_id.map(pd.read_csv(cfg.OSM_LABELS_CSV).set_index("tile_id").osm_label)
    df["map"] = map_labels(df)
    rows = [{"what": "Dynamic World as published", **wacc(df, "dw_label", cfg.TAXONOMY)},
            {"what": "Dynamic World, bare -> Urban", **wacc(df, "dw_fixed", cfg.TAXONOMY)},
            {"what": "OpenStreetMap", **wacc(df, "osm", cfg.TAXONOMY)},
            {"what": "Final map, 4 classes", **wacc(df, "map", cfg.BINS)},
            {"what": "Final map, 5 classes", **wacc(df, "map", cfg.TAXONOMY)}]
    zp = pd.read_csv(cfg.RESULTS_DIR / "zero_shot_predictions.csv")
    for norm, name in (("source", "Zero-shot, EuroSAT scaling"), ("target", "Zero-shot, Lahore scaling")):
        per = [wacc(df.merge(g[["tile_id", "pred_bin"]], on="tile_id"), "pred_bin", cfg.BINS)
               for _, g in zp[zp.norm == norm].groupby("seed")]
        rows.append({"what": name + " (mean of seeds)", "n": per[0]["n"],
                     "acc_w": np.mean([p["acc_w"] for p in per]), "sd_seeds": np.std([p["acc_w"] for p in per], ddof=1)})
    return pd.DataFrame(rows)


def read_labels(prefix: str) -> pd.DataFrame:
    files = sorted(RETURNED.glob(f"labels_{prefix}*.csv"))
    if not files:
        return pd.DataFrame(columns=["tile_id", "label"])
    d = pd.concat([pd.read_csv(f, dtype={"note": str}) for f in files], ignore_index=True)
    bad = ~d.label.isin(cfg.GOLD_CHOICES)
    if bad.any():
        sys.exit(f"Unknown labels: {sorted(d.label[bad].unique())}")
    if d.annotator.nunique() > 1:
        sys.exit(f"Pages {prefix}* came back with several initials: {sorted(d.annotator.unique())}")
    return d.drop_duplicates("tile_id", keep="last")


def score(args) -> None:
    sheet = pd.read_csv(SHEET)
    a, b = read_labels("R"), read_labels("S")
    print(f"Main labeller: {len(a)} of {len(sheet)}   second labeller: {len(b)} of {N_SECOND}")
    if (len(a) < len(sheet) or len(b) < N_SECOND) and not args.partial:
        sys.exit("Labelling is not finished. Nothing was scored.")
    res = evaluate(sheet.merge(a[["tile_id", "label"]].rename(columns={"label": "human"}), on="tile_id"))
    res.to_csv(cfg.RESULTS_DIR / "independent_check.csv", index=False)
    print(res.round(4).to_string(index=False))
    if len(b):
        if a.annotator.iloc[0].lower() == b.annotator.iloc[0].lower():
            sys.exit("Both sets carry the same initials. The second set must come from a different person.")
        m = a.merge(b, on="tile_id", suffixes=("_1", "_2"))
        agree = {"n": len(m), "raw_agreement": float((m.label_1 == m.label_2).mean()),
                 "cohen_kappa": kappa(m.label_1, m.label_2)}
        (cfg.RESULTS_DIR / "independent_check_agreement.json").write_text(json.dumps(agree, indent=2), encoding="utf-8")
        print(agree)
        print(pd.crosstab(m.label_1, m.label_2).to_string())


def curves(args) -> None:
    sheet = pd.read_csv(SHEET)
    a = read_labels("R")
    df = sheet.merge(a[["tile_id", "label"]].rename(columns={"label": "human"}), on="tile_id")
    df = df[df.human != "Unusable"].copy()
    pop = test_set().dw_label.value_counts()
    pop = pop[pop.index.isin(df.dw_label.unique())]
    df["w"] = df.dw_label.map((pop / pop.sum()) / df.dw_label.value_counts(normalize=True))
    idx = pd.read_csv(cfg.TILE_INDEX_CSV)
    tiles = np.sort(idx[idx.role == "test"].tile_id.to_numpy())
    where = np.searchsorted(tiles, df.tile_id)
    m4 = df.human.isin(cfg.BINS).to_numpy()
    names = np.array(cfg.TAXONOMY)
    runs = pd.read_csv(cfg.RESULTS_DIR / "finetune_preds.csv").drop_duplicates(
        ["source", "budget", "init", "seed"], keep="last")
    rows = []
    for r in runs.itertuples():
        p = names[[int(ch) for ch in r.pred[1:]]]
        assert len(p) == len(tiles)
        hit = p[where] == df.human.to_numpy()
        rows.append({"source": r.source, "budget": r.budget, "init": r.init, "seed": r.seed,
                     "acc4_w": np.average(hit[m4], weights=df.w[m4])})
    res = pd.DataFrame(rows)
    res.to_csv(cfg.RESULTS_DIR / "independent_check_curves_runs.csv", index=False)
    t = res.groupby(["source", "init", "budget"]).acc4_w.agg(["mean", "std", "count"]).reset_index()
    t.to_csv(cfg.RESULTS_DIR / "independent_check_curves.csv", index=False)
    print(f"{len(res)} of 180 runs")
    print(t.round(4).to_string(index=False))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build")
    sub.add_parser("score").add_argument("--partial", action="store_true")
    sub.add_parser("curves")
    args = ap.parse_args()
    {"build": build, "score": score, "curves": curves}[args.cmd](args)


if __name__ == "__main__":
    main()
