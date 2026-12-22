"""Step 8 (RQ2): how good, and how biased, are OSM weak labels?

Compares OSM labels with blind gold labels on every gold tile, at several
purity thresholds. Reports agreement where OSM gives a label, and coverage per
gold class: if OSM labels 80% of Urban tiles but 20% of Agricultural ones,
training on OSM labels inherits that skew.

    uv run python scripts/08_osm_label_quality.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402

from lulc import config as cfg  # noqa: E402
from lulc.metrics import accuracy, cluster_bootstrap, kappa  # noqa: E402
from lulc.osm import derive_labels  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--min-fracs", type=float, nargs="+", default=[0.5, 0.6, 0.7, 0.8])
    args = ap.parse_args()
    cfg.ensure_dirs()

    gold = pd.read_csv(cfg.GOLD_LABELS_CSV)
    osm = pd.read_csv(cfg.OSM_LABELS_CSV)
    df = gold[gold.label_final != "Unusable"].merge(osm, on="tile_id", how="inner").reset_index(drop=True)
    frac = df[[f"frac_{c}" for c in cfg.TAXONOMY]].set_axis(cfg.TAXONOMY, axis=1)
    print(f"Gold tiles with OSM fractions: {len(df)}")

    summary, coverage = [], []
    for t in args.min_fracs:
        lab = derive_labels(frac, t)["osm_label"]
        covered = lab != "Unlabeled"
        both = covered & df.label_final.isin(cfg.TAXONOMY)
        y, p, g = df.label_final[both].to_numpy(), lab[both].to_numpy(), df.block_id[both].to_numpy()
        acc, lo, hi = cluster_bootstrap(y, p, g, accuracy) if both.sum() else (float("nan"),) * 3
        summary.append({"min_frac": t, "gold_tiles": len(df), "osm_labelled": int(covered.sum()),
                        "coverage": float(covered.mean()), "n_compared": int(both.sum()),
                        "agreement": acc, "agreement_lo": lo, "agreement_hi": hi,
                        "kappa": kappa(y, p) if both.sum() > 1 else float("nan")})
        for c, grp in df.groupby("label_final"):
            coverage.append({"min_frac": t, "gold_class": c, "tiles": len(grp),
                             "osm_coverage": float(covered[grp.index].mean())})
        pd.crosstab(pd.Series(y, name="gold"), pd.Series(p, name="osm")).to_csv(
            cfg.RESULTS_DIR / f"osm_confusion_minfrac{t:.2f}.csv")

    s = pd.DataFrame(summary)
    s.to_csv(cfg.RESULTS_DIR / "osm_label_quality.csv", index=False)
    cov = pd.DataFrame(coverage)
    cov.to_csv(cfg.RESULTS_DIR / "osm_coverage_by_gold_class.csv", index=False)
    print(s.to_string(index=False))
    print("\nOSM coverage by gold class:")
    print(cov.pivot(index="gold_class", columns="min_frac", values="osm_coverage").round(3).to_string())


if __name__ == "__main__":
    main()
