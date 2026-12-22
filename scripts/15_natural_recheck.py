"""Step 15: blind recheck of the 19 tiles labelled Natural in the first human sample.

Why: several of these tiles look like farmland on the satellite image. To keep
the recheck blind, they are mixed with 21 other tiles of the same sample and
shuffled, and the page shows neither the earlier label nor the tile number.

build  Writes one page with 40 tiles to work/natural_recheck/.
score  Compares the new labels with the first ones, for each person, and repeats the accuracy
       calculation of the first sample with the new labels.

Fixed before labelling: the 40 tiles (seed 2027), the class definitions, and the
use of the result. The first labels remain the main result of the paper, because
only part of the sample is rechecked and mainly one class. The recalculated
accuracies are reported beside them as a sensitivity check, whatever they show.

    uv run python scripts/15_natural_recheck.py build
    uv run python scripts/15_natural_recheck.py score
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from lulc import config as cfg  # noqa: E402

OUT = cfg.WORK_DIR / "natural_recheck"
SHEET = OUT / "answer_key_do_not_open" / "sheet.csv"
RETURNED = OUT / "returned"
ROUND1 = cfg.WORK_DIR / "dw_check"
OTHERS = {"Agricultural": 12, "Other": 5, "Urban": 4}     # tiles mixed in with the 19 Natural ones
SEED = 2027


def module(name: str):
    spec = importlib.util.spec_from_file_location(name[:2], Path(__file__).with_name(name))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def first_sample() -> pd.DataFrame:
    lab = pd.concat([pd.read_csv(f) for f in sorted((ROUND1 / "returned").glob("*.csv"))])
    lab = lab.drop_duplicates("tile_id", keep="last")[["tile_id", "label"]].rename(columns={"label": "human"})
    return pd.read_csv(ROUND1 / "dw_check_sheet.csv").merge(lab, on="tile_id")


def build() -> None:
    from lulc.tiles import read_scene

    if SHEET.exists():
        sys.exit(f"{SHEET} exists. The sample is fixed and must not be redrawn.")
    for d in (SHEET.parent, RETURNED):
        d.mkdir(parents=True, exist_ok=True)
    s, rng = first_sample(), np.random.RandomState(SEED)
    pick = pd.concat([s[s.human == "Natural"]] + [s[s.human == c].sample(n=n, random_state=rng) for c, n in OTHERS.items()])
    pick = pick.sample(frac=1.0, random_state=rng).reset_index(drop=True)
    pick.rename(columns={"human": "first_label"}).to_csv(SHEET, index=False)
    page = module("04_review_set.py")
    for old, new in (("work/review/returned/", "work/natural_recheck/returned/"), ('"tile "+it.id+"  ("+(st.i+1)+" of "+ITEMS.length+")"', '"tile "+(st.i+1)+" of "+ITEMS.length')):
        assert old in page.HTML
        page.HTML = page.HTML.replace(old, new)
    page.cfg.REVIEW_DIR = OUT
    print([p.name for p in page.write_pages(pick, read_scene(cfg.LAHORE_TIF)[0], "N", 50)], len(pick), "tiles")


def score() -> None:
    sheet = pd.read_csv(SHEET)
    files = sorted(RETURNED.glob("labels_N*.csv"))
    if not files:
        sys.exit(f"No file in {RETURNED}")
    new = pd.concat([pd.read_csv(f, dtype={"note": str}) for f in files]).drop_duplicates(["tile_id", "annotator"], keep="last")
    if not new.label.isin(cfg.GOLD_CHOICES).all():
        sys.exit("Unknown labels in the returned files.")
    s, step14 = first_sample(), module("14_independent_check.py")
    before, labels, results = step14.evaluate(s), [], []
    for who, g in new.groupby("annotator"):                    # every person is scored alone
        m = sheet.merge(g[["tile_id", "label"]], on="tile_id")
        if len(m) < len(sheet):
            sys.exit(f"{who} labelled {len(m)} of {len(sheet)} tiles. Finish the page first; nothing was scored.")
        print(f"\n===== {who} =====\n" + pd.crosstab(m.first_label, m.label).to_string())
        nat = m.first_label == "Natural"
        print(f"\nSame label again: Natural {(m.label[nat] == 'Natural').sum()} of {nat.sum()}, "
              f"other tiles {(m.label[~nat] == m.first_label[~nat]).sum()} of {(~nat).sum()}")
        after = step14.evaluate(s.assign(human=s.tile_id.map(m.set_index("tile_id").label).fillna(s.human)))
        res = before[["what", "n", "acc_w"]].merge(after[["what", "n", "acc_w", "ci_lo", "ci_hi", "kappa"]], on="what", suffixes=("_first", "_recheck"))
        print("\n" + res.round(4).to_string(index=False))
        labels.append(m[["tile_id", "first_label", "label"]].assign(annotator=who)); results.append(res.assign(annotator=who))
    pd.concat(labels).to_csv(cfg.RESULTS_DIR / "natural_recheck_labels.csv", index=False)
    pd.concat(results).to_csv(cfg.RESULTS_DIR / "natural_recheck.csv", index=False)


if __name__ == "__main__":
    if sys.argv[1:] not in (["build"], ["score"]):
        sys.exit(__doc__)
    build() if sys.argv[1] == "build" else score()
