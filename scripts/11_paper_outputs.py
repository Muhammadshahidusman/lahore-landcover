"""Step 11: collect every table, figure and map for the paper into new_Result/.

Reads only finished result files (no GPU, no training) and writes:
  new_Result/tables/   T1..T7 as CSV, plus all_tables.xlsx (one sheet per table)
  new_Result/figures/  Fig1..Fig7 as 300 dpi PNG
  new_Result/maps/     the Lahore land-cover GeoTIFFs and area table
  new_Result/README.md what each file is and a suggested caption

    uv run python scripts/11_paper_outputs.py
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from lulc import config as cfg  # noqa: E402

R = cfg.RESULTS_DIR
OUT = cfg.ROOT / "new_Result"
TAB, FIG, MAPS = OUT / "tables", OUT / "figures", OUT / "maps"
BINS4 = ["Urban", "Agricultural", "Natural", "Water"]
# Validated categorical order (blue, orange, aqua, yellow); markers + legend carry identity too.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
INIT_STYLE = {"eurosat": (SERIES[0], "^", "EuroSAT weights"), "imagenet": (SERIES[1], "o", "ImageNet weights"),
              "rf": (SERIES[2], "D", "Random forest"), "scratch": (SERIES[3], "s", "From scratch")}
INK, MUTED, GRID = "#1f1f1e", "#6b6a63", "#e4e3dd"


def pct(x):
    return round(100 * float(x), 1)


def human_table() -> pd.DataFrame:
    """Blind human labels (step 04c) with weights that undo the stratified sample."""
    d = cfg.WORK_DIR / "dw_check"
    sheet = pd.read_csv(d / "dw_check_sheet.csv")
    lab = pd.concat([pd.read_csv(f) for f in sorted((d / "returned").glob("*.csv"))], ignore_index=True)
    lab = lab.drop_duplicates("tile_id", keep="last")[["tile_id", "label"]].rename(columns={"label": "human"})
    df = sheet.merge(lab, on="tile_id")
    df = df[df.human != "Unusable"].copy()
    ref = pd.read_csv(cfg.GOLD_LABELS_CSV)
    pop = ref[ref["set"] == "test"].label_final.value_counts(normalize=True)
    df["w"] = df.dw_label.map(pop / df.dw_label.value_counts(normalize=True))
    return df


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def main() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.labelcolor": INK,
                         "savefig.dpi": 300, "savefig.bbox": "tight"})
    for p in (TAB, FIG, MAPS):
        p.mkdir(parents=True, exist_ok=True)

    idx = pd.read_csv(cfg.TILE_INDEX_CSV)
    osm = pd.read_csv(cfg.OSM_LABELS_CSV)
    ref = pd.read_csv(cfg.GOLD_LABELS_CSV)
    human = human_table()
    ft = pd.read_csv(R / "finetune_curves_v2.csv")
    tables = {}

    # ---- T1 data summary
    meta = json.loads((cfg.OSM_DIR / "download_meta.json").read_text(encoding="utf-8"))
    ind = pd.read_csv(R / "eurosat_indomain.csv")
    roles = idx.role.value_counts()
    mapinfo = json.loads((R / "map" / "map_summary.json").read_text(encoding="utf-8"))
    rows = [
        ("EuroSAT RGB", "images (train / val / test)",
         f"{int(ind.n_train[0]):,} / {int(ind.n_val[0]):,} / {int(ind.n_test[0]):,}"),
        ("Lahore Sentinel-2 L2A", "median composite", "1 Jan - 30 Mar 2026, 10 m, RGB"),
        ("Lahore Sentinel-2 L2A", "area mapped", f"{mapinfo['mapped_km2']:,.0f} km2"),
        ("Lahore tiles (640 m)", "valid tiles", f"{int((idx.role != 'invalid').sum()):,}"),
        ("Lahore tiles (640 m)", "test / training pool / buffer",
         f"{roles.get('test', 0):,} / {roles.get('pool', 0):,} / {roles.get('buffer', 0):,}"),
        ("Spatial blocks", "block size / buffer", f"{cfg.BLOCK_TILES * 0.64:.2f} km / {cfg.BUFFER_TILES} tile"),
    ]
    for name, info in meta.get("layer_info", {}).items():
        rows.append(("OpenStreetMap", f"layer: {name}", f"{info['count']:,} features"))
    n_clear = int(human.human.isin(cfg.TAXONOMY).sum())
    rows.append(("Human labels (blind)", "test tiles labelled / with one clear class",
                 f"{len(human)} / {n_clear} ({len(human) - n_clear} Mixed)"))
    tables["T1_data_summary"] = pd.DataFrame(rows, columns=["dataset", "item", "value"])

    # ---- T2 label sources: how many tiles each source labels, by class
    lab_osm = osm[osm.role.isin(["test", "pool"])].osm_label.value_counts()
    lab_dw = ref.label_final.value_counts()
    rf = pd.read_csv(cfg.WORK_DIR / "reference_fractions.csv")
    fix = pd.DataFrame({"Urban": rf.dw_built + rf.dw_bare, "Agricultural": rf.dw_crops,
                        "Natural": rf.dw_trees + rf.dw_grass + rf.dw_flooded_vegetation + rf.dw_shrub_and_scrub,
                        "Water": rf.dw_water, "Other": rf.dw_snow_and_ice})
    lab_fix = fix.idxmax(axis=1).where(fix.max(axis=1) >= cfg.OSM_MIN_FRAC, "Mixed").value_counts()
    hw = human.groupby("human").w.sum() / human.w.sum()
    t2 = []
    n_all = len(ref)
    for c in cfg.TAXONOMY + ["Mixed"]:
        t2.append({"class": c, "OSM_tiles": int(lab_osm.get(c, 0)), "DynamicWorld_tiles": int(lab_dw.get(c, 0)),
                   "DW_bare_to_urban_tiles": int(lab_fix.get(c, 0)),
                   "human_share_of_test_area_pct": pct(hw.get(c, 0))})
    t2.append({"class": "Unlabelled", "OSM_tiles": int(lab_osm.get("Unlabeled", 0)),
               "DynamicWorld_tiles": 0, "DW_bare_to_urban_tiles": 0, "human_share_of_test_area_pct": 0.0})
    t2 = pd.DataFrame(t2)
    t2.loc[len(t2)] = {"class": "Total tiles (test + pool)", "OSM_tiles": n_all, "DynamicWorld_tiles": n_all,
                       "DW_bare_to_urban_tiles": n_all, "human_share_of_test_area_pct": 100.0}
    tables["T2_label_sources_by_class"] = t2

    # ---- T3 zero-shot transfer
    zs = pd.read_csv(R / "zero_shot_summary.csv").set_index("norm")
    zp = pd.read_csv(R / "zero_shot_predictions.csv")
    hv = {}
    for (norm, seed), g in zp.groupby(["norm", "seed"]):
        m = g.merge(human[["tile_id", "human", "w"]], on="tile_id")
        m = m[m.human.isin(BINS4)]
        hv.setdefault(norm, []).append(np.average(m.pred_bin == m.human, weights=m.w))
    t3 = [{"setting": "EuroSAT test set (in-domain)", "input_scaling": "EuroSAT statistics",
           "acc_vs_dynamic_world_pct": np.nan, "acc_vs_human_pct": np.nan,
           "acc_eurosat_pct": pct(ind.test_acc.mean()), "sd_pct": pct(ind.test_acc.std())}]
    names = {"source": "EuroSAT statistics (no adaptation)", "target": "Lahore statistics (label-free)"}
    for norm in ("source", "target"):
        t3.append({"setting": "Lahore test tiles, 4 classes", "input_scaling": names[norm],
                   "acc_vs_dynamic_world_pct": pct(zs.loc[norm, "lahore_acc"]),
                   "acc_vs_human_pct": pct(np.mean(hv[norm])), "acc_eurosat_pct": np.nan,
                   "sd_pct": pct(np.std(hv[norm], ddof=1))})
    tables["T3_zero_shot_transfer"] = pd.DataFrame(t3)

    # ---- T4 OSM label quality
    q = pd.read_csv(R / "osm_label_quality.csv")
    cov = pd.read_csv(R / "osm_coverage_by_gold_class.csv").pivot(index="min_frac", columns="gold_class",
                                                                  values="osm_coverage")
    t4 = q[["min_frac", "osm_labelled", "coverage", "agreement", "agreement_lo", "agreement_hi", "kappa"]].copy()
    for c in ("coverage", "agreement", "agreement_lo", "agreement_hi"):
        t4[c] = (100 * t4[c]).round(1)
    t4["kappa"] = t4.kappa.round(3)
    for c in ("Urban", "Agricultural", "Other"):
        t4[f"coverage_of_{c}_tiles_pct"] = t4.min_frac.map((100 * cov[c]).round(1))
    tables["T4_osm_label_quality_vs_DW"] = t4.rename(columns={"coverage": "coverage_pct",
                                                              "agreement": "agreement_pct",
                                                              "agreement_lo": "ci_lo_pct",
                                                              "agreement_hi": "ci_hi_pct"})

    # ---- T5 Dynamic World vs human labels
    dws = json.loads((R / "dw_check_summary.json").read_text(encoding="utf-8"))
    per = pd.read_csv(R / "dw_check_per_class.csv")
    per["users_acc_pct"] = (100 * per.users_acc).round(1)
    per["producers_acc_pct"] = (100 * per.producers_acc).round(1)
    t5 = per[["class", "dw_tiles", "human_tiles", "users_acc_pct", "producers_acc_pct"]].copy()
    t5.loc[len(t5)] = {"class": "Overall (weighted to test set)", "dw_tiles": dws["n_clear"],
                       "human_tiles": dws["n_clear"], "users_acc_pct": pct(dws["dw_accuracy_weighted"]),
                       "producers_acc_pct": np.nan}
    t5.loc[len(t5)] = {"class": "Cohen's kappa", "dw_tiles": np.nan, "human_tiles": np.nan,
                       "users_acc_pct": round(dws["dw_kappa"], 3), "producers_acc_pct": np.nan}
    tables["T5_dynamic_world_vs_human"] = t5
    tables["T5b_dynamic_world_confusion"] = pd.read_csv(R / "dw_check_confusion.csv")

    # ---- T6 fine-tuning vs human labels
    src_name = {"osm": "OpenStreetMap", "gold": "Dynamic World", "dwfix": "Dynamic World, bare->Urban"}
    g = ft.groupby(["source", "n_train", "init"])
    t6 = g.agg(acc4_human=("h_acc4_w", "mean"), acc4_human_sd=("h_acc4_w", "std"),
               acc5_human=("h_acc5_w", "mean"), acc5_human_sd=("h_acc5_w", "std"),
               acc5_vs_dw=("acc5", "mean"), recall_urban=("h_recall_Urban", "mean"),
               recall_agri=("h_recall_Agricultural", "mean"), seeds=("seed", "nunique")).reset_index()
    for c in t6.columns:
        if c.startswith(("acc", "recall")):
            t6[c] = (100 * t6[c]).round(1)
    t6["source"] = t6.source.map(src_name)
    t6["init"] = t6.init.map({k: v[2] for k, v in INIT_STYLE.items()})
    tables["T6_finetuning_vs_human"] = t6

    # ---- T7 final map
    area = pd.read_csv(R / "map" / "area_by_class.csv")
    mh, th = mapinfo["map_vs_human"], mapinfo["tile_vs_human"]
    t7 = area[["class", "km2", "share_pct"]].round(1).copy()
    extra = [("Mapped area", round(mapinfo["mapped_km2"], 1), 100.0),
             ("Map accuracy vs human, 4 classes (weighted)", np.nan, pct(mh["h_acc4_w"])),
             ("Map accuracy vs human, 5 classes (weighted)", np.nan, pct(mh["h_acc5_w"])),
             ("Tile model accuracy vs human, 4 classes", np.nan, pct(th["h_acc4_w"])),
             ("Training tiles (free labels only)", mapinfo["n_train"], np.nan),
             ("Cell size (m)", mapinfo["cell_m"], np.nan),
             ("Run time (min)", mapinfo["runtime_min"], np.nan)]
    for name, a, b in extra:
        t7.loc[len(t7)] = {"class": name, "km2": a, "share_pct": b}
    tables["T7_final_map"] = t7.rename(columns={"share_pct": "share_or_accuracy_pct"})

    for name, t in tables.items():
        t.to_csv(TAB / f"{name}.csv", index=False)
    with pd.ExcelWriter(TAB / "all_tables.xlsx") as xw:
        for name, t in tables.items():
            t.to_excel(xw, sheet_name=name[:31], index=False)

    # ---- Figures
    for src, dst in ((cfg.ROOT / "results" / "Study_AreaMAp.png", FIG / "Fig1_study_area.png"),
                     (R / "split_map.png", FIG / "Fig2_spatial_split.png"),
                     (R / "map" / "lahore_landcover.png", FIG / "Fig7_lahore_landcover_map.png")):
        if src.exists():
            shutil.copy2(src, dst)

    # Fig3: zero-shot transfer, judged by human labels
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    labels = ["EuroSAT test\n(Europe)", "Lahore, EuroSAT\nscaling", "Lahore, Lahore\nscaling"]
    vals = [100 * ind.test_acc.mean(), 100 * np.mean(hv["source"]), 100 * np.mean(hv["target"])]
    sds = [100 * ind.test_acc.std(), 100 * np.std(hv["source"], ddof=1), 100 * np.std(hv["target"], ddof=1)]
    bars = ax.bar(labels, vals, width=0.55, color=SERIES[0], yerr=sds, capsize=3,
                  error_kw={"ecolor": MUTED, "lw": 1})
    for b, v, e in zip(bars, vals, sds):
        ax.text(b.get_x() + b.get_width() / 2, v + e + 2, f"{v:.0f}%", ha="center", color=INK, fontsize=10)
    ax.set_ylim(0, 110)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("No labels: EuroSAT model in Europe vs Lahore (4 classes, human-judged)")
    style(ax)
    fig.savefig(FIG / "Fig3_zero_shot_transfer.png")
    plt.close(fig)

    # Fig4: what each label source covers, by class (share of labelled tiles)
    classes = ["Urban", "Agricultural", "Natural", "Water", "Other"]
    osm_c = osm[osm.role.isin(["test", "pool"])].osm_label.value_counts()
    srcs = [("OpenStreetMap", osm_c.reindex(classes).fillna(0) / n_all),
            ("Dynamic World", lab_dw.reindex(classes).fillna(0) / n_all),
            ("Human (test sample)", hw.reindex(classes).fillna(0))]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    x = np.arange(len(classes))
    wdt = 0.26
    for i, (name, s) in enumerate(srcs):
        ax.bar(x + (i - 1) * (wdt + 0.02), 100 * s.values, width=wdt, color=SERIES[i], label=name)
    ax.set_xticks(x, classes)
    ax.set_ylabel("Share of tiles (%)")
    ax.set_title("Which classes each label source provides")
    ax.legend(frameon=False, fontsize=9)
    style(ax)
    fig.savefig(FIG / "Fig4_label_source_coverage.png")
    plt.close(fig)

    # Fig5: Dynamic World vs human confusion (counts)
    conf = pd.read_csv(R / "dw_check_confusion.csv").set_index("human")
    order = [c for c in ["Urban", "Agricultural", "Natural", "Water", "Other", "Mixed"]]
    conf = conf.reindex(index=order, columns=order).fillna(0)
    from matplotlib.colors import LinearSegmentedColormap
    blues = LinearSegmentedColormap.from_list("b", ["#f4f8fd", "#86b6ef", "#2a78d6", "#0d366b"])
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    im = ax.imshow(conf.values, cmap=blues)
    for i in range(len(order)):
        for j in range(len(order)):
            v = int(conf.values[i, j])
            if v:
                ax.text(j, i, v, ha="center", va="center", fontsize=9,
                        color="white" if v > conf.values.max() * 0.5 else INK)
    ax.set_xticks(range(len(order)), order, rotation=35, ha="right")
    ax.set_yticks(range(len(order)), order)
    ax.set_xlabel("Dynamic World label")
    ax.set_ylabel("Human label")
    ax.set_title("Dynamic World vs blind human labels (200 test tiles)")
    fig.colorbar(im, ax=ax, fraction=0.04, label="tiles")
    fig.savefig(FIG / "Fig5_dynamic_world_vs_human.png")
    plt.close(fig)

    # Fig6: label-efficiency curves, judged by human labels (4 classes, weighted)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    for ax, src in zip(axes, ("osm", "gold", "dwfix")):
        d = ft[ft.source == src].groupby(["init", "n_train"]).h_acc4_w.agg(["mean", "std"]).reset_index()
        for init, (col, mk, name) in INIT_STYLE.items():
            gg = d[d.init == init]
            ax.errorbar(gg.n_train, 100 * gg["mean"], yerr=100 * gg["std"].fillna(0), color=col, marker=mk,
                        ms=6, lw=2, capsize=3, label=name)
        ax.axhline(100 * np.mean(hv["target"]), ls=":", color=MUTED, lw=1.2,
                   label="No labels, Lahore scaling")
        ax.set_xscale("log")
        ticks = sorted(set(d.n_train))
        ax.set_xticks(ticks, [str(t) for t in ticks])
        ax.minorticks_off()
        ax.set_xlabel("Training tiles")
        ax.set_title(f"Labels from {src_name[src]}")
        style(ax)
    axes[0].set_ylabel("Accuracy vs human labels, 4 classes (%)")
    axes[0].set_ylim(25, 95)
    axes[-1].legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "Fig6_label_efficiency_human.png")
    plt.close(fig)

    # ---- Maps
    for f in ("lahore_landcover.tif", "lahore_confidence.tif", "area_by_class.csv", "map_summary.json"):
        if (R / "map" / f).exists():
            shutil.copy2(R / "map" / f, MAPS / f)

    (OUT / "README.md").write_text(README, encoding="utf-8")
    print(f"Wrote {len(tables)} tables, figures and maps to {OUT}")


README = """# new_Result: paper outputs

Built by `scripts/11_paper_outputs.py` from finished result files. Rerun it to refresh.
Accuracy "vs human" = blind human labels on 194 test tiles, weighted to the full test set.

## tables/ (CSV, and all_tables.xlsx with one sheet each)
- T1_data_summary: datasets, tiles, split, OSM layers, human labels
- T2_label_sources_by_class: tiles labelled per class by OSM, Dynamic World, corrected DW; human class shares
- T3_zero_shot_transfer: EuroSAT model with no Lahore labels (EuroSAT vs Lahore input scaling)
- T4_osm_label_quality_vs_DW: OSM coverage and agreement at 4 coverage thresholds
- T5_dynamic_world_vs_human (+ T5b confusion): how accurate Dynamic World is in Lahore
- T6_finetuning_vs_human: every label source x starting weights x training size, mean and SD over 3 seeds
- T7_final_map: area per class, map accuracy, run time

## figures/ (300 dpi PNG)
- Fig1_study_area: Lahore district location and elevation
- Fig2_spatial_split: 640 m tiles grouped into 5.12 km blocks; test, training pool, buffer
- Fig3_zero_shot_transfer: 98.9% in Europe, 39% in Lahore, 79% after label-free rescaling
- Fig4_label_source_coverage: OSM labels almost only Urban; Dynamic World and humans see farmland
- Fig5_dynamic_world_vs_human: Dynamic World calls dense brick neighbourhoods bare soil
- Fig6_label_efficiency_human: corrected free labels hold ~84%; uncorrected DW labels get worse with more data
- Fig7_lahore_landcover_map: final map from free labels only, 83% vs human labels

## maps/
- lahore_landcover.tif: classes 0 Urban, 1 Agricultural, 2 Natural, 3 Water, 4 Other; 255 no data; 160 m cells
- lahore_confidence.tif: mean top-class probability x 100
- area_by_class.csv, map_summary.json
"""

if __name__ == "__main__":
    main()
