"""Step 13: publication tables (main + supplementary).

Main paper (Paper_Material/2_Tables/):
  Table1  datasets and experimental design
  Table2  EuroSAT model in Lahore without Lahore labels
  Table3  quality of free label sources vs blind human labels
  Table4  accuracy vs number of free training labels (summary)
  Table5  final map: confusion matrix vs human labels, producer's/user's accuracy
Supplementary (Paper_Material/4_Supplementary/tables/): S1 all fine-tuning runs, S2 OSM
thresholds, S3 zero-shot per seed, S4 EuroSAT in-domain per seed, S5 DW vs human.

Every table is written as CSV, as one formatted Excel workbook, as LaTeX
(booktabs) and, when python-docx is installed, as a Word file with captions
ready to paste into the manuscript.

    uv run python scripts/13_paper_tables.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from lulc import config as cfg  # noqa: E402
from lulc.paperdata import BINS4, CLASSES, PaperData  # noqa: E402

OUT = cfg.ROOT / "Paper_Material"
MAIN, SUPP = OUT / "2_Tables", OUT / "4_Supplementary" / "tables"
D = PaperData()
EN = "\u2013"


def ms(v, sd=None, d=1):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return EN
    return f"{v:.{d}f}" if sd is None or np.isnan(sd) else f"{v:.{d}f} \u00b1 {sd:.{d}f}"


def kappa(a, b):
    from sklearn.metrics import cohen_kappa_score
    return float(cohen_kappa_score(a, b)) if len(a) > 1 else float("nan")


# --------------------------------------------------------------------------
def table1():
    i, ind, m = D.idx, D.eurosat, D.map_summary
    roles = i.role.value_counts()
    meta = __import__("json").loads((cfg.OSM_DIR / "download_meta.json").read_text(encoding="utf-8"))
    n_osm = sum(v["count"] for v in meta["layer_info"].values())
    rows = [
        ("Source domain", "EuroSAT RGB (Sentinel-2 L1C), 10 classes",
         f"{int(ind.n_train[0]):,} / {int(ind.n_val[0]):,} / {int(ind.n_test[0]):,} train / val / test images"),
        ("Target scene", "Sentinel-2 L2A median composite, Lahore",
         f"1 Jan{EN}30 Mar 2026; 10 m; RGB; {m['mapped_km2']:,.0f} km\u00b2"),
        ("Tiles", "64 \u00d7 64 px (640 m), \u2265 95% valid pixels", f"{int((i.role != 'invalid').sum()):,} tiles"),
        ("Spatial split", "5.12 km blocks, 30% test, 1-tile buffer",
         f"{roles['pool']:,} pool / {roles['test']:,} test / {roles['buffer']:,} buffer"),
        ("Free labels 1", "OpenStreetMap (current, Oct 2026)", f"{n_osm:,} features; tile label if one class \u2265 60%"),
        ("Free labels 2", "Google Dynamic World V1, same months", "Tile label if one class \u2265 60%, else Mixed"),
        ("Reference", "Blind human labels, test blocks only",
         f"{len(D.human)} tiles, stratified by DW class; accuracies re-weighted"),
        ("Models", "ResNet50 (EuroSAT / ImageNet / random init); random forest",
         "Adam, lr 1e-4, 15 epochs, flips + 90\u00b0 rotations; 3 seeds"),
        ("Hardware", "NVIDIA Quadro P2000, 4 GB", f"Final map: {m['runtime_min']:.0f} min end to end"),
    ]
    return pd.DataFrame(rows, columns=["Component", "Description", "Size / setting"])


def table2():
    zh = D.zero_shot_vs_human()
    ind = D.eurosat
    zs = D.zs_summary
    rows = [{"Setting": "EuroSAT test set (Europe, in-domain)", "Input scaling": "EuroSAT",
             "OA vs human (%)": f"{ms(100 * ind.test_acc.mean(), 100 * ind.test_acc.std())}\u1d43",
             "Urban found (%)": EN, "Agricultural found (%)": EN, "Natural found (%)": EN,
             "OA vs Dynamic World (%)": EN}]
    names = {"source": "EuroSAT (no adaptation)", "target": "Lahore (label-free)"}
    for norm in ("source", "target"):
        g = zh[zh.norm == norm]
        rows.append({"Setting": "Lahore test tiles", "Input scaling": names[norm],
                     "OA vs human (%)": ms(100 * g.acc4_w.mean(), 100 * g.acc4_w.std()),
                     "Urban found (%)": ms(100 * g.recall_Urban.mean(), 100 * g.recall_Urban.std(), 0),
                     "Agricultural found (%)": ms(100 * g.recall_Agricultural.mean(),
                                                  100 * g.recall_Agricultural.std(), 0),
                     "Natural found (%)": ms(100 * g.recall_Natural.mean(), 100 * g.recall_Natural.std(), 0),
                     "OA vs Dynamic World (%)": ms(100 * zs.loc[norm, "lahore_acc"], 100 * zs.loc[norm, "lahore_acc_sd"])})
    note = (f"Mean \u00b1 SD over 3 seeds. OA = overall accuracy on the 4 classes EuroSAT can express (Urban, "
            f"Agricultural, Natural, Water), weighted to the full test set. \u1d43 EuroSAT test images, 10 classes.")
    return pd.DataFrame(rows), note


def table3():
    h = D.human.copy()
    osm = D.osm.set_index("tile_id").osm_label
    h["osm"] = h.tile_id.map(osm)
    h["fix"] = h.tile_id.map(D.dw_fix)
    q = D.osm_quality.set_index("min_frac").loc[cfg.OSM_MIN_FRAC]
    cov = D.osm_coverage.pivot(index="min_frac", columns="gold_class", values="osm_coverage").loc[cfg.OSM_MIN_FRAC]
    n_all = len(D.dw)
    rows = []

    def agree(col):
        m = h[h[col].isin(CLASSES) & h.human.isin(CLASSES)]
        return float(np.average(m[col] == m.human, weights=m.w)), kappa(m.human, m[col]), len(m)

    a, k, n = agree("osm")
    rows.append({"Source": "OpenStreetMap", "Tiles labelled (%)": f"{100 * q.coverage:.1f}",
                 "Agreement with humans (%)": f"{100 * a:.0f} (n = {n})", "Kappa": f"{k:.2f}",
                 "Main limitation": f"Labels {100 * cov['Agricultural']:.0f}% of farmland and "
                                    f"{100 * cov['Other']:.0f}% of bare-land tiles; almost only Urban"})
    dwl = D.dw.label_final
    a, k, n = agree("dw_label")
    rows.append({"Source": "Dynamic World (as published)", "Tiles labelled (%)": f"{100 * (dwl != 'Mixed').mean():.1f}",
                 "Agreement with humans (%)": f"{100 * a:.0f} (n = {n})", "Kappa": f"{k:.2f}",
                 "Main limitation": f"{int(((h.human == 'Urban') & (h.dw_label == 'Other')).sum())} of "
                                    f"{int((h.human == 'Urban').sum())} urban tiles called bare soil"})
    a, k, n = agree("fix")
    rows.append({"Source": "Dynamic World, bare \u2192 Urban", "Tiles labelled (%)":
                 f"{100 * (D.dw_fix.reindex(D.dw.tile_id) != 'Mixed').mean():.1f}",
                 "Agreement with humans (%)": f"{100 * a:.0f} (n = {n})", "Kappa": f"{k:.2f}",
                 "Main limitation": "No bare-land class; trees and parks mostly called farmland"})
    note = (f"Tiles labelled = share of the {n_all:,} test + pool tiles given one class (\u2265 60% cover). "
            "Agreement is computed on human-labelled test tiles where both the source and the human gave a "
            "single class, weighted to the test set. OSM labels only 20 of those tiles.")
    return pd.DataFrame(rows), note


def table4():
    ft = D.ft
    g = ft.groupby(["source", "init", "n_train"]).h_acc4_w.agg(["mean", "std"]).reset_index()
    names = {"eurosat": "ResNet50, EuroSAT weights", "imagenet": "ResNet50, ImageNet weights",
             "scratch": "ResNet50, from scratch", "rf": "Random forest"}
    src = {"osm": "OpenStreetMap", "gold": "Dynamic World", "dwfix": "Dynamic World, bare \u2192 Urban"}
    rows = []
    for s in ("osm", "gold", "dwfix"):
        d = g[g.source == s]
        sizes = sorted(d.n_train.unique())
        cols = {"25": 25, "100": 100, "250": 250, "Largest": max(sizes)}
        for j, init in enumerate(("eurosat", "imagenet", "scratch", "rf")):
            r = {"Label source": src[s] if j == 0 else "", "Model": names[init]}
            for cname, n in cols.items():
                v = d[(d.init == init) & (d.n_train == n)]
                r[cname] = ms(100 * v["mean"].iloc[0], 100 * v["std"].iloc[0]) if len(v) else EN
            rows.append(r)
    t = pd.DataFrame(rows).rename(columns={"25": "25 tiles", "100": "100 tiles", "250": "250 tiles",
                                           "Largest": "Largest set\u1d43"})
    zt = D.zero_shot_vs_human()
    ref = zt[zt.norm == "target"].acc4_w
    note = (f"Overall accuracy (%) vs blind human labels, 4 classes, weighted; mean \u00b1 SD over 3 seeds. "
            f"For comparison, no labels at all (Lahore scaling): {ms(100 * ref.mean(), 100 * ref.std())}. "
            f"\u1d43 1,000 tiles for Dynamic World; 285 tiles for OSM (every OSM-labelled pool tile).")
    return t, note


def table5():
    m = D.map_at_human()
    m = m[m.human.isin(CLASSES)]
    cm = pd.crosstab(m.human, m.map_class).reindex(index=CLASSES, columns=CLASSES).fillna(0).astype(int)
    pa = [100 * cm.loc[c, c] / cm.loc[c].sum() if cm.loc[c].sum() else np.nan for c in CLASSES]
    ua = [100 * cm.loc[c, c] / cm[c].sum() if cm[c].sum() else np.nan for c in CLASSES]
    t = cm.copy()
    t.index.name = "Human \\ Map"
    t["Total"] = cm.sum(axis=1)
    t["Producer's acc. (%)"] = [ms(v, d=0) for v in pa]
    t.loc["Total"] = list(cm.sum(axis=0)) + [int(cm.values.sum()), ""]
    t.loc["User's acc. (%)"] = [ms(v, d=0) for v in ua] + ["", ""]
    area = D.area.set_index("class").reindex(CLASSES)
    t.loc["Mapped area (km\u00b2)"] = [f"{v:,.0f}" for v in area.km2] + [f"{area.km2.sum():,.0f}", ""]
    mh = D.map_summary["map_vs_human"]
    note = (f"Counts of human-labelled test tiles (majority map class within each 640 m tile). Overall "
            f"accuracy, weighted to the test set: {100 * mh['h_acc4_w']:.1f}% (4 classes), "
            f"{100 * mh['h_acc5_w']:.1f}% (5 classes). The free labels contain no bare-land class, so "
            f"'Other' is never mapped.")
    return t.reset_index(), note


# ---- supplementary ---------------------------------------------------------
def supp_tables():
    out = {}
    ft = D.ft.copy()
    g = ft.groupby(["source", "n_train", "init"]).agg(
        acc4_human=("h_acc4_w", "mean"), acc4_human_sd=("h_acc4_w", "std"),
        acc5_human=("h_acc5_w", "mean"), acc5_human_sd=("h_acc5_w", "std"),
        acc5_vs_dw=("acc5", "mean"), urban_found=("h_recall_Urban", "mean"),
        agri_found=("h_recall_Agricultural", "mean"), seeds=("seed", "nunique")).reset_index()
    for c in g.columns:
        if c.startswith(("acc", "urban", "agri")):
            g[c] = (100 * g[c]).round(1)
    out["TableS1_all_finetuning_runs"] = (g, "Every fine-tuning configuration, mean and SD over 3 seeds (%).")
    q = D.osm_quality.copy()
    for c in ("coverage", "agreement", "agreement_lo", "agreement_hi"):
        q[c] = (100 * q[c]).round(1)
    q["kappa"] = q.kappa.round(3)
    out["TableS2_osm_thresholds"] = (q, "OSM labels against Dynamic World at four coverage thresholds; "
                                        "95% CIs from a block bootstrap.")
    zh = D.zero_shot_vs_human().round(4)
    out["TableS3_zero_shot_per_seed"] = (zh, "Zero-shot accuracy per seed vs human labels (fractions).")
    out["TableS4_eurosat_in_domain"] = (D.eurosat.round(4), "EuroSAT ResNet50 training runs (in-domain test).")
    h = D.human
    out["TableS5_dynamic_world_vs_human"] = (pd.crosstab(h.human, h.dw_label).reset_index(),
                                             "Dynamic World label vs blind human label, tile counts.")
    return out


# ---- writers ---------------------------------------------------------------
def write_xlsx(path, tables):
    from openpyxl.styles import Alignment, Border, Font, Side
    from openpyxl.utils import get_column_letter
    thick, thin = Side(style="medium"), Side(style="thin")
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        for name, (df, cap, note) in tables.items():
            df.to_excel(xw, sheet_name=name[:31], index=False, startrow=2)
            ws = xw.sheets[name[:31]]
            ws["A1"] = cap
            ws["A1"].font = Font(bold=True, size=11)
            n_r, n_c = len(df) + 3, df.shape[1]
            for c in range(1, n_c + 1):
                ws.cell(3, c).font = Font(bold=True)
                ws.cell(3, c).border = Border(top=thick, bottom=thin)
                ws.cell(n_r, c).border = Border(bottom=thick)
                width = max(len(str(df.columns[c - 1])), *(len(str(v)) for v in df.iloc[:, c - 1])) + 2
                ws.column_dimensions[get_column_letter(c)].width = min(width, 60)
                for r in range(3, n_r + 1):
                    ws.cell(r, c).alignment = Alignment(wrap_text=True, vertical="top")
            if note:
                ws.cell(n_r + 2, 1, note).font = Font(italic=True, size=9)


def write_tex(path, tables):
    parts = ["% Requires \\usepackage{booktabs}\n"]
    for name, (df, cap, note) in tables.items():
        cols = "l" * df.shape[1]
        body = df.to_latex(index=False, escape=True, column_format=cols)
        parts.append(f"% {name}\n\\begin{{table}}[ht]\n\\centering\n\\caption{{{cap}}}\n\\small\n{body}"
                     + (f"\\par\\footnotesize {note}\n" if note else "") + "\\end{table}\n")
    path.write_text("\n".join(parts), encoding="utf-8")


def write_docx(path, tables):
    try:
        import docx
        from docx.enum.section import WD_ORIENT
        from docx.oxml import OxmlElement
        from docx.oxml.ns import qn
        from docx.shared import Pt
    except ImportError:
        print("  python-docx not installed: Word file skipped (CSV, Excel and LaTeX written)")
        return
    doc = docx.Document()
    sec = doc.sections[0]
    sec.orientation = WD_ORIENT.LANDSCAPE
    sec.page_width, sec.page_height = sec.page_height, sec.page_width
    style = doc.styles["Normal"]
    style.font.name = "Palatino Linotype"
    style.font.size = Pt(9)

    def border(cell, **sides):
        tcpr = cell._tc.get_or_add_tcPr()
        b = OxmlElement("w:tcBorders")
        for side, sz in sides.items():
            e = OxmlElement(f"w:{side}")
            e.set(qn("w:val"), "single")
            e.set(qn("w:sz"), str(sz))
            e.set(qn("w:color"), "000000")
            b.append(e)
        tcpr.append(b)

    for k, (name, (df, cap, note)) in enumerate(tables.items()):
        p = doc.add_paragraph()
        num = name.split("_")[0].replace("Table", "Table ")
        r = p.add_run(f"{num}. ")
        r.bold = True
        p.add_run(cap)
        t = doc.add_table(rows=len(df) + 1, cols=df.shape[1])
        for j, col in enumerate(df.columns):
            cell = t.cell(0, j)
            cell.text = str(col)
            cell.paragraphs[0].runs[0].bold = True
            border(cell, top=12, bottom=6)
        for i in range(len(df)):
            for j in range(df.shape[1]):
                v = df.iat[i, j]
                cell = t.cell(i + 1, j)
                cell.text = "" if (isinstance(v, float) and np.isnan(v)) else str(v)
                if i == len(df) - 1:
                    border(cell, bottom=12)
        for row in t.rows:
            for cell in row.cells:
                for par in cell.paragraphs:
                    par.paragraph_format.space_after = Pt(0)
                    for run in par.runs:
                        run.font.size = Pt(8.5)
        if note:
            n = doc.add_paragraph(note)
            n.runs[0].italic = True
            n.runs[0].font.size = Pt(8)
        if k < len(tables) - 1:
            doc.add_paragraph()
    doc.save(path)


def main() -> None:
    MAIN.mkdir(parents=True, exist_ok=True)
    SUPP.mkdir(parents=True, exist_ok=True)
    t2, n2 = table2()
    t3, n3 = table3()
    t4, n4 = table4()
    t5, n5 = table5()
    main_tables = {
        "Table1_data_design": (table1(), "Datasets, labels and experimental design.", ""),
        "Table2_zero_shot": (t2, "Accuracy of the EuroSAT-trained ResNet50 in Lahore without any Lahore labels.", n2),
        "Table3_free_label_quality": (t3, "Quality of free label sources against blind human labels.", n3),
        "Table4_label_efficiency": (t4, "Accuracy against human labels by label source, model and number of "
                                        "free-labelled training tiles.", n4),
        "Table5_map_accuracy": (t5, "Accuracy of the final Lahore land-cover map against blind human labels.", n5),
    }
    supp = {k: (df, cap, "") for k, (df, cap) in supp_tables().items()}
    for folder, tabs, stem in ((MAIN, main_tables, "paper_tables"), (SUPP, supp, "supplementary_tables")):
        for name, (df, _, _) in tabs.items():
            df.to_csv(folder / f"{name}.csv", index=False, encoding="utf-8-sig")
        write_xlsx(folder / f"{stem}.xlsx", tabs)
        write_tex(folder / f"{stem}.tex", tabs)
        write_docx(folder / f"{stem}.docx", tabs)
    for name, (df, cap, note) in main_tables.items():
        print(f"\n== {name}: {cap}")
        print(df.to_string(index=False))
    print(f"\nWrote tables to {MAIN} and {SUPP}")


if __name__ == "__main__":
    main()
