"""Step 4: blind hand-labelled 'gold' set (build labeling pages, then merge labels).

build  Samples gold tiles at random: --n-test from test blocks (the evaluation
       set) and --n-pool from pool blocks (small clean training set). Writes
       work/review/review_sheet.csv and self-contained HTML labeling pages.
       Annotators never see OSM labels or model predictions.
merge  Reads exported CSVs from work/review/returned/, reports inter-annotator
       agreement, applies work/review/adjudicated.csv if present, and writes
       work/gold_labels.csv.

    uv run python scripts/04_review_set.py build
    uv run python scripts/04_review_set.py merge
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from lulc import config as cfg  # noqa: E402
from lulc.metrics import kappa  # noqa: E402

SHEET = cfg.REVIEW_DIR / "review_sheet.csv"
RETURNED = cfg.REVIEW_DIR / "returned"
ADJUDICATED = cfg.REVIEW_DIR / "adjudicated.csv"
KEYS = {"Urban": "1", "Agricultural": "2", "Natural": "3", "Water": "4",
        "Other": "5", "Mixed": "6", "Unusable": "7"}
HELP = {
    "Urban": "buildings, roads, industry dominate",
    "Agricultural": "crop fields, orchards, managed pasture",
    "Natural": "trees, scrub, unmanaged grass, large parks",
    "Water": "river, canal, lake, ponds",
    "Other": "bare soil, fallow, quarry, brick kilns, construction",
    "Mixed": "no class covers half of the red square",
    "Unusable": "cloud, haze, no-data or too dark to judge",
}


def context_jpeg_b64(rgb, r, c, tile=cfg.TILE, scale=2) -> str:
    """3 x 3 tile neighbourhood, centre tile outlined in red, as base64 JPEG."""
    from PIL import Image, ImageDraw

    h, w, _ = rgb.shape
    canvas = np.zeros((3 * tile, 3 * tile, 3), dtype=np.uint8)
    y0, x0 = (r - 1) * tile, (c - 1) * tile
    ys0, xs0 = max(0, y0), max(0, x0)
    ys1, xs1 = min(h, y0 + 3 * tile), min(w, x0 + 3 * tile)
    canvas[ys0 - y0:ys1 - y0, xs0 - x0:xs1 - x0] = rgb[ys0:ys1, xs0:xs1]
    img = Image.fromarray(canvas).resize((3 * tile * scale, 3 * tile * scale), Image.NEAREST)
    ImageDraw.Draw(img).rectangle([tile * scale, tile * scale, 2 * tile * scale - 1, 2 * tile * scale - 1],
                                  outline=(255, 40, 40), width=2)
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=88)
    return base64.b64encode(buf.getvalue()).decode("ascii")


HTML = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Lahore tile labeling __BATCH__</title>
<style>
:root{--bg:#15171a;--panel:#1f2226;--fg:#e9e9e9;--muted:#9aa0a6;--accent:#4c9a6a;--warn:#e0b84c}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.4 system-ui,sans-serif}
header{display:flex;flex-wrap:wrap;gap:12px;align-items:center;padding:10px 16px;background:var(--panel)}
header input{background:#111;color:var(--fg);border:1px solid #444;border-radius:6px;padding:6px 8px;width:120px}
button{background:#2b2f34;color:var(--fg);border:1px solid #444;border-radius:6px;padding:8px 10px;cursor:pointer;font:inherit}
button:hover{border-color:var(--accent)}button.on{background:var(--accent);border-color:var(--accent);color:#fff}
main{display:flex;flex-wrap:wrap;gap:16px;padding:16px}
#img{width:min(576px,100%);image-rendering:pixelated;border-radius:6px;background:#000}
#side{flex:1;min-width:260px;display:flex;flex-direction:column;gap:8px}
#btns{display:flex;flex-direction:column;gap:6px}
.lab{display:flex;justify-content:space-between;gap:12px;width:100%;text-align:left}
.lab small{color:var(--muted);text-align:right}.lab.on small{color:#eef}
#note{width:100%;background:#111;color:var(--fg);border:1px solid #444;border-radius:6px;padding:6px}
#msg{color:var(--warn);min-height:1.2em}a{color:#8ab4f8}.muted{color:var(--muted)}
</style></head><body>
<header><strong>Batch __BATCH__</strong>
<label>Annotator <input id="who" placeholder="initials"></label>
<span id="prog" class="muted"></span>
<button id="prev">&larr; Prev</button><button id="next">Next &rarr;</button>
<button id="jump">First unlabeled</button><button id="exp">Export CSV</button></header>
<main><div><img id="img" alt="tile"><div class="muted" id="meta"></div></div>
<div id="side"><div class="muted">Label what covers at least half of the <b>red square</b>.
Keys 1-7 label and advance. Arrow keys move.</div>
<div id="btns"></div>
<input id="note" placeholder="optional note (e.g. brick kiln, fallow)">
<a id="maps" target="_blank" rel="noopener">Open location in Google Maps (satellite)</a>
<div id="msg"></div></div></main>
<script>
const ITEMS=__ITEMS__;const CHOICES=__CHOICES__;const KEY="lahore-labeler:__BATCH__";
let st={labels:{},notes:{},who:"",i:0};
try{const s=JSON.parse(localStorage.getItem(KEY)||"null");if(s)st=Object.assign(st,s);}catch(e){}
const $=id=>document.getElementById(id);
function save(){try{localStorage.setItem(KEY,JSON.stringify(st));}catch(e){$("msg").textContent="Browser storage unavailable: export before closing.";}}
CHOICES.forEach(c=>{const b=document.createElement("button");b.className="lab";b.dataset.c=c.name;
b.innerHTML="<span>"+c.key+". "+c.name+"</span><small>"+c.help+"</small>";b.onclick=()=>setLabel(c.name);$("btns").appendChild(b);});
function render(){const it=ITEMS[st.i];$("img").src="data:image/jpeg;base64,"+it.img;$("maps").href=it.url;
$("meta").textContent="tile "+it.id+"  ("+(st.i+1)+" of "+ITEMS.length+")";
$("note").value=st.notes[it.id]||"";const done=Object.keys(st.labels).length;
$("prog").textContent=done+" / "+ITEMS.length+" labeled";
document.querySelectorAll(".lab").forEach(b=>b.classList.toggle("on",st.labels[it.id]===b.dataset.c));}
function go(d){st.i=Math.max(0,Math.min(ITEMS.length-1,st.i+d));save();render();}
function setLabel(c){const it=ITEMS[st.i];st.labels[it.id]=c;save();if(st.i<ITEMS.length-1)go(1);else render();}
$("note").oninput=e=>{st.notes[ITEMS[st.i].id]=e.target.value;save();};
$("who").value=st.who;$("who").oninput=e=>{st.who=e.target.value.trim();save();};
$("prev").onclick=()=>go(-1);$("next").onclick=()=>go(1);
$("jump").onclick=()=>{const k=ITEMS.findIndex(it=>!st.labels[it.id]);if(k>=0){st.i=k;save();render();}};
document.addEventListener("keydown",e=>{if(e.target.tagName==="INPUT")return;
const c=CHOICES.find(x=>x.key===e.key);if(c){setLabel(c.name);return;}
if(e.key==="ArrowRight")go(1);if(e.key==="ArrowLeft")go(-1);});
function q(s){s=String(s==null?"":s);return /[",\n]/.test(s)?'"'+s.replace(/"/g,'""')+'"':s;}
$("exp").onclick=()=>{if(!st.who){$("msg").textContent="Enter your initials first.";$("who").focus();return;}
const rows=["tile_id,label,annotator,note"];ITEMS.forEach(it=>{if(st.labels[it.id])rows.push([it.id,st.labels[it.id],st.who,st.notes[it.id]||""].map(q).join(","));});
const blob=new Blob([rows.join("\n")+"\n"],{type:"text/csv"});const a=document.createElement("a");
a.href=URL.createObjectURL(blob);a.download="labels___BATCH___"+st.who+".csv";document.body.appendChild(a);a.click();a.remove();
$("msg").textContent="Exported "+(rows.length-1)+" labels. Put the file in work/review/returned/.";};
render();
</script></body></html>
"""


def write_pages(sheet: pd.DataFrame, rgb, prefix: str, batch_size: int) -> list:
    choices = [{"name": n, "key": KEYS[n], "help": HELP[n]} for n in cfg.GOLD_CHOICES]
    paths = []
    for b, start in enumerate(range(0, len(sheet), batch_size), 1):
        part = sheet.iloc[start:start + batch_size]
        items = [{"id": int(t.tile_id), "url": t.maps_url, "img": context_jpeg_b64(rgb, int(t.row), int(t.col))}
                 for t in part.itertuples()]
        name = f"{prefix}{b:02d}"
        html = (HTML.replace("__ITEMS__", json.dumps(items)).replace("__CHOICES__", json.dumps(choices))
                .replace("__BATCH__", name))
        path = cfg.REVIEW_DIR / f"labeler_{name}.html"
        path.write_text(html, encoding="utf-8")
        paths.append(path)
    return paths


def build(args) -> None:
    from lulc.tiles import read_scene

    cfg.ensure_dirs()
    if SHEET.exists() and not args.force:
        sys.exit(f"{SHEET} exists. Re-sampling would orphan existing labels; use --force to overwrite.")
    idx = pd.read_csv(cfg.TILE_INDEX_CSV)
    rng = np.random.RandomState(args.seed)
    parts = []
    for role, n in (("test", args.n_test), ("pool", args.n_pool)):
        cand = idx[idx.role == role]
        pick = cand.sample(n=min(n, len(cand)), random_state=rng).copy()
        pick["set"] = role
        pick["double"] = 0
        k = min(args.n_double // 2, len(pick))
        pick.loc[pick.sample(n=k, random_state=rng).index, "double"] = 1
        parts.append(pick)
    sheet = pd.concat(parts).sample(frac=1.0, random_state=rng).reset_index(drop=True)
    sheet["order"] = np.arange(len(sheet))
    sheet["maps_url"] = [f"https://www.google.com/maps/@{la:.6f},{lo:.6f},16z/data=!3m1!1e3"
                         for la, lo in zip(sheet.lat, sheet.lon)]
    cols = ["tile_id", "set", "order", "double", "row", "col", "block_id", "lon", "lat", "maps_url"]
    sheet[cols].to_csv(SHEET, index=False)

    rgb, _, _ = read_scene(cfg.LAHORE_TIF)
    a = write_pages(sheet, rgb, "A", args.batch_size)
    dbl = sheet[sheet.double == 1].sample(frac=1.0, random_state=rng)
    b = write_pages(dbl, rgb, "B", args.batch_size)
    RETURNED.mkdir(parents=True, exist_ok=True)
    print(f"Sampled {len(sheet)} tiles ({(sheet.set == 'test').sum()} test, {(sheet.set == 'pool').sum()} pool), "
          f"{len(dbl)} flagged for a second annotator.")
    print(f"Annotator A: {len(a)} pages labeler_A*.html; annotator B: {len(b)} pages labeler_B*.html")
    print(f"Pages are in {cfg.REVIEW_DIR}. Exported CSVs go in {RETURNED}.")


def merge(args) -> None:
    sheet = pd.read_csv(SHEET)
    files = sorted(RETURNED.glob("*.csv"))
    if not files:
        sys.exit(f"No CSVs in {RETURNED}")
    lab = pd.concat([pd.read_csv(f, dtype={"note": str}) for f in files], ignore_index=True)
    bad = ~lab["label"].isin(cfg.GOLD_CHOICES)
    if bad.any():
        print(f"Dropping {bad.sum()} rows with unknown labels: {sorted(lab.loc[bad, 'label'].unique())}")
    lab = lab[~bad].drop_duplicates(["tile_id", "annotator"], keep="last")

    multi = lab.groupby("tile_id").filter(lambda g: g["annotator"].nunique() >= 2)
    agreement = {}
    if len(multi):
        pairs = (multi.sort_values("annotator").groupby("tile_id")["label"]
                 .apply(lambda s: list(s)[:2]).tolist())
        a1, a2 = [p[0] for p in pairs], [p[1] for p in pairs]
        agreement = {"n_tiles": len(pairs), "raw_agreement": float(np.mean(np.array(a1) == np.array(a2))),
                     "cohen_kappa": kappa(a1, a2)}
        print(f"Inter-annotator: {agreement['n_tiles']} tiles, agreement {agreement['raw_agreement']:.1%}, "
              f"kappa {agreement['cohen_kappa']:.3f}")

    adj = pd.read_csv(ADJUDICATED).set_index("tile_id")["label"] if ADJUDICATED.exists() else pd.Series(dtype=object)
    final, conflicts = {}, []
    for tid, g in lab.groupby("tile_id"):
        if tid in adj.index:
            final[tid] = adj[tid]
        elif g["label"].nunique() == 1:
            final[tid] = g["label"].iloc[0]
        else:
            conflicts.append({"tile_id": tid, **{f"label_{a}": l for a, l in zip(g.annotator, g.label)}})
    if conflicts:
        pd.DataFrame(conflicts).to_csv(cfg.REVIEW_DIR / "disagreements.csv", index=False)
        print(f"{len(conflicts)} unresolved disagreements -> {cfg.REVIEW_DIR / 'disagreements.csv'}. "
              f"Add decisions to {ADJUDICATED} (tile_id,label) and merge again.")

    n_ann = lab.groupby("tile_id")["annotator"].nunique()
    gold = sheet[["tile_id", "set", "double"]].copy()
    gold["label_final"] = gold["tile_id"].map(final)
    gold["n_annotators"] = gold["tile_id"].map(n_ann).fillna(0).astype(int)
    gold = gold[gold.label_final.notna()]
    gold.to_csv(cfg.GOLD_LABELS_CSV, index=False)
    (cfg.RESULTS_DIR / "annotator_agreement.json").write_text(json.dumps(agreement, indent=2), encoding="utf-8")
    print(f"{len(gold)} of {len(sheet)} tiles have a final label -> {cfg.GOLD_LABELS_CSV}")
    print(pd.crosstab(gold.label_final, gold.set, margins=True).to_string())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--n-test", type=int, default=400)
    b.add_argument("--n-pool", type=int, default=300)
    b.add_argument("--n-double", type=int, default=100)
    b.add_argument("--batch-size", type=int, default=50)
    b.add_argument("--seed", type=int, default=cfg.SEED)
    b.add_argument("--force", action="store_true")
    sub.add_parser("merge")
    args = ap.parse_args()
    cfg.ensure_dirs()
    build(args) if args.cmd == "build" else merge(args)


if __name__ == "__main__":
    main()
