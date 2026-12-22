"""Runs the saved networks and refills the data of the deep learning figures (4, 6, 7, 8 and 9).

Only needed if the models change. Takes about 15 minutes on a processor, less on a graphics card.
From the project folder:

    uv run python paper_figures/fig_scripts/01_prepare_model_outputs.py --project .

Writes to data/: training_history.csv, model_scores.csv, feature_embedding.csv,
feature_neighbours.csv, gradcam.npz and gradcam.csv.
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
ap = argparse.ArgumentParser()
ap.add_argument("--project", type=Path, required=True)
ap.add_argument("--eurosat", type=Path, default=None, help="folder of EuroSAT images, default data/Eurosat_Dataset")
args = ap.parse_args()
P = args.project.resolve()
sys.path.insert(0, str(P))

import torch  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.manifold import TSNE  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

from lulc import config as cfg  # noqa: E402
from lulc.data import load_eurosat, prepare  # noqa: E402
from lulc.models import load_eurosat_resnet50  # noqa: E402
from lulc.tiles import channel_stats, crop_tiles, read_scene  # noqa: E402

torch.set_flush_denormal(True)          # avoids very slow arithmetic on some processors
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEEDS, BINS = (42, 43, 44), cfg.BINS
TO_BIN = np.array([BINS.index(cfg.EUROSAT_TO_BIN[c]) for c in cfg.EUROSAT_CLASSES])
PER_CLASS = 100                          # EuroSAT test images per class in the feature map

# ---------------------------------------------------------------- 1. learning curves, from the training logs
rows = [dict(stage="eurosat", source="EuroSAT", n_train=18900, init="imagenet", seed=s, **h) for s in SEEDS
        for h in json.loads((P / f"results/lahore_osm/eurosat_indomain_seed{s}.json").read_text())["history"]]
cur = None
for line in open(P / "logs/step07_v2.log", encoding="utf-8", errors="replace"):
    if m := re.search(r"\[seed (\d+)\] (\w+) n=(\d+) init=(\w+)", line):
        cur = dict(stage="lahore", source=m[2], n_train=int(m[3]), init=m[4], seed=int(m[1]))
    elif (m := re.search(r"epoch=(\d+)\s+train_loss=([\d.]+)", line)) and cur:
        rows.append(dict(**cur, epoch=int(m[1]), train_loss=float(m[2])))
pd.DataFrame(rows).drop_duplicates(["stage", "source", "n_train", "init", "seed", "epoch"], keep="last").to_csv(
    DATA / "training_history.csv", index=False)


# ---------------------------------------------------------------- 2. scores of the source models
def run(model, tiles, mean, std, size=32):
    """Class probabilities and the 2,048 pooled features of each tile."""
    feats, out = [], []
    hook = model.avgpool.register_forward_hook(lambda _m, _i, o: feats.append(o.flatten(1).cpu().numpy().copy()))
    with torch.no_grad():
        for i in range(0, len(tiles), size):
            x = torch.from_numpy(np.ascontiguousarray(tiles[i:i + size])).permute(0, 3, 1, 2).float() / 255
            out.append(torch.softmax(model(prepare(x, DEVICE, 224, mean, std)), 1).cpu().numpy())
    hook.remove()
    return np.concatenate(out), np.concatenate(feats)


def record(domain, norm, seed, truth, prob, weight, ids):
    """Predicted class = shared class of the most probable EuroSAT class; confidence = summed probability of that class."""
    pred = TO_BIN[prob.argmax(1)]
    conf = np.array([p[TO_BIN == k].sum() for p, k in zip(prob, pred)])
    names = np.array(BINS)
    return pd.DataFrame(dict(domain=domain, norm=norm, seed=seed, item=ids, true=names[truth], predicted=names[pred],
                             confidence=conf.round(5), weight=np.round(weight, 5)))


tiles, labels, _ = load_eurosat(args.eurosat or cfg.EUROSAT_DIR)
idx = pd.read_csv(cfg.TILE_INDEX_CSV)
rgb = read_scene(cfg.LAHORE_TIF)[0]
pool = idx[idx.role == "pool"]
L_STATS = channel_stats(crop_tiles(rgb, pool.row, pool.col))
t = pd.read_csv(DATA / "tiles.csv")
test = t[t.role == "test"]
s1 = test[test.human_sample_1.notna()].copy()
s1["w"] = s1.dw_label.map(test.dw_label.value_counts(normalize=True) / s1.dw_label.value_counts(normalize=True))
s1 = s1[s1.human_sample_1.isin(BINS)].reset_index(drop=True)
T1, y1 = crop_tiles(rgb, s1.row, s1.col), s1.human_sample_1.map(BINS.index).to_numpy()
both = test.assign(human=test.human_sample_1.fillna(test.human_sample_2))
both = both[both.human.isin(BINS)].reset_index(drop=True)
TB = crop_tiles(rgb, both.row, both.col)

scores = []
for s in SEEDS:
    path = cfg.MODELS_DIR / f"eurosat_resnet50_seed{s}.pth"
    ck = torch.load(path, map_location="cpu")
    model = load_eurosat_resnet50(path).to(DEVICE).eval()
    _, tmp = train_test_split(np.arange(len(labels)), test_size=0.30, stratify=labels, random_state=s)
    _, te = train_test_split(tmp, test_size=0.50, stratify=labels[tmp], random_state=s)     # same split as script 05
    p, f = run(model, tiles[te], ck["mean"], ck["std"])
    acc = (p.argmax(1) == labels[te]).mean()
    print(f"seed {s}: EuroSAT test accuracy {acc:.4f}, recorded in training {ck['test_acc']:.4f}", flush=True)
    assert abs(acc - ck["test_acc"]) < 0.002
    scores.append(record("EuroSAT", "eurosat", s, TO_BIN[labels[te]], p, np.ones(len(te)), te))
    for norm, st in (("eurosat", (ck["mean"], ck["std"])), ("lahore", L_STATS)):
        p, _ = run(model, T1, *st)
        scores.append(record("Lahore", norm, s, y1, p, s1.w, s1.tile_id))
    if s == 42:
        model42, stats42, f_e, y_e = model, (ck["mean"], ck["std"]), f, TO_BIN[labels[te]]
        rng = np.random.default_rng(42)
        pick = np.concatenate([rng.choice(np.flatnonzero(labels[te] == c), PER_CLASS, replace=False) for c in range(10)])
pd.concat(scores).to_csv(DATA / "model_scores.csv", index=False)

# ---------------------------------------------------------------- 3. feature space of the seed 42 model
f_l = {"eurosat": run(model42, TB, *stats42)[1], "lahore": run(model42, TB, *L_STATS)[1]}
yb = both.human.map(BINS.index).to_numpy()
unit = lambda a: a / np.linalg.norm(a, axis=1, keepdims=True)  # noqa: E731
near = []
for norm, f in f_l.items():                                    # classes of the 10 most similar EuroSAT images
    order = np.argsort(-unit(f) @ unit(f_e).T, axis=1)[:, :10]
    near.append(pd.DataFrame({"norm": norm, "human": both.human, **{k: (y_e[order] == i).mean(1) for i, k in enumerate(BINS)},
                              "similarity": np.sort(-(unit(f) @ unit(f_e).T), axis=1)[:, :10].mean(1) * -1}))
pd.concat(near).round(4).to_csv(DATA / "feature_neighbours.csv", index=False)
X = np.vstack([f_e[pick], f_l["eurosat"], f_l["lahore"]])      # one joint map, so that positions can be compared
E = TSNE(n_components=2, perplexity=30, init="pca", random_state=42).fit_transform(PCA(50, random_state=42).fit_transform(unit(X)))
n = len(TB)
pd.DataFrame({"set": ["EuroSAT"] * len(pick) + ["Lahore, EuroSAT statistics"] * n + ["Lahore, Lahore statistics"] * n,
              "label": np.array(BINS)[np.concatenate([y_e[pick], yb, yb])], "x": E[:, 0].round(3), "y": E[:, 1].round(3)}
             ).to_csv(DATA / "feature_embedding.csv", index=False)

# ---------------------------------------------------------------- 4. Grad-CAM of the seed 42 model
P0 = run(model42, T1, *stats42)[0]
cams, info = {}, []
for k, name in enumerate(BINS):
    i = np.flatnonzero(y1 == k)
    i = i[np.argsort(P0[i].max(1), kind="stable")]
    j = i[(len(i) - 1) // 2]                                   # tile of median confidence, so not hand-picked
    cams[f"{name}_tile"] = T1[j]
    x = torch.from_numpy(T1[j][None].copy()).permute(0, 3, 1, 2).float() / 255
    for norm, st in (("eurosat", stats42), ("lahore", L_STATS)):
        keep = []
        hook = model42.layer4.register_forward_hook(lambda _m, _i, o: keep.append(o))
        logit = model42(prepare(x, DEVICE, 224, *st)); hook.remove()
        a = keep[0]; a.retain_grad(); c = int(logit.argmax()); logit[0, c].backward(); model42.zero_grad()
        g = (a.grad.mean((2, 3), keepdim=True) * a).sum(1, keepdim=True).clamp(min=0).detach()
        g = torch.nn.functional.interpolate(g, size=(224, 224), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
        cams[f"{name}_{norm}"] = (g / g.max()).astype(np.float32)
        info.append(dict(human=name, tile_id=int(s1.tile_id[j]), norm=norm, predicted=cfg.EUROSAT_CLASSES[c],
                         confidence=round(float(torch.softmax(logit, 1).max()), 3)))
np.savez_compressed(DATA / "gradcam.npz", **cams)
pd.DataFrame(info).to_csv(DATA / "gradcam.csv", index=False)
print("Done")
