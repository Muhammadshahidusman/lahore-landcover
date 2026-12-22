"""Torch datasets over in-memory uint8 tile arrays, plus GPU-side preprocessing."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from . import config as cfg


class ArrayTileDataset(Dataset):
    """(N, 64, 64, 3) uint8 tiles -> (3, 64, 64) float tensors in [0, 1].

    Training augmentation is limited to flips and 90-degree rotations, which
    are valid for nadir imagery. No colour jitter: it would change the
    radiometry this study is trying to measure.
    """

    def __init__(self, tiles: np.ndarray, labels=None, train: bool = False):
        self.tiles = tiles
        self.labels = None if labels is None else np.asarray(labels, dtype=np.int64)
        self.train = train

    def __len__(self) -> int:
        return len(self.tiles)

    def __getitem__(self, i):
        t = torch.from_numpy(np.ascontiguousarray(self.tiles[i])).permute(2, 0, 1).float() / 255.0
        if self.train:
            if torch.rand(1).item() < 0.5:
                t = torch.flip(t, [2])
            if torch.rand(1).item() < 0.5:
                t = torch.flip(t, [1])
            t = torch.rot90(t, int(torch.randint(0, 4, (1,)).item()), (1, 2))
        y = -1 if self.labels is None else int(self.labels[i])
        return t, y


def prepare(x: torch.Tensor, device, size: int, mean, std) -> torch.Tensor:
    """Move to device, upsample 64 -> size, standardise with the given stats."""
    x = x.to(device, non_blocking=True)
    if x.shape[-1] != size:
        x = F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)
    m = torch.as_tensor(mean, dtype=x.dtype, device=device).view(1, 3, 1, 1)
    s = torch.as_tensor(std, dtype=x.dtype, device=device).view(1, 3, 1, 1)
    return (x - m) / s


def load_eurosat(data_dir: Path = cfg.EUROSAT_DIR):
    """Load the flat EuroSAT RGB folder (<Class>_<id>.jpg) into memory.

    Returns (tiles uint8 N x 64 x 64 x 3, labels int64, filenames).
    """
    from PIL import Image
    from tqdm import tqdm

    idx = {c: i for i, c in enumerate(cfg.EUROSAT_CLASSES)}
    names = sorted(f for f in os.listdir(data_dir) if f.lower().endswith(".jpg"))
    keep = [(f, idx[f.rsplit(".", 1)[0].rsplit("_", 1)[0]]) for f in names
            if f.rsplit(".", 1)[0].rsplit("_", 1)[0] in idx]
    tiles = np.empty((len(keep), cfg.TILE, cfg.TILE, 3), dtype=np.uint8)
    for k, (f, _) in enumerate(tqdm(keep, desc="load EuroSAT")):
        img = Image.open(Path(data_dir) / f).convert("RGB")
        if img.size != (cfg.TILE, cfg.TILE):
            img = img.resize((cfg.TILE, cfg.TILE), Image.BILINEAR)
        tiles[k] = np.asarray(img)
    labels = np.array([y for _, y in keep], dtype=np.int64)
    return tiles, labels, [f for f, _ in keep]
