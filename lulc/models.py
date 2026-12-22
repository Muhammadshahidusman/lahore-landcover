"""ResNet50 construction, training loop and inference (torch 1.13 compatible)."""
from __future__ import annotations

import copy
import random

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from . import config as cfg
from .data import ArrayTileDataset, prepare

INITS = ("scratch", "imagenet", "eurosat")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_resnet50(n_classes: int, init: str = "imagenet", eurosat_ckpt=None) -> nn.Module:
    """init: 'scratch' (random), 'imagenet' (torchvision weights) or 'eurosat' (our checkpoint)."""
    from torchvision import models

    if init == "imagenet":
        m = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
    elif init == "scratch":
        m = models.resnet50(weights=None)
    elif init == "eurosat":
        if eurosat_ckpt is None:
            raise ValueError("init='eurosat' needs eurosat_ckpt")
        m = load_eurosat_resnet50(eurosat_ckpt)
    else:
        raise ValueError(f"unknown init {init!r}")
    if m.fc.out_features != n_classes:
        m.fc = nn.Linear(m.fc.in_features, n_classes)
    return m


def load_eurosat_resnet50(path) -> nn.Module:
    from torchvision import models

    ckpt = torch.load(path, map_location="cpu")
    m = models.resnet50(weights=None)
    m.fc = nn.Linear(m.fc.in_features, len(cfg.EUROSAT_CLASSES))
    m.load_state_dict(ckpt["model_state"])
    return m


@torch.no_grad()
def predict_logits(model, tiles, device, mean, std, size: int = 224, batch_size: int = 32) -> np.ndarray:
    model.to(device).eval()
    loader = DataLoader(ArrayTileDataset(tiles), batch_size=batch_size, shuffle=False, num_workers=0)
    out = []
    for xb, _ in loader:
        with torch.cuda.amp.autocast(enabled=device.type == "cuda"):
            out.append(model(prepare(xb, device, size, mean, std)).float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 1))


def fit(model, tiles, labels, *, epochs: int, lr: float, batch_size: int, seed: int,
        device, mean, std, weight_decay: float = 1e-4, size: int = 224, val=None, log=print):
    """Adam + cosine schedule, fixed epochs. If ``val=(tiles, labels)`` is given,
    the weights with the best validation accuracy are restored at the end.
    """
    set_seed(seed)
    model.to(device)
    g = torch.Generator()
    g.manual_seed(seed)
    loader = DataLoader(ArrayTileDataset(tiles, labels, train=True), batch_size=batch_size,
                        shuffle=True, generator=g, num_workers=0,
                        pin_memory=device.type == "cuda")
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    use_amp = device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    crit = nn.CrossEntropyLoss()
    best_acc, best_state, history = -1.0, None, []
    for ep in range(1, epochs + 1):
        model.train()
        total, n = 0.0, 0
        for xb, yb in loader:
            xb = prepare(xb, device, size, mean, std)
            yb = yb.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=use_amp):
                loss = crit(model(xb), yb)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total += float(loss.item()) * len(yb)
            n += len(yb)
        sched.step()
        rec = {"epoch": ep, "train_loss": total / max(n, 1)}
        if val is not None:
            pred = predict_logits(model, val[0], device, mean, std, size).argmax(1)
            rec["val_acc"] = float((pred == np.asarray(val[1])).mean())
            if rec["val_acc"] > best_acc:
                best_acc = rec["val_acc"]
                best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
        history.append(rec)
        log("  " + "  ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in rec.items()))
    if best_state is not None:
        model.load_state_dict(best_state)
    return history
