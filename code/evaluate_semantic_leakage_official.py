#!/usr/bin/env python3
"""Content-probe semantic leakage on frozen E_f. No generator sampling."""
import argparse
import csv
import json
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from models.networks import StructuralDisentangleModel
from utils.config_utils import load_config
from utils.dataset import GenImageDataset
from utils.protocol import load_split, resolve_model_classes, split_paths, subset_from_paths


class ProbeMLP(nn.Module):
    def __init__(self, in_dim, num_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, in_dim),
            nn.ReLU(),
            nn.Linear(in_dim, num_classes),
        )

    def forward(self, x):
        return self.net(x)


@torch.no_grad()
def _extract_zf(model, loader, device):
    model.eval()
    zs, ys = [], []
    for batch in loader:
        if len(batch) == 3:
            x, _, y_c = batch
        else:
            raise RuntimeError("dataset must return content labels")
        x = x.to(device, non_blocking=True)
        z = model.E_f(x)
        if isinstance(z, tuple):
            z = z[0]
        zs.append(z.detach().cpu())
        ys.append(y_c.cpu())
    return torch.cat(zs, 0), torch.cat(ys, 0)


def _macro_f1(pred, target, num_classes):
    f1s = []
    for c in range(num_classes):
        tp = ((pred == c) & (target == c)).sum().item()
        fp = ((pred == c) & (target != c)).sum().item()
        fn = ((pred != c) & (target == c)).sum().item()
        if tp + fp == 0 or tp + fn == 0:
            f1s.append(0.0)
            continue
        p = tp / (tp + fp)
        r = tp / (tp + fn)
        f1s.append(0.0 if p + r == 0 else 2 * p * r / (p + r))
    return sum(f1s) / max(len(f1s), 1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--config", default="configs/paper_protocol.yaml")
    p.add_argument("--data_root", default="./data")
    p.add_argument("--split_file", required=True)
    p.add_argument("--num_content_classes", type=int, default=10)
    p.add_argument("--clustering_method", default="kmeans")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out_csv", default="results/seed0_semantic_leakage/leakage.csv")
    p.add_argument("--out_json", default="results/seed0_semantic_leakage/leakage.json")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    cfg = load_config(args.config)
    data_root = args.data_root
    model_classes = resolve_model_classes(cfg, data_root)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"classes={model_classes} device={device}", flush=True)

    dataset = GenImageDataset(
        root=data_root,
        models=model_classes,
        size=cfg["data"]["image_size"],
        return_content_label=True,
        num_content_classes=args.num_content_classes,
        clustering_method=args.clustering_method,
        official_real_filter=bool(cfg.get("data", {}).get("official_real_filter", True)),
    )
    print(f"dataset n={len(dataset)} content_labels={len(dataset.content_labels)}", flush=True)

    split = load_split(args.split_file)
    train_set = subset_from_paths(dataset, split_paths(split, "train", data_root))
    test_set = subset_from_paths(dataset, split_paths(split, "test", data_root))
    print(f"train={len(train_set)} test={len(test_set)}", flush=True)

    model = StructuralDisentangleModel(
        num_classes=len(model_classes),
        use_map_decoder=cfg["model"]["use_map_decoder"],
        use_spatial_pyramid=cfg["model"].get("use_spatial_pyramid", True),
        use_freq=cfg["model"].get("use_freq", True),
        use_ssl=cfg["model"].get("use_ssl", False),
        generator_type=cfg["model"].get("generator_type", "adain"),
        diffusion_cfg=cfg.get("diffusion", None),
    ).to(device)
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f"load missing={len(missing)} unexpected={len(unexpected)}", flush=True)
    model.eval()

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)
    test_loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)
    print("extracting train E_f...", flush=True)
    z_train, y_train = _extract_zf(model, train_loader, device)
    print("extracting test E_f...", flush=True)
    z_val, y_val = _extract_zf(model, test_loader, device)
    print(f"z_train={tuple(z_train.shape)} z_test={tuple(z_val.shape)}", flush=True)

    probe = ProbeMLP(z_train.shape[1], args.num_content_classes).to(device)
    opt = torch.optim.Adam(probe.parameters(), lr=args.lr)
    x_train, t_train = z_train.to(device), y_train.to(device)
    x_val, t_val = z_val.to(device), y_val.to(device)
    for ep in range(args.epochs):
        probe.train()
        logits = probe(x_train)
        loss = F.cross_entropy(logits, t_train)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if (ep + 1) % 5 == 0 or ep == 0:
            print(f"epoch {ep+1}/{args.epochs} loss={loss.item():.4f}", flush=True)

    probe.eval()
    with torch.no_grad():
        pred = probe(x_val).argmax(dim=1)
        acc = (pred == t_val).float().mean().item()
        f1 = _macro_f1(pred.cpu(), t_val.cpu(), args.num_content_classes)
    chance = 1.0 / args.num_content_classes
    print(f"Content Probe ACC={acc:.4f}, MacroF1={f1:.4f}, Chance={chance:.4f}", flush=True)

    os.makedirs(os.path.dirname(args.out_csv) or ".", exist_ok=True)
    row = {
        "checkpoint": args.checkpoint,
        "split_file": args.split_file,
        "num_content_classes": args.num_content_classes,
        "clustering_method": args.clustering_method,
        "seed": args.seed,
        "n_train": int(z_train.size(0)),
        "n_test": int(z_val.size(0)),
        "content_probe_acc": acc,
        "content_probe_macro_f1": f1,
        "chance_level": chance,
    }
    with open(args.out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        w.writeheader()
        w.writerow(row)
    with open(args.out_json, "w") as f:
        json.dump(row, f, indent=2)
    print(f"Saved {args.out_csv}", flush=True)


if __name__ == "__main__":
    main()
