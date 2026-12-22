#!/usr/bin/env python3
"""Stronger content probes (linear + MLP, mini-batch) on frozen E_f."""
import argparse, csv, json, os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from models.networks import StructuralDisentangleModel
from utils.config_utils import load_config
from utils.dataset import GenImageDataset
from utils.protocol import load_split, resolve_model_classes, split_paths, subset_from_paths


def macro_f1(pred, target, num_classes):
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


def per_class_stats(pred, target, num_classes):
    out = {}
    for c in range(num_classes):
        m = target == c
        n = int(m.sum().item())
        acc = float((pred[m] == target[m]).float().mean().item()) if n else float("nan")
        pred_n = int((pred == c).sum().item())
        out[str(c)] = {"n": n, "acc": acc, "pred_n": pred_n}
    return out


@torch.no_grad()
def extract_zf(model, loader, device):
    model.eval()
    zs, ys = [], []
    for batch in loader:
        x, _, y_c = batch
        x = x.to(device, non_blocking=True)
        z = model.E_f(x)
        if isinstance(z, tuple):
            z = z[0]
        zs.append(z.detach().cpu())
        ys.append(y_c.cpu())
    return torch.cat(zs, 0), torch.cat(ys, 0)


def train_probe(probe, x_train, y_train, x_val, y_val, epochs, lr, batch_size, device, name):
    opt = torch.optim.Adam(probe.parameters(), lr=lr)
    ds = TensorDataset(x_train, y_train)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True)
    num_classes = int(y_train.max().item()) + 1
    best = {"acc": -1}
    for ep in range(epochs):
        probe.train()
        total = 0.0
        n = 0
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            loss = F.cross_entropy(probe(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * xb.size(0)
            n += xb.size(0)
        probe.eval()
        with torch.no_grad():
            pred = probe(x_val.to(device)).argmax(dim=1).cpu()
            acc = float((pred == y_val).float().mean().item())
            f1 = macro_f1(pred, y_val, num_classes)
        if acc > best["acc"]:
            best = {"acc": acc, "f1": f1, "epoch": ep + 1, "per_class": per_class_stats(pred, y_val, num_classes)}
        if (ep + 1) % 10 == 0 or ep == 0:
            print(f"[{name}] epoch {ep+1}/{epochs} loss={total/max(n,1):.4f} acc={acc:.4f} f1={f1:.4f} best_acc={best['acc']:.4f}@{best['epoch']}", flush=True)
    return best


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--config", default="configs/paper_protocol.yaml")
    p.add_argument("--data_root", default="./data")
    p.add_argument("--split_file", required=True)
    p.add_argument("--num_content_classes", type=int, default=10)
    p.add_argument("--clustering_method", default="kmeans")
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--extract_batch_size", type=int, default=64)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out_csv", default="results/seed0_semantic_leakage/leakage_strong.csv")
    p.add_argument("--out_json", default="results/seed0_semantic_leakage/leakage_strong.json")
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
    model.load_state_dict(state, strict=False)
    model.eval()

    train_loader = DataLoader(train_set, batch_size=args.extract_batch_size, shuffle=False, num_workers=2, pin_memory=True)
    test_loader = DataLoader(test_set, batch_size=args.extract_batch_size, shuffle=False, num_workers=2, pin_memory=True)
    print("extracting train E_f...", flush=True)
    z_train, y_train = extract_zf(model, train_loader, device)
    print("extracting test E_f...", flush=True)
    z_val, y_val = extract_zf(model, test_loader, device)
    print(f"z_train={tuple(z_train.shape)} z_test={tuple(z_val.shape)}", flush=True)
    # class histogram
    for name, y in (("train", y_train), ("test", y_val)):
        bc = torch.bincount(y, minlength=args.num_content_classes).tolist()
        print(f"{name} content hist={bc}", flush=True)

    dim = z_train.shape[1]
    k = args.num_content_classes
    linear = nn.Linear(dim, k).to(device)
    mlp = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, k)).to(device)
    results = {
        "linear": train_probe(linear, z_train, y_train, z_val, y_val, args.epochs, args.lr, args.batch_size, device, "linear"),
        "mlp": train_probe(mlp, z_train, y_train, z_val, y_val, args.epochs, args.lr, args.batch_size, device, "mlp"),
    }
    chance = 1.0 / k
    print("\n===== BEST =====", flush=True)
    rows = []
    for name, best in results.items():
        print(f"{name}: acc={best['acc']:.4f} f1={best['f1']:.4f} epoch={best['epoch']} chance={chance:.4f}", flush=True)
        print(f"  per_class={best['per_class']}", flush=True)
        rows.append({
            "probe": name,
            "n_train": int(z_train.size(0)),
            "n_test": int(z_val.size(0)),
            "acc": best["acc"],
            "macro_f1": best["f1"],
            "best_epoch": best["epoch"],
            "chance_level": chance,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
        })

    os.makedirs(os.path.dirname(args.out_csv) or ".", exist_ok=True)
    with open(args.out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    with open(args.out_json, "w") as f:
        json.dump({"chance": chance, "results": results, "rows": rows}, f, indent=2)
    print(f"Saved {args.out_csv}", flush=True)


if __name__ == "__main__":
    main()
