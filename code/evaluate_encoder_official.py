#!/usr/bin/env python3
"""Official encoder-side metrics on unedited images. Does not run the generator."""
import argparse
import csv
import json
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from evaluate_fdr import _intra_fd, _inter_fd
from evaluate_snr import compute_snr_metrics
from models.networks import StructuralDisentangleModel
from utils.config_utils import load_config
from utils.dataset import GenImageDataset
from utils.protocol import (
    load_split,
    resolve_model_classes,
    split_paths,
    subset_from_paths,
    synthetic_indices,
)


def _extract(model, subset, device, batch_size=128):
    loader = DataLoader(subset, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)
    feats, labels, preds = [], [], []
    model.eval()
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            z = model.E_f(x)
            if isinstance(z, tuple):
                z = z[0]
            logits = model.D_fp(z)
            pred = logits.argmax(dim=1)
            feats.append(z.detach().cpu())
            labels.append(y.cpu())
            preds.append(pred.cpu())
    return torch.cat(feats, 0), torch.cat(labels, 0), torch.cat(preds, 0)


def _filter_classes(feats, labels, preds, keep):
    keep = set(int(c) for c in keep)
    mask = torch.tensor([int(y) in keep for y in labels.tolist()], dtype=torch.bool)
    return feats[mask], labels[mask], preds[mask]


def _metrics(feats, labels, preds, eps, seed, repeats):
    by = {}
    for y in labels.unique().tolist():
        by[int(y)] = feats[labels == y]
    fd_intra = _intra_fd(by, seed=seed, repeats=repeats, eps=eps)
    fd_inter = _inter_fd(by, eps=eps)
    fdr = (fd_inter / fd_intra) if fd_intra > 0 else 0.0
    snr = compute_snr_metrics(feats, labels)
    acc = float((preds == labels).float().mean().item()) if len(labels) else float("nan")
    per_class = {}
    for y in sorted(set(int(v) for v in labels.tolist())):
        m = labels == y
        per_class[y] = float((preds[m] == labels[m]).float().mean().item())
    return {
        "n": int(labels.numel()),
        "n_classes": len(by),
        "fd_intra": fd_intra,
        "fd_inter": fd_inter,
        "fdr": fdr,
        "acc": acc,
        "per_class_acc": per_class,
        **snr,
    }


def _print(name, m, class_names):
    print(f"\n===== {name} =====", flush=True)
    print(f"n={m['n']} classes={m['n_classes']}", flush=True)
    print(f"FD intra={m['fd_intra']:.6f}  inter={m['fd_inter']:.6f}  FDR={m['fdr']:.6f}", flush=True)
    print(
        f"Signal={m['Signal Energy']:.6f}  NoiseVar={m['Noise Variance']:.6f}  "
        f"SNR={m['SNR (dB)']:.6f} dB  Margin={m['Geometric Margin']:.6f}  "
        f"TheoErr={m['Theo. Error Bound']:.6f}",
        flush=True,
    )
    print(f"D_fp acc={m['acc']*100:.2f}%", flush=True)
    for y, a in m["per_class_acc"].items():
        cname = class_names[y] if y < len(class_names) else str(y)
        print(f"  {cname}: {a*100:.2f}%", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", default="configs/paper_protocol.yaml")
    parser.add_argument("--data_root", default="./data")
    parser.add_argument("--split_file", required=True)
    parser.add_argument("--out_csv", default="results/seed0_encoder_official/encoder_metrics.csv")
    parser.add_argument("--out_json", default="results/seed0_encoder_official/encoder_metrics.json")
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--eps", type=float, default=1e-6)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=1)
    args = parser.parse_args()

    cfg = load_config(args.config)
    data_root = args.data_root or cfg["data"]["root"]
    model_classes = resolve_model_classes(cfg, data_root)
    syn = synthetic_indices(model_classes)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"classes={model_classes} synthetic={syn} device={device}", flush=True)

    split = load_split(args.split_file)
    dataset = GenImageDataset(
        root=data_root,
        models=model_classes,
        size=cfg["data"]["image_size"],
        official_real_filter=bool(cfg.get("data", {}).get("official_real_filter", True)),
    )
    print(f"dataset n={len(dataset)} dropped={getattr(dataset, 'dropped_real_extras', None)}", flush=True)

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
    print(f"load_state_dict missing={len(missing)} unexpected={len(unexpected)}", flush=True)
    model.eval()

    rows = []
    all_out = {}
    for which in ("test", "train"):
        paths = split_paths(split, which, data_root)
        subset = subset_from_paths(dataset, paths)
        print(f"[{which}] subset={len(subset)} / split_paths={len(paths)}", flush=True)
        feats, labels, preds = _extract(model, subset, device, args.batch_size)
        settings = {
            f"{which}_all5": (feats, labels, preds),
            f"{which}_syn4": _filter_classes(feats, labels, preds, syn),
        }
        for name, (f, y, p) in settings.items():
            m = _metrics(f, y, p, args.eps, args.seed, args.repeats)
            _print(name, m, model_classes)
            all_out[name] = {
                k: (v if not isinstance(v, dict) else {str(a): b for a, b in v.items()})
                for k, v in m.items()
            }
            rows.append({
                "setting": name,
                "split": which,
                "n": m["n"],
                "n_classes": m["n_classes"],
                "fd_intra": m["fd_intra"],
                "fd_inter": m["fd_inter"],
                "fdr": m["fdr"],
                "acc": m["acc"],
                "signal_energy": m["Signal Energy"],
                "noise_variance": m["Noise Variance"],
                "snr_db": m["SNR (dB)"],
                "geometric_margin": m["Geometric Margin"],
                "theo_error": m["Theo. Error Bound"],
            })

    os.makedirs(os.path.dirname(args.out_csv) or ".", exist_ok=True)
    with open(args.out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with open(args.out_json, "w") as f:
        json.dump({"classes": model_classes, "synthetic": syn, "metrics": all_out}, f, indent=2)
    print(f"Saved {args.out_csv}", flush=True)
    print(f"Saved {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
