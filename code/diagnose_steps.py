#!/usr/bin/env python3
"""4-step vs 20-step official-path diagnostic on seed-0 weights.

Not a paper table. Same ξ_obs, same z_c, same z_f; only the Euler step count changes.
Saves metrics CSV, a short summary, and a few image grids.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import defaultdict

import torch
import torch.nn.functional as F
import torchvision.utils as vutils

from models.losses import SSIM
from utils.config_utils import load_config
from utils.dataset import GenImageDataset
from utils.eval_metrics import destination_histogram, histogram_rates
from utils.protocol import (
    anonymization_centroid,
    build_model_from_config,
    extract_zf,
    load_checkpoint_state,
    load_split,
    official_generate,
    predict_label,
    real_index,
    record_xi_obs,
    resolve_model_classes,
    resolve_split_file,
    set_seed,
    split_paths,
    subset_from_paths,
    synthetic_indices,
    TABLE3_TAMPER_DIRECTIONS,
)


def _indices_by_class(subset, num_classes):
    from torch.utils.data import Subset

    chain = []
    cur = subset
    while isinstance(cur, Subset):
        chain.append(cur.indices)
        cur = cur.dataset
    samples = cur.samples
    by = {i: [] for i in range(num_classes)}
    for local_i in range(len(subset)):
        src = local_i
        for idxs in reversed(chain):
            src = idxs[src]
        _p, y = samples[src]
        by[int(y)].append(local_i)
    return by


def _load_batch(subset, indices, device):
    xs, ys = [], []
    for i in indices:
        x, y = subset[i]
        xs.append(x)
        ys.append(int(y) if not torch.is_tensor(y) else int(y.item()))
    x = torch.stack(xs, dim=0).to(device)
    y = torch.tensor(ys, device=device, dtype=torch.long)
    return x, y


@torch.no_grad()
def _stats(t: torch.Tensor) -> dict:
    return {
        "min": float(t.min().item()),
        "max": float(t.max().item()),
        "mean": float(t.mean().item()),
        "std": float(t.std().item()),
        "frac_01": float(((t >= 0) & (t <= 1)).float().mean().item()),
        "l1_from_mid": float((t - 0.5).abs().mean().item()),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--config", default="configs/paper_protocol.yaml")
    p.add_argument("--data_root", default=None)
    p.add_argument("--split_file", default=None)
    p.add_argument("--num_samples", type=int, default=64)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out_dir", default="results/seed0_step_diag")
    p.add_argument("--grid_per_class", type=int, default=2)
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    cfg = load_config(args.config)
    data_root = args.data_root or cfg["data"]["root"]
    set_seed(int(args.seed))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_classes = resolve_model_classes(cfg, data_root)
    ridx = real_index(model_classes)
    syn = synthetic_indices(model_classes)
    print(f"[init] device={device} classes={model_classes} real_idx={ridx}", flush=True)

    split_path = resolve_split_file(args.split_file) or os.path.join(
        os.path.dirname(os.path.dirname(args.checkpoint)), "split.json"
    )
    split = load_split(split_path)
    print(f"[split] {split_path}", flush=True)

    dataset = GenImageDataset(
        root=data_root,
        models=model_classes,
        size=cfg["data"]["image_size"],
        sort_files=True,
        official_real_filter=bool(cfg.get("data", {}).get("official_real_filter", True)),
    )
    train_subset = subset_from_paths(dataset, split_paths(split, "train", data_root))
    test_subset = subset_from_paths(dataset, split_paths(split, "test", data_root))
    print(f"[data] train={len(train_subset)} test={len(test_subset)}", flush=True)

    ckpt, state = load_checkpoint_state(args.checkpoint, map_location="cpu")
    model = build_model_from_config(cfg, num_classes=len(model_classes), device=device)
    model.load_state_dict(state, strict=False)
    model.eval()
    for param in model.parameters():
        param.requires_grad = False

    proto_path = os.path.join(os.path.dirname(os.path.dirname(args.checkpoint)), "prototypes.pt")
    if "prototypes" in ckpt:
        raw = ckpt["prototypes"]
        prototypes = {int(k): v.to(device) for k, v in raw.items()}
        print("[prototypes] loaded from checkpoint", flush=True)
    elif os.path.isfile(proto_path):
        raw = torch.load(proto_path, map_location=device, weights_only=False)
        prototypes = {int(k): v.to(device) for k, v in raw.items()}
        print(f"[prototypes] loaded from {proto_path}", flush=True)
    else:
        raise SystemExit("missing prototypes")
    anon_c = anonymization_centroid(prototypes, model_classes).to(device)

    ssim_mod = SSIM().to(device)
    by_class = _indices_by_class(test_subset, len(model_classes))
    n = int(args.num_samples)
    bs = int(args.batch_size)
    step_list = (4, 20)
    name = {i: model_classes[i] for i in range(len(model_classes))}

    # conditions: (task, src_idx, tgt_name, zf_kind, tgt_idx_or_none)
    conditions = []
    for ti in syn:
        conditions.append(("injection", ridx, name[ti], "proto", ti))
    for si in syn:
        conditions.append(("anonymization", si, "synthetic_centroid", "centroid", None))
    for src_n, tgt_n in TABLE3_TAMPER_DIRECTIONS:
        si = model_classes.index(src_n)
        ti = model_classes.index(tgt_n)
        conditions.append(("tampering", si, tgt_n, "ref", ti))

    rows = []
    # keep a few images for grids: first grid_per_class of real and of first two synthetics
    grid_bank = defaultdict(list)  # key -> list of (orig, recon4, recon20, edit4, edit20)

    def zf_for(kind, x, tgt_idx):
        b = x.size(0)
        if kind == "proto":
            return prototypes[int(tgt_idx)].to(device).unsqueeze(0).expand(b, -1).contiguous()
        if kind == "centroid":
            return anon_c.unsqueeze(0).expand(b, -1).contiguous()
        # tampering: first n test refs of target, cycled
        refs_idx = by_class[int(tgt_idx)][: max(n, 1)]
        # we'll pick per-batch below
        return None

    # Preload tampering reference z_f for each target class (test split, first n, cycle)
    ref_zf = {}
    for _, _, _, kind, ti in conditions:
        if kind != "ref" or ti in ref_zf:
            continue
        idxs = by_class[int(ti)][:n]
        zs = []
        for s in range(0, len(idxs), bs):
            xb, _ = _load_batch(test_subset, idxs[s : s + bs], device)
            zs.append(extract_zf(model, xb))
        ref_zf[int(ti)] = torch.cat(zs, dim=0)
        print(f"[ref zf] {name[int(ti)]}: {ref_zf[int(ti)].shape}", flush=True)

    for task, src_idx, tgt_name, kind, tgt_idx in conditions:
        src_name = name[src_idx]
        src_list = by_class[src_idx][:n]
        want_grid = (src_idx == ridx or src_idx in syn[:2]) and len(grid_bank[(task, src_name, tgt_name)]) < args.grid_per_class
        acc = {
            steps: {
                "ssim_edit": [],
                "ssim_recon": [],
                "l1_edit": [],
                "l1_recon": [],
                "hit": [],
                "recon_hit": [],
                "unedit": [],
                "dest": [],
                "recon_dest": [],
                "xmin": [],
                "xmax": [],
            }
            for steps in step_list
        }
        cursor = 0
        for s in range(0, len(src_list), bs):
            sl = src_list[s : s + bs]
            x, y = _load_batch(test_subset, sl, device)
            z_c = model.encode_content(x)
            z_f_src = extract_zf(model, x)
            if kind == "ref":
                # cycle the precomputed target-class references
                r = ref_zf[int(tgt_idx)]
                take = []
                for _ in range(x.size(0)):
                    take.append(r[cursor % r.size(0)])
                    cursor += 1
                z_f_tgt = torch.stack(take, dim=0)
                tgt_labels = torch.full((x.size(0),), int(tgt_idx), device=device, dtype=torch.long)
            elif kind == "proto":
                z_f_tgt = prototypes[int(tgt_idx)].to(device).unsqueeze(0).expand(x.size(0), -1).contiguous()
                tgt_labels = torch.full((x.size(0),), int(tgt_idx), device=device, dtype=torch.long)
            else:
                z_f_tgt = anon_c.unsqueeze(0).expand(x.size(0), -1).contiguous()
                tgt_labels = y  # anonymization: hit = still original source (we want this LOW if success)
            xi = record_xi_obs(x)
            y_un = predict_label(model, x)

            gens = {}
            for steps in step_list:
                x_edit = official_generate(model, z_c, z_f_tgt, xi, steps=steps, solver="euler")
                x_recon = official_generate(model, z_c, z_f_src, xi, steps=steps, solver="euler")
                gens[steps] = (x_edit, x_recon)
                y_e = predict_label(model, x_edit)
                y_r = predict_label(model, x_recon)
                if task == "anonymization":
                    hit = (y_e == y).float()
                    rh = (y_r == y).float()
                    uh = (y_un == y).float()
                else:
                    hit = (y_e == tgt_labels).float()
                    rh = (y_r == tgt_labels).float()
                    uh = (y_un == tgt_labels).float()
                a = acc[steps]
                a["ssim_edit"].append(ssim_mod(x, x_edit).item())
                a["ssim_recon"].append(ssim_mod(x, x_recon).item())
                a["l1_edit"].append(F.l1_loss(x_edit, x).item())
                a["l1_recon"].append(F.l1_loss(x_recon, x).item())
                a["hit"].append(hit)
                a["recon_hit"].append(rh)
                a["unedit"].append(uh)
                a["dest"].append(y_e.detach().cpu())
                a["recon_dest"].append(y_r.detach().cpu())
                st = _stats(x_edit)
                a["xmin"].append(st["min"])
                a["xmax"].append(st["max"])

            # stash a couple of images from the first batch
            key = (task, src_name, tgt_name)
            if len(grid_bank[key]) < args.grid_per_class:
                e4, r4 = gens[4]
                e20, r20 = gens[20]
                remain = args.grid_per_class - len(grid_bank[key])
                for i in range(min(remain, x.size(0))):
                    grid_bank[key].append(
                        (x[i].cpu(), r4[i].cpu(), r20[i].cpu(), e4[i].cpu(), e20[i].cpu())
                    )

        def _mean(xs):
            return float(sum(xs) / max(len(xs), 1))

        def _catmean(tensors):
            return float(torch.cat(tensors).float().mean().item()) if tensors else float("nan")

        for steps in step_list:
            a = acc[steps]
            dest = destination_histogram(torch.cat(a["dest"]).tolist(), model_classes)
            rdest = destination_histogram(torch.cat(a["recon_dest"]).tolist(), model_classes)
            row = {
                "task": task,
                "source": src_name,
                "target": tgt_name,
                "steps": steps,
                "n": len(src_list),
                "hit_pct": 100.0 * _catmean(a["hit"]),
                "recon_hit_pct": 100.0 * _catmean(a["recon_hit"]),
                "unedit_pct": 100.0 * _catmean(a["unedit"]),
                "ssim_edit": _mean(a["ssim_edit"]),
                "ssim_recon": _mean(a["ssim_recon"]),
                "l1_edit": _mean(a["l1_edit"]),
                "l1_recon": _mean(a["l1_recon"]),
                "x_edit_min": min(a["xmin"]) if a["xmin"] else float("nan"),
                "x_edit_max": max(a["xmax"]) if a["xmax"] else float("nan"),
                "destination": json.dumps(dest, ensure_ascii=False),
                "recon_destination": json.dumps(rdest, ensure_ascii=False),
            }
            rows.append(row)
            print(
                f"  [{task} {src_name}->{tgt_name} | {steps}step] "
                f"hit={row['hit_pct']:.2f}% recon_hit={row['recon_hit_pct']:.2f}% "
                f"unedit={row['unedit_pct']:.2f}% "
                f"SSIM={row['ssim_edit']:.4f}/{row['ssim_recon']:.4f} "
                f"L1={row['l1_edit']:.4f}/{row['l1_recon']:.4f} "
                f"range=[{row['x_edit_min']:.3f},{row['x_edit_max']:.3f}] "
                f"dest={dest}",
                flush=True,
            )

    csv_path = os.path.join(args.out_dir, "step_compare.csv")
    fields = list(rows[0].keys()) if rows else []
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"Saved {csv_path}", flush=True)

    # image grids: orig | 4-recon | 20-recon | 4-edit | 20-edit
    grid_dir = os.path.join(args.out_dir, "grids")
    os.makedirs(grid_dir, exist_ok=True)
    for key, items in grid_bank.items():
        if not items:
            continue
        task, src_name, tgt_name = key
        cols = []
        for orig, r4, r20, e4, e20 in items:
            cols.extend([orig, r4, r20, e4, e20])
        grid = torch.stack(cols, dim=0)
        fn = os.path.join(grid_dir, f"{task}_{src_name}_to_{tgt_name}.png")
        vutils.save_image(grid, fn, nrow=5, padding=2)
        print(f"Saved {fn}  (each row: orig | 4-recon | 20-recon | 4-edit | 20-edit)", flush=True)

    # also a compact summary comparing 4 vs 20 averages
    by_key = defaultdict(dict)
    for r in rows:
        by_key[(r["task"], r["source"], r["target"])][r["steps"]] = r
    summary_path = os.path.join(args.out_dir, "summary.txt")
    with open(summary_path, "w") as f:
        f.write("4-step vs 20-step official Euler diagnostic (same xi, z_c, z_f)\n")
        f.write(f"n={n} per condition  seed={args.seed}\n\n")
        f.write(
            f"{'task':<14}{'src':<10}{'tgt':<22}{'hit4':>8}{'hit20':>8}"
            f"{'ssim4':>9}{'ssim20':>9}{'l14':>8}{'l120':>8}"
            f"{'rSSIM4':>9}{'rSSIM20':>9}\n"
        )
        for key, d in by_key.items():
            a, b = d.get(4, {}), d.get(20, {})
            f.write(
                f"{key[0]:<14}{key[1]:<10}{key[2]:<22}"
                f"{a.get('hit_pct', float('nan')):8.2f}{b.get('hit_pct', float('nan')):8.2f}"
                f"{a.get('ssim_edit', float('nan')):9.4f}{b.get('ssim_edit', float('nan')):9.4f}"
                f"{a.get('l1_edit', float('nan')):8.4f}{b.get('l1_edit', float('nan')):8.4f}"
                f"{a.get('ssim_recon', float('nan')):9.4f}{b.get('ssim_recon', float('nan')):9.4f}\n"
            )
    print(f"Saved {summary_path}", flush=True)
    print(open(summary_path).read(), flush=True)
    print("DIAGNOSTIC_DONE", flush=True)


if __name__ == "__main__":
    main()
