import argparse
import csv
import os
import random

import torch
from torch.utils.data import DataLoader

from models.networks import StructuralDisentangleModel
from utils.config_utils import load_config
from utils.dataset import GenImageDataset


@torch.no_grad()
def _extract_features_by_class(model, dataset, device, max_per_class: int, seed: int):
    rng = random.Random(seed)
    num_classes = len(dataset.models)
    indices_by_class = {i: [] for i in range(num_classes)}
    for idx, (_, y) in enumerate(dataset.samples):
        indices_by_class[int(y)].append(idx)

    selected_indices = []
    for c in range(num_classes):
        idxs = indices_by_class[c]
        if not idxs:
            continue
        if max_per_class > 0 and len(idxs) > max_per_class:
            picked = rng.sample(idxs, k=max_per_class)
        else:
            picked = idxs
        selected_indices.extend(picked)

    subset = torch.utils.data.Subset(dataset, selected_indices)
    loader = DataLoader(subset, batch_size=128, shuffle=False, num_workers=0)

    feats_by_class = {i: [] for i in range(num_classes)}
    for x, y in loader:
        x = x.to(device)
        z_f = model.E_f(x)
        if isinstance(z_f, tuple):
            z_f = z_f[0]
        z_f = z_f.detach().cpu()
        for i in range(z_f.size(0)):
            feats_by_class[int(y[i])].append(z_f[i])

    out = {}
    for c in range(num_classes):
        if feats_by_class[c]:
            out[c] = torch.stack(feats_by_class[c], dim=0)
    return out


def _mean_and_cov(x: torch.Tensor, eps: float):
    x = x.float()
    mu = x.mean(dim=0)
    xc = x - mu
    if x.size(0) == 1:
        cov = torch.eye(x.size(1), dtype=torch.float32) * eps
    else:
        cov = (xc.t() @ xc) / (x.size(0) - 1)
        cov = cov + torch.eye(cov.size(0), dtype=torch.float32) * eps
    return mu, cov


def _sqrtm_trace_psd(a: torch.Tensor):
    w, _ = torch.linalg.eigh(a)
    w = torch.clamp(w, min=0.0)
    return torch.sqrt(w).sum()


def _frechet_distance(mu1, cov1, mu2, cov2):
    diff = mu1 - mu2
    diff_term = diff.dot(diff)

    w1, v1 = torch.linalg.eigh(cov1)
    w1 = torch.clamp(w1, min=0.0)
    cov1_sqrt = (v1 * torch.sqrt(w1).unsqueeze(0)) @ v1.t()

    a = cov1_sqrt @ cov2 @ cov1_sqrt
    trace_sqrt = _sqrtm_trace_psd(a)

    trace = torch.trace(cov1) + torch.trace(cov2) - 2.0 * trace_sqrt
    return (diff_term + trace).item()


def _intra_fd(feats_by_class, seed: int, repeats: int, eps: float):
    rng = random.Random(seed)
    fds = []
    for c, x in feats_by_class.items():
        n = x.size(0)
        if n < 4:
            continue
        for _ in range(repeats):
            idx = list(range(n))
            rng.shuffle(idx)
            half = n // 2
            a = x[idx[:half]]
            b = x[idx[half:half * 2]]
            mu1, cov1 = _mean_and_cov(a, eps)
            mu2, cov2 = _mean_and_cov(b, eps)
            fds.append(_frechet_distance(mu1, cov1, mu2, cov2))
    return sum(fds) / max(len(fds), 1)


def _inter_fd(feats_by_class, eps: float):
    classes = sorted(list(feats_by_class.keys()))
    if len(classes) < 2:
        return 0.0
    stats = {}
    for c in classes:
        mu, cov = _mean_and_cov(feats_by_class[c], eps)
        stats[c] = (mu, cov)

    fds = []
    for i in range(len(classes)):
        for j in range(i + 1, len(classes)):
            ci, cj = classes[i], classes[j]
            mu1, cov1 = stats[ci]
            mu2, cov2 = stats[cj]
            fds.append(_frechet_distance(mu1, cov1, mu2, cov2))
    return sum(fds) / max(len(fds), 1)


def main():
    parser = argparse.ArgumentParser(description="Fingerprint Feature Space Separability via FDR")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--config", type=str, default="configs/paper_protocol.yaml")
    parser.add_argument("--data_root", type=str, default=None)
    parser.add_argument("--max_per_class", type=int, default=2000)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--eps", type=float, default=1e-6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out_csv", type=str, default="results/fdr_metrics.csv")
    args = parser.parse_args()

    cfg = load_config(args.config)
    data_root = args.data_root or cfg["data"]["root"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if 'data' in cfg and 'models' in cfg['data']:
        model_classes = cfg['data']['models']
    else:
        model_classes = sorted([d for d in os.listdir(data_root) if os.path.isdir(os.path.join(data_root, d))])

    dataset = GenImageDataset(
        root=data_root,
        models=model_classes,
        size=cfg["data"]["image_size"],
        return_content_label=False,
    )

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

    # We only need E_f for FDR
    # But keys might be 'E_f.xxx' or 'module.E_f.xxx'
    # The saved state usually has 'E_f.xxx'
    # Let's filter for E_f
    ef_state = {}
    for k, v in state.items():
        if k.startswith("E_f."):
             ef_state[k.replace("E_f.", "")] = v # StructuralDisentangleModel.E_f is a module
        elif k.startswith("module.E_f."):
             ef_state[k.replace("module.E_f.", "")] = v

    # Load into model.E_f directly
    model.E_f.load_state_dict(ef_state, strict=True)
    model.eval()

    feats_by_class = _extract_features_by_class(model, dataset, device, args.max_per_class, args.seed)
    feature_dim = next(iter(feats_by_class.values())).size(1) if feats_by_class else 0

    fd_intra = _intra_fd(feats_by_class, seed=args.seed, repeats=max(1, int(args.repeats)), eps=float(args.eps))
    fd_inter = _inter_fd(feats_by_class, eps=float(args.eps))
    fdr = (fd_inter / fd_intra) if fd_intra > 0 else 0.0

    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)
    with open(args.out_csv, "w", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "checkpoint",
                "config",
                "data_root",
                "num_classes",
                "feature_dim",
                "max_per_class",
                "repeats",
                "eps",
                "fd_intra",
                "fd_inter",
                "fdr",
            ],
        )
        w.writeheader()
        w.writerow(
            {
                "checkpoint": args.checkpoint,
                "config": args.config,
                "data_root": data_root,
                "num_classes": len(model_classes),
                "feature_dim": feature_dim,
                "max_per_class": args.max_per_class,
                "repeats": args.repeats,
                "eps": args.eps,
                "fd_intra": fd_intra,
                "fd_inter": fd_inter,
                "fdr": fdr,
            }
        )

    print(f"FD intra: {fd_intra:.6f}")
    print(f"FD inter: {fd_inter:.6f}")
    print(f"FDR:      {fdr:.6f}")
    print(f"Saved metrics to {args.out_csv}")


if __name__ == "__main__":
    main()
