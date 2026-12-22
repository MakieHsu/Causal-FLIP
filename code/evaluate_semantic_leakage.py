import argparse
import os
import csv
import random

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from models.networks import StructuralDisentangleModel
from utils.dataset import GenImageDataset
from utils.config_utils import load_config


class ProbeMLP(nn.Module):
    def __init__(self, in_dim: int, num_classes: int):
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
    for x, _, y_c in loader:
        x = x.to(device)
        z_f = model.E_f(x)
        if isinstance(z_f, tuple):
            z_f = z_f[0]
        zs.append(z_f.detach().cpu())
        ys.append(y_c.cpu())
    return torch.cat(zs, dim=0), torch.cat(ys, dim=0)


def _macro_f1(pred, target, num_classes: int):
    f1s = []
    for c in range(num_classes):
        tp = ((pred == c) & (target == c)).sum().item()
        fp = ((pred == c) & (target != c)).sum().item()
        fn = ((pred != c) & (target == c)).sum().item()
        denom_p = tp + fp
        denom_r = tp + fn
        if denom_p == 0 or denom_r == 0:
            f1s.append(0.0)
            continue
        p = tp / denom_p
        r = tp / denom_r
        if p + r == 0:
            f1s.append(0.0)
        else:
            f1s.append(2 * p * r / (p + r))
    return sum(f1s) / max(len(f1s), 1)


def main():
    parser = argparse.ArgumentParser(description="Semantic Leakage Evaluation (Content Probe)")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--config", type=str, default="configs/paper_protocol.yaml")
    parser.add_argument("--data_root", type=str, default=None)
    parser.add_argument("--num_content_classes", type=int, default=10)
    parser.add_argument("--clustering_method", type=str, default="kmeans")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out_csv", type=str, default="results/semantic_leakage.csv")
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    cfg = load_config(args.config)
    data_root = args.data_root or cfg["data"]["root"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model_classes = sorted([d for d in os.listdir(data_root) if os.path.isdir(os.path.join(data_root, d))])
    dataset = GenImageDataset(
        root=data_root,
        models=model_classes,
        size=cfg["data"]["image_size"],
        return_content_label=True,
        num_content_classes=args.num_content_classes,
        clustering_method=args.clustering_method,
    )

    total_size = len(dataset)
    train_size = int(0.8 * total_size)
    val_size = total_size - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(
        dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(args.seed),
    )

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = StructuralDisentangleModel(
        num_classes=len(model_classes),
        use_map_decoder=cfg["model"]["use_map_decoder"],
        use_spatial_pyramid=cfg["model"].get("use_spatial_pyramid", True),
        use_freq=cfg["model"].get("use_freq", True),
        use_ssl=cfg["model"].get("use_ssl", False),
        generator_type=cfg["model"].get("generator_type", "adain"),
        diffusion_cfg=cfg.get("diffusion", None),
    ).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device, weights_only=True))
    model.eval()

    z_train, y_train = _extract_zf(model, train_loader, device)
    z_val, y_val = _extract_zf(model, val_loader, device)

    probe = ProbeMLP(in_dim=z_train.shape[1], num_classes=args.num_content_classes).to(device)
    opt = torch.optim.Adam(probe.parameters(), lr=args.lr)

    x_train = z_train.to(device)
    t_train = y_train.to(device)
    x_val = z_val.to(device)
    t_val = y_val.to(device)

    for _ in range(args.epochs):
        probe.train()
        logits = probe(x_train)
        loss = F.cross_entropy(logits, t_train)
        opt.zero_grad()
        loss.backward()
        opt.step()

    probe.eval()
    with torch.no_grad():
        pred = probe(x_val).argmax(dim=1)
        acc = (pred == t_val).float().mean().item()
        f1 = _macro_f1(pred.cpu(), t_val.cpu(), args.num_content_classes)

    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)
    with open(args.out_csv, "w", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "checkpoint",
                "config",
                "data_root",
                "num_content_classes",
                "clustering_method",
                "seed",
                "content_probe_acc",
                "content_probe_macro_f1",
                "chance_level",
            ],
        )
        w.writeheader()
        w.writerow(
            {
                "checkpoint": args.checkpoint,
                "config": args.config,
                "data_root": data_root,
                "num_content_classes": args.num_content_classes,
                "clustering_method": args.clustering_method,
                "seed": args.seed,
                "content_probe_acc": acc,
                "content_probe_macro_f1": f1,
                "chance_level": 1.0 / args.num_content_classes,
            }
        )

    print(f"Content Probe ACC={acc:.4f}, MacroF1={f1:.4f}, Chance={1.0/args.num_content_classes:.4f}")
    print(f"Saved metrics to {args.out_csv}")


if __name__ == "__main__":
    main()
