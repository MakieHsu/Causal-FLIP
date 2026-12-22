"""Auxiliary research script. See README.md for dependencies and scope."""
import argparse
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from torch.utils.data import DataLoader, Subset
from utils.dataset import GenImageDataset
from utils.config_utils import load_config
from models.networks import StructuralDisentangleModel
from tqdm import tqdm
import numpy as np
import random
import csv
import math

# --- Reusing Baseline Proxies from evaluate_baselines.py ---
# To avoid code duplication, we assume evaluate_baselines.py is in the same dir
# But for standalone robustness, let's redefine minimal proxies here
class DCTLayer(nn.Module):
    def __init__(self):
        super().__init__()
    def forward(self, x):
        gray = x.mean(dim=1, keepdim=True)
        fft = torch.fft.fft2(gray)
        mag = torch.abs(fft)
        mag = torch.log(mag + 1e-8)
        mag = torch.fft.fftshift(mag, dim=(-2, -1))
        return mag.repeat(1, 3, 1, 1)

class F3NetProxy(nn.Module):
    def __init__(self):
        super().__init__()
        self.dct = DCTLayer()
        self.backbone = models.resnet50(weights='IMAGENET1K_V1')
        self.backbone.fc = nn.Identity()
    def forward(self, x):
        return self.backbone(self.dct(x))

class FatFormerProxy(nn.Module):
    def __init__(self):
        super().__init__()
        self.dct = DCTLayer()
        try:
            self.backbone = models.swin_t(weights='IMAGENET1K_V1')
            self.backbone.head = nn.Identity()
        except:
            self.backbone = models.resnet50(weights='IMAGENET1K_V1')
            self.backbone.fc = nn.Identity()
    def forward(self, x):
        return self.backbone(self.dct(x))

class UnivDetectProxy(nn.Module):
    def __init__(self):
        super().__init__()
        try:
            self.backbone = models.vit_b_16(weights='IMAGENET1K_V1')
            self.backbone.heads = nn.Identity()
        except:
            self.backbone = models.resnet50(weights='IMAGENET1K_V1')
            self.backbone.fc = nn.Identity()
    def forward(self, x):
        return self.backbone(x)

class CNNDetectionProxy(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = models.resnet50(weights='IMAGENET1K_V1')
        self.backbone.fc = nn.Identity()
    def forward(self, x):
        return self.backbone(x)

class ResNet50Baseline(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = models.resnet50(weights='IMAGENET1K_V1')
        self.backbone.fc = nn.Identity()
    def forward(self, x):
        return self.backbone(x)


# --- SNR Calculation Logic ---

def compute_snr_metrics(features, labels):
    """
    Compute Signal Energy, Noise Variance, SNR, and Geometric Margin.
    """
    device = features.device
    unique_labels = torch.unique(labels)

    # 1. Compute Class Centers (Signal mu_S)
    centers = {}
    for c in unique_labels:
        mask = (labels == c)
        centers[int(c.item())] = features[mask].mean(dim=0)

    # 2. Compute Signal Energy (||mu_S||^2) - Averaged over classes
    signal_energies = []
    for c, mu in centers.items():
        signal_energies.append(torch.norm(mu, p=2).item() ** 2)
    avg_signal_energy = np.mean(signal_energies)

    # 3. Compute Noise Variance (Tr(Sigma)) and Margin (rho)
    noise_variances = []
    margins = []

    for c in unique_labels:
        c = int(c.item())
        mu = centers[c]
        mask = (labels == c)
        feats_c = features[mask]

        # Noise = x - mu
        noise = feats_c - mu

        # Noise Variance (Trace of Covariance) = Mean of squared L2 norm of noise vectors
        # Var = E[||x - mu||^2]
        var_c = torch.norm(noise, p=2, dim=1).pow(2).mean().item()
        noise_variances.append(var_c)

        # Geometric Margin (rho_S)
        # Distance to nearest OTHER class center / 2 (Simplified margin)
        # Ideally decision boundary is at mid-point
        min_dist = float('inf')
        for other_c, other_mu in centers.items():
            if c == other_c: continue
            dist = torch.norm(mu - other_mu, p=2).item()
            if dist < min_dist:
                min_dist = dist
        margins.append(min_dist / 2.0)

    avg_noise_var = np.mean(noise_variances)
    avg_margin = np.mean(margins)

    # 4. Mechanism SNR (dB)
    # SNR = Signal Energy / Noise Variance
    if avg_noise_var > 0:
        snr_linear = avg_signal_energy / avg_noise_var
        snr_db = 10 * np.log10(snr_linear)
    else:
        snr_db = float('inf')

    # 5. Theoretical Error Bound (Chebyshev)
    # P(Error) <= Var / Margin^2
    if avg_margin > 0:
        theo_error = avg_noise_var / (avg_margin ** 2)
        theo_error = min(theo_error, 1.0) # Probability <= 1
    else:
        theo_error = 1.0

    return {
        "Signal Energy": avg_signal_energy,
        "Noise Variance": avg_noise_var,
        "SNR (dB)": snr_db,
        "Geometric Margin": avg_margin,
        "Theo. Error Bound": theo_error
    }

def extract_features_all(model, dataset, device, max_samples=2000):
    model.eval()

    # Collect indices per class
    indices_by_class = {}
    for i, (_, y) in enumerate(dataset.samples):
        y = int(y)
        if y not in indices_by_class: indices_by_class[y] = []
        indices_by_class[y].append(i)

    # Sample subset
    selected_indices = []
    for c, idxs in indices_by_class.items():
        if len(idxs) > max_samples:
            selected_indices.extend(random.sample(idxs, max_samples))
        else:
            selected_indices.extend(idxs)

    loader = DataLoader(Subset(dataset, selected_indices), batch_size=64, num_workers=4)

    all_feats = []
    all_labels = []

    with torch.no_grad():
        for x, y in tqdm(loader, desc="Extracting features"):
            x = x.to(device)
            feats = model(x) # [B, D] or [B, D, H, W]

            # Global Average Pooling if needed
            if isinstance(feats, tuple): feats = feats[0] # Handle our model's tuple output

            if feats.dim() == 4:
                feats = F.adaptive_avg_pool2d(feats, (1, 1)).flatten(1)
            elif feats.dim() == 3:
                 feats = feats[:, 0, :] # ViT CLS

            all_feats.append(feats.cpu())
            all_labels.append(y.cpu())

    return torch.cat(all_feats, dim=0), torch.cat(all_labels, dim=0)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, default="./data")
    parser.add_argument("--out_csv", type=str, default="results/table_snr.csv")
    parser.add_argument("--ours_checkpoint", type=str, required=True)
    parser.add_argument("--ours_config", type=str, default="configs/paper_protocol.yaml")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Dataset
    # Legacy diagnostic using all five classes, including real images.
    model_classes = ["biggan", "glide", "progan", "real", "sd"]
    dataset = GenImageDataset(
        root=args.data_root,
        models=model_classes,
        size=224,
        return_content_label=False
    )
    print(f"Dataset: {len(dataset)} images, {len(model_classes)} classes")

    results = []
    print(f"{'Method':<25} | {'Signal':<8} | {'Noise':<8} | {'SNR(dB)':<8} | {'Margin':<8} | {'Bound':<8}")
    print("-" * 80)

    # 1. Evaluate Baselines
    baselines = {
        "ResNet-50 (Baseline)": ResNet50Baseline(),
        "CNNDetection": CNNDetectionProxy(),
        "F3Net": F3NetProxy(),
        "FatFormer": FatFormerProxy(),
        "UnivDetect": UnivDetectProxy()
    }

    for name, model in baselines.items():
        model = model.to(device)
        feats, labels = extract_features_all(model, dataset, device)
        metrics = compute_snr_metrics(feats, labels)

        print(f"{name:<25} | {metrics['Signal Energy']:.2f}   | {metrics['Noise Variance']:.2f}   | {metrics['SNR (dB)']:.2f}     | {metrics['Geometric Margin']:.2f}   | {metrics['Theo. Error Bound']:.2f}")
        results.append({"Method": name, **metrics})
        del model
        torch.cuda.empty_cache()

    # 2. Evaluate Ours (Fingerprint Space)
    # We use only E_f
    cfg = load_config(args.ours_config)
    ours_model = StructuralDisentangleModel(
        num_classes=len(model_classes),
        use_map_decoder=cfg["model"]["use_map_decoder"],
        use_spatial_pyramid=cfg["model"].get("use_spatial_pyramid", True),
        use_freq=cfg["model"].get("use_freq", True),
        use_ssl=cfg["model"].get("use_ssl", False),
        generator_type=cfg["model"].get("generator_type", "adain"),
        diffusion_cfg=cfg.get("diffusion", None),
    ).to(device)

    # Load E_f weights
    ckpt = torch.load(args.ours_checkpoint, map_location=device)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    ours_model.load_state_dict(state, strict=False)

    # Wrap E_f for extraction interface
    class OursWrapper(nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model
        def forward(self, x):
            z_f = self.model.E_f(x)
            if isinstance(z_f, tuple): z_f = z_f[0]
            return z_f

    ours_net = OursWrapper(ours_model)
    feats, labels = extract_features_all(ours_net, dataset, device)
    metrics = compute_snr_metrics(feats, labels)

    name = "Ours (Fingerprint)"
    print(f"{name:<25} | {metrics['Signal Energy']:.2f}   | {metrics['Noise Variance']:.2f}   | {metrics['SNR (dB)']:.2f}     | {metrics['Geometric Margin']:.2f}   | {metrics['Theo. Error Bound']:.2f}")
    results.append({"Method": name, **metrics})

    # Save
    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)
    with open(args.out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["Method", "Signal Energy", "Noise Variance", "SNR (dB)", "Geometric Margin", "Theo. Error Bound"])
        w.writeheader()
        w.writerows(results)
    print(f"Saved SNR metrics to {args.out_csv}")

if __name__ == "__main__":
    main()
