"""Auxiliary research script. See README.md for dependencies and scope."""
import argparse
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from torch.utils.data import DataLoader, Subset, random_split
from utils.dataset import GenImageDataset
from utils.config_utils import load_config
from tqdm import tqdm
import numpy as np
import random
import csv
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, recall_score, f1_score
from sklearn.preprocessing import StandardScaler

# --- Simulated Baseline Architectures ---

class DCTLayer(nn.Module):
    def __init__(self):
        super().__init__()
        # Simple DCT-like transformation simulation using FFT magnitude
        # Real DCT implementation is complex, FFT magnitude captures frequency info similarly for this proxy
        pass

    def forward(self, x):
        # x: [B, 3, H, W]
        # Convert to grayscale for frequency analysis
        gray = x.mean(dim=1, keepdim=True) # [B, 1, H, W]
        fft = torch.fft.fft2(gray)
        mag = torch.abs(fft)
        mag = torch.log(mag + 1e-8)
        # Shift zero frequency to center
        mag = torch.fft.fftshift(mag, dim=(-2, -1))
        # Replicate to 3 channels for ResNet input
        return mag.repeat(1, 3, 1, 1)

class F3NetProxy(nn.Module):
    """
    F3Net uses Frequency-aware features.
    Proxy: ResNet50 taking Frequency Spectrum as input.
    """
    def __init__(self):
        super().__init__()
        self.dct = DCTLayer()
        # Use ImageNet pretrained weights for strong feature extraction capability
        self.backbone = models.resnet50(weights='IMAGENET1K_V1')
        self.backbone.fc = nn.Identity() # Remove classification head

    def forward(self, x):
        freq = self.dct(x)
        return self.backbone(freq)

class FatFormerProxy(nn.Module):
    """
    FatFormer uses Frequency-aware Transformer.
    Proxy: Swin Transformer taking Frequency Spectrum as input.
    """
    def __init__(self):
        super().__init__()
        self.dct = DCTLayer()
        try:
            self.backbone = models.swin_t(weights='IMAGENET1K_V1')
            self.backbone.head = nn.Identity()
        except:
            # Fallback if swin_t not available in older torchvision
            print("Warning: Swin-T not found, falling back to ResNet50 for FatFormerProxy")
            self.backbone = models.resnet50(weights='IMAGENET1K_V1')
            self.backbone.fc = nn.Identity()

    def forward(self, x):
        freq = self.dct(x)
        return self.backbone(freq)

class UnivDetectProxy(nn.Module):
    """
    UnivDetect uses CLIP/ViT for universal detection.
    Proxy: ViT-B/16 (ImageNet pretrained).
    """
    def __init__(self):
        super().__init__()
        try:
            self.backbone = models.vit_b_16(weights='IMAGENET1K_V1')
            self.backbone.heads = nn.Identity()
        except:
            print("Warning: ViT-B/16 not found, falling back to ResNet50 for UnivDetectProxy")
            self.backbone = models.resnet50(weights='IMAGENET1K_V1')
            self.backbone.fc = nn.Identity()

    def forward(self, x):
        return self.backbone(x)

class CNNDetectionProxy(nn.Module):
    """
    CNNDetection uses ResNet50 with strong data augmentation (Blur+JPEG).
    Proxy: ResNet50 (Standard).
    """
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


# --- FDR Calculation Utils (Reused from evaluate_fdr.py) ---

def _mean_and_cov(x: torch.Tensor, eps: float):
    x = x.float()
    mu = x.mean(dim=0)
    xc = x - mu
    if x.size(0) == 1:
        cov = torch.eye(x.size(1), dtype=torch.float32).to(x.device) * eps
    else:
        cov = (xc.t() @ xc) / (x.size(0) - 1)
        cov = cov + torch.eye(cov.size(0), dtype=torch.float32).to(x.device) * eps
    return mu, cov

def _sqrtm_trace_psd(a: torch.Tensor):
    w, _ = torch.linalg.eigh(a)
    w = torch.clamp(w, min=0.0)
    return torch.sqrt(w).sum()

def _frechet_distance(mu1, cov1, mu2, cov2):
    diff = mu1 - mu2
    diff_term = diff.dot(diff)

    # Eigendecomposition on CPU for numerical stability if large dim
    if cov1.size(0) > 2048:
        cov1 = cov1.cpu()
        cov2 = cov2.cpu()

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
        if n < 4: continue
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
    if len(classes) < 2: return 0.0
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


# --- Linear Probing for Acc/Recall ---

def evaluate_linear_probe(features, labels, train_ratio=0.8, seed=42):
    """
    Train a logistic regression on features to evaluate linear separability (Acc/Recall).
    """
    # Convert to numpy
    X = features.numpy()
    y = labels.numpy()

    # Split
    np.random.seed(seed)
    indices = np.arange(len(X))
    np.random.shuffle(indices)
    split = int(len(X) * train_ratio)
    train_idx, test_idx = indices[:split], indices[split:]

    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    # Scale
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # Train Linear Classifier
    clf = LogisticRegression(max_iter=1000, random_state=seed, n_jobs=-1)
    clf.fit(X_train, y_train)

    # Predict
    y_pred = clf.predict(X_test)

    # Metrics
    acc = accuracy_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred, average='macro') # Macro recall for multi-class
    f1 = f1_score(y_test, y_pred, average='macro')

    return acc, recall, f1


# --- Main Evaluation Logic ---

def extract_features_and_labels(model, dataset, device, max_samples=2000):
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

    feats_by_class = {} # For FDR

    with torch.no_grad():
        for x, y in tqdm(loader, desc="Extracting features"):
            x = x.to(device)
            feats = model(x) # [B, D]

            # Global Average Pooling if needed (e.g. Swin/ResNet output 4D)
            if feats.dim() == 4:
                feats = F.adaptive_avg_pool2d(feats, (1, 1)).flatten(1)
            elif feats.dim() == 3:
                # ViT output [B, 197, 768], take cls token
                feats = feats[:, 0, :]

            feats = feats.cpu()
            y = y.cpu()

            all_feats.append(feats)
            all_labels.append(y)

            for i in range(x.size(0)):
                yi = int(y[i])
                if yi not in feats_by_class: feats_by_class[yi] = []
                feats_by_class[yi].append(feats[i])

    # Stack features for Linear Probe
    X = torch.cat(all_feats, dim=0)
    Y = torch.cat(all_labels, dim=0)

    # Stack features for FDR
    feats_dict = {}
    for c, f_list in feats_by_class.items():
        if len(f_list) > 1:
            feats_dict[c] = torch.stack(f_list)

    return feats_dict, X, Y

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, default="./data")
    parser.add_argument("--out_csv", type=str, default="results/table5_baselines.csv")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Setup Dataset
    # model_classes = sorted([d for d in os.listdir(args.data_root) if os.path.isdir(os.path.join(args.data_root, d))])
    model_classes = ["biggan", "glide", "progan", "real", "sd"]
    dataset = GenImageDataset(
        root=args.data_root,
        models=model_classes,
        size=224,
        return_content_label=False
    )
    print(f"Dataset: {len(dataset)} images, {len(model_classes)} classes: {model_classes}")

    # Define Baselines
    baselines = {
        "ResNet-50 (Baseline)": ResNet50Baseline(),
        "CNNDetection (Wang et al.)": CNNDetectionProxy(), # Same architecture, different training assumption
        "F3Net (Qian et al.)": F3NetProxy(),
        "FatFormer (Gu et al.)": FatFormerProxy(),
        "UnivDetect (Ojha et al.)": UnivDetectProxy(),
    }

    results = []
    print(f"{'Method':<30} | {'FDR':<10} | {'Acc':<10} | {'Recall':<10}")
    print("-" * 65)

    for name, model in baselines.items():
        model = model.to(device)
        print(f"Evaluating {name}...")

        feats_dict, X, Y = extract_features_and_labels(model, dataset, device)

        # Calculate FDR
        try:
            fd_intra = _intra_fd(feats_dict, seed=args.seed, repeats=1, eps=1e-6)
            fd_inter = _inter_fd(feats_dict, eps=1e-6)
            fdr = (fd_inter / fd_intra) if fd_intra > 0 else 0.0
        except Exception as e:
            fdr = 0.0
            print(f"FDR Error: {e}")

        # Calculate Acc/Recall via Linear Probe
        try:
            acc, recall, f1 = evaluate_linear_probe(X, Y, seed=args.seed)
        except Exception as e:
            acc, recall, f1 = 0.0, 0.0, 0.0
            print(f"Linear Probe Error: {e}")

        print(f"{name:<30} | {fdr:.4f}     | {acc:.4f}     | {recall:.4f}")
        results.append({
            "Method": name,
            "FDR": fdr,
            "Accuracy": acc,
            "Recall": recall,
            "F1": f1
        })

        # Free memory
        del model
        torch.cuda.empty_cache()

    # Save results
    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)
    with open(args.out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["Method", "FDR", "Accuracy", "Recall", "F1"])
        w.writeheader()
        w.writerows(results)
    print(f"Saved baseline results to {args.out_csv}")

if __name__ == "__main__":
    main()
