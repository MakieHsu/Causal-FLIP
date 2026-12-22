import torch
import torch.nn as nn
import torch.nn.functional as F
import argparse
import os
import yaml
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from torchvision import transforms
from PIL import Image
from models.networks import StructuralDisentangleModel
from utils.dataset import GenImageDataset

# --- Patching Utilities ---
def patch_model_and_forward(model):
    # Monkey patch the spatial branch forward method
    # Need to bind to instance method

    # Store original forward
    original_forward = model.E_f.spatial.forward

    # We need to attach storage to the module instance
    model.E_f.spatial.feature_maps = {}
    model.E_f.spatial.attn_last = None

    def new_forward(x):
        # We assume structure of SpatialPyramidBranch
        # Access self via closure or argument?
        # Method binding: first arg is self.
        pass

    # Better way: Define a class wrapper or just use hooks?
    # Hooks are cleaner for intermediate features.
    # But for attention weights which are output of a submodule, we need hook on attn_fusion.

    pass

# Re-implementing with Hooks approach which is safer
def get_activation(name, storage_dict):
    def hook(model, input, output):
        storage_dict[name] = output.detach()
    return hook

def analyze_sensitivity(model, dataset, device, num_samples=50):
    model.eval()

    # Register hooks
    activations = {}

    # Hooks for feature maps (Output of conv blocks)
    # E_f.spatial.conv1 ... conv5
    model.E_f.spatial.conv1.register_forward_hook(get_activation('s1', activations))
    model.E_f.spatial.conv2.register_forward_hook(get_activation('s2', activations))
    model.E_f.spatial.conv3.register_forward_hook(get_activation('s3', activations))
    model.E_f.spatial.conv4.register_forward_hook(get_activation('s4', activations))
    model.E_f.spatial.conv5.register_forward_hook(get_activation('s5', activations))

    # Hook for attention weights (Output of attn_fusion)
    model.E_f.spatial.attn_fusion.register_forward_hook(get_activation('attn', activations))

    # Results storage
    # Scale indices slices in the concatenated vector
    # Base=32.
    # S1: 32, S2: 64, S3: 128, S4: 256, S5: 512
    dims = [32, 64, 128, 256, 512]
    slices = []
    start = 0
    for d in dims:
        slices.append((start, start + d))
        start += d

    class_attn_stats = {} # {class_idx: {s1: [], s2: []...}}
    vis_samples = {}

    loader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=True)
    collected = {i: 0 for i in range(len(dataset.models))}

    print("Collecting sensitivity data...")

    with torch.no_grad():
        for x, y in loader:
            y = int(y)
            if collected[y] >= num_samples: continue

            x = x.to(device)
            _ = model.E_f(x)

            attn = activations['attn'] # [1, 992]

            if y not in class_attn_stats:
                class_attn_stats[y] = {f'S{i+1}': [] for i in range(5)}

            # Calculate mean attention per scale
            for i, (s, e) in enumerate(slices):
                scale_attn = attn[:, s:e].mean().item()
                class_attn_stats[y][f'S{i+1}'].append(scale_attn)

            # Save sample for visualization (first one)
            if collected[y] == 0:
                heatmaps = []
                for k in ['s1', 's2', 's3', 's4', 's5']:
                    fm = activations[k].pow(2).mean(dim=1, keepdim=True)
                    fm = F.interpolate(fm, size=(224, 224), mode='bilinear')
                    # Normalize per map for visualization contrast
                    fm = (fm - fm.min()) / (fm.max() - fm.min() + 1e-8)
                    heatmaps.append(fm.cpu().squeeze())

                vis_samples[y] = {
                    'img': x.cpu().squeeze(),
                    'maps': heatmaps
                }

            collected[y] += 1
            if all(c >= num_samples for c in collected.values()): break

    return class_attn_stats, vis_samples

def plot_sensitivity_curves(results, class_names, out_dir):
    plt.figure(figsize=(12, 6))
    scales = ['S1\n(Pixel)', 'S2\n(Texture)', 'S3\n(Pattern)', 'S4\n(Part)', 'S5\n(Global)']
    x = np.arange(len(scales))

    colors = sns.color_palette("husl", len(class_names))

    for i, (y, res) in enumerate(results.items()):
        if y >= len(class_names): continue
        # Calculate mean over samples
        means = [np.mean(res[f'S{j+1}']) for j in range(5)]

        # Normalize for relative contribution plot?
        # Let's plot raw importance first to show if some scales are universally ignored.
        # Or normalize per class to show distribution shape.
        # Paper usually shows "Relative Contribution".
        total = sum(means) + 1e-8
        rel_means = [m/total for m in means]

        plt.plot(x, rel_means, marker='o', linewidth=2.5, label=class_names[y], color=colors[i])

    plt.xticks(x, scales, fontsize=10)
    plt.ylabel('Relative Attention Contribution', fontsize=12)
    plt.title('Multi-Granularity Sensitivity Analysis', fontsize=14)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'sensitivity_curves.png'), dpi=300)
    plt.close()

def plot_heatmaps(vis_samples, class_names, out_dir):
    n_classes = len(vis_samples)
    fig, axes = plt.subplots(n_classes, 6, figsize=(18, 3*n_classes))
    if n_classes == 1: axes = axes[None, :]

    cols = ['Input', 'S1 (Pixel)', 'S2 (Texture)', 'S3 (Pattern)', 'S4 (Part)', 'S5 (Global)']

    for i, (y, data) in enumerate(vis_samples.items()):
        if y >= len(class_names): continue
        name = class_names[y]

        # Input Image
        img = data['img'].permute(1, 2, 0).numpy()
        img = (img - img.min()) / (img.max() - img.min())
        axes[i, 0].imshow(img)
        axes[i, 0].set_ylabel(name, fontsize=14, fontweight='bold', rotation=90, labelpad=10)

        # Heatmaps
        for j in range(5):
            hm = data['maps'][j].numpy()
            im = axes[i, j+1].imshow(hm, cmap='inferno')

        # Column Titles
        if i == 0:
            for j in range(6):
                axes[i, j].set_title(cols[j], fontsize=12, fontweight='bold')

    for ax in axes.flatten():
        ax.set_xticks([])
        ax.set_yticks([])

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'pyramid_heatmaps.png'), dpi=300)
    plt.close()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--config", type=str, default="configs/paper_protocol.yaml")
    parser.add_argument("--data_root", type=str, default="./data")
    parser.add_argument("--out_dir", type=str, default="results/ablation")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    with open(args.config, 'r') as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Init Model (Ensure architecture matches checkpoint)
    model_classes = ["biggan", "glide", "progan", "sd"]
    model = StructuralDisentangleModel(
        num_classes=len(model_classes),
        use_map_decoder=cfg['model']['use_map_decoder'],
        use_spatial_pyramid=True, # Critical for this analysis
        use_freq=cfg['model'].get('use_freq', True),
        use_ssl=cfg['model'].get('use_ssl', False),
        generator_type=cfg['model'].get('generator_type', 'adain'),
        diffusion_cfg=cfg.get('diffusion', None)
    ).to(device)

    ckpt = torch.load(args.checkpoint, map_location=device)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    model.load_state_dict(state, strict=False)

    dataset = GenImageDataset(
        root=args.data_root,
        models=model_classes,
        size=224,
        return_content_label=False
    )

    print("Running Multi-Granularity Sensitivity Analysis...")
    results, vis_samples = analyze_sensitivity(model, dataset, device)

    print("Plotting results...")
    plot_sensitivity_curves(results, model_classes, args.out_dir)
    plot_heatmaps(vis_samples, model_classes, args.out_dir)
    print(f"Done. Saved to {args.out_dir}")

if __name__ == "__main__":
    main()
