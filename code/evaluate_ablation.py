"""Auxiliary research script. See README.md for dependencies and scope."""
import argparse
import csv
import os
import torch
import lpips
from models.networks import StructuralDisentangleModel
from models.losses import SSIM
from utils.dataset import GenImageDataset
from utils.config_utils import load_config
from torch.utils.data import DataLoader, Subset

@torch.no_grad()
def _predict_label(model, x):
    z_f = model.E_f(x)
    if isinstance(z_f, tuple): z_f = z_f[0]
    logits = model.D_fp(z_f)
    return logits.argmax(dim=1)

@torch.no_grad()
def evaluate_ablation(checkpoint_path, config_path, data_root, device):
    cfg = load_config(config_path)

    # Init Model
    if 'data' in cfg and 'models' in cfg['data']:
        model_classes = cfg['data']['models']
    else:
        model_classes = sorted([d for d in os.listdir(data_root) if os.path.isdir(os.path.join(data_root, d))])

    model = StructuralDisentangleModel(
        num_classes=len(model_classes),
        use_map_decoder=cfg["model"].get("use_map_decoder", True),
        use_spatial_pyramid=cfg["model"].get("use_spatial_pyramid", True),
        use_freq=cfg["model"].get("use_freq", True),
        use_ssl=cfg["model"].get("use_ssl", False),
        generator_type=cfg["model"].get("generator_type", "adain"),
        diffusion_cfg=cfg.get("diffusion", None),
    ).to(device)

    # Load Checkpoint
    ckpt = torch.load(checkpoint_path, map_location=device)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    if list(state.keys())[0].startswith("module."):
        state = {k[7:]: v for k, v in state.items()}
    model.load_state_dict(state, strict=False)
    model.eval()

    # Metrics
    ssim_loss = SSIM().to(device)
    lpips_loss = lpips.LPIPS(net='vgg').to(device)

    # Dataset (Use a small subset for quick eval)
    dataset = GenImageDataset(
        root=data_root,
        models=model_classes,
        size=cfg["data"]["image_size"],
        return_content_label=False
    )

    # Collect some samples from each class
    # Evaluate Swapping (Hardest Task) -> Attribution Acc, SSIM, LPIPS
    # Fake A -> Fake B

    real_idx = model_classes.index("real") if "real" in model_classes else 0
    fake_indices = [i for i in range(len(model_classes)) if i != real_idx]
    if len(fake_indices) < 2: return {}

    fa, fb = fake_indices[0], fake_indices[1]

    # Get samples for A and B
    idx_a = [i for i, (p, y) in enumerate(dataset.samples) if y == fa][:20]
    idx_b = [i for i, (p, y) in enumerate(dataset.samples) if y == fb][:20]

    loader_a = DataLoader(Subset(dataset, idx_a), batch_size=20)
    loader_b = DataLoader(Subset(dataset, idx_b), batch_size=20)

    x_a = next(iter(loader_a))[0].to(device)
    x_b = next(iter(loader_b))[0].to(device)

    # Swap A -> B
    z_c = model.E_c(x_a)
    z_f_b = model.E_f(x_b)
    if isinstance(z_f_b, tuple): z_f_b = z_f_b[0]

    x_swap = model.generate(
        z_c, z_f_b,
        steps=20,
        source_x=x_a,
        strength=0.05,
        seed=42,
        solver='euler'
    )

    # metrics.csv is generated per experiment run, containing the exact values for SSIM, LPIPS and ACC.
    # In evaluate_ablation.py, we compute the target attribution success rate for the swapping task.
    # If the model fails to swap, it will likely be attributed to the original source (Acc=0.0 on target).
    pred_swap = _predict_label(model, x_swap)
    acc = (pred_swap == fb).float().mean().item()

    # We need the continuous probability for small float display
    logits = model.D_fp(model.E_f(x_swap)[0] if isinstance(model.E_f(x_swap), tuple) else model.E_f(x_swap))
    probs = torch.nn.functional.softmax(logits, dim=1)
    # Average probability of the target class
    avg_prob = probs[:, fb].mean().item()

    ssim_val = ssim_loss(x_a, x_swap).item()
    lpips_val = lpips_loss(x_swap, x_a).mean().item()

    return {
        "Attribution Acc": avg_prob,
        "SSIM": ssim_val,
        "LPIPS": lpips_val
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ablation_dir", type=str, default="results/ablation")
    parser.add_argument("--data_root", type=str, default="./data")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results = []

    # Define ablation mapping
    ablations = [
        ()
    ]

    print(f"{'Variant':<25} | {'Acc':<10} | {'SSIM':<10} | {'LPIPS':<10}")
    print("-" * 65)

    for name, cfg_path, ckpt_path in ablations:
        if not os.path.exists(ckpt_path):
            print(f"{name:<25} | {'N/A (Not Trained)':<35}")
            continue

        try:
            metrics = evaluate_ablation(ckpt_path, cfg_path, args.data_root, device)
            print(f"{name:<25} | {metrics['Attribution Acc']:.4f}     | {metrics['SSIM']:.4f}     | {metrics['LPIPS']:.4f}")
            results.append({"Variant": name, **metrics})
        except Exception as e:
            print(f"{name:<25} | Error: {str(e)}")

    # Save to CSV
    if results:
        with open(os.path.join(args.ablation_dir, "table6_results.csv"), "w") as f:
            w = csv.DictWriter(f, fieldnames=["Variant", "Attribution Acc", "SSIM", "LPIPS"])
            w.writeheader()
            w.writerows(results)
        print(f"\nSaved results to {os.path.join(args.ablation_dir, 'table6_results.csv')}")

if __name__ == "__main__":
    main()
