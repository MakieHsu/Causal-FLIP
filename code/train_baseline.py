"""Auxiliary research script. See README.md for dependencies and scope."""
import argparse
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler, random_split
from tqdm import tqdm
import sys

# Add current directory to path just in case
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from utils.dataset import GenImageDataset
from utils.logger import ExperimentLogger
from utils.config_utils import load_config


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    pbar = tqdm(loader, desc="Training", leave=False)
    for images, labels in pbar:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

        pbar.set_postfix({'loss': running_loss/total, 'acc': 100.*correct/total})

    return running_loss / len(loader), 100. * correct / total

def validate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in tqdm(loader, desc="Validation", leave=False):
            images, labels = images.to(device), labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

    return running_loss / len(loader), 100. * correct / total

def main():
    parser = argparse.ArgumentParser(description="Baseline Training")
    parser.add_argument("--model", type=str, required=True, choices=['resnet', 'f3net', 'lgrad'],
                        help="Baseline model to train: resnet (CNNDetection), f3net, or lgrad")
    parser.add_argument("--config", type=str, default="configs/paper_protocol.yaml", help="Path to config file for data settings")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.0001)
    args = parser.parse_args()

    # Implementations of these comparison models are external to this package.
    try:
        from baselines import models as baseline_models
        name = {"resnet": "CNNDetection", "f3net": "F3Net", "lgrad": "LGrad"}[args.model]
        baseline_cls = getattr(baseline_models, name)
    except (ImportError, AttributeError) as exc:
        raise SystemExit("Provide the selected architecture in baselines.models. See README.md.") from exc

    # Load Config for Data Path
    cfg = load_config(args.config)
    data_root = cfg['data']['root']

    # Logger
    logger = ExperimentLogger("results", f"baseline_{args.model}")
    logger.info(f"Training Baseline: {args.model}")
    logger.info(f"Data Root: {data_root}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Data Setup (Reusing Logic from main.py)
    if not os.path.exists(data_root):
        logger.info(f"Error: Data root {data_root} not found.")
        return

    model_classes = sorted([d for d in os.listdir(data_root) if os.path.isdir(os.path.join(data_root, d))])
    logger.info(f"Classes: {model_classes}")

    dataset = GenImageDataset(
        root=data_root,
        models=model_classes,
        size=cfg['data']['image_size'], # Use size from config, usually 256
        return_content_label=False
    )

    # Split
    total_size = len(dataset)
    train_size = int(0.8 * total_size)
    val_size = total_size - train_size
    train_dataset, val_dataset = random_split(
        dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(cfg['experiment']['seed'])
    )

    # Weighted Sampler for Class Imbalance
    logger.info("Calculating weights for sampler...")
    train_targets = []
    # This might be slow for large datasets, but necessary
    for idx in train_dataset.indices:
        _, target = dataset.samples[idx]
        train_targets.append(target)

    class_counts = {}
    for t in train_targets:
        class_counts[t] = class_counts.get(t, 0) + 1

    weights = []
    for t in train_targets:
        weights.append(1.0 / class_counts[t])
    weights = torch.DoubleTensor(weights)

    sampler = WeightedRandomSampler(weights, len(weights))

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, sampler=sampler, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=4)

    # Model Init
    num_classes = len(model_classes)
    model = baseline_cls(num_classes=num_classes).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    # Training Loop
    best_acc = 0.0
    save_dir = logger.get_checkpoint_dir()

    for epoch in range(args.epochs):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = validate(model, val_loader, criterion, device)

        logger.info(f"Epoch [{epoch+1}/{args.epochs}] "
                    f"Train Loss: {train_loss:.4f} Acc: {train_acc:.2f}% | "
                    f"Val Loss: {val_loss:.4f} Acc: {val_acc:.2f}%")

        # Log to CSV
        logger.log_metrics(epoch+1, {
            "train_loss": train_loss, "train_acc": train_acc,
            "val_loss": val_loss, "val_acc": val_acc
        })

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), os.path.join(save_dir, "best_model.pth"))

    logger.info(f"Best Validation Accuracy: {best_acc:.2f}%")
    logger.close()

if __name__ == "__main__":
    main()
