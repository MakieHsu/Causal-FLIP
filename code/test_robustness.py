"""Post-processing robustness evaluation for the paper protocol.

Reports true 0-1 hit rate (injection / tampering) or original-source rate
(anonymization) in percent, on edited images and on the same unedited inputs
after JPEG 90/70/50, Gaussian blur σ=0.5/1.0, and center crops that keep 50%
and 25% of the area.

Gaussian noise is not part of the robustness set. A leftover helper
remains below; its previous name/impl mismatch (name std=0.05, impl 0.01) is
documented and corrected if that helper is ever used.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from io import BytesIO

import torch
import torch.nn.functional as F
from PIL import Image, ImageFilter
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from tqdm import tqdm

from utils.config_utils import load_config
from utils.dataset import GenImageDataset
from utils.external_validator import load_external_validator
from utils.protocol import (
    TABLE3_TAMPER_DIRECTIONS,
    anonymization_centroid,
    build_model_from_config,
    class_index,
    compute_class_prototypes,
    default_sample_steps,
    default_solver,
    extract_zf,
    load_checkpoint_state,
    load_split,
    official_generate,
    predict_label,
    real_index,
    record_xi_obs,
    resolve_model_classes,
    set_seed,
    split_paths,
    subset_from_paths,
    synthetic_indices,
)


class GaussianBlur:
    def __init__(self, sigma):
        self.sigma = sigma

    def __call__(self, img):
        return img.filter(ImageFilter.GaussianBlur(radius=self.sigma))


class JpegCompression:
    def __init__(self, quality):
        self.quality = quality

    def __call__(self, img):
        output = BytesIO()
        img.save(output, "JPEG", quality=self.quality)
        output.seek(0)
        return Image.open(output).convert("RGB")


class CenterCropKeepArea:
    """Center crop that keeps a given *area* fraction, then resizes back.

    ratio_side = sqrt(area_fraction): 0.707 ≈ 50% area, 0.5 = 25% area.
    """

    def __init__(self, area_fraction: float):
        self.area_fraction = float(area_fraction)
        self.side_ratio = float(area_fraction) ** 0.5

    def __call__(self, img):
        w, h = img.size
        new_w = max(1, int(round(w * self.side_ratio)))
        new_h = max(1, int(round(h * self.side_ratio)))
        left = (w - new_w) // 2
        top = (h - new_h) // 2
        img = img.crop((left, top, left + new_w, top + new_h))
        return img.resize((w, h), Image.BILINEAR)


class GaussianNoise:
    """Legacy helper (NOT used in robustness).

    Earlier code was named std=0.05 but applied std=0.01. The constructor now
    uses the value it is given; robustness does not include this attack.
    """

    def __init__(self, std):
        self.std = std

    def __call__(self, tensor):
        return tensor + torch.randn_like(tensor) * self.std


def official_attacks():
    return {
        "Clean": None,
        "JPEG (Q=90)": JpegCompression(90),
        "JPEG (Q=70)": JpegCompression(70),
        "JPEG (Q=50)": JpegCompression(50),
        "Blur (sigma=0.5)": GaussianBlur(0.5),
        "Blur (sigma=1.0)": GaussianBlur(1.0),
        "Center Crop (50% area)": CenterCropKeepArea(0.50),
        "Center Crop (25% area)": CenterCropKeepArea(0.25),
    }


def _to_pil():
    return transforms.ToPILImage()


def _to_tensor(size=224):
    return transforms.Compose([transforms.Resize((size, size)), transforms.ToTensor()])


def apply_attack_to_tensor(x, attack_fn, size=224):
    """x: [B,3,H,W] in [0,1] -> attacked tensor of the same shape."""
    if attack_fn is None:
        return x
    to_pil = _to_pil()
    to_t = _to_tensor(size)
    out = []
    for i in range(x.size(0)):
        img = to_pil(x[i].detach().cpu().clamp(0, 1))
        img = attack_fn(img)
        out.append(to_t(img))
    return torch.stack(out, dim=0).to(x.device)


def _indices_by_class(subset, num_classes):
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


def _rate_pct(pred, labels):
    if pred.numel() == 0:
        return float("nan")
    return float((pred == labels).float().mean().item()) * 100.0


@torch.no_grad()
def evaluate_task(
    model,
    test_subset,
    src_indices,
    zf_builder,
    label_builder,
    task,
    attacks,
    device,
    steps,
    solver,
    batch_size,
    image_size,
    num_samples,
    external=None,
):
    use = src_indices[: int(num_samples)]
    rows = []
    # Generate one batch at a time and immediately apply every official attack
    # to that same edited / unedited pair. This keeps results identical to a
    # full pre-cache, but stays within a 15 GB host without holding all images.
    acc = {
        name: {"pred_edit": [], "pred_unedit": [], "labels": [], "pred_ext_e": [], "pred_ext_u": []}
        for name in attacks
    }
    for start in range(0, len(use), batch_size):
        sl = use[start : start + batch_size]
        xs, ys = [], []
        for j in sl:
            x, y = test_subset[j]
            xs.append(x)
            ys.append(int(y))
        x = torch.stack(xs, dim=0).to(device)
        y = torch.tensor(ys, device=device, dtype=torch.long)
        z_c = model.E_c(x)
        xi = record_xi_obs(x)
        z_f_tgt = zf_builder(x, y)
        y_tgt = label_builder(x, y)
        x_edit = official_generate(model, z_c, z_f_tgt, xi, steps=steps, solver=solver)
        for attack_name, attack_fn in attacks.items():
            x_e_a = apply_attack_to_tensor(x_edit, attack_fn, size=image_size)
            x_u_a = apply_attack_to_tensor(x, attack_fn, size=image_size)
            pe = predict_label(model, x_e_a)
            pu = predict_label(model, x_u_a)
            lab = y if task == "anonymization" else y_tgt
            acc[attack_name]["pred_edit"].append(pe.cpu())
            acc[attack_name]["pred_unedit"].append(pu.cpu())
            acc[attack_name]["labels"].append(lab.cpu())
            if external is not None:
                acc[attack_name]["pred_ext_e"].append(external.predict(x_e_a).cpu())
                acc[attack_name]["pred_ext_u"].append(external.predict(x_u_a).cpu())

    for attack_name in attacks:
        pe = torch.cat(acc[attack_name]["pred_edit"])
        pu = torch.cat(acc[attack_name]["pred_unedit"])
        lab = torch.cat(acc[attack_name]["labels"])
        row = {
            "attack": attack_name,
            "task": task,
            "n": int(lab.numel()),
            "edited_rate_pct": _rate_pct(pe, lab),
            "unedited_rate_pct": _rate_pct(pu, lab),
        }
        if acc[attack_name]["pred_ext_e"]:
            row["ext_edited_rate_pct"] = _rate_pct(torch.cat(acc[attack_name]["pred_ext_e"]), lab)
            row["ext_unedited_rate_pct"] = _rate_pct(torch.cat(acc[attack_name]["pred_ext_u"]), lab)
        rows.append(row)
        print(
            f"  [{task} | {attack_name}] edited={row['edited_rate_pct']:.2f}%  "
            f"unedited={row['unedited_rate_pct']:.2f}%  n={row['n']}",
            flush=True,
        )
    return rows


def main():
    parser = argparse.ArgumentParser(description="Official paper-protocol robustness evaluation")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--config", type=str, default="configs/paper_protocol.yaml")
    parser.add_argument("--data_root", type=str, required=False, default=None)
    parser.add_argument("--split_file", type=str, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--num_samples", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--sample_steps", type=int, default=None)
    parser.add_argument("--solver", type=str, default=None, choices=["euler", "heun"])
    parser.add_argument(
        "--task",
        type=str,
        default="all",
        choices=["all", "injection", "anonymization", "tampering"],
        help="Official default is 'all' (Tables 6 on edited images + unedited controls).",
    )
    parser.add_argument("--out_csv", type=str, default="results/robustness.csv")
    parser.add_argument("--external_checkpoint", type=str, default=None)
    parser.add_argument("--external_entry", type=str, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    data_root = args.data_root or cfg["data"]["root"]
    seed = int(args.seed if args.seed is not None else cfg.get("experiment", {}).get("seed", 0))
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model_classes = resolve_model_classes(cfg, data_root)
    ridx = real_index(model_classes)
    syn = synthetic_indices(model_classes)
    print(f"[init] classes={model_classes} | real_idx={ridx} ({model_classes[ridx]})", flush=True)

    split_file = args.split_file
    if not split_file:
        run_dir = os.path.dirname(os.path.dirname(os.path.abspath(args.checkpoint)))
        for c in (
            os.path.join(run_dir, "split.json"),
            os.path.join(os.path.dirname(os.path.abspath(args.checkpoint)), "split.json"),
        ):
            if os.path.isfile(c):
                split_file = c
                break
    if not split_file or not os.path.isfile(split_file):
        raise FileNotFoundError(
            "Official robustness eval requires the persisted training split. Pass --split_file."
        )
    split = load_split(split_file)
    print(f"[split] {split_file}", flush=True)

    dataset = GenImageDataset(
        root=data_root,
        models=model_classes,
        size=cfg["data"]["image_size"],
        sort_files=True,
        official_real_filter=bool(cfg.get("data", {}).get("official_real_filter", True)),
    )
    train_subset = subset_from_paths(dataset, split_paths(split, "train", data_root))
    test_subset = subset_from_paths(dataset, split_paths(split, "test", data_root))
    by_class = _indices_by_class(test_subset, len(model_classes))

    ckpt, state = load_checkpoint_state(args.checkpoint, map_location="cpu")
    model = build_model_from_config(cfg, num_classes=len(model_classes), device=device)
    model.load_state_dict(state, strict=False)
    model.eval()

    if isinstance(ckpt, dict) and ckpt.get("prototypes"):
        prototypes = {int(k): v.to(device) for k, v in ckpt["prototypes"].items()}
        anon_c = ckpt["anon_centroid"].to(device) if ckpt.get("anon_centroid") is not None else anonymization_centroid(prototypes, model_classes)
        print("[prototypes] loaded from checkpoint", flush=True)
    else:
        print("[prototypes] computing on the training split only...", flush=True)
        prototypes = compute_class_prototypes(
            model, train_subset, device, num_classes=len(model_classes), batch_size=32
        )
        anon_c = anonymization_centroid(prototypes, model_classes)

    steps = int(args.sample_steps or default_sample_steps(cfg, 20))
    solver = args.solver or default_solver(cfg)
    print(f"[gen] official {steps}-step {solver} τ=0→1 (no short-range strength)", flush=True)

    external = load_external_validator(args.external_checkpoint, args.external_entry, device=device)
    if external is None:
        print("[external] no FusionDetect / external validator provided; external columns omitted.", flush=True)

    attacks = official_attacks()
    tasks = ["injection", "anonymization", "tampering"] if args.task == "all" else [args.task]
    all_rows = []

    if "injection" in tasks:
        print("\n=== Robustness / Injection ===", flush=True)
        # Cycle targets over the four synthetic sources; each Real test image
        # is injected with that source's *training* prototype.
        proto_stack = torch.stack([prototypes[i] for i in syn], dim=0).to(device)
        proto_labels = torch.tensor(syn, device=device, dtype=torch.long)
        offset = {"k": 0}

        def zf_builder(x, y, stack=proto_stack, off=offset):
            b = x.size(0)
            choice = torch.arange(off["k"], off["k"] + b, device=x.device) % stack.size(0)
            off["k"] += b
            return stack[choice]

        def label_builder(x, y, labs=proto_labels, off_labs=offset):
            # offset already advanced in zf_builder; reconstruct the same cycle.
            start = off_labs["k"] - x.size(0)
            choice = torch.arange(start, start + x.size(0), device=x.device) % labs.numel()
            return labs[choice]

        rows = evaluate_task(
            model, test_subset, by_class[ridx], zf_builder, label_builder,
            "injection", attacks, device, steps, solver, args.batch_size,
            cfg["data"]["image_size"], args.num_samples, external=external,
        )
        for r in rows:
            r["source"] = model_classes[ridx]
            r["target"] = "cycled_synthetic_prototypes"
        all_rows.extend(rows)

    if "anonymization" in tasks:
        print("\n=== Robustness / Anonymization ===", flush=True)
        # All synthetic test images → equal-weight centroid. Metric = original-source rate.
        src_idxs = []
        for fi in syn:
            src_idxs.extend(by_class[fi])
        src_idxs.sort()

        def zf_builder(x, y, c=anon_c):
            return c.to(x.device).unsqueeze(0).expand(x.size(0), -1)

        def label_builder(x, y):
            return y

        rows = evaluate_task(
            model, test_subset, src_idxs, zf_builder, label_builder,
            "anonymization", attacks, device, steps, solver, args.batch_size,
            cfg["data"]["image_size"], args.num_samples, external=external,
        )
        for r in rows:
            r["source"] = "synthetic"
            r["target"] = "synthetic_centroid"
        all_rows.extend(rows)

    if "tampering" in tasks:
        print("\n=== Robustness / Tampering (source pairs) ===", flush=True)
        # Pool the official directions, using test-split references (not prototypes).
        pairs = []
        for src_name, tgt_name in TABLE3_TAMPER_DIRECTIONS:
            si = class_index(model_classes, src_name)
            ti = class_index(model_classes, tgt_name)
            srcs = list(by_class[si])
            refs = list(by_class[ti])
            if not srcs or not refs:
                print(f"Skipping {src_name}->{tgt_name}: missing test images", flush=True)
                continue
            # Take a share of num_samples from each direction.
            take = max(1, int(args.num_samples) // len(TABLE3_TAMPER_DIRECTIONS))
            for k, sidx in enumerate(srcs[:take]):
                pairs.append((sidx, refs[k % len(refs)], ti, src_name, tgt_name))
        # Custom path: evaluate_task expects a flat index list + builders.
        # We store pairs in a list and treat src_indices as range(len(pairs)).
        pair_list = pairs
        # Build a tiny wrapper dataset indexer over test_subset via the stored src idx.

        class _PairView:
            def __init__(self, base, pairs):
                self.base = base
                self.pairs = pairs

            def __len__(self):
                return len(self.pairs)

            def __getitem__(self, i):
                sidx, _ridx, _ti, _sn, _tn = self.pairs[i]
                return self.base[sidx]

        view = _PairView(test_subset, pair_list)

        def zf_builder(x, y, pairs=pair_list, base=test_subset, start_holder={"k": 0}):
            # Called in chunks; recover the matching references in order.
            zs = []
            for _ in range(x.size(0)):
                _sidx, ridx, _ti, _sn, _tn = pairs[start_holder["k"]]
                start_holder["k"] += 1
                xr, _yr = base[ridx]
                zs.append(xr)
            xref = torch.stack(zs, dim=0).to(x.device)
            return extract_zf(model, xref)

        def label_builder(x, y, pairs=pair_list, start_holder={"k": 0}):
            # start_holder is already advanced by zf_builder.
            labs = []
            start = start_holder["k"] - x.size(0)
            for i in range(x.size(0)):
                labs.append(pairs[start + i][2])
            return torch.tensor(labs, device=x.device, dtype=torch.long)

        # Reset holders by using fresh dicts... wait, defaults are mutable and shared.
        # Re-create closures with a shared offset.
        off = {"k": 0}

        def zf_builder(x, y, pairs=pair_list, base=test_subset, off=off):
            zs = []
            for _ in range(x.size(0)):
                _sidx, ridx, _ti, _sn, _tn = pairs[off["k"]]
                off["k"] += 1
                xr, _yr = base[ridx]
                zs.append(xr)
            xref = torch.stack(zs, dim=0).to(x.device)
            return extract_zf(model, xref)

        def label_builder(x, y, pairs=pair_list, off=off):
            labs = []
            start = off["k"] - x.size(0)
            for i in range(x.size(0)):
                labs.append(pairs[start + i][2])
            return torch.tensor(labs, device=x.device, dtype=torch.long)

        rows = evaluate_task(
            model, view, list(range(len(pair_list))), zf_builder, label_builder,
            "tampering", attacks, device, steps, solver, args.batch_size,
            cfg["data"]["image_size"], len(pair_list), external=external,
        )
        for r in rows:
            r["source"] = "table3_directions"
            r["target"] = "table3_references"
        all_rows.extend(rows)

    os.makedirs(os.path.dirname(os.path.abspath(args.out_csv)) or ".", exist_ok=True)
    fieldnames = [
        "task",
        "attack",
        "source",
        "target",
        "n",
        "edited_rate_pct",
        "unedited_rate_pct",
        "ext_edited_rate_pct",
        "ext_unedited_rate_pct",
    ]
    with open(args.out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for row in all_rows:
            w.writerow(row)
    print(f"Saved robustness metrics to {args.out_csv}", flush=True)


if __name__ == "__main__":
    main()
