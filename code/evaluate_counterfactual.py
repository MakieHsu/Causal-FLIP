"""Source intervention counterfactual evaluation for the paper protocol.

Metrics: injection/tampering = target hit rate; anonymization = original-source
rate + destination histogram. Also SSIM, LPIPS, CLIP, CLUB, d_target (fingerprint recovery error),
unedited-input control, and same-fingerprint reconstruction baseline.

Uses the persisted source-stratified split: prototypes from the training split
only, eval images (and tampering references) from the test split only.
Generation records ξ_obs once per input and runs 20-step Euler from τ=0 to 1.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from collections import defaultdict

import torch
from torch.utils.data import DataLoader, Subset
import lpips
from tqdm import tqdm

from models.losses import SSIM, CLUB
from utils.config_utils import load_config
from utils.dataset import GenImageDataset
from utils.eval_metrics import (
    CLIPSimilarity,
    club_value,
    destination_histogram,
    fingerprint_recovery_error,
    format_percent,
    histogram_rates,
)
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
    official_generate,
    predict_label,
    real_index,
    record_xi_obs,
    resolve_model_classes,
    resolve_split_file,
    load_split,
    set_seed,
    split_paths,
    subset_from_paths,
    synthetic_indices,
)


def _maybe_load_split(args, cfg, data_root, ckpt_path):
    candidates = [args.split_file]
    if ckpt_path:
        run_dir = os.path.dirname(os.path.dirname(os.path.abspath(ckpt_path)))
        candidates.append(os.path.join(run_dir, "split.json"))
        candidates.append(os.path.join(os.path.dirname(os.path.abspath(ckpt_path)), "split.json"))
    for c in candidates:
        if c and os.path.isfile(c):
            print(f"[split] loaded {c}", flush=True)
            return load_split(c)
    raise FileNotFoundError(
        "Official eval requires the persisted training split (split.json). "
        "Pass --split_file, or place split.json next to the training run directory."
    )


def _load_prototypes(ckpt, model, train_subset, device, model_classes, batch_size):
    proto = None
    anon = None
    if isinstance(ckpt, dict) and ckpt.get("prototypes"):
        raw = ckpt["prototypes"]
        proto = {int(k): v.to(device) for k, v in raw.items()}
        if ckpt.get("anon_centroid") is not None:
            anon = ckpt["anon_centroid"].to(device)
        print("[prototypes] loaded from checkpoint", flush=True)
    if proto is None:
        print("[prototypes] computing on the training split only...", flush=True)
        proto = compute_class_prototypes(
            model, train_subset, device, num_classes=len(model_classes), batch_size=batch_size
        )
    if anon is None:
        anon = anonymization_centroid(proto, model_classes)
    return proto, anon


def _stack_class(dataset, indices, n, device):
    xs = []
    # dataset[i] -> x, y
    for i in indices[:n]:
        x, y = dataset[i]
        xs.append(x)
    if not xs:
        return None
    return torch.stack(xs, dim=0).to(device)


def _indices_by_class(subset, num_classes):
    raw = subset
    # Walk down to the samples list + map subset indices to original indices.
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


def _metric_pack(ssim_mod, lpips_mod, clip_mod, x_in, x_out):
    out = {
        "ssim": float(ssim_mod(x_in, x_out).item()),
        "lpips": float(lpips_mod(x_out, x_in).mean().item()),
    }
    if clip_mod is not None:
        out["clip"] = float(clip_mod(x_in, x_out).mean().item())
    else:
        out["clip"] = float("nan")
    return out


def _club_on(model, club_mod, x):
    if club_mod is None:
        return float("nan")
    z_c = model.E_c(x)
    z_f = extract_zf(model, x)
    return club_value(club_mod, z_c, z_f)


@torch.no_grad()
def _eval_batch_condition(
    model,
    x,
    z_c,
    z_f_tgt,
    xi,
    steps,
    solver,
    ssim_mod,
    lpips_mod,
    clip_mod,
    club_mod,
    target_labels,
    original_labels,
    task,
    external=None,
):
    x_edit = official_generate(model, z_c, z_f_tgt, xi, steps=steps, solver=solver)
    y_pred = predict_label(model, x_edit)
    y_unedit = predict_label(model, x)
    # Same-fingerprint reconstruction baseline, same ξ_obs and z_c.
    z_f_src = extract_zf(model, x)
    x_recon = official_generate(model, z_c, z_f_src, xi, steps=steps, solver=solver)
    y_recon = predict_label(model, x_recon)

    z_f_hat = extract_zf(model, x_edit)
    d_tgt = fingerprint_recovery_error(z_f_hat, z_f_tgt)

    pack = _metric_pack(ssim_mod, lpips_mod, clip_mod, x, x_edit)
    pack_recon = _metric_pack(ssim_mod, lpips_mod, clip_mod, x, x_recon)

    if task == "anonymization":
        hit = (y_pred == original_labels).float()
        unedit_rate = (y_unedit == original_labels).float()
        recon_rate = (y_recon == original_labels).float()
    else:
        hit = (y_pred == target_labels).float()
        unedit_rate = (y_unedit == target_labels).float()
        recon_rate = (y_recon == target_labels).float()

    ext = {}
    if external is not None:
        y_ext = external.predict(x_edit)
        y_ext_u = external.predict(x)
        if task == "anonymization":
            ext["ext_hit"] = (y_ext == original_labels).float()
            ext["ext_unedit"] = (y_ext_u == original_labels).float()
        else:
            ext["ext_hit"] = (y_ext == target_labels).float()
            ext["ext_unedit"] = (y_ext_u == target_labels).float()
        ext["ext_pred"] = y_ext

    return {
        "x_edit": x_edit,
        "y_pred": y_pred,
        "y_unedit": y_unedit,
        "y_recon": y_recon,
        "hit": hit,
        "unedit_rate": unedit_rate,
        "recon_rate": recon_rate,
        "d_target": d_tgt,
        "club": _club_on(model, club_mod, x_edit),
        "metrics": pack,
        "recon_metrics": pack_recon,
        "external": ext,
    }


def _reduce_rows(rows):
    if not rows:
        return {}
    keys = [
        "hit_rate_pct",
        "unedit_target_or_orig_pct",
        "recon_target_or_orig_pct",
        "ssim",
        "lpips",
        "clip",
        "club",
        "d_target",
        "recon_ssim",
        "recon_lpips",
        "recon_clip",
        "ext_hit_rate_pct",
        "ext_unedit_pct",
        "n",
    ]
    out = {}
    for k in keys:
        vals = [r[k] for r in rows if k in r and r[k] == r[k]]  # filter NaN
        if not vals:
            continue
        if k == "n":
            out[k] = int(sum(vals))
        else:
            # weighted by n if present
            ns = [r.get("n", 1) for r in rows]
            out[k] = float(sum(v * n for v, n in zip(vals, ns))) / max(1, sum(ns))
    # merge destination histograms
    dest = defaultdict(int)
    for r in rows:
        for name, c in (r.get("destination") or {}).items():
            dest[name] += int(c)
    if dest:
        out["destination"] = dict(dest)
        out["destination_rate"] = histogram_rates(out["destination"])
    return out


def main():
    parser = argparse.ArgumentParser(description="Official paper-protocol counterfactual evaluation")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--config", type=str, default="configs/paper_protocol.yaml")
    parser.add_argument("--data_root", type=str, default=None)
    parser.add_argument("--split_file", type=str, default=None)
    parser.add_argument("--num_samples", type=int, default=100)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--sample_steps", type=int, default=None)
    parser.add_argument("--solver", type=str, default=None, choices=["euler", "heun"])
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--out_csv", type=str, default="results/counterfactual.csv")
    parser.add_argument("--out_json", type=str, default=None)
    parser.add_argument(
        "--legacy_img2img",
        action="store_true",
        help="DEBUG ONLY: use short-range sample_from_image (not official, excluded from standard evaluation).",
    )
    parser.add_argument("--strength", type=float, default=0.05, help="Used only with --legacy_img2img.")
    parser.add_argument("--external_checkpoint", type=str, default=None)
    parser.add_argument("--external_entry", type=str, default=None)
    parser.add_argument("--skip_clip", action="store_true")
    args = parser.parse_args()

    if args.legacy_img2img:
        raise SystemExit(
            "Refusing to run the counterfactual script in --legacy_img2img mode. "
            "Short-range img2img is not the paper protocol. Remove the flag."
        )

    cfg = load_config(args.config)
    data_root = args.data_root or cfg["data"]["root"]
    seed = int(args.seed if args.seed is not None else cfg.get("experiment", {}).get("seed", 0))
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model_classes = resolve_model_classes(cfg, data_root)
    ridx = real_index(model_classes)
    syn = synthetic_indices(model_classes)
    print(
        f"[init] device={device} | classes={model_classes} | real_idx={ridx} ({model_classes[ridx]})",
        flush=True,
    )

    split = _maybe_load_split(args, cfg, data_root, args.checkpoint)
    if list(split.get("models", model_classes)) != list(model_classes):
        print(f"[warn] split models {split.get('models')} != config models {model_classes}", flush=True)

    dataset = GenImageDataset(
        root=data_root,
        models=model_classes,
        size=cfg["data"]["image_size"],
        sort_files=True,
        official_real_filter=bool(cfg.get("data", {}).get("official_real_filter", True)),
    )
    train_subset = subset_from_paths(dataset, split_paths(split, "train", data_root))
    test_subset = subset_from_paths(dataset, split_paths(split, "test", data_root))
    print(f"[data] train={len(train_subset)} test={len(test_subset)} (no train leakage into eval)", flush=True)

    ckpt, state = load_checkpoint_state(args.checkpoint, map_location="cpu")
    model = build_model_from_config(cfg, num_classes=len(model_classes), device=device)
    model.load_state_dict(state, strict=False)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False

    prototypes, anon_c = _load_prototypes(
        ckpt, model, train_subset, device, model_classes, batch_size=cfg["data"].get("batch_size", 32)
    )
    for i, name in enumerate(model_classes):
        status = "ok" if i in prototypes else "MISSING"
        print(f"  prototype {i} {name}: {status}", flush=True)
    print("[prototypes] anonymization centroid excludes Real", flush=True)

    ssim_mod = SSIM().to(device)
    lpips_mod = lpips.LPIPS(net="vgg").to(device)
    clip_mod = None
    if not args.skip_clip:
        try:
            clip_mod = CLIPSimilarity(device)
        except Exception as exc:
            print(f"[warn] CLIP unavailable ({exc}); CLIP column will be NaN.", flush=True)

    club_mod = model.club
    external = load_external_validator(args.external_checkpoint, args.external_entry, device=device)
    if external is None:
        print("[external] no FusionDetect / external validator provided; external columns omitted.", flush=True)
    else:
        print("[external] loaded optional external validator.", flush=True)

    steps = int(args.sample_steps or default_sample_steps(cfg, 20))
    solver = args.solver or default_solver(cfg)
    print(f"[gen] official  {steps}-step {solver}  τ=0→1  (no short-range strength)", flush=True)

    by_class = _indices_by_class(test_subset, len(model_classes))
    n = int(args.num_samples)
    bs = int(args.batch_size)

    results = []

    def run_condition(task, source_name, target_name, src_idx, zf_builder, tgt_label_builder, desc):
        idxs = by_class[src_idx]
        if len(idxs) < 1:
            print(f"Skipping {desc}: no test images for {source_name}", flush=True)
            return
        use = idxs[:n]
        hits, unedits, recons, d_tgts = [], [], [], []
        ssims, lpipss, clips, clubs = [], [], [], []
        r_ssims, r_lpipss, r_clips = [], [], []
        metric_weights = []
        preds = []
        ext_hits, ext_unedits = [], []
        for start in range(0, len(use), bs):
            sl = use[start : start + bs]
            xs = []
            ys = []
            for j in sl:
                x, y = test_subset[j]
                xs.append(x)
                ys.append(int(y))
            x = torch.stack(xs, dim=0).to(device)
            y = torch.tensor(ys, device=device, dtype=torch.long)
            z_c = model.E_c(x)
            xi = record_xi_obs(x)
            z_f_tgt = zf_builder(x, y)
            tgt_labels = tgt_label_builder(x, y)
            out = _eval_batch_condition(
                model, x, z_c, z_f_tgt, xi, steps, solver,
                ssim_mod, lpips_mod, clip_mod, club_mod,
                tgt_labels, y, task, external=external,
            )
            hits.append(out["hit"].cpu())
            unedits.append(out["unedit_rate"].cpu())
            recons.append(out["recon_rate"].cpu())
            d_tgts.append(out["d_target"].cpu())
            ssims.append(out["metrics"]["ssim"])
            lpipss.append(out["metrics"]["lpips"])
            clips.append(out["metrics"]["clip"])
            clubs.append(out["club"])
            r_ssims.append(out["recon_metrics"]["ssim"])
            r_lpipss.append(out["recon_metrics"]["lpips"])
            r_clips.append(out["recon_metrics"]["clip"])
            metric_weights.append(len(sl))
            preds.extend(out["y_pred"].cpu().tolist())
            if out["external"]:
                ext_hits.append(out["external"]["ext_hit"].cpu())
                ext_unedits.append(out["external"]["ext_unedit"].cpu())

        hit_rate = float(torch.cat(hits).mean().item()) if hits else 0.0
        unedit = float(torch.cat(unedits).mean().item()) if unedits else 0.0
        recon = float(torch.cat(recons).mean().item()) if recons else 0.0
        d_mean = float(torch.cat(d_tgts).mean().item()) if d_tgts else float("nan")
        dest = destination_histogram(preds, model_classes)

        def _wavg(vals):
            if not vals:
                return float("nan")
            w = metric_weights
            den = float(sum(w)) if w else 0.0
            if den <= 0:
                return float("nan")
            return float(sum(v * wi for v, wi in zip(vals, w)) / den)

        row = {
            "task": task,
            "source": source_name,
            "target": target_name,
            "n": len(use),
            "hit_rate_pct": format_percent(hit_rate),
            "unedit_target_or_orig_pct": format_percent(unedit),
            "recon_target_or_orig_pct": format_percent(recon),
            "ssim": _wavg(ssims),
            "lpips": _wavg(lpipss),
            "clip": _wavg(clips),
            "club": _wavg(clubs),
            "d_target": d_mean,
            "recon_ssim": _wavg(r_ssims),
            "recon_lpips": _wavg(r_lpipss),
            "recon_clip": _wavg(r_clips),
            "destination": dest,
        }
        if ext_hits:
            row["ext_hit_rate_pct"] = format_percent(float(torch.cat(ext_hits).mean().item()))
            row["ext_unedit_pct"] = format_percent(float(torch.cat(ext_unedits).mean().item()))
        metric_name = "orig-source rate" if task == "anonymization" else "target hit rate"
        print(
            f"  [{task}] {source_name} -> {target_name}: "
            f"{metric_name}={row['hit_rate_pct']:.2f}%  "
            f"unedit={row['unedit_target_or_orig_pct']:.2f}%  "
            f"recon={row['recon_target_or_orig_pct']:.2f}%  "
            f"SSIM={row['ssim']:.4f} LPIPS={row['lpips']:.4f} CLIP={row['clip']:.4f} "
            f"CLUB={row['club']:.4f} d_target={row['d_target']:.4f}  "
            f"dest={dest}",
            flush=True,
        )
        results.append(row)

    # 1. Injection: Real test images, training-split prototype of each synthetic source.
    print("\n=== Injection (Real test → synthetic train prototypes) ===", flush=True)
    for fi in syn:
        proto = prototypes[fi].to(device)

        def zf_builder(x, y, p=proto):
            return p.unsqueeze(0).expand(x.size(0), -1)

        def tgt_builder(x, y, lab=fi):
            return torch.full((x.size(0),), int(lab), device=x.device, dtype=torch.long)

        run_condition(
            "injection",
            model_classes[ridx],
            model_classes[fi],
            ridx,
            zf_builder,
            tgt_builder,
            f"injection {model_classes[fi]}",
        )

    # 2. Anonymization: synthetic test images → equal-weight synthetic centroid.
    print("\n=== Anonymization (synthetic test → four-source centroid, Real excluded) ===", flush=True)
    for fi in syn:

        def zf_builder(x, y, c=anon_c):
            return c.to(x.device).unsqueeze(0).expand(x.size(0), -1)

        def tgt_builder(x, y):
            return y  # unused for hit; original-source rate uses y

        run_condition(
            "anonymization",
            model_classes[fi],
            "synthetic_centroid",
            fi,
            zf_builder,
            tgt_builder,
            f"anonymization {model_classes[fi]}",
        )

    # 3. Tampering: counterfactual directions, test-split references (not prototypes).
    print("\n=== Tampering (source pairs; test-split references) ===", flush=True)
    for src_name, tgt_name in TABLE3_TAMPER_DIRECTIONS:
        si = class_index(model_classes, src_name)
        ti = class_index(model_classes, tgt_name)
        ref_idxs = list(by_class[ti])
        if not ref_idxs:
            print(f"Skipping {src_name}->{tgt_name}: no test references for {tgt_name}", flush=True)
            continue

        def zf_builder(x, y, refs=ref_idxs, tsub=test_subset):
            # Paired 1-to-1 with cycling over the test-split reference list, not a prototype.
            # Call sites process x in chunks; we bind a mutable offset via a closure list.
            return None  # replaced below

        # Build references on the fly with a running offset stored on the function.
        offset = {"k": 0}

        def zf_builder(x, y, refs=ref_idxs, tsub=test_subset, off=offset):
            zs = []
            for _ in range(x.size(0)):
                j = refs[off["k"] % len(refs)]
                off["k"] += 1
                xr, _yr = tsub[j]
                zs.append(xr)
            xref = torch.stack(zs, dim=0).to(x.device)
            return extract_zf(model, xref)

        def tgt_builder(x, y, lab=ti):
            return torch.full((x.size(0),), int(lab), device=x.device, dtype=torch.long)

        run_condition(
            "tampering",
            src_name,
            tgt_name,
            si,
            zf_builder,
            tgt_builder,
            f"tampering {src_name}->{tgt_name}",
        )

    os.makedirs(os.path.dirname(os.path.abspath(args.out_csv)) or ".", exist_ok=True)
    fieldnames = [
        "task",
        "source",
        "target",
        "n",
        "hit_rate_pct",
        "unedit_target_or_orig_pct",
        "recon_target_or_orig_pct",
        "ssim",
        "lpips",
        "clip",
        "club",
        "d_target",
        "recon_ssim",
        "recon_lpips",
        "recon_clip",
        "destination",
        "ext_hit_rate_pct",
        "ext_unedit_pct",
    ]
    with open(args.out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for row in results:
            written = dict(row)
            if "destination" in written:
                written["destination"] = json.dumps(written["destination"])
            w.writerow(written)
    print(f"Saved counterfactual metrics to {args.out_csv}", flush=True)

    out_json = args.out_json or os.path.splitext(args.out_csv)[0] + ".json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Saved JSON to {out_json}", flush=True)


if __name__ == "__main__":
    main()
