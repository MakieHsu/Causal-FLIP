"""Official two-stage training loop for the paper protocol.

Stage 1: freeze E_c; train E_f + D_fp + CLUB. Losses: L_cls, crop consistency
on z_f itself, and CLUB (fit q, then update E_f with q fixed).

Stage 2: freeze E_c, E_f, and D_fp. Train only the conditional flow-matching
generator. Losses: Eq. (9) velocity regression, pixel consistency vs the
input on intervened samples, and L_cls^tgt only for injection and tampering
(λ=1). Anonymization uses λ=0 and does not assign an alternative class.
"""

from __future__ import annotations

import contextlib
from typing import Dict, Optional, Sequence

import torch
import torch.nn.functional as F
from tqdm import tqdm

from utils.protocol import (
    anonymization_centroid,
    extract_zf,
    official_generate_train,
    record_xi_obs,
    synthetic_indices,
)


def _zero() -> float:
    return 0.0


def _item(v) -> float:
    if isinstance(v, torch.Tensor):
        return float(v.detach().item())
    return float(v or 0.0)


def set_stage_trainable(model, stage: int) -> None:
    """Freeze / unfreeze modules for the official two-stage protocol."""
    for p in model.E_c.parameters():
        p.requires_grad = False
    model.E_c.eval()

    if int(stage) == 1:
        for p in model.E_f.parameters():
            p.requires_grad = True
        for p in model.D_fp.parameters():
            p.requires_grad = True
        for p in model.club.parameters():
            p.requires_grad = True
        if hasattr(model, "G"):
            for p in model.G.parameters():
                p.requires_grad = False
        if hasattr(model, "D_img"):
            for p in model.D_img.parameters():
                p.requires_grad = False
        if getattr(model, "D_map", None) is not None:
            for p in model.D_map.parameters():
                p.requires_grad = False
        model.E_f.train()
        model.D_fp.train()
        model.club.train()
        if hasattr(model, "G"):
            model.G.eval()
    elif int(stage) == 2:
        for p in model.E_f.parameters():
            p.requires_grad = False
        for p in model.D_fp.parameters():
            p.requires_grad = False
        for p in model.club.parameters():
            p.requires_grad = False
        for p in model.G.parameters():
            p.requires_grad = True
        if hasattr(model, "D_img"):
            for p in model.D_img.parameters():
                p.requires_grad = False
        if getattr(model, "D_map", None) is not None:
            for p in model.D_map.parameters():
                p.requires_grad = False
        model.E_f.eval()
        model.D_fp.eval()
        model.club.eval()
        model.G.train()
    else:
        raise ValueError(f"Unknown training stage: {stage}")


def _random_crop(x: torch.Tensor) -> torch.Tensor:
    """Random crop with half side length (25% area), same geometry as the old SSL crop."""
    _b, _c, h, w = x.shape
    h_crop, w_crop = max(1, h // 2), max(1, w // 2)
    i = torch.randint(0, h - h_crop + 1, (1,), device=x.device).item()
    j = torch.randint(0, w - w_crop + 1, (1,), device=x.device).item()
    return x[:, :, i : i + h_crop, j : j + w_crop]


def train_one_epoch_stage1(
    loader,
    model,
    optimizer_Ef,
    optimizer_CLUB,
    device,
    loss_weights,
    max_steps: int | None = None,
    debug_log_every: int = 0,
):
    set_stage_trainable(model, 1)
    log = {
        "stage": 1,
        "loss_cls": 0.0,
        "loss_cls_raw": 0.0,
        "loss_crop": 0.0,
        "loss_club": 0.0,
        "loss_club_est": 0.0,
        "loss_G_total": 0.0,
        "acc": 0.0,
        # Keep keys expected by the existing logger / CSV writer.
        "loss_rec": 0.0,
        "loss_gan": 0.0,
        "loss_map": 0.0,
        "loss_ssl": 0.0,
        "loss_D": 0.0,
        "loss_D_real": 0.0,
        "loss_D_fake": 0.0,
        "loss_diffusion_eps": 0.0,
        "loss_cf_cls": 0.0,
        "cf_acc": 0.0,
    }
    steps = 0
    pbar = tqdm(loader, desc="Stage 1", leave=False)
    for x, y_m in pbar:
        x = x.to(device)
        y_m = y_m.to(device)

        with torch.no_grad():
            z_c_spatial = model.E_c(x)

        z_f = extract_zf(model, x)

        pred = model.D_fp(z_f)
        l_cls = F.cross_entropy(pred, y_m)
        loss_cls = float(loss_weights.get("cls", 1.0) or 0.0) * l_cls
        with torch.no_grad():
            acc = (pred.argmax(dim=1) == y_m).float().mean()

        # Crop consistency on the source representation z_f itself (not an SSL head).
        x_crop = _random_crop(x)
        z_f_crop = extract_zf(model, x_crop)
        # z_f_crop may have a different spatial path through E_f but the same dim.
        loss_crop_raw = 1.0 - F.cosine_similarity(z_f, z_f_crop, dim=-1).mean()
        loss_crop = float(loss_weights.get("crop", 1.0) or 0.0) * loss_crop_raw

        loss_club_bound = 0.0
        loss_club_est_val = 0.0
        if hasattr(model, "club") and float(loss_weights.get("club", 0.0) or 0.0) > 0.0:
            # 1) Fit q on this batch (z_c and z_f detached).
            loss_club_est = model.club.learning_loss(z_c_spatial.detach(), z_f.detach())
            loss_club_est_val = _item(loss_club_est)
            optimizer_CLUB.zero_grad()
            loss_club_est.backward()
            optimizer_CLUB.step()
            # 2) Update E_f with q fixed: bound uses detached z_c and live z_f.
            mi_bound = model.club(z_c_spatial.detach(), z_f)
            loss_club_bound = float(loss_weights["club"]) * mi_bound

        loss = loss_cls + loss_crop
        if isinstance(loss_club_bound, torch.Tensor):
            loss = loss + loss_club_bound

        if not torch.isfinite(loss):
            continue

        optimizer_Ef.zero_grad()
        loss.backward()
        grad_clip = float(loss_weights.get("grad_clip", 0.0) or 0.0)
        if grad_clip > 0:
            params = []
            for g in optimizer_Ef.param_groups:
                params.extend(g.get("params", []))
            torch.nn.utils.clip_grad_norm_(params, grad_clip)
        optimizer_Ef.step()

        log["loss_cls"] += _item(loss_cls)
        log["loss_cls_raw"] += _item(l_cls)
        log["loss_crop"] += _item(loss_crop)
        log["loss_club"] += _item(loss_club_bound)
        log["loss_club_est"] += loss_club_est_val
        log["loss_G_total"] += _item(loss)
        log["acc"] += _item(acc)
        steps += 1
        if steps % 20 == 0:
            pbar.set_postfix(
                {
                    "cls": f"{_item(l_cls):.3f}",
                    "crop": f"{_item(loss_crop):.3f}",
                    "club": f"{_item(loss_club_bound):.3f}",
                    "acc": f"{_item(acc)*100:.1f}%",
                }
            )
        if max_steps is not None and steps >= max_steps:
            break

    if steps == 0:
        return log
    for k, v in list(log.items()):
        if k != "stage" and isinstance(v, (int, float)):
            log[k] = v / steps
    log["x_min"] = 0.0
    log["x_max"] = 1.0
    log["rec_min"] = 0.0
    log["rec_max"] = 0.0
    return log


def _assign_interventions(
    y_m: torch.Tensor,
    z_f: torch.Tensor,
    prototypes: Dict[int, torch.Tensor],
    anon_centroid: torch.Tensor,
    real_idx: int,
    syn_indices: Sequence[int],
):
    """Build Table II conditions for a training batch.

    Real samples: injection toward a random synthetic *training* prototype.
    Synthetic samples: 50% anonymization (equal-weight synthetic centroid,
    no target class) and 50% tampering (fingerprint of a different-source
    image in the batch, not a class prototype).
    """
    device = y_m.device
    b = y_m.size(0)
    z_f_tgt = z_f.detach().clone()
    y_tgt = y_m.new_full((b,), -1)
    op = y_m.new_zeros((b,), dtype=torch.long)  # 0=none, 1=inj, 2=anon, 3=tamp
    lambda_cls = torch.zeros(b, device=device)

    proto_stack = None
    proto_labels = None
    if syn_indices:
        proto_list = []
        labels = []
        for i in syn_indices:
            if i in prototypes:
                proto_list.append(prototypes[i].to(device))
                labels.append(i)
        if proto_list:
            proto_stack = torch.stack(proto_list, dim=0)
            proto_labels = torch.tensor(labels, device=device, dtype=torch.long)

    is_real = y_m == int(real_idx)
    is_fake = ~is_real

    # Injection for real inputs.
    if bool(is_real.any()) and proto_stack is not None:
        n_real = int(is_real.sum())
        choice = torch.randint(0, proto_stack.size(0), (n_real,), device=device)
        z_f_tgt[is_real] = proto_stack[choice]
        y_tgt[is_real] = proto_labels[choice]
        op[is_real] = 1
        lambda_cls[is_real] = 1.0

    # Anonymization / tampering for synthetic inputs.
    if bool(is_fake.any()):
        fake_pos = is_fake.nonzero(as_tuple=False).flatten()
        # Split the fake indices in-batch: first half tampering, second half anonymization
        # after a random permutation so both ops are represented.
        perm = fake_pos[torch.randperm(fake_pos.numel(), device=device)]
        n_tamp = perm.numel() // 2
        tamp_idx = perm[:n_tamp]
        anon_idx = perm[n_tamp:]

        if tamp_idx.numel() > 0:
            # With no other synthetic source in this batch use the balanced
            # centroid (no target loss), never the real class or the same source.
            y_src = y_m
            for i in tamp_idx.tolist():
                candidates = ((y_src != y_src[i]) & is_fake).nonzero(as_tuple=False).flatten()
                if candidates.numel() == 0:
                    z_f_tgt[i] = anon_centroid.to(device)
                    op[i] = 2
                    continue
                ref = candidates[torch.randint(0, candidates.numel(), (1,), device=device)]
                z_f_tgt[i] = z_f[ref].detach()
                y_tgt[i] = y_src[ref]
                # Only count as tampering if the reference source actually differs.
                if int(y_tgt[i]) != int(y_src[i]):
                    op[i] = 3
                    lambda_cls[i] = 1.0

        if anon_idx.numel() > 0:
            z_f_tgt[anon_idx] = anon_centroid.to(device).unsqueeze(0).expand(anon_idx.numel(), -1)
            y_tgt[anon_idx] = -1  # no alternative class
            op[anon_idx] = 2
            lambda_cls[anon_idx] = 0.0  # λ = 0 for anonymization

    return z_f_tgt, y_tgt, lambda_cls, op


def train_one_epoch_stage2(
    loader,
    model,
    optimizer_G,
    device,
    loss_weights,
    prototypes: Dict[int, torch.Tensor],
    anon_centroid: torch.Tensor,
    real_idx: int,
    model_classes: Sequence[str],
    cf_sample_steps: int = 4,
    solver: str = "euler",
    max_steps: int | None = None,
    debug_log_every: int = 0,
    micro_batch: int | None = None,
    amp: str | None = "bf16",
):
    set_stage_trainable(model, 2)
    syn = synthetic_indices(model_classes)
    # Keep prototype tensors on the training device.
    prototypes = {int(k): v.to(device) for k, v in prototypes.items()}
    anon_centroid = anon_centroid.to(device)

    log = {
        "stage": 2,
        "loss_diffusion_eps": 0.0,
        "loss_diffusion_eps_raw": 0.0,
        "loss_pix": 0.0,
        "loss_cf_pix": 0.0,
        "loss_cf_cls": 0.0,
        "loss_cf_cls_raw": 0.0,
        "cf_acc": 0.0,
        "loss_G_total": 0.0,
        "n_inj": 0.0,
        "n_anon": 0.0,
        "n_tamp": 0.0,
        "acc": 0.0,
        "loss_cls": 0.0,
        "loss_cls_raw": 0.0,
        "loss_rec": 0.0,
        "loss_gan": 0.0,
        "loss_map": 0.0,
        "loss_ssl": 0.0,
        "loss_club": 0.0,
        "loss_D": 0.0,
        "loss_D_real": 0.0,
        "loss_D_fake": 0.0,
        "loss_crop": 0.0,
    }
    if device.type == "cuda":
        torch.cuda.empty_cache()

    amp_name = (amp or "off").strip().lower()
    amp_dtype = {
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "fp16": torch.float16,
        "float16": torch.float16,
    }.get(amp_name)
    autocast = (
        torch.autocast(device_type="cuda", dtype=amp_dtype)
        if (amp_dtype is not None and device.type == "cuda")
        else contextlib.nullcontext()
    )

    steps = 0
    pbar = tqdm(loader, desc="Stage 2", leave=False)
    last_fm_raw = last_pix_raw = last_cf_raw = last_cf_acc = 0.0
    for x, y_m in pbar:
        x = x.to(device, non_blocking=True)
        y_m = y_m.to(device, non_blocking=True)
        b = x.size(0)
        mb = int(micro_batch) if micro_batch else b
        mb = max(1, min(mb, b))

        with torch.no_grad():
            z_c = model.E_c(x)
            z_f = extract_zf(model, x)

        # Table II interventions are assigned on the full batch so tampering
        # can still pick an in-batch reference; generation is then chunked.
        z_f_tgt, y_tgt, lambda_cls, op = _assign_interventions(
            y_m, z_f, prototypes, anon_centroid, real_idx, syn
        )
        xi_obs = record_xi_obs(x)

        optimizer_G.zero_grad(set_to_none=True)
        acc = {
            "loss_fm": 0.0,
            "loss_fm_raw": 0.0,
            "loss_pix": 0.0,
            "loss_cf_cls": 0.0,
            "loss_cf_cls_raw": 0.0,
            "loss": 0.0,
        }
        cf_acc_num = 0.0
        cf_acc_den = 0.0
        used = 0

        for start in range(0, b, mb):
            sl = slice(start, min(start + mb, b))
            chunk_b = sl.stop - sl.start
            scale = chunk_b / float(b)
            with autocast:
                # Eq. (9): identity / matching-sample flow-matching velocity regression.
                rec, loss_fm_raw = model.G.reconstruct_train(x[sl], z_c[sl], z_f[sl])
                loss_fm = float(loss_weights.get("diffusion_eps", 1.0) or 0.0) * loss_fm_raw
                x_cf = official_generate_train(
                    model,
                    z_c[sl],
                    z_f_tgt[sl],
                    xi_obs[sl],
                    steps=int(cf_sample_steps),
                    solver=solver,
                )
                loss_pix_raw = F.l1_loss(x_cf, x[sl])
                loss_pix = float(loss_weights.get("cf_pix", loss_weights.get("pix", 1.0)) or 0.0) * loss_pix_raw
                loss_cf_cls = x_cf.new_zeros(())
                loss_cf_cls_raw = x_cf.new_zeros(())
                cls_mask = lambda_cls[sl] > 0
                if bool(cls_mask.any()):
                    z_f_cf = extract_zf(model, x_cf[cls_mask])
                    logits_cf = model.D_fp(z_f_cf)
                    y_use = y_tgt[sl][cls_mask]
                    loss_cf_cls_raw = F.cross_entropy(logits_cf, y_use)
                    loss_cf_cls = float(loss_weights.get("cf_cls", 1.0) or 0.0) * loss_cf_cls_raw
                    with torch.no_grad():
                        hit = (logits_cf.argmax(dim=1) == y_use).float().sum()
                        cf_acc_num += float(hit.item())
                        cf_acc_den += float(y_use.numel())
                loss = loss_fm + loss_pix + loss_cf_cls
            if not torch.isfinite(loss):
                continue
            (loss * scale).backward()
            used += chunk_b
            acc["loss_fm"] += _item(loss_fm) * chunk_b
            acc["loss_fm_raw"] += _item(loss_fm_raw) * chunk_b
            acc["loss_pix"] += _item(loss_pix) * chunk_b
            acc["loss_cf_cls"] += _item(loss_cf_cls) * chunk_b
            acc["loss_cf_cls_raw"] += _item(loss_cf_cls_raw) * chunk_b
            acc["loss"] += _item(loss) * chunk_b
            last_fm_raw = _item(loss_fm_raw)
            last_pix_raw = _item(loss_pix_raw)
            last_cf_raw = _item(loss_cf_cls_raw)

        if used == 0:
            continue

        grad_clip = float(loss_weights.get("grad_clip", 0.0) or 0.0)
        if grad_clip > 0:
            params = []
            for g in optimizer_G.param_groups:
                params.extend(g.get("params", []))
            torch.nn.utils.clip_grad_norm_(params, grad_clip)
        optimizer_G.step()

        inv = 1.0 / float(used)
        loss_fm = acc["loss_fm"] * inv
        loss_fm_raw = acc["loss_fm_raw"] * inv
        loss_pix = acc["loss_pix"] * inv
        loss_cf_cls = acc["loss_cf_cls"] * inv
        loss_cf_cls_raw = acc["loss_cf_cls_raw"] * inv
        loss = acc["loss"] * inv
        cf_acc = (cf_acc_num / cf_acc_den) if cf_acc_den else 0.0
        last_cf_acc = cf_acc

        log["loss_diffusion_eps"] += loss_fm
        log["loss_diffusion_eps_raw"] += loss_fm_raw
        log["loss_pix"] += loss_pix
        log["loss_cf_pix"] += loss_pix
        log["loss_cf_cls"] += loss_cf_cls
        log["loss_cf_cls_raw"] += loss_cf_cls_raw
        log["cf_acc"] += cf_acc
        log["loss_G_total"] += loss
        log["n_inj"] += float((op == 1).sum().item())
        log["n_anon"] += float((op == 2).sum().item())
        log["n_tamp"] += float((op == 3).sum().item())
        steps += 1
        if steps % 20 == 0:
            pbar.set_postfix(
                {
                    "fm": f"{last_fm_raw:.3f}",
                    "pix": f"{last_pix_raw:.3f}",
                    "cf_cls": f"{last_cf_raw:.3f}",
                    "cf_acc": f"{last_cf_acc*100:.1f}%",
                }
            )
        if max_steps is not None and steps >= max_steps:
            break

    if steps == 0:
        return log
    # n_inj / n_anon / n_tamp are counts per epoch; convert to per-step means
    # so logs stay on a comparable scale.
    for k, v in list(log.items()):
        if k != "stage" and isinstance(v, (int, float)):
            log[k] = v / steps
    log["x_min"] = 0.0
    log["x_max"] = 1.0
    log["rec_min"] = 0.0
    log["rec_max"] = 0.0
    return log
