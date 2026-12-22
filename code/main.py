import argparse
import os
import shutil

import torch
import torch.optim as optim
from torch.utils.data import DataLoader

from utils.dataset import GenImageDataset
from utils.logger import ExperimentLogger
from utils.config_utils import load_config
from models.networks import StructuralDisentangleModel
from train_engine import train_one_epoch
from train_protocol import set_stage_trainable, train_one_epoch_stage1, train_one_epoch_stage2
from evaluate_fdr import _intra_fd, _inter_fd
from utils.protocol import (
    anonymization_centroid,
    build_model_from_config,
    compute_class_prototypes,
    default_solver,
    generator_cfg_from_config,
    load_checkpoint_state,
    real_index,
    resolve_model_classes,
    load_split,
    save_split,
    set_seed,
    stratified_split,
    subset_from_paths,
    split_paths,
    validate_stage_epochs,
)


def _is_paper_protocol(cfg: dict) -> bool:
    train = cfg.get("train", {})
    if "stage1_epochs" in train or "stage2_epochs" in train:
        return True
    name = str(cfg.get("experiment", {}).get("name", "")).lower()
    return name in {"paper_protocol", "tdsc", "official"}


class SeedLogger(ExperimentLogger):
    """Logger that writes directly into a seed-specific directory (no extra timestamp)."""

    def __init__(self, save_dir, config_name="paper_protocol"):
        import csv
        import datetime
        import logging
        from utils.logger import _TqdmHandler

        self.run_id = os.path.basename(os.path.abspath(save_dir))
        self.save_dir = save_dir
        os.makedirs(self.save_dir, exist_ok=True)
        os.makedirs(os.path.join(self.save_dir, "checkpoints"), exist_ok=True)

        self.log_file = os.path.join(self.save_dir, "train.log")
        self.logger = logging.getLogger(f"{self.run_id}_{id(self)}")
        self.logger.setLevel(logging.INFO)
        self.logger.propagate = False
        self.logger.handlers.clear()

        fh = logging.FileHandler(self.log_file)
        fh.setFormatter(logging.Formatter("%(asctime)s - %(message)s"))
        self.logger.addHandler(fh)

        ch = _TqdmHandler()
        ch.setFormatter(logging.Formatter("%(message)s"))
        self.logger.addHandler(ch)

        self.csv_file = os.path.join(self.save_dir, "metrics.csv")
        self.csv_headers = []
        self.csv_file_handle = None
        self.csv_writer = None

        self.info(f"Experiment started: {self.run_id}")
        self.info(f"Saving results to: {self.save_dir}")


def _make_loader(dataset, cfg, shuffle, sampler=None):
    return DataLoader(
        dataset,
        batch_size=cfg["data"]["batch_size"],
        shuffle=shuffle if sampler is None else False,
        sampler=sampler,
        num_workers=cfg["data"].get("num_workers", 4),
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )


def main():
    parser = argparse.ArgumentParser(description="CausalFingerprint training")
    parser.add_argument("--config", type=str, default="configs/paper_protocol.yaml", help="Path to config file")
    parser.add_argument("--seed", type=int, default=None, help="Override experiment.seed")
    parser.add_argument("--data_root", type=str, default=None, help="Override data.root")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume from")
    parser.add_argument("--resume_epoch", type=int, default=None, help="Override start epoch when resuming model-only checkpoints")
    parser.add_argument("--resume_ef_only", action="store_true", help="Only load E_f.* from checkpoint")
    parser.add_argument("--max_steps", type=int, default=None, help="Limit max steps per epoch for debugging")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.seed is not None:
        cfg.setdefault("experiment", {})["seed"] = int(args.seed)
    if args.data_root is not None:
        cfg.setdefault("data", {})["root"] = args.data_root

    seed = int(cfg["experiment"].get("seed", 0))
    set_seed(seed)

    paper = _is_paper_protocol(cfg)
    config_name = os.path.splitext(os.path.basename(args.config))[0]
    base_save_dir = cfg["experiment"].get("save_dir", "results")
    if paper:
        save_root = os.path.join(base_save_dir, f"seed_{seed}")
        logger = SeedLogger(save_root, config_name)
    else:
        logger = ExperimentLogger(base_save_dir, config_name)

    logger.info(f"Loaded config from {args.config}")
    logger.info(f"Experiment Run ID: {logger.run_id}")
    logger.info(f"Protocol: {'paper (two-stage)' if paper else 'legacy joint training'}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    data_root = cfg["data"]["root"]
    logger.info(f"Loading data from {data_root}...")
    if not os.path.exists(data_root):
        raise FileNotFoundError(f"Data root {data_root} not found.")

    model_classes = resolve_model_classes(cfg, data_root)
    logger.info(f"Detected classes: {model_classes}")
    ridx = real_index(model_classes)
    logger.info(f"Real class index: {ridx} ({model_classes[ridx]})")

    official_filter = bool(cfg.get("data", {}).get("official_real_filter", paper))
    dataset = GenImageDataset(
        root=data_root,
        models=model_classes,
        size=cfg["data"]["image_size"],
        return_content_label=False,
        sort_files=True,
        official_real_filter=official_filter,
    )
    dropped = getattr(dataset, "dropped_real_extras", {})
    if dropped:
        logger.info(f"Official real-file filter dropped extras: {dropped}")
    logger.info(f"Dataset size after filtering: {len(dataset)}")

    if paper:
        train_ratio = float(cfg.get("data", {}).get("train_ratio", 0.8))
        split_shuffle = bool(cfg.get("data", {}).get("split_shuffle", True))
        split_path = os.path.join(logger.get_save_dir(), "split.json")
        if os.path.isfile(split_path):
            split = load_split(split_path)
            logger.info(f"Reusing persisted split from {split_path}")
        else:
            split = stratified_split(
                dataset.samples,
                data_root,
                model_classes,
                seed=seed,
                train_ratio=train_ratio,
                shuffle=split_shuffle,
            )
            save_split(split, split_path)
            logger.info(f"Persisted source-stratified 80/20 split to {split_path}")
        logger.info(f"Split counts: {split['counts']}")
        train_dataset = subset_from_paths(dataset, split_paths(split, "train", data_root))
        val_dataset = subset_from_paths(dataset, split_paths(split, "test", data_root))
    else:
        total_size = len(dataset)
        train_size = int(0.8 * total_size)
        val_size = total_size - train_size
        train_dataset, val_dataset = torch.utils.data.random_split(
            dataset,
            [train_size, val_size],
            generator=torch.Generator().manual_seed(seed),
        )

    logger.info(f"Total images: {len(dataset)}. Split into Train: {len(train_dataset)}, Val: {len(val_dataset)}")

    use_weighted_sampler = cfg["data"].get("use_weighted_sampler", not paper)
    sampler = None
    shuffle = True
    if use_weighted_sampler:
        train_targets = []
        logger.info("Calculating class weights for balanced sampling...")
        if hasattr(train_dataset, "indices"):
            for idx in train_dataset.indices:
                _, target = dataset.samples[idx]
                train_targets.append(target)
        else:
            train_targets = [y for _, y in train_dataset]
        class_counts = {}
        for t in train_targets:
            class_counts[t] = class_counts.get(t, 0) + 1
        logger.info(f"Train Class Counts: {class_counts}")
        class_weights = {cls: (1.0 / count) if count > 0 else 0.0 for cls, count in class_counts.items()}
        sample_weights = [class_weights[t] for t in train_targets]
        sampler = torch.utils.data.WeightedRandomSampler(
            weights=torch.DoubleTensor(sample_weights),
            num_samples=len(sample_weights),
            replacement=True,
        )
        shuffle = False
        logger.info("WeightedRandomSampler initialized.")
    else:
        logger.info("WeightedRandomSampler disabled.")

    train_loader = _make_loader(train_dataset, cfg, shuffle=shuffle, sampler=sampler)
    val_loader = _make_loader(val_dataset, cfg, shuffle=False)

    logger.info("Initializing Structural Disentanglement Model...")
    if paper:
        model = build_model_from_config(cfg, num_classes=len(model_classes), device=device)
        logger.info(
            f"Wired flow config into the model: {generator_cfg_from_config(cfg)} | "
            f"E_c ImageNet normalize={cfg.get('model', {}).get('normalize_content', True)}"
        )
    else:
        model = StructuralDisentangleModel(
            num_classes=len(model_classes),
            use_map_decoder=cfg["model"]["use_map_decoder"],
            use_spatial_pyramid=cfg["model"].get("use_spatial_pyramid", True),
            use_freq=cfg["model"].get("use_freq", True),
            use_ssl=cfg["model"].get("use_ssl", False),
            generator_type=cfg["model"].get("generator_type", "adain"),
            diffusion_cfg=cfg.get("flow", cfg.get("diffusion", None)),
        ).to(device)

    if paper:
        _train_paper(
            cfg=cfg,
            args=args,
            logger=logger,
            model=model,
            train_loader=train_loader,
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            dataset=dataset,
            model_classes=model_classes,
            real_idx=ridx,
            device=device,
            seed=seed,
        )
    else:
        _train_legacy(
            cfg=cfg,
            args=args,
            logger=logger,
            model=model,
            train_loader=train_loader,
            val_dataset=val_dataset,
            dataset=dataset,
            model_classes=model_classes,
            real_idx=ridx,
            device=device,
        )


def _save_ckpt(path, epoch, stage, model, optimizer_G=None, optimizer_D=None, extra=None):
    payload = {
        "epoch": int(epoch),
        "stage": stage,
        "model": model.state_dict(),
        "optimizer_G": None if optimizer_G is None else optimizer_G.state_dict(),
        "optimizer_D": None if optimizer_D is None else optimizer_D.state_dict(),
    }
    if extra:
        payload.update(extra)
    torch.save(payload, path)


def _train_paper(
    cfg,
    args,
    logger,
    model,
    train_loader,
    train_dataset,
    val_dataset,
    dataset,
    model_classes,
    real_idx,
    device,
    seed,
):
    epochs, stage1_epochs, stage2_epochs = validate_stage_epochs(cfg)
    lr = cfg["train"]["lr"]
    loss_weights = dict(cfg["loss_weights"])
    if "grad_clip" in cfg["train"]:
        loss_weights["grad_clip"] = cfg["train"]["grad_clip"]
    save_dir = logger.get_checkpoint_dir()
    save_every = cfg["train"].get("save_every", 5)
    cf_sample_steps = int(cfg["train"].get("cf_sample_steps", 4) or 4)
    stage2_micro_batch = cfg["train"].get("stage2_micro_batch", 8)
    stage2_micro_batch = int(stage2_micro_batch) if stage2_micro_batch else None
    stage2_amp = cfg["train"].get("stage2_amp", "bf16")
    solver = default_solver(cfg)

    optimizer_Ef = optim.Adam(
        list(model.E_f.parameters()) + list(model.D_fp.parameters()), lr=lr
    )
    optimizer_CLUB = optim.Adam(model.club.parameters(), lr=cfg["train"].get("club_lr", lr))
    optimizer_G = optim.Adam(model.G.parameters(), lr=lr)

    resume_path = args.resume or cfg.get("train", {}).get("resume_from", None)
    start_epoch = 0
    loaded_stage = 0
    if resume_path:
        logger.info(f"Resuming from checkpoint: {resume_path}")
        ckpt, state = load_checkpoint_state(resume_path, map_location="cpu")
        model.load_state_dict(state, strict=False)
        if isinstance(ckpt, dict):
            start_epoch = int(ckpt.get("epoch", 0))
            loaded_stage = int(ckpt.get("stage", 0) or 0)
            if ckpt.get("optimizer_G") is not None:
                # May belong to either stage; try both, ignore mismatch.
                try:
                    if start_epoch >= stage1_epochs:
                        optimizer_G.load_state_dict(ckpt["optimizer_G"])
                    else:
                        optimizer_Ef.load_state_dict(ckpt["optimizer_G"])
                except Exception as exc:
                    logger.info(f"Could not restore optimizer state ({exc}); continuing with fresh optimizers.")
            if ckpt.get("optimizer_CLUB") is not None:
                try:
                    optimizer_CLUB.load_state_dict(ckpt["optimizer_CLUB"])
                except Exception:
                    pass
        if args.resume_epoch is not None:
            start_epoch = int(args.resume_epoch)
        logger.info(f"Loaded checkpoint (epoch={start_epoch}, stage={loaded_stage})")

    extra_base = {
        "model_classes": list(model_classes),
        "real_idx": int(real_idx),
        "seed": int(seed),
        "split_file": os.path.join(logger.get_save_dir(), "split.json"),
    }

    logger.info(
        f"Starting official two-stage training: {epochs} epochs "
        f"(stage 1: {stage1_epochs}, stage 2: {stage2_epochs}), lr={lr}, batch={cfg['data']['batch_size']}"
    )
    if start_epoch >= epochs:
        logger.info(f"Checkpoint epoch ({start_epoch}) >= target epochs ({epochs}). Nothing to do.")
        logger.close()
        return

    prototypes = None
    anon_c = None

    def maybe_save(epoch, stage, opt, name=None):
        if name is None:
            if save_every is None or save_every <= 0 or (epoch % save_every != 0):
                return
            name = f"model_ep{epoch}.pth"
        path = os.path.join(save_dir, name)
        extra = dict(extra_base)
        extra["optimizer_CLUB"] = optimizer_CLUB.state_dict()
        if prototypes is not None:
            extra["prototypes"] = {int(k): v.detach().cpu() for k, v in prototypes.items()}
            extra["anon_centroid"] = anon_c.detach().cpu() if anon_c is not None else None
        _save_ckpt(path, epoch, stage, model, optimizer_G=opt, extra=extra)
        logger.info(f"Saved checkpoint: {path}")

    # ---------------- Stage 1 ----------------
    if start_epoch < stage1_epochs:
        logger.info(
            f"=== STAGE 1 active: freeze E_c; train E_f + D_fp + CLUB "
            f"(epochs 1–{stage1_epochs} of {epochs}) ==="
        )
        set_stage_trainable(model, 1)
        for epoch in range(start_epoch, stage1_epochs):
            logger.info(f"Epoch [{epoch+1}/{epochs}] — stage=1")
            log = train_one_epoch_stage1(
                loader=train_loader,
                model=model,
                optimizer_Ef=optimizer_Ef,
                optimizer_CLUB=optimizer_CLUB,
                device=device,
                loss_weights=loss_weights,
                max_steps=args.max_steps,
            )
            log["stage"] = 1
            logger.info(
                f"Epoch [{epoch+1}/{epochs}] stage=1 "
                f"total: {log.get('loss_G_total', 0.0):.4f} | "
                f"Cls: {log.get('loss_cls', 0.0):.4f} (raw {log.get('loss_cls_raw', 0.0):.4f}) | "
                f"Crop: {log.get('loss_crop', 0.0):.4f} | "
                f"CLUB: {log.get('loss_club', 0.0):.4f} (est {log.get('loss_club_est', 0.0):.4f}) | "
                f"Acc: {log.get('acc', 0.0)*100:.2f}%"
            )
            logger.log_metrics(epoch + 1, log)
            maybe_save(epoch + 1, stage=1, opt=optimizer_Ef)

        stage1_path = os.path.join(save_dir, "model_stage1.pth")
        _save_ckpt(
            stage1_path,
            stage1_epochs,
            1,
            model,
            optimizer_G=optimizer_Ef,
            extra={**extra_base, "optimizer_CLUB": optimizer_CLUB.state_dict()},
        )
        logger.info(f"Stage 1 complete. Saved {stage1_path}")
        start_epoch = stage1_epochs

    # ---------------- Stage 2 ----------------
    if start_epoch < epochs and stage2_epochs > 0:
        logger.info(
            f"=== STAGE 2 active: freeze E_c, E_f, D_fp; train flow-matching generator only "
            f"(epochs {stage1_epochs+1}–{epochs} of {epochs}) ==="
        )
        set_stage_trainable(model, 2)
        logger.info("Computing training-split class prototypes (no test images)...")
        prototypes = compute_class_prototypes(
            model,
            train_dataset,
            device,
            num_classes=len(model_classes),
            batch_size=cfg["data"]["batch_size"],
            num_workers=0,
        )
        for i, name in enumerate(model_classes):
            if i in prototypes:
                logger.info(f"  prototype[{i}] {name}: dim={tuple(prototypes[i].shape)}")
            else:
                logger.info(f"  prototype[{i}] {name}: MISSING")
        anon_c = anonymization_centroid(prototypes, model_classes)
        logger.info(
            "Anonymization centroid = equal-weight mean of "
            f"{[model_classes[i] for i in prototypes if i != real_idx and i in prototypes]} "
            "(Real excluded)."
        )
        proto_path = os.path.join(logger.get_save_dir(), "prototypes.pt")
        torch.save(
            {
                "prototypes": {int(k): v.detach().cpu() for k, v in prototypes.items()},
                "anon_centroid": anon_c.detach().cpu(),
                "model_classes": list(model_classes),
                "real_idx": int(real_idx),
            },
            proto_path,
        )
        logger.info(f"Saved prototypes to {proto_path}")
        logger.info(
            f"Stage-2 memory settings: micro_batch={stage2_micro_batch or 'full'}, "
            f"amp={stage2_amp or 'off'} (effective batch stays {cfg['data']['batch_size']}; "
            f"eval remains 20-step Euler)"
        )
        if device.type == "cuda":
            torch.cuda.empty_cache()

        for epoch in range(start_epoch, epochs):
            logger.info(f"Epoch [{epoch+1}/{epochs}] — stage=2")
            log = train_one_epoch_stage2(
                loader=train_loader,
                model=model,
                optimizer_G=optimizer_G,
                device=device,
                loss_weights=loss_weights,
                prototypes=prototypes,
                anon_centroid=anon_c,
                real_idx=int(real_idx),
                model_classes=model_classes,
                cf_sample_steps=cf_sample_steps,
                solver=solver,
                max_steps=args.max_steps,
                micro_batch=stage2_micro_batch,
                amp=stage2_amp,
            )
            log["stage"] = 2
            logger.info(
                f"Epoch [{epoch+1}/{epochs}] stage=2 "
                f"total: {log.get('loss_G_total', 0.0):.4f} | "
                f"FM: {log.get('loss_diffusion_eps', 0.0):.4f} (raw {log.get('loss_diffusion_eps_raw', 0.0):.4f}) | "
                f"Pix: {log.get('loss_cf_pix', 0.0):.4f} | "
                f"TgtCls: {log.get('loss_cf_cls', 0.0):.4f} (raw {log.get('loss_cf_cls_raw', 0.0):.4f}) | "
                f"cf_acc: {log.get('cf_acc', 0.0)*100:.2f}% | "
                f"ops/step inj={log.get('n_inj', 0.0):.1f} anon={log.get('n_anon', 0.0):.1f} tamp={log.get('n_tamp', 0.0):.1f}"
            )
            logger.log_metrics(epoch + 1, log)
            maybe_save(epoch + 1, stage=2, opt=optimizer_G)

        extra = {
            **extra_base,
            "prototypes": {int(k): v.detach().cpu() for k, v in prototypes.items()},
            "anon_centroid": anon_c.detach().cpu(),
        }
        stage2_path = os.path.join(save_dir, "model_stage2.pth")
        final_path = os.path.join(save_dir, "model_final.pth")
        _save_ckpt(stage2_path, epochs, 2, model, optimizer_G=optimizer_G, extra=extra)
        _save_ckpt(final_path, epochs, 2, model, optimizer_G=optimizer_G, extra=extra)
        logger.info(f"Stage 2 complete. Saved {stage2_path} and {final_path}")
    else:
        final_path = os.path.join(save_dir, "model_final.pth")
        _save_ckpt(final_path, epochs, 1, model, optimizer_G=optimizer_Ef, extra=extra_base)
        logger.info(f"Training Finished (stage 1 only). Model saved to {final_path}")

    logger.info("Training Finished.")
    logger.close()


def _train_legacy(
    cfg,
    args,
    logger,
    model,
    train_loader,
    val_dataset,
    dataset,
    model_classes,
    real_idx,
    device,
):
    """Unmodified joint-training path, kept for configs/flow_club.yaml."""
    params_G = list(model.E_f.parameters()) + list(model.G.parameters()) + list(model.D_fp.parameters())
    if cfg["model"]["use_map_decoder"]:
        params_G += list(model.D_map.parameters())

    optimizer_G = optim.Adam(params_G, lr=cfg["train"]["lr"])
    d_lr = cfg["train"].get("d_lr", cfg["train"]["lr"])
    optimizer_D = optim.Adam(model.D_img.parameters(), lr=d_lr)
    club_lr = cfg["train"].get("club_lr", cfg["train"]["lr"])
    optimizer_CLUB = optim.Adam(model.club.parameters(), lr=club_lr)

    resume_path = args.resume or cfg.get("train", {}).get("resume_from", None)
    resume_ef_only = bool(args.resume_ef_only or cfg.get("train", {}).get("resume_ef_only", False))
    resume_epoch_override = args.resume_epoch
    if resume_epoch_override is None:
        resume_epoch_override = cfg.get("train", {}).get("resume_epoch", None)
    start_epoch = 0
    if resume_path:
        logger.info(f"Resuming from checkpoint: {resume_path}")
        ckpt, state = load_checkpoint_state(resume_path, map_location="cpu")
        if resume_ef_only:
            ef_state = {k: v for k, v in state.items() if k.startswith("E_f.")}
            model.load_state_dict(ef_state, strict=False)
            start_epoch = 0
            logger.info("Loaded E_f.* only from checkpoint (optimizer states not restored)")
        else:
            model.load_state_dict(state, strict=True)
            if isinstance(ckpt, dict) and "model" in ckpt:
                start_epoch = int(ckpt.get("epoch", 0))
                if ckpt.get("optimizer_G") is not None:
                    optimizer_G.load_state_dict(ckpt["optimizer_G"])
                if ckpt.get("optimizer_D") is not None:
                    optimizer_D.load_state_dict(ckpt["optimizer_D"])
                logger.info(f"Loaded checkpoint dict (epoch={start_epoch})")
            else:
                start_epoch = int(resume_epoch_override or 0)
                logger.info("Loaded model-only checkpoint (optimizer states not restored)")

    save_dir = logger.get_checkpoint_dir()
    epochs = cfg["train"]["epochs"]
    save_every = cfg["train"].get("save_every", 5)
    loss_weights = cfg["loss_weights"]
    cf_cfg = cfg.get("cf_train", {})
    debug_log_every = int(cfg.get("train", {}).get("debug_log_every", 0) or 0)
    fdr_every = int(cfg.get("train", {}).get("fdr_every", 0) or 0)
    fdr_max_per_class = int(cfg.get("train", {}).get("fdr_max_per_class", 200) or 200)
    fdr_repeats = int(cfg.get("train", {}).get("fdr_repeats", 1) or 1)
    fdr_eps = float(cfg.get("train", {}).get("fdr_eps", 1e-6) or 1e-6)
    fdr_seed = int(cfg.get("train", {}).get("fdr_seed", cfg["experiment"]["seed"]) or cfg["experiment"]["seed"])
    if "grad_clip" in cfg["train"]:
        loss_weights["grad_clip"] = cfg["train"]["grad_clip"]

    @torch.no_grad()
    def compute_fdr_on_split():
        indices_by_class = {i: [] for i in range(len(model_classes))}
        for ds_idx in val_dataset.indices:
            _, y = dataset.samples[int(ds_idx)]
            indices_by_class[int(y)].append(int(ds_idx))
        rng = torch.Generator().manual_seed(int(fdr_seed))
        selected = []
        for c, idxs in indices_by_class.items():
            if not idxs:
                continue
            if fdr_max_per_class > 0 and len(idxs) > fdr_max_per_class:
                perm = torch.randperm(len(idxs), generator=rng).tolist()
                picked = [idxs[i] for i in perm[:fdr_max_per_class]]
            else:
                picked = idxs
            selected.extend(picked)
        subset = torch.utils.data.Subset(dataset, selected)
        loader = DataLoader(subset, batch_size=128, shuffle=False, num_workers=0)
        feats_by_class = {}
        for x, y in loader:
            x = x.to(device)
            z_f = model.E_f(x)
            if isinstance(z_f, tuple):
                z_f = z_f[0]
            z_f = z_f.detach().cpu()
            y = y.detach().cpu()
            for i in range(z_f.size(0)):
                yi = int(y[i])
                feats_by_class.setdefault(yi, []).append(z_f[i])
        feats_by_class = {c: torch.stack(v, dim=0) for c, v in feats_by_class.items() if len(v) > 0}
        fd_intra = _intra_fd(feats_by_class, seed=int(fdr_seed), repeats=max(1, int(fdr_repeats)), eps=float(fdr_eps))
        fd_inter = _inter_fd(feats_by_class, eps=float(fdr_eps))
        fdr = (fd_inter / fd_intra) if fd_intra > 0 else 0.0
        return fd_intra, fd_inter, fdr

    logger.info(f"Starting training for {epochs} epochs...")
    if start_epoch >= epochs:
        logger.info(f"Checkpoint epoch ({start_epoch}) >= target epochs ({epochs}). Nothing to do.")
        logger.close()
        return

    for epoch in range(start_epoch, epochs):
        log = train_one_epoch(
            loader=train_loader,
            model=model,
            optimizer_G=optimizer_G,
            optimizer_D=optimizer_D,
            optimizer_CLUB=optimizer_CLUB,
            device=device,
            loss_weights=loss_weights,
            cf_cfg=cf_cfg,
            real_idx=int(real_idx),
            debug_log_every=debug_log_every,
            max_steps=args.max_steps,
        )
        log.setdefault("fd_intra", None)
        log.setdefault("fd_inter", None)
        log.setdefault("fdr", None)
        if fdr_every > 0 and ((epoch + 1) % fdr_every == 0):
            model.eval()
            fd_intra, fd_inter, fdr = compute_fdr_on_split()
            model.train()
            log["fd_intra"] = fd_intra
            log["fd_inter"] = fd_inter
            log["fdr"] = fdr

        logger.info(
            f"Epoch [{epoch+1}/{epochs}] "
            f"G_total: {log.get('loss_G_total', 0.0):.4f} | "
            f"Rec: {log.get('loss_rec', 0.0):.4f} (L1 {log.get('loss_l1', 0.0):.4f}, Per {log.get('loss_perceptual', 0.0):.4f}, 1-SSIM {log.get('loss_ssim', 0.0):.4f}) | "
            f"SSIM: {log.get('ssim', 0.0):.4f} | "
            f"GAN: {log.get('loss_gan', 0.0):.4f} | "
            f"Cls: {log.get('loss_cls', 0.0):.4f} (raw {log.get('loss_cls_raw', 0.0):.4f}) | "
            f"Map: {log.get('loss_map', 0.0):.4f} | "
            f"SSL: {log.get('loss_ssl', 0.0):.4f} | "
            f"Eps: {log.get('loss_diffusion_eps', 0.0):.4f} (raw {log.get('loss_diffusion_eps_raw', 0.0):.4f}) | "
            f"Acc: {log.get('acc', 0.0)*100:.2f}%"
        )
        logger.log_metrics(epoch + 1, log)
        if save_every is not None and save_every > 0 and (epoch + 1) % save_every == 0:
            path = os.path.join(save_dir, f"model_ep{epoch+1}.pth")
            torch.save(
                {
                    "epoch": epoch + 1,
                    "model": model.state_dict(),
                    "optimizer_G": optimizer_G.state_dict(),
                    "optimizer_D": optimizer_D.state_dict(),
                },
                path,
            )
            logger.info(f"Saved checkpoint: {path}")

    final_path = os.path.join(save_dir, "model_final.pth")
    torch.save(
        {
            "epoch": epochs,
            "model": model.state_dict(),
            "optimizer_G": optimizer_G.state_dict(),
            "optimizer_D": optimizer_D.state_dict(),
        },
        final_path,
    )
    logger.info(f"Training Finished. Model saved to {final_path}")
    logger.close()


if __name__ == "__main__":
    main()
