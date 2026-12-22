import torch
import torch.nn.functional as F
from tqdm import tqdm
from models.losses import SSIM, VGGPerceptualLoss

def train_one_epoch(
    loader,
    model,
    optimizer_G,
    optimizer_D,
    optimizer_CLUB,
    device,
    loss_weights,
    cf_cfg=None,
    real_idx: int | None = None,
    debug_log_every: int = 0,
    max_steps: int | None = None,
):
    model.train()

    # Initialize losses
    # Check if we need to init them every epoch or passed in.
    # Better to init outside if stateful, but these are stateless usually.
    # However, VGG loads weights, so better to init once.
    # We will assume they are lightweight to init or cached.
    # Actually VGG is heavy, let's cache it if possible or init inside if not passed.
    # For simplicity, we init here but ideally should be passed.
    if not hasattr(train_one_epoch, 'ssim_loss'):
        train_one_epoch.ssim_loss = SSIM().to(device)
        train_one_epoch.perceptual_loss = VGGPerceptualLoss().to(device)

    ssim_loss = train_one_epoch.ssim_loss
    perceptual_loss = train_one_epoch.perceptual_loss

    log = {
        'loss_rec': 0.0,
        'loss_l1': 0.0,
        'loss_perceptual': 0.0,
        'loss_ssim': 0.0,
        'ssim': 0.0,
        'loss_cf_rec': 0.0,
        'loss_cf_l1': 0.0,
        'loss_cf_perceptual': 0.0,
        'loss_cf_ssim': 0.0,
        'cf_ssim': 0.0,
        'loss_cf_cls': 0.0,
        'loss_cf_cls_raw': 0.0,
        'cf_acc': 0.0,
        'loss_gan': 0.0,
        'loss_gan_raw': 0.0,
        'loss_map': 0.0,
        'loss_cls': 0.0,
        'loss_cls_raw': 0.0,
        'loss_ssl': 0.0,
        'loss_club': 0.0,
        'loss_club_est': 0.0,
        'loss_diffusion_eps': 0.0,
        'loss_diffusion_eps_raw': 0.0,
        'loss_G_total': 0.0,
        'loss_D': 0.0,
        'loss_D_real': 0.0,
        'loss_D_fake': 0.0,
        'acc': 0.0
    }
    x_min = float("inf")
    x_max = float("-inf")
    rec_min = float("inf")
    rec_max = float("-inf")

    steps = 0

    cf_cfg = cf_cfg or {}
    cf_enabled = bool(cf_cfg.get("enabled", False))
    cf_strength_min = float(cf_cfg.get("strength_min", 0.0) or 0.0)
    cf_strength_max = float(cf_cfg.get("strength_max", 0.0) or 0.0)
    cf_removal_prob = float(cf_cfg.get("removal_prob", 0.0) or 0.0)
    cf_real_momentum = float(cf_cfg.get("real_proto_momentum", 0.98) or 0.98)
    cf_batch_frac = float(cf_cfg.get("batch_frac", 1.0) or 1.0)
    cf_every = int(cf_cfg.get("every", 1) or 1)
    cf_batch_frac = max(0.0, min(1.0, cf_batch_frac))
    cf_every = max(1, int(cf_every))

    if cf_enabled and not hasattr(train_one_epoch, "cf_real_proto"):
        train_one_epoch.cf_real_proto = None

    pbar = tqdm(loader, desc="Training", leave=False)
    for x, y_m in pbar:
        x = x.to(device)
        y_m = y_m.to(device)
        batch_size = x.size(0)

        # ==========================
        # 1. Train Generator
        # ==========================
        rec, map_rec, z_c_spatial, z_f, z_ssl = model(x)

        # Reconstruction Losses
        l_rec_pix = F.l1_loss(rec, x)
        l_per = perceptual_loss(rec, x)
        ssim_val = ssim_loss(rec, x)
        l_ssim = 1 - ssim_val

        loss_rec = (loss_weights['rec'] * l_rec_pix +
                    loss_weights['perceptual'] * l_per +
                    loss_weights['ssim'] * l_ssim)

        # Classification Loss
        pred_src_feat = model.D_fp(z_f)
        l_cls = F.cross_entropy(pred_src_feat, y_m)
        loss_cls = loss_weights['cls'] * l_cls

        # Calculate Accuracy
        with torch.no_grad():
            _, pred_label = torch.max(pred_src_feat, 1)
            acc = (pred_label == y_m).float().mean()

        # Map Loss (Sparsity / Regularization)
        loss_map = 0.0
        if map_rec is not None:
            # Simple L1 regularization for now as we lack GT
            loss_map = loss_weights['map'] * map_rec.abs().mean()

        # Self-Supervised Loss (Patch Consistency)
        loss_ssl = 0.0
        if z_ssl is not None:
            # Generate Random Crops for SSL
            # We crop from x, pass through E_f to get z_patch
            # Crop size e.g. 128x128 from 224x224
            B, C, H, W = x.shape
            h_crop, w_crop = H // 2, W // 2

            # Vectorized random cropping is tricky, let's just do center crop or fixed random
            # For efficiency in this loop, we do a simple random crop for the batch
            i = torch.randint(0, H - h_crop + 1, (1,)).item()
            j = torch.randint(0, W - w_crop + 1, (1,)).item()
            x_crop = x[:, :, i:i+h_crop, j:j+w_crop]

            # Pass crop through E_f
            # Note: E_f handles varying size due to AdaptivePool or Conv
            # But FrequencyBranch has fixed kernel size unrolling.
            # FrequencyBranch checks scale > size. If crop is small, some scales skipped.
            if model.E_f.use_ssl:
                _, z_ssl_crop = model.E_f(x_crop)
                # Cosine Similarity Loss: maximize sim -> minimize 1 - sim
                # z_ssl is normalized, z_ssl_crop is normalized
                loss_ssl = loss_weights.get('ssl', 1.0) * (1 - F.cosine_similarity(z_ssl, z_ssl_crop).mean())

        # GAN Loss (Generator side)
        for p in model.D_img.parameters():
            p.requires_grad = False
        pred_fake = model.D_img(rec)
        l_gan = F.mse_loss(pred_fake, torch.ones_like(pred_fake))
        loss_gan = loss_weights['gan'] * l_gan

        loss_diffusion_eps = 0.0
        loss_diffusion_eps_raw = 0.0
        if getattr(model, "diffusion_eps_loss", None) is not None:
            loss_diffusion_eps_raw = model.diffusion_eps_loss
            loss_diffusion_eps = loss_weights.get("diffusion_eps", 0.0) * loss_diffusion_eps_raw

        # CLUB Loss (Mutual Information Minimization)
        loss_club_bound = 0.0
        loss_club_est_val = 0.0
        if hasattr(model, 'club') and loss_weights.get('club', 0.0) > 0.0:
            # 1. Update the CLUB estimator (maximize log-likelihood)
            loss_club_est = model.club.learning_loss(z_c_spatial.detach(), z_f.detach())
            loss_club_est_val = loss_club_est.item()

            optimizer_CLUB.zero_grad()
            loss_club_est.backward()
            optimizer_CLUB.step()

            # 2. Compute the MI bound to minimize (update E_f only)
            # We don't want this to update CLUB parameters, but optimizer_G doesn't contain them anyway.
            # However, PyTorch will compute gradients for them. Since we just stepped optimizer_CLUB,
            # it's fine, the gradients will just be overwritten next step.
            mi_bound = model.club(z_c_spatial.detach(), z_f)
            loss_club_bound = loss_weights['club'] * mi_bound

        optimizer_G.zero_grad()
        loss_G_base = loss_rec + loss_cls + loss_map + loss_gan + loss_ssl + loss_diffusion_eps + loss_club_bound
        if isinstance(loss_G_base, torch.Tensor) and not torch.isfinite(loss_G_base):
            for p in model.D_img.parameters():
                p.requires_grad = True
            continue
        loss_G_base.backward()

        loss_cf_rec = 0.0
        loss_cf_l1 = 0.0
        loss_cf_per = 0.0
        loss_cf_ssim = 0.0
        cf_ssim_val = 0.0
        loss_cf_cls = 0.0
        loss_cf_cls_raw = 0.0
        cf_acc = 0.0
        do_cf = (
            cf_enabled
            and (steps % cf_every == 0)
            and model.generator_type in ["diffusion", "flow"]
            and float(loss_weights.get("cf_cls", 0.0) or 0.0) > 0.0
            and float(cf_strength_max) > 0.0
            and hasattr(model, "G")
        )
        if do_cf:
            n_cf = int(round(float(batch_size) * cf_batch_frac))
            n_cf = max(1, min(batch_size, n_cf))

            x_src = x[:n_cf]
            y_src = y_m[:n_cf]
            z_c_src = z_c_spatial[:n_cf]
            z_f_src = z_f[:n_cf].detach()

            perm = torch.randperm(n_cf, device=device)
            z_f_tgt = z_f_src[perm]
            y_tgt = y_src[perm]

            if real_idx is not None and int(real_idx) >= 0 and int(real_idx) < int(model.D_fp.out_features):
                real_mask = (y_m == int(real_idx))
                if bool(real_mask.any()):
                    z_real = z_f[real_mask].detach().mean(dim=0)
                    if train_one_epoch.cf_real_proto is None:
                        train_one_epoch.cf_real_proto = z_real
                    else:
                        train_one_epoch.cf_real_proto = (
                            cf_real_momentum * train_one_epoch.cf_real_proto + (1.0 - cf_real_momentum) * z_real
                        )
                if train_one_epoch.cf_real_proto is not None and cf_removal_prob > 0.0:
                    fake_mask = (y_src != int(real_idx))
                    if bool(fake_mask.any()):
                        r = torch.rand(n_cf, device=device)
                        use_rm = fake_mask & (r < cf_removal_prob)
                        if bool(use_rm.any()):
                            z_f_tgt = z_f_tgt.clone()
                            y_tgt = y_tgt.clone()
                            z_f_tgt[use_rm] = train_one_epoch.cf_real_proto.detach().to(device).expand(use_rm.sum(), -1)
                            y_tgt[use_rm] = int(real_idx)

            if model.generator_type == "diffusion":
                num_timesteps = int(model.G.scheduler.num_timesteps)
                t_min = int(round(max(0.0, min(1.0, cf_strength_min)) * (num_timesteps - 1)))
                t_max = int(round(max(0.0, min(1.0, cf_strength_max)) * (num_timesteps - 1)))
                t_min = min(num_timesteps - 1, max(0, t_min))
                t_max = min(num_timesteps - 1, max(t_min, t_max))

                t_cf = torch.randint(t_min, t_max + 1, (n_cf,), device=device, dtype=torch.long)
                noise_cf = torch.randn_like(x_src)
                x_t = model.G.scheduler.q_sample(x_src, t_cf, noise_cf)
                eps_pred = model.G.eps_net(x_t, t_cf, z_c_src, z_f_tgt)
                x0_cf = model.G.scheduler.predict_x0_from_eps(x_t, t_cf, eps_pred).clamp(0.0, 1.0)

            elif model.generator_type == "flow":
                t_min_f = max(0.0, min(1.0, cf_strength_min))
                t_max_f = max(0.0, min(1.0, cf_strength_max))

                t_lower = 1.0 - t_max_f
                t_upper = 1.0 - t_min_f

                t_cf = torch.rand(n_cf, device=device) * (t_upper - t_lower) + t_lower
                noise_cf = torch.randn_like(x_src)
                t_view = t_cf.view(-1, 1, 1, 1)
                x_t = (1 - t_view) * noise_cf + t_view * x_src

                x0_cf = model.G.predict_x1_from_vel(x_t, t_cf, z_c_src, z_f_tgt).clamp(0.0, 1.0)
            else:
                x0_cf = x_src # Fallback check

            loss_cf_l1 = F.l1_loss(x0_cf, x_src)
            loss_cf_per = perceptual_loss(x0_cf, x_src)
            cf_ssim_val = ssim_loss(x0_cf, x_src)
            loss_cf_ssim = 1 - cf_ssim_val
            loss_cf_rec = (
                float(loss_weights.get("cf_rec", 0.0) or 0.0) * loss_cf_l1
                + float(loss_weights.get("cf_perceptual", 0.0) or 0.0) * loss_cf_per
                + float(loss_weights.get("cf_ssim", 0.0) or 0.0) * loss_cf_ssim
            )

            if model.E_f.use_ssl:
                z_f_cf, _ = model.E_f(x0_cf)
            else:
                z_f_cf = model.E_f(x0_cf)
            logits_cf = model.D_fp(z_f_cf)
            loss_cf_cls_raw = F.cross_entropy(logits_cf, y_tgt)
            loss_cf_cls = float(loss_weights.get("cf_cls", 0.0) or 0.0) * loss_cf_cls_raw
            with torch.no_grad():
                _, pred_cf = torch.max(logits_cf, 1)
                cf_acc = (pred_cf == y_tgt).float().mean()

            loss_cf_total = 0.0
            if isinstance(loss_cf_rec, torch.Tensor):
                loss_cf_total = loss_cf_total + loss_cf_rec
            if isinstance(loss_cf_cls, torch.Tensor):
                loss_cf_total = loss_cf_total + loss_cf_cls
            if isinstance(loss_cf_total, torch.Tensor) and loss_cf_total.item() != 0.0:
                loss_cf_total.backward()

        loss_G = loss_G_base
        if isinstance(loss_cf_rec, torch.Tensor):
            loss_G = loss_G + loss_cf_rec.detach()
        if isinstance(loss_cf_cls, torch.Tensor):
            loss_G = loss_G + loss_cf_cls.detach()

        grad_clip = float(loss_weights.get("grad_clip", 0.0) or 0.0)
        if grad_clip > 0:
            params_to_clip = []
            for g in optimizer_G.param_groups:
                params_to_clip.extend(g.get("params", []))
            torch.nn.utils.clip_grad_norm_(params_to_clip, grad_clip)
        optimizer_G.step()
        for p in model.D_img.parameters():
            p.requires_grad = True

        # ==========================
        # 2. Train Discriminator
        # ==========================
        pred_real = model.D_img(x)
        l_d_real = F.mse_loss(pred_real, torch.ones_like(pred_real))

        pred_fake_detach = model.D_img(rec.detach())
        l_d_fake = F.mse_loss(pred_fake_detach, torch.zeros_like(pred_fake_detach))

        loss_D = (l_d_real + l_d_fake) * 0.5

        optimizer_D.zero_grad()
        loss_D.backward()
        optimizer_D.step()

        # Logging
        log['loss_rec'] += loss_rec.item()
        log['loss_l1'] += l_rec_pix.item()
        log['loss_perceptual'] += l_per.item()
        log['loss_ssim'] += l_ssim.item()
        log['ssim'] += ssim_val.item()
        log['loss_gan'] += loss_gan.item()
        log['loss_gan_raw'] += l_gan.item()
        log['loss_map'] += loss_map.item() if isinstance(loss_map, torch.Tensor) else 0.0
        log['loss_cls'] += loss_cls.item()
        log['loss_cls_raw'] += l_cls.item()
        log['loss_cf_rec'] += loss_cf_rec.item() if isinstance(loss_cf_rec, torch.Tensor) else 0.0
        log['loss_cf_l1'] += loss_cf_l1.item() if isinstance(loss_cf_l1, torch.Tensor) else 0.0
        log['loss_cf_perceptual'] += loss_cf_per.item() if isinstance(loss_cf_per, torch.Tensor) else 0.0
        log['loss_cf_ssim'] += loss_cf_ssim.item() if isinstance(loss_cf_ssim, torch.Tensor) else 0.0
        log['cf_ssim'] += cf_ssim_val.item() if isinstance(cf_ssim_val, torch.Tensor) else 0.0
        log['loss_cf_cls'] += loss_cf_cls.item() if isinstance(loss_cf_cls, torch.Tensor) else 0.0
        log['loss_cf_cls_raw'] += loss_cf_cls_raw.item() if isinstance(loss_cf_cls_raw, torch.Tensor) else 0.0
        log['cf_acc'] += cf_acc.item() if isinstance(cf_acc, torch.Tensor) else float(cf_acc or 0.0)
        log['loss_diffusion_eps'] += loss_diffusion_eps.item() if isinstance(loss_diffusion_eps, torch.Tensor) else 0.0
        log['loss_diffusion_eps_raw'] += loss_diffusion_eps_raw.item() if isinstance(loss_diffusion_eps_raw, torch.Tensor) else 0.0
        log['acc'] += acc.item()
        log['loss_ssl'] += loss_ssl.item() if isinstance(loss_ssl, torch.Tensor) else 0.0
        log['loss_club'] += loss_club_bound.item() if isinstance(loss_club_bound, torch.Tensor) else 0.0
        log['loss_club_est'] += loss_club_est_val
        log['loss_G_total'] += loss_G.item()
        log['loss_D'] += loss_D.item()
        log['loss_D_real'] += l_d_real.item()
        log['loss_D_fake'] += l_d_fake.item()
        steps += 1

        x_min = min(x_min, float(x.min().detach().cpu()))
        x_max = max(x_max, float(x.max().detach().cpu()))
        rec_min = min(rec_min, float(rec.min().detach().cpu()))
        rec_max = max(rec_max, float(rec.max().detach().cpu()))

        if steps % 20 == 0:
            postfix = {
                "rec": f"{loss_rec.item():.3f}",
                "l1": f"{l_rec_pix.item():.3f}",
                "ssim": f"{ssim_val.item():.3f}",
                "per": f"{l_per.item():.3f}",
                "gan": f"{loss_gan.item():.3f}",
                "cls": f"{loss_cls.item():.3f}",
                "acc": f"{acc.item()*100:.1f}%",
                "D": f"{loss_D.item():.3f}",
            }
            if isinstance(cf_ssim_val, torch.Tensor) and cf_enabled:
                postfix["cf_ssim"] = f"{cf_ssim_val.item():.3f}"
            if isinstance(loss_cf_cls_raw, torch.Tensor) and cf_enabled:
                postfix["cf_acc"] = f"{float(cf_acc)*100:.1f}%"
            if isinstance(loss_ssl, torch.Tensor) and loss_ssl.item() != 0.0:
                postfix["ssl"] = f"{loss_ssl.item():.3f}"
            if isinstance(loss_club_bound, torch.Tensor) and loss_club_bound.item() != 0.0:
                postfix["club"] = f"{loss_club_bound.item():.3f}"
            if isinstance(loss_diffusion_eps, torch.Tensor) and loss_diffusion_eps.item() != 0.0:
                postfix["eps"] = f"{loss_diffusion_eps.item():.3f}"
            if int(debug_log_every) > 0 and (steps % int(debug_log_every) == 0):
                postfix["x_rng"] = f"{float(x.min()):.2f}-{float(x.max()):.2f}"
                postfix["r_rng"] = f"{float(rec.min()):.2f}-{float(rec.max()):.2f}"
            pbar.set_postfix(postfix)

        if max_steps is not None and steps >= max_steps:
            break

    # Average logs
    for k in log:
        log[k] /= steps

    log["x_min"] = x_min
    log["x_max"] = x_max
    log["rec_min"] = rec_min
    log["rec_max"] = rec_max

    return log
