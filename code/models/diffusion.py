import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def _sinusoidal_timestep_embedding(timesteps: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000.0) * torch.arange(0, half, device=timesteps.device, dtype=torch.float32) / half
    )
    args = timesteps.float().unsqueeze(1) * freqs.unsqueeze(0)
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=1)
    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb


class _ResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, emb_dim: int, cond_dim: int, groups: int = 8):
        super().__init__()
        self.in_ch = in_ch
        self.out_ch = out_ch

        self.norm1 = nn.GroupNorm(num_groups=groups, num_channels=in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)

        self.norm2 = nn.GroupNorm(num_groups=groups, num_channels=out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1)

        self.emb_proj = nn.Linear(emb_dim + cond_dim, out_ch * 2)

        if in_ch != out_ch:
            self.skip = nn.Conv2d(in_ch, out_ch, kernel_size=1)
        else:
            self.skip = nn.Identity()

    def forward(self, x: torch.Tensor, emb: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))

        scale_shift = self.emb_proj(torch.cat([emb, cond], dim=1))
        scale, shift = torch.chunk(scale_shift, chunks=2, dim=1)
        scale = scale.unsqueeze(-1).unsqueeze(-1)
        shift = shift.unsqueeze(-1).unsqueeze(-1)

        h = self.norm2(h)
        h = h * (1 + scale) + shift
        h = self.conv2(F.silu(h))
        return h + self.skip(x)


class _Downsample(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, kernel_size=3, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class _Upsample(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        return self.conv(x)


class ConditionalEpsUNet(nn.Module):
    def __init__(
        self,
        in_ch: int = 3,
        base_ch: int = 64,
        time_emb_dim: int = 256,
        content_ch: int = 256,
        fp_dim: int = 128,
        groups: int = 8,
    ):
        super().__init__()
        self.time_emb_dim = time_emb_dim
        self.fp_dim = fp_dim

        self.time_mlp = nn.Sequential(
            nn.Linear(time_emb_dim, time_emb_dim * 4),
            nn.SiLU(),
            nn.Linear(time_emb_dim * 4, time_emb_dim),
        )

        self.in_conv = nn.Conv2d(in_ch, base_ch, kernel_size=3, padding=1)

        ch1 = base_ch
        ch2 = base_ch * 2
        ch3 = base_ch * 4
        ch4 = base_ch * 8
        ch5 = base_ch * 8

        self.down1 = _ResBlock(ch1, ch1, time_emb_dim, fp_dim, groups)
        self.ds1 = _Downsample(ch1)

        self.down2 = _ResBlock(ch1, ch2, time_emb_dim, fp_dim, groups)
        self.ds2 = _Downsample(ch2)

        self.down3 = _ResBlock(ch2, ch3, time_emb_dim, fp_dim, groups)
        self.ds3 = _Downsample(ch3)

        self.down4 = _ResBlock(ch3, ch4, time_emb_dim, fp_dim, groups)
        self.ds4 = _Downsample(ch4)

        self.down5 = _ResBlock(ch4, ch5, time_emb_dim, fp_dim, groups)

        self.content_proj = nn.Conv2d(content_ch, ch5, kernel_size=1)

        self.mid1 = _ResBlock(ch5, ch5, time_emb_dim, fp_dim, groups)
        self.mid2 = _ResBlock(ch5, ch5, time_emb_dim, fp_dim, groups)

        self.us4 = _Upsample(ch5)
        self.up4 = _ResBlock(ch5 + ch4, ch4, time_emb_dim, fp_dim, groups)

        self.us3 = _Upsample(ch4)
        self.up3 = _ResBlock(ch4 + ch3, ch3, time_emb_dim, fp_dim, groups)

        self.us2 = _Upsample(ch3)
        self.up2 = _ResBlock(ch3 + ch2, ch2, time_emb_dim, fp_dim, groups)

        self.us1 = _Upsample(ch2)
        self.up1 = _ResBlock(ch2 + ch1, ch1, time_emb_dim, fp_dim, groups)

        self.out_norm = nn.GroupNorm(num_groups=groups, num_channels=ch1)
        self.out_conv = nn.Conv2d(ch1, in_ch, kernel_size=3, padding=1)

    def forward(self, x_t: torch.Tensor, t: torch.Tensor, z_c_spatial: torch.Tensor, z_f: torch.Tensor) -> torch.Tensor:
        temb = _sinusoidal_timestep_embedding(t, self.time_emb_dim)
        temb = self.time_mlp(temb)

        h = self.in_conv(x_t)

        s1 = self.down1(h, temb, z_f)
        h = self.ds1(s1)

        s2 = self.down2(h, temb, z_f)
        h = self.ds2(s2)

        s3 = self.down3(h, temb, z_f)
        h = self.ds3(s3)

        s4 = self.down4(h, temb, z_f)
        h = self.ds4(s4)

        h = self.down5(h, temb, z_f)
        if z_c_spatial.shape[-2:] != h.shape[-2:]:
            z_c_spatial = F.interpolate(z_c_spatial, size=h.shape[-2:], mode="bilinear", align_corners=False)
        h = h + self.content_proj(z_c_spatial)

        h = self.mid1(h, temb, z_f)
        h = self.mid2(h, temb, z_f)

        h = self.us4(h)
        h = torch.cat([h, s4], dim=1)
        h = self.up4(h, temb, z_f)

        h = self.us3(h)
        h = torch.cat([h, s3], dim=1)
        h = self.up3(h, temb, z_f)

        h = self.us2(h)
        h = torch.cat([h, s2], dim=1)
        h = self.up2(h, temb, z_f)

        h = self.us1(h)
        h = torch.cat([h, s1], dim=1)
        h = self.up1(h, temb, z_f)

        out = self.out_conv(F.silu(self.out_norm(h)))
        return out


class DiffusionScheduler(nn.Module):
    def __init__(self, num_timesteps: int = 1000, beta_start: float = 1e-4, beta_end: float = 2e-2):
        super().__init__()
        betas = torch.linspace(beta_start, beta_end, steps=num_timesteps, dtype=torch.float32)
        alphas = 1.0 - betas
        alpha_bars = torch.cumprod(alphas, dim=0)

        self.num_timesteps = num_timesteps
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alpha_bars", alpha_bars)

    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        a = self.alpha_bars[t].view(-1, 1, 1, 1)
        return torch.sqrt(a) * x0 + torch.sqrt(1.0 - a) * noise

    def predict_x0_from_eps(self, x_t: torch.Tensor, t: torch.Tensor, eps: torch.Tensor) -> torch.Tensor:
        a = self.alpha_bars[t].view(-1, 1, 1, 1)
        return (x_t - torch.sqrt(1.0 - a) * eps) / torch.sqrt(a)

    def ddim_timesteps(self, steps: int) -> torch.Tensor:
        steps = int(steps)
        steps = max(1, steps)
        indices = torch.linspace(self.num_timesteps - 1, 0, steps=steps, dtype=torch.float32)
        indices = indices.round().to(dtype=torch.long)
        indices = torch.unique_consecutive(indices)
        if indices.numel() == 0:
            return torch.tensor([self.num_timesteps - 1], dtype=torch.long)
        return indices


class ConditionalDiffusionReconstructor(nn.Module):
    def __init__(
        self,
        image_size: int = 224,
        in_ch: int = 3,
        base_ch: int = 64,
        num_timesteps: int = 1000,
        beta_start: float = 1e-4,
        beta_end: float = 2e-2,
        content_ch: int = 256,
        fp_dim: int = 128,
    ):
        super().__init__()
        self.image_size = image_size
        self.scheduler = DiffusionScheduler(num_timesteps=num_timesteps, beta_start=beta_start, beta_end=beta_end)
        self.eps_net = ConditionalEpsUNet(
            in_ch=in_ch,
            base_ch=base_ch,
            time_emb_dim=256,
            content_ch=content_ch,
            fp_dim=fp_dim,
        )

    def reconstruct_train(self, x: torch.Tensor, z_c_spatial: torch.Tensor, z_f: torch.Tensor):
        b = x.size(0)
        t = torch.randint(0, self.scheduler.num_timesteps, (b,), device=x.device, dtype=torch.long)
        noise = torch.randn_like(x)
        x_t = self.scheduler.q_sample(x, t, noise)
        eps_pred = self.eps_net(x_t, t, z_c_spatial, z_f)
        x0_pred = self.scheduler.predict_x0_from_eps(x_t, t, eps_pred)
        x0_pred = x0_pred.clamp(0.0, 1.0)
        loss_eps = F.mse_loss(eps_pred, noise)
        return x0_pred, loss_eps

    @torch.no_grad()
    def sample(self, z_c_spatial: torch.Tensor, z_f: torch.Tensor, steps: int = 20) -> torch.Tensor:
        device = z_f.device
        b = z_f.size(0)
        x = torch.randn(b, 3, self.image_size, self.image_size, device=device)
        timesteps = self.scheduler.ddim_timesteps(steps).to(device)

        for i in range(len(timesteps)):
            t = timesteps[i].repeat(b)
            eps = self.eps_net(x, t, z_c_spatial, z_f)
            x0 = self.scheduler.predict_x0_from_eps(x, t, eps).clamp(0.0, 1.0)

            if i == len(timesteps) - 1:
                x = x0
                break

            t_prev = timesteps[i + 1].repeat(b)
            a_prev = self.scheduler.alpha_bars[t_prev].view(-1, 1, 1, 1)
            x = torch.sqrt(a_prev) * x0 + torch.sqrt(1.0 - a_prev) * eps

        return x

    @torch.no_grad()
    def sample_from_image(
        self,
        x0: torch.Tensor,
        z_c_spatial: torch.Tensor,
        z_f: torch.Tensor,
        steps: int = 20,
        strength: float = 0.2,
        seed: int | None = None,
    ) -> torch.Tensor:
        device = z_f.device
        x0 = x0.to(device)
        x0 = x0.clamp(0.0, 1.0)

        b = x0.size(0)
        steps = int(max(1, steps))
        strength = float(strength)
        strength = min(1.0, max(0.0, strength))

        t_start = int(round(strength * (self.scheduler.num_timesteps - 1)))
        t_start = min(self.scheduler.num_timesteps - 1, max(0, t_start))
        if steps > (t_start + 1):
            steps = t_start + 1

        if seed is not None:
            g = torch.Generator(device=device)
            g.manual_seed(int(seed))
            noise = torch.randn(x0.shape, device=device, dtype=x0.dtype, generator=g)
        else:
            noise = torch.randn_like(x0)

        t0 = torch.full((b,), t_start, device=device, dtype=torch.long)
        x = self.scheduler.q_sample(x0, t0, noise)

        timesteps = torch.linspace(t_start, 0, steps=steps, device=device, dtype=torch.long)
        timesteps = torch.unique_consecutive(timesteps)

        for i in range(len(timesteps)):
            t = timesteps[i].repeat(b)
            eps = self.eps_net(x, t, z_c_spatial, z_f)
            x0_pred = self.scheduler.predict_x0_from_eps(x, t, eps).clamp(0.0, 1.0)

            if i == len(timesteps) - 1:
                x = x0_pred
                break

            t_prev = timesteps[i + 1].repeat(b)
            a_prev = self.scheduler.alpha_bars[t_prev].view(-1, 1, 1, 1)
            x = torch.sqrt(a_prev) * x0_pred + torch.sqrt(1.0 - a_prev) * eps

        return x
