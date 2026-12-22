import torch
import torch.nn as nn
import torch.nn.functional as F
from .diffusion import ConditionalEpsUNet

class ConditionalFlowMatcher(nn.Module):
    def __init__(
        self,
        image_size: int = 224,
        in_ch: int = 3,
        base_ch: int = 64,
        num_timesteps: int = 1000, # Used for scaling time embedding
        content_ch: int = 256,
        fp_dim: int = 128,
        loss_type: str = "mse",
        huber_beta: float = 1.0,
    ):
        super().__init__()
        self.image_size = image_size
        self.num_timesteps = num_timesteps
        self.loss_type = str(loss_type).lower()
        self.huber_beta = float(huber_beta)

        # We reuse ConditionalEpsUNet as the Velocity Network
        # v_theta(x_t, t, z_c, z_f)
        self.net = ConditionalEpsUNet(
            in_ch=in_ch,
            base_ch=base_ch,
            time_emb_dim=256,
            content_ch=content_ch,
            fp_dim=fp_dim,
        )

    def reconstruct_train(self, x1: torch.Tensor, z_c_spatial: torch.Tensor, z_f: torch.Tensor):
        """
        Train with Conditional Flow Matching (Optimal Transport path).
        x1: Real data (B, C, H, W)
        """
        b = x1.size(0)
        device = x1.device

        # x0 ~ N(0, I)
        x0 = torch.randn_like(x1)

        # t ~ U[0, 1]
        t = torch.rand(b, device=device)

        # Interpolation: x_t = (1 - t) * x0 + t * x1
        # Reshape t for broadcasting
        t_view = t.view(b, 1, 1, 1)
        x_t = (1 - t_view) * x0 + t_view * x1

        # Target velocity: v = dx_t/dt = x1 - x0
        v_target = x1 - x0

        # Predict velocity
        # Scale t to [0, num_timesteps] for the embedding
        t_scaled = t * (self.num_timesteps - 1)
        v_pred = self.net(x_t, t_scaled, z_c_spatial, z_f)

        if self.loss_type in ["huber", "smooth_l1", "smoothl1"]:
            try:
                loss = F.smooth_l1_loss(v_pred, v_target, beta=max(1e-6, self.huber_beta))
            except TypeError:
                loss = F.smooth_l1_loss(v_pred, v_target)
        else:
            loss = F.mse_loss(v_pred, v_target)

        # We can return a "reconstructed" x1 for logging purposes using one-step Euler
        # x1_pred = x_t + (1 - t) * v_pred
        x1_pred = x_t + (1 - t_view) * v_pred
        x1_pred = x1_pred.clamp(0.0, 1.0)

        return x1_pred, loss

    def _init_noise(self, z_f: torch.Tensor, xi_obs: torch.Tensor | None, seed: int | None):
        if xi_obs is not None:
            return xi_obs
        device = z_f.device
        b = z_f.size(0)
        shape = (b, 3, self.image_size, self.image_size)
        if seed is not None:
            g = torch.Generator(device=device)
            g.manual_seed(int(seed))
            return torch.randn(shape, device=device, dtype=z_f.dtype, generator=g)
        return torch.randn(shape, device=device, dtype=z_f.dtype)

    def forward_sample(
        self,
        z_c_spatial: torch.Tensor,
        z_f: torch.Tensor,
        steps: int = 20,
        xi_obs: torch.Tensor | None = None,
        seed: int | None = None,
        solver: str = "euler",
    ) -> torch.Tensor:
        """Differentiable Euler/Heun integration from τ=0 to 1, starting at ξ_obs.

        Official inference wraps this in no_grad via `sample()`. Stage-2
        intervention training calls this directly so target-class gradients
        can reach the velocity network through the frozen validator.
        """
        device = z_f.device
        b = z_f.size(0)
        steps = int(max(1, steps))
        x = self._init_noise(z_f, xi_obs, seed)
        times = torch.linspace(0, 1, steps + 1, device=device)
        solver = str(solver or "euler").lower()

        for i in range(steps):
            t_curr = times[i]
            t_next = times[i + 1]
            dt = t_next - t_curr
            t_batch = torch.full((b,), t_curr, device=device)
            t_scaled = t_batch * (self.num_timesteps - 1)
            v_pred = self.net(x, t_scaled, z_c_spatial, z_f)
            if solver == "heun":
                x_guess = x + v_pred * dt
                t_next_batch = torch.full((b,), t_next, device=device)
                t_next_scaled = t_next_batch * (self.num_timesteps - 1)
                v_next = self.net(x_guess, t_next_scaled, z_c_spatial, z_f)
                v_pred = (v_pred + v_next) / 2.0
            x = x + v_pred * dt
        return x.clamp(0.0, 1.0)

    @torch.no_grad()
    def sample(
        self,
        z_c_spatial: torch.Tensor,
        z_f: torch.Tensor,
        steps: int = 20,
        xi_obs: torch.Tensor | None = None,
        seed: int | None = None,
        solver: str = "euler",
    ) -> torch.Tensor:
        """Official inference: 20-step Euler (default) from τ=0 to 1 with recorded ξ_obs."""
        return self.forward_sample(
            z_c_spatial, z_f, steps=steps, xi_obs=xi_obs, seed=seed, solver=solver
        )

    @torch.no_grad()
    def sample_from_image(
        self,
        x1_source: torch.Tensor,
        z_c_spatial: torch.Tensor,
        z_f: torch.Tensor,
        steps: int = 20,
        strength: float = 0.2,
        seed: int | None = None,
        solver: str = "euler", # euler or heun
    ) -> torch.Tensor:
        """LEGACY / DEBUG ONLY: short-range img2img from t=1-strength to t=1.

        This is *not* the official paper protocol. Official generation records
        ξ_obs and integrates from τ=0 to 1 with `sample()` / `forward_sample()`.
        Kept only so older debug calls can still run when explicitly requested.
        1. Invert ODE from t=1 to t=1-strength using x1_source and z_f_source (need to infer z_f_source if not provided, here we assume z_f is TARGET, so we need z_f_source too? No, usually we invert with source z_f, then generate with target z_f.
        Wait, standard Img2Img (SDEEdit) just adds noise.
        But for high fidelity, Inversion is better.
        Since we don't have z_f_source here (only z_f target), let's stick to SDEEdit but fix the noise schedule.

        The issue might be that t=1 is data, t=0 is noise.
        We want to start close to data.
        So t_start = 1.0 - strength.
        If strength=0.2, t_start=0.8.
        We integrate from 0.8 to 1.0.

        Let's try to improve the integration.
        And maybe we should not add random noise x0, but just use x1_source as the starting point?
        No, Flow Matching is defined between x0 and x1.

        Let's implement Inversion if possible. But we need z_f_source.
        In visualize_counterfactual.py, we have zf_src!
        Let's update this signature to accept z_f_source.
        """
        # For now, let's keep SDEEdit but ensure steps are sufficient.
        # And make sure strength logic is correct.

        device = z_f.device
        x1_source = x1_source.to(device).clamp(0.0, 1.0)
        b = x1_source.size(0)

        strength = float(strength)
        strength = min(1.0, max(0.0, strength))

        if strength == 0:
            return x1_source

        t_start = 1.0 - strength

        # Initial noise x0
        if seed is not None:
            g = torch.Generator(device=device)
            g.manual_seed(int(seed))
            x0 = torch.randn(x1_source.shape, device=device, dtype=x1_source.dtype, generator=g)
        else:
            x0 = torch.randn_like(x1_source)

        # x_t = (1 - t) * x0 + t * x1
        # This is the "noised" image on the OT path
        x = (1 - t_start) * x0 + t_start * x1_source

        # Integrate from t_start to 1
        n_steps = int(max(1, steps))
        times = torch.linspace(t_start, 1.0, n_steps + 1, device=device)

        for i in range(n_steps):
            t_curr = times[i]
            t_next = times[i+1]
            dt = t_next - t_curr

            # Predict velocity
            t_batch = torch.full((b,), t_curr, device=device)
            t_scaled = t_batch * (self.num_timesteps - 1)
            v_pred = self.net(x, t_scaled, z_c_spatial, z_f)

            if solver == "heun":
                x_guess = x + v_pred * dt
                t_next_batch = torch.full((b,), t_next, device=device)
                t_next_scaled = t_next_batch * (self.num_timesteps - 1)
                v_next = self.net(x_guess, t_next_scaled, z_c_spatial, z_f)
                v_final = (v_pred + v_next) / 2.0
                x = x + v_final * dt
            else:
                x = x + v_pred * dt

        return x.clamp(0.0, 1.0)

    @torch.no_grad()
    def invert_and_generate(
        self,
        x1_source: torch.Tensor,
        z_c_spatial: torch.Tensor,
        z_f_source: torch.Tensor,
        z_f_target: torch.Tensor,
        steps: int = 20,
        strength: float = 0.2,
        solver: str = "euler",
    ) -> torch.Tensor:
        """
        True Counterfactual:
        1. Invert x1_source (with z_f_source) from t=1 -> t=1-strength
        2. Generate (with z_f_target) from t=1-strength -> t=1
        """
        device = x1_source.device
        b = x1_source.size(0)

        # 1. Inversion (Backward Integration)
        # t goes from 1.0 down to 1.0 - strength
        t_end = 1.0 - strength
        n_steps = int(max(1, steps))

        # Backward time schedule
        times_inv = torch.linspace(1.0, t_end, n_steps + 1, device=device)
        x = x1_source.clone()

        for i in range(n_steps):
            t_curr = times_inv[i]
            t_next = times_inv[i+1]
            dt = t_next - t_curr # Negative

            t_batch = torch.full((b,), t_curr, device=device)
            t_scaled = t_batch * (self.num_timesteps - 1)

            # Use SOURCE fingerprint for inversion
            v_pred = self.net(x, t_scaled, z_c_spatial, z_f_source)

            if solver == "heun":
                x_guess = x + v_pred * dt
                t_next_batch = torch.full((b,), t_next, device=device)
                t_next_scaled = t_next_batch * (self.num_timesteps - 1)
                v_next = self.net(x_guess, t_next_scaled, z_c_spatial, z_f_source)
                v_final = (v_pred + v_next) / 2.0
                x = x + v_final * dt
            else:
                x = x + v_pred * dt

        # 2. Generation (Forward Integration)
        # t goes from 1.0 - strength up to 1.0
        # Use TARGET fingerprint
        times_fwd = torch.linspace(t_end, 1.0, n_steps + 1, device=device)

        for i in range(n_steps):
            t_curr = times_fwd[i]
            t_next = times_fwd[i+1]
            dt = t_next - t_curr # Positive

            t_batch = torch.full((b,), t_curr, device=device)
            t_scaled = t_batch * (self.num_timesteps - 1)

            v_pred = self.net(x, t_scaled, z_c_spatial, z_f_target)

            if solver == "heun":
                x_guess = x + v_pred * dt
                t_next_batch = torch.full((b,), t_next, device=device)
                t_next_scaled = t_next_batch * (self.num_timesteps - 1)
                v_next = self.net(x_guess, t_next_scaled, z_c_spatial, z_f_target)
                v_final = (v_pred + v_next) / 2.0
                x = x + v_final * dt
            else:
                x = x + v_pred * dt

        return x.clamp(0.0, 1.0)

    def predict_x1_from_vel(self, x_t: torch.Tensor, t: torch.Tensor, z_c_spatial: torch.Tensor, z_f: torch.Tensor) -> torch.Tensor:
        """
        One-step prediction of x1 from x_t given v_t.
        x_t = (1-t)x0 + t*x1
        v_t = x1 - x0
        => x1 = x_t + (1-t)v_t
        """
        t_scaled = t * (self.num_timesteps - 1)
        v_pred = self.net(x_t, t_scaled, z_c_spatial, z_f)

        t_view = t.view(-1, 1, 1, 1)
        x1_pred = x_t + (1 - t_view) * v_pred
        return x1_pred.clamp(0.0, 1.0)
