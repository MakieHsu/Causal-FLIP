import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18
from .fingerprint import FingerprintNet
from .diffusion import ConditionalDiffusionReconstructor
from .flow import ConditionalFlowMatcher
from .losses import CLUB

class ContentEncoder(nn.Module):
    def __init__(self, latent_dim=256, normalize=True):
        super().__init__()
        # Do not silently freeze an untrained backbone if the download fails.
        base = resnet18(weights="IMAGENET1K_V1")
        self.enc = nn.Sequential(*list(base.children())[:-2]) # Output: [B, 512, H/32, W/32]
        self.proj = nn.Conv2d(512, latent_dim, 1)
        self.normalize = bool(normalize)
        # Standard ImageNet mean/std; inputs are expected in [0, 1].
        self.register_buffer("imagenet_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("imagenet_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        if self.normalize:
            x = (x - self.imagenet_mean) / self.imagenet_std
        return self.proj(self.enc(x))

class AdaIN(nn.Module):
    def __init__(self, style_dim, num_features):
        super().__init__()
        self.norm = nn.InstanceNorm2d(num_features, affine=False)
        self.fc = nn.Linear(style_dim, num_features * 2)

    def forward(self, x, s):
        h = self.fc(s)
        h = h.view(h.size(0), h.size(1), 1, 1)
        gamma, beta = torch.chunk(h, chunks=2, dim=1)
        return (1 + gamma) * self.norm(x) + beta

class ResBlockAdaIN(nn.Module):
    def __init__(self, dim, style_dim):
        super().__init__()
        self.conv1 = nn.Conv2d(dim, dim, 3, 1, 1)
        self.conv2 = nn.Conv2d(dim, dim, 3, 1, 1)
        self.adain1 = AdaIN(style_dim, dim)
        self.adain2 = AdaIN(style_dim, dim)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x, s):
        out = self.conv1(x)
        out = self.adain1(out, s)
        out = self.act(out)
        out = self.conv2(out)
        out = self.adain2(out, s)
        out = self.act(out)
        return x + out

class Generator(nn.Module):
    def __init__(self, content_dim=256, style_dim=128):
        super().__init__()
        self.res1 = ResBlockAdaIN(content_dim, style_dim)
        self.res2 = ResBlockAdaIN(content_dim, style_dim)
        self.res3 = ResBlockAdaIN(content_dim, style_dim)

        # Upsampling to restore resolution (assuming 224x224 input -> 7x7 feat -> 32x down)
        self.up = nn.Sequential(
            nn.Upsample(scale_factor=2), nn.Conv2d(content_dim, 128, 3, 1, 1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.Upsample(scale_factor=2), nn.Conv2d(128, 64, 3, 1, 1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Upsample(scale_factor=2), nn.Conv2d(64, 32, 3, 1, 1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Upsample(scale_factor=2), nn.Conv2d(32, 16, 3, 1, 1), nn.BatchNorm2d(16), nn.ReLU(),
            nn.Upsample(scale_factor=2), nn.Conv2d(16, 3, 3, 1, 1), nn.Tanh()
        )

    def forward(self, content, style):
        x = self.res1(content, style)
        x = self.res2(x, style)
        x = self.res3(x, style)
        return self.up(x)

class PatchDiscriminator(nn.Module):
    def __init__(self, input_nc=3, ndf=64):
        super().__init__()
        self.model = nn.Sequential(
            nn.Conv2d(input_nc, ndf, 4, 2, 1), nn.LeakyReLU(0.2, True),
            nn.Conv2d(ndf, ndf * 2, 4, 2, 1, bias=False), nn.BatchNorm2d(ndf * 2), nn.LeakyReLU(0.2, True),
            nn.Conv2d(ndf * 2, ndf * 4, 4, 2, 1, bias=False), nn.BatchNorm2d(ndf * 4), nn.LeakyReLU(0.2, True),
            nn.Conv2d(ndf * 4, 1, 4, 1, 1) # Output 1 channel map
        )

    def forward(self, x):
        return self.model(x)

class MapDecoder(nn.Module):
    """
    Decoder to reconstruct the spatial fingerprint map from the fingerprint vector.
    """
    def __init__(self, fp_dim=128, out_channels=3):
        super().__init__()
        self.fc = nn.Linear(fp_dim, 256 * 7 * 7)
        self.conv = nn.Sequential(
            nn.ConvTranspose2d(256, 128, 4, 2, 1), # 14x14
            nn.BatchNorm2d(128),
            nn.ReLU(True),
            nn.ConvTranspose2d(128, 64, 4, 2, 1),  # 28x28
            nn.BatchNorm2d(64),
            nn.ReLU(True),
            nn.ConvTranspose2d(64, 32, 4, 2, 1),   # 56x56
            nn.BatchNorm2d(32),
            nn.ReLU(True),
            nn.ConvTranspose2d(32, 16, 4, 2, 1),   # 112x112
            nn.BatchNorm2d(16),
            nn.ReLU(True),
            nn.ConvTranspose2d(16, out_channels, 4, 2, 1), # 224x224
            nn.Tanh()
        )

    def forward(self, z_f):
        x = self.fc(z_f)
        x = x.view(-1, 256, 7, 7)
        return self.conv(x)

class StructuralDisentangleModel(nn.Module):
    def __init__(
        self,
        num_classes=2,
        use_map_decoder=True,
        use_spatial_pyramid=True,
        use_freq=True,
        use_ssl=False,
        generator_type="adain",
        diffusion_cfg=None,
        flow_cfg=None,
        fp_dim=128,
        normalize_content=True,
        sample_steps=20,
    ):
        super().__init__()
        self.fp_dim = int(fp_dim)
        self.sample_steps = int(sample_steps)
        self.E_c = ContentEncoder(latent_dim=256, normalize=normalize_content)

        # Always freeze content encoder for Structural Disentanglement
        for p in self.E_c.parameters():
            p.requires_grad = False

        self.E_f = FingerprintNet(
            dim=self.fp_dim,
            use_spatial_pyramid=use_spatial_pyramid,
            use_freq=use_freq,
            use_ssl=use_ssl
        )
        self.generator_type = generator_type
        # Official yaml uses `flow:`; older scripts looked for a missing `diffusion:` key.
        gen_cfg = {}
        if diffusion_cfg:
            gen_cfg.update(diffusion_cfg)
        if flow_cfg:
            gen_cfg.update(flow_cfg)

        if self.generator_type == "diffusion":
            self.G = ConditionalDiffusionReconstructor(
                image_size=gen_cfg.get("image_size", 224),
                in_ch=3,
                base_ch=gen_cfg.get("base_ch", 64),
                num_timesteps=gen_cfg.get("num_timesteps", 1000),
                beta_start=gen_cfg.get("beta_start", 1e-4),
                beta_end=gen_cfg.get("beta_end", 2e-2),
                content_ch=256,
                fp_dim=self.fp_dim,
            )
        elif self.generator_type == "flow":
            self.G = ConditionalFlowMatcher(
                image_size=gen_cfg.get("image_size", 224),
                in_ch=3,
                base_ch=gen_cfg.get("base_ch", 64),
                num_timesteps=gen_cfg.get("num_timesteps", 1000),
                content_ch=256,
                fp_dim=self.fp_dim,
                loss_type=gen_cfg.get("flow_loss", "mse"),
                huber_beta=gen_cfg.get("flow_huber_beta", 1.0),
            )
        else:
            self.G = Generator(content_dim=256, style_dim=self.fp_dim)
        self.diffusion_eps_loss = None

        # Discriminators
        self.D_img = PatchDiscriminator()
        self.D_fp = nn.Linear(self.fp_dim, num_classes) # Classifier on fingerprint feature

        # Map Decoder
        self.use_map_decoder = use_map_decoder
        if use_map_decoder:
            self.D_map = MapDecoder(fp_dim=self.fp_dim, out_channels=3)
        else:
            self.D_map = None

        # CLUB Estimator for MI minimization (z_c_spatial pooled dim: 256, z_f dim)
        self.club = CLUB(x_dim=256, y_dim=self.fp_dim, hidden_size=256)

    def forward(self, x):
        # E_c is frozen
        with torch.no_grad():
            z_c_spatial = self.E_c(x)

        # Handle SSL return tuple
        if self.E_f.use_ssl:
            z_f, z_ssl = self.E_f(x)
        else:
            z_f = self.E_f(x)
            z_ssl = None

        if self.generator_type in ["diffusion", "flow"]:
            rec, loss_eps = self.G.reconstruct_train(x, z_c_spatial, z_f)
            self.diffusion_eps_loss = loss_eps
        else:
            rec = self.G(z_c_spatial, z_f)
            self.diffusion_eps_loss = None

        map_rec = None
        if self.use_map_decoder:
            map_rec = self.D_map(z_f)

        return rec, map_rec, z_c_spatial, z_f, z_ssl

    def generate(
        self,
        z_c_spatial,
        z_f,
        steps=20,
        source_x=None,
        strength=0.05,
        seed=None,
        solver="euler",
        xi_obs=None,
        protocol="paper",
        use_legacy_img2img=False,
    ):
        """Generate an image conditioned on (z_c, z_f).

        Official paper protocol (`protocol="paper"`, default): record ξ_obs
        once, keep z_c fixed, and integrate with Euler/Heun from τ=0 to 1.
        Short-range `sample_from_image` (source_x + strength) is a legacy /
        debug option and is used only when `use_legacy_img2img=True` or
        `protocol="legacy_img2img"`.
        """
        steps = int(steps if steps is not None else self.sample_steps)
        use_legacy = bool(use_legacy_img2img) or str(protocol) == "legacy_img2img"
        if self.generator_type == "flow":
            if use_legacy and source_x is not None:
                return self.G.sample_from_image(
                    source_x,
                    z_c_spatial,
                    z_f,
                    steps=steps,
                    strength=strength,
                    seed=seed,
                    solver=solver,
                )
            return self.G.sample(
                z_c_spatial,
                z_f,
                steps=steps,
                xi_obs=xi_obs,
                seed=seed,
                solver=solver,
            )
        elif self.generator_type == "diffusion":
            if use_legacy and source_x is not None:
                # diffusion sample_from_image does not take a solver argument
                return self.G.sample_from_image(
                    source_x,
                    z_c_spatial,
                    z_f,
                    steps=steps,
                    strength=strength,
                    seed=seed,
                )
            return self.G.sample(z_c_spatial, z_f, steps=steps)
        return self.G(z_c_spatial, z_f)

    def encode_content(self, x):
        with torch.no_grad():
            return self.E_c(x)

    def encode_fingerprint(self, x):
        out = self.E_f(x)
        return out[0] if isinstance(out, tuple) else out
