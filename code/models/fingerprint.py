import torch
import torch.nn as nn
import torch.nn.functional as F

class SpatialPyramidBranch(nn.Module):
    """
    Ultra-Fine 5-Scale Spatial Branch
    Uses 5 scales with different strides and dilation to capture pixel-to-global fingerprints.
    """
    def __init__(self, in_channels=3, base_channels=32):
        super().__init__()

        # Scale 1: Pixel Level (Stride 1) - High Freq
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, base_channels, 3, 1, 1), nn.ReLU(),
            nn.Conv2d(base_channels, base_channels, 3, 1, 1), nn.ReLU()
        )

        # Scale 2: Texture Level (Stride 2)
        self.conv2 = nn.Sequential(
            nn.Conv2d(base_channels, base_channels*2, 3, 2, 1), nn.ReLU(),
            nn.Conv2d(base_channels*2, base_channels*2, 3, 1, 1), nn.ReLU()
        )

        # Scale 3: Pattern Level (Stride 4)
        self.conv3 = nn.Sequential(
            nn.Conv2d(base_channels*2, base_channels*4, 3, 2, 1), nn.ReLU(),
            nn.Conv2d(base_channels*4, base_channels*4, 3, 1, 1), nn.ReLU()
        )

        # Scale 4: Part Level (Stride 8, Dilated)
        self.conv4 = nn.Sequential(
            nn.Conv2d(base_channels*4, base_channels*8, 3, 2, 1), nn.ReLU(),
            nn.Conv2d(base_channels*8, base_channels*8, 3, 1, 2, dilation=2), nn.ReLU()
        )

        # Scale 5: Global Level (Stride 16, Dilated)
        self.conv5 = nn.Sequential(
            nn.Conv2d(base_channels*8, base_channels*16, 3, 2, 1), nn.ReLU(),
            nn.Conv2d(base_channels*16, base_channels*16, 3, 1, 4, dilation=4), nn.ReLU()
        )

        self.pool = nn.AdaptiveAvgPool2d(1)

        # Attention Fusion
        total_channels = base_channels * (1 + 2 + 4 + 8 + 16)
        self.attn_fusion = nn.Sequential(
            nn.Linear(total_channels, total_channels // 2),
            nn.ReLU(),
            nn.Linear(total_channels // 2, total_channels),
            nn.Sigmoid()
        )
        self.out_dim = total_channels

    def forward(self, x):
        f1 = self.conv1(x)
        f2 = self.conv2(f1)
        f3 = self.conv3(f2)
        f4 = self.conv4(f3)
        f5 = self.conv5(f4)

        v1 = self.pool(f1).flatten(1)
        v2 = self.pool(f2).flatten(1)
        v3 = self.pool(f3).flatten(1)
        v4 = self.pool(f4).flatten(1)
        v5 = self.pool(f5).flatten(1)

        concat_feat = torch.cat([v1, v2, v3, v4, v5], dim=1)
        attn_weight = self.attn_fusion(concat_feat)

        return concat_feat * attn_weight

class FrequencyBranch(nn.Module):
    def __init__(self, in_channels=3, num_scales=2, out_channels=128):
        super().__init__()
        if isinstance(num_scales, int):
            base_scales = [8, 16, 32, 64]
            k = max(min(num_scales, len(base_scales)), 1)
            self.scales = base_scales[:k]
        else:
            self.scales = list(num_scales)
        self.convs = nn.ModuleList()
        per_scale = max(out_channels // len(self.scales), 1)
        for _ in self.scales:
            self.convs.append(
                nn.Sequential(
                    nn.Conv2d(in_channels * 2, 64, 3, 2, 1),
                    nn.ReLU(),
                    nn.Conv2d(64, per_scale, 3, 2, 1),
                    nn.ReLU(),
                )
            )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.out_dim = per_scale * len(self.scales)

    def forward(self, x):
        b, c, h, w = x.shape
        feats = []
        for idx, s in enumerate(self.scales):
            if s > h or s > w:
                continue
            patches = F.unfold(x, kernel_size=s, stride=s)
            patches = patches.view(b, c, s, s, -1)
            patches = patches.permute(0, 4, 1, 2, 3)
            patches = patches.reshape(-1, c, s, s)
            dct = torch.fft.fft2(patches, dim=(-2, -1))
            mag = torch.abs(dct)
            phase = torch.angle(dct)
            freq = torch.cat([mag, phase], dim=1)
            h_freq = self.convs[idx](freq)
            h_freq = self.pool(h_freq).flatten(1)
            h_freq = h_freq.view(b, -1, h_freq.shape[1]).mean(dim=1)
            feats.append(h_freq)
        if not feats:
            return x.new_zeros(b, self.out_dim)
        return torch.cat(feats, dim=1)

class SSLHead(nn.Module):
    """
    Projection head for Self-Supervised Learning (SimCLR style)
    Projects features to a space where cosine similarity is computed.
    """
    def __init__(self, in_dim, proj_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, in_dim),
            nn.ReLU(),
            nn.Linear(in_dim, proj_dim)
        )

    def forward(self, x):
        return F.normalize(self.net(x), dim=1)

class FingerprintNet(nn.Module):
    def __init__(
        self,
        dim=128,
        use_spatial_pyramid=True,
        use_freq=True,
        use_ssl=False,
        num_scales=2
    ):
        super().__init__()
        self.use_spatial_pyramid = use_spatial_pyramid
        self.use_freq = use_freq
        self.use_ssl = use_ssl

        feat_dim = 0

        # 1. Spatial Branch
        if use_spatial_pyramid:
            self.spatial = SpatialPyramidBranch(in_channels=3)
            feat_dim += self.spatial.out_dim
        else:
            # Fallback to simple encoder if pyramid disabled
            self.spatial = nn.Sequential(
                nn.Conv2d(3, 32, 3, 2, 1), nn.ReLU(),
                nn.Conv2d(32, 64, 3, 2, 1), nn.ReLU(),
                nn.Conv2d(64, 128, 3, 2, 1), nn.ReLU(),
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten()
            )
            feat_dim += 128

        # 2. Frequency Branch
        self.freq_branch = None
        if use_freq:
            self.freq_branch = FrequencyBranch(
                in_channels=3,
                num_scales=num_scales,
                out_channels=128
            )
            feat_dim += self.freq_branch.out_dim

        # Fusion
        self.fc = nn.Linear(feat_dim, dim)

        # 3. SSL Head
        self.ssl_head = None
        if use_ssl:
            self.ssl_head = SSLHead(dim, proj_dim=128)

    def forward(self, r):
        feats = []

        # Spatial
        x_spatial = self.spatial(r)
        feats.append(x_spatial)

        # Freq
        if self.use_freq and self.freq_branch is not None:
            x_freq = self.freq_branch(r)
            feats.append(x_freq)

        x = torch.cat(feats, dim=1)
        z_f = self.fc(x)

        if self.use_ssl:
            z_ssl = self.ssl_head(z_f)
            return z_f, z_ssl

        return z_f
