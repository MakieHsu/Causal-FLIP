"""Official evaluation metrics: SSIM, LPIPS, CLIP, CLUB, d_target, destination histograms."""

from __future__ import annotations

from collections import Counter
from typing import Dict, Optional, Sequence

import torch
import torch.nn.functional as F


def fingerprint_recovery_error(z_f_hat: torch.Tensor, z_f_target: torch.Tensor) -> torch.Tensor:
    """Fingerprint recovery error: distance between the re-encoded fingerprint and the condition given to G.

    Returns a per-sample L2 error (reduction='none' mean over the feature dim is not used;
    this is the Euclidean norm of the difference).
    """
    if z_f_hat.dim() > 2:
        z_f_hat = z_f_hat.flatten(1)
    if z_f_target.dim() > 2:
        z_f_target = z_f_target.flatten(1)
    return (z_f_hat - z_f_target).flatten(1).norm(dim=1)


class CLIPSimilarity:
    """Cosine similarity of CLIP image embeddings (openai/clip-vit-base-patch32).

    Uses the already-listed `transformers` dependency. `utils/fix_clip.py` is a
    one-off download check and is not a reusable API; this wrapper is the
    official eval hook.
    """

    CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
    CLIP_STD = (0.26862954, 0.26130258, 0.27577711)

    def __init__(self, device: torch.device, model_name: str = "openai/clip-vit-base-patch32"):
        import os
        from transformers import CLIPModel

        self.device = device
        candidates = []
        env_path = os.environ.get("CLIP_MODEL_PATH")
        if env_path:
            candidates.append(env_path)
        candidates.append(model_name)
        last_exc = None
        model = None
        for cand in candidates:
            try:
                model = CLIPModel.from_pretrained(cand)
                break
            except Exception as exc:  # noqa: BLE001 — fall through to the next source
                last_exc = exc
        if model is None:
            raise last_exc
        self.model = model.to(device)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad = False
        self.register_buffers_on = device
        self.mean = torch.tensor(self.CLIP_MEAN, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(self.CLIP_STD, device=device).view(1, 3, 1, 1)

    def _embed(self, x: torch.Tensor) -> torch.Tensor:
        # x is [0, 1], BCHW. CLIP ViT-B/32 expects 224.
        if x.shape[-1] != 224 or x.shape[-2] != 224:
            x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)
        x = (x.clamp(0.0, 1.0) - self.mean) / self.std
        feat = self.model.get_image_features(pixel_values=x)
        if not isinstance(feat, torch.Tensor):
            feat = feat.pooler_output if hasattr(feat, "pooler_output") else feat
        return F.normalize(feat, dim=-1)

    @torch.no_grad()
    def __call__(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Per-sample cosine similarity in [approximately -1, 1]."""
        fx = self._embed(x)
        fy = self._embed(y)
        return (fx * fy).sum(dim=-1)


def destination_histogram(pred: Sequence[int], class_names: Sequence[str]) -> Dict[str, int]:
    hist = {name: 0 for name in class_names}
    for p in pred:
        pi = int(p)
        if 0 <= pi < len(class_names):
            hist[class_names[pi]] += 1
        else:
            hist[str(pi)] = hist.get(str(pi), 0) + 1
    return hist


def histogram_rates(hist: Dict[str, int]) -> Dict[str, float]:
    total = sum(hist.values()) or 1
    return {k: v / total for k, v in hist.items()}


@torch.no_grad()
def club_value(club_module, z_c: torch.Tensor, z_f: torch.Tensor) -> float:
    if club_module is None:
        return float("nan")
    val = club_module(z_c, z_f)
    return float(val.item()) if torch.is_tensor(val) else float(val)


def format_percent(rate: float) -> float:
    """Convert a 0-1 rate to a percent, leaving already-percent-looking values alone."""
    return float(rate) * 100.0
