"""Shared helpers for the official paper-protocol (research snapshot).

These utilities implement the P0 training/eval contract:
- stable, source-stratified 80/20 splits with sorted file lists
- official ImageNet-style filtering of the real/ folder
- training-split prototypes and the four-source anonymization centroid
- official 20-step Euler 0→1 sampling with a recorded ξ_obs
"""

from __future__ import annotations

import json
import os
import random
import re
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import torch
from torch.utils.data import DataLoader, Dataset, Subset

OFFICIAL_MODELS = ["biggan", "glide", "progan", "real", "sd"]
SYNTHETIC_SOURCES = ["progan", "biggan", "glide", "sd"]
# Source manipulation directions (do not mix with fully random pairings).
TABLE3_TAMPER_DIRECTIONS = [
    ("progan", "biggan"),
    ("biggan", "glide"),
    ("glide", "sd"),
]
IMAGE_EXTS = (".png", ".jpg", ".jpeg")
# ImageNet filenames look like n01440764_10026.JPEG (synset id + underscore).
IMAGENET_NAME_RE = re.compile(r"^n\d+", re.IGNORECASE)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
REAL_CLASS_ALIASES = {"real", "imagenet"}


def is_image_file(name: str) -> bool:
    return name.lower().endswith(IMAGE_EXTS)


def is_official_real_file(path: str) -> bool:
    """Keep only ImageNet-style n*.jpg / n*.JPEG names; drop the 100 random extras."""
    return bool(IMAGENET_NAME_RE.match(os.path.basename(path)))


def is_real_class_name(name: str) -> bool:
    return str(name).lower() in REAL_CLASS_ALIASES or "real" in str(name).lower()


def resolve_model_classes(cfg: dict, data_root: Optional[str] = None) -> List[str]:
    models = None
    if cfg is not None:
        models = cfg.get("data", {}).get("models")
    if models:
        return list(models)
    if data_root and os.path.isdir(data_root):
        found = sorted(
            d for d in os.listdir(data_root) if os.path.isdir(os.path.join(data_root, d))
        )
        if found:
            return found
    return list(OFFICIAL_MODELS)


def real_index(model_classes: Sequence[str]) -> int:
    for i, name in enumerate(model_classes):
        if is_real_class_name(name):
            return i
    raise ValueError(
        f"Could not find a real/ImageNet class in {list(model_classes)}. "
        "Official protocol expects a folder named 'real'."
    )


def synthetic_indices(model_classes: Sequence[str]) -> List[int]:
    ridx = real_index(model_classes)
    return [i for i, name in enumerate(model_classes) if i != ridx and not is_real_class_name(name)]


def class_index(model_classes: Sequence[str], name: str) -> int:
    lowered = {str(n).lower(): i for i, n in enumerate(model_classes)}
    key = str(name).lower()
    if key not in lowered:
        raise KeyError(f"Class '{name}' not in {list(model_classes)}")
    return lowered[key]


def list_class_files(
    root: str,
    class_name: str,
    official_real_filter: bool = True,
) -> Tuple[List[str], int]:
    """Return sorted absolute paths for one class, plus the number of dropped extras."""
    folder = os.path.join(root, class_name)
    if not os.path.isdir(folder):
        return [], 0
    files = [f for f in os.listdir(folder) if is_image_file(f)]
    files.sort()
    dropped = 0
    if official_real_filter and is_real_class_name(class_name):
        kept = [f for f in files if is_official_real_file(f)]
        dropped = len(files) - len(kept)
        files = kept
    paths = [os.path.join(folder, f) for f in files]
    paths.sort()
    return paths, dropped


def collect_samples(
    root: str,
    model_classes: Sequence[str],
    official_real_filter: bool = True,
) -> Tuple[List[Tuple[str, int]], Dict[str, int]]:
    samples: List[Tuple[str, int]] = []
    dropped = {}
    for i, name in enumerate(model_classes):
        paths, n_drop = list_class_files(root, name, official_real_filter=official_real_filter)
        dropped[name] = n_drop
        for p in paths:
            samples.append((p, i))
    return samples, dropped


def _rel(path: str, root: str) -> str:
    return os.path.relpath(path, root).replace("\\", "/")


def stratified_split(
    samples: Sequence[Tuple[str, int]],
    data_root: str,
    model_classes: Sequence[str],
    seed: int,
    train_ratio: float = 0.8,
    shuffle: bool = True,
) -> dict:
    """Source-stratified 80/20 split. Files are sorted first so the split is stable."""
    by_class: Dict[int, List[str]] = {i: [] for i in range(len(model_classes))}
    for path, y in samples:
        by_class[int(y)].append(path)
    train_rel, test_rel = [], []
    counts = {}
    for i, name in enumerate(model_classes):
        paths = sorted(by_class[i], key=lambda p: _rel(p, data_root))
        if shuffle:
            rng = random.Random(int(seed) + 17 * (i + 1))
            rng.shuffle(paths)
        n = len(paths)
        n_train = int(round(n * float(train_ratio))) if n > 0 else 0
        n_train = max(0, min(n, n_train))
        train_paths = paths[:n_train]
        test_paths = paths[n_train:]
        train_rel.extend(_rel(p, data_root) for p in train_paths)
        test_rel.extend(_rel(p, data_root) for p in test_paths)
        counts[name] = {"total": n, "train": len(train_paths), "test": len(test_paths)}
    train_rel.sort()
    test_rel.sort()
    return {
        "protocol": "paper_protocol",
        "data_root": os.path.abspath(data_root),
        "models": list(model_classes),
        "real_idx": real_index(model_classes),
        "seed": int(seed),
        "train_ratio": float(train_ratio),
        "shuffle": bool(shuffle),
        "counts": counts,
        "train": train_rel,
        "test": test_rel,
    }


def save_split(split: dict, path: str) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(split, f, indent=2)
    return path


def load_split(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def resolve_split_file(path: Optional[str], run_dir: Optional[str] = None) -> Optional[str]:
    candidates = []
    if path:
        candidates.append(path)
    if run_dir:
        candidates.append(os.path.join(run_dir, "split.json"))
        candidates.append(os.path.join(os.path.dirname(run_dir), "split.json"))
    for c in candidates:
        if c and os.path.isfile(c):
            return c
    return None


def split_paths(split: dict, which: str, data_root: str) -> List[str]:
    rels = split[which]
    return [os.path.normpath(os.path.join(data_root, r)) for r in rels]


def subset_from_paths(dataset: Dataset, paths: Sequence[str]) -> Subset:
    """Select dataset indices whose sample paths are in `paths`."""
    wanted = {os.path.normpath(os.path.abspath(p)) for p in paths}
    samples = getattr(dataset, "samples", None)
    if samples is None:
        raise AttributeError("dataset must expose .samples as (path, label) pairs")
    indices = []
    for i, (p, _) in enumerate(samples):
        if os.path.normpath(os.path.abspath(p)) in wanted:
            indices.append(i)
    return Subset(dataset, indices)


def extract_zf(model, x: torch.Tensor) -> torch.Tensor:
    out = model.E_f(x)
    if isinstance(out, tuple):
        return out[0]
    return out


@torch.no_grad()
def compute_class_prototypes(
    model,
    dataset: Dataset,
    device: torch.device,
    num_classes: int,
    batch_size: int = 32,
    num_workers: int = 0,
) -> Dict[int, torch.Tensor]:
    """Mean fingerprint per class. Caller must pass the *training* split only."""
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    sums = {i: None for i in range(num_classes)}
    counts = {i: 0 for i in range(num_classes)}
    was_training = model.training
    model.eval()
    for batch in loader:
        x = batch[0].to(device)
        y = batch[1].to(device)
        z = extract_zf(model, x)
        for i in range(z.size(0)):
            yi = int(y[i])
            zi = z[i].detach()
            if sums[yi] is None:
                sums[yi] = zi.clone()
            else:
                sums[yi] = sums[yi] + zi
            counts[yi] += 1
    if was_training:
        model.train()
    prototypes = {}
    for i in range(num_classes):
        if counts[i] == 0 or sums[i] is None:
            continue
        prototypes[i] = (sums[i] / float(counts[i])).detach()
    return prototypes


def anonymization_centroid(
    prototypes: Dict[int, torch.Tensor],
    model_classes: Sequence[str],
) -> torch.Tensor:
    """Equal-weight mean of the four registered *synthetic* sources. Real is excluded."""
    syn = synthetic_indices(model_classes)
    missing = [model_classes[i] for i in syn if i not in prototypes]
    if missing:
        raise RuntimeError(f"Missing training-split prototypes for synthetic sources: {missing}")
    stacked = torch.stack([prototypes[i] for i in syn], dim=0)
    return stacked.mean(dim=0)


def record_xi_obs(x: torch.Tensor, generator: Optional[torch.Generator] = None) -> torch.Tensor:
    """Draw a single initial noise realization ξ_obs, one per input, same shape as x."""
    if generator is None:
        return torch.randn_like(x)
    return torch.randn(x.shape, device=x.device, dtype=x.dtype, generator=generator)


def official_generate(
    model,
    z_c: torch.Tensor,
    z_f: torch.Tensor,
    xi_obs: torch.Tensor,
    steps: Optional[int] = None,
    solver: str = "euler",
):
    """Paper-protocol generation: reuse ξ_obs, keep z_c, Euler (or Heun) from τ=0 to 1.

    This path must NOT use short-range sample_from_image / strength img2img.
    """
    if steps is None:
        steps = int(getattr(getattr(model, "G", None), "sample_steps", 20) or 20)
        if hasattr(model, "sample_steps") and model.sample_steps:
            steps = int(model.sample_steps)
    return model.generate(
        z_c,
        z_f,
        steps=int(steps),
        xi_obs=xi_obs,
        solver=solver,
        protocol="paper",
    )


def official_generate_train(
    model,
    z_c: torch.Tensor,
    z_f: torch.Tensor,
    xi_obs: torch.Tensor,
    steps: int,
    solver: str = "euler",
):
    """Differentiable official-path sampler used in stage-2 intervention losses."""
    return model.G.forward_sample(
        z_c, z_f, steps=int(steps), xi_obs=xi_obs, solver=solver
    )


def generator_cfg_from_config(cfg: dict) -> dict:
    """Prefer the yaml `flow:` section; fall back to `diffusion:` for legacy configs."""
    flow = cfg.get("flow") if cfg else None
    diff = cfg.get("diffusion") if cfg else None
    out = {}
    if isinstance(diff, dict):
        out.update(diff)
    if isinstance(flow, dict):
        out.update(flow)
    return out


def default_sample_steps(cfg: dict, fallback: int = 20) -> int:
    gcfg = generator_cfg_from_config(cfg or {})
    return int(gcfg.get("sample_steps", fallback) or fallback)


def default_solver(cfg: dict, fallback: str = "euler") -> str:
    gcfg = generator_cfg_from_config(cfg or {})
    return str(gcfg.get("solver", fallback) or fallback)


def build_model_from_config(cfg: dict, num_classes: int, device=None):
    from models.networks import StructuralDisentangleModel

    model_cfg = cfg.get("model", {})
    gen_cfg = generator_cfg_from_config(cfg)
    model = StructuralDisentangleModel(
        num_classes=num_classes,
        use_map_decoder=bool(model_cfg.get("use_map_decoder", False)),
        use_spatial_pyramid=model_cfg.get("use_spatial_pyramid", True),
        use_freq=model_cfg.get("use_freq", True),
        use_ssl=model_cfg.get("use_ssl", False),
        fp_dim=int(model_cfg.get("fp_dim", 128)),
        generator_type=model_cfg.get("generator_type", "flow"),
        diffusion_cfg=gen_cfg,
        flow_cfg=gen_cfg,
        normalize_content=model_cfg.get("normalize_content", True),
        sample_steps=int(gen_cfg.get("sample_steps", 20) or 20),
    )
    if device is not None:
        model = model.to(device)
    return model


def load_checkpoint_state(path: str, map_location="cpu"):
    try:
        ckpt = torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        ckpt = torch.load(path, map_location=map_location)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    if isinstance(state, dict) and state and list(state.keys())[0].startswith("module."):
        state = {k[7:]: v for k, v in state.items()}
    return ckpt, state


def set_seed(seed: int) -> None:
    random.seed(int(seed))
    try:
        import numpy as np

        np.random.seed(int(seed))
    except Exception:
        pass
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def validate_stage_epochs(cfg: dict) -> Tuple[int, int, int]:
    train = cfg.get("train", {})
    epochs = int(train.get("epochs", 50))
    s1 = int(train.get("stage1_epochs", 25))
    s2 = int(train.get("stage2_epochs", 25))
    if s1 < 0 or s2 < 0:
        raise ValueError(f"stage1_epochs and stage2_epochs must be >= 0, got {s1}, {s2}")
    if s1 + s2 != epochs:
        raise ValueError(
            f"train.stage1_epochs ({s1}) + train.stage2_epochs ({s2}) "
            f"must equal train.epochs ({epochs})"
        )
    return epochs, s1, s2


def predict_label(model, x: torch.Tensor) -> torch.Tensor:
    z = extract_zf(model, x)
    logits = model.D_fp(z)
    return logits.argmax(dim=1)


def predict_logits(model, x: torch.Tensor) -> torch.Tensor:
    z = extract_zf(model, x)
    return model.D_fp(z)
