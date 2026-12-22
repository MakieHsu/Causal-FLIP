"""Optional hook for a separately trained external validator (e.g. FusionDetect).

This repository does not contain FusionDetect training or inference code.
If a checkpoint / callable is provided at eval time, official scripts will
report external hit rates and (optionally) an external CLUB bound on the
same outputs as the internal validator. If nothing is provided, those
columns are omitted and the gap is recorded in PROTOCOL_P0.md.
"""

from __future__ import annotations

import importlib
import importlib.util
import os
from typing import Optional

import torch
import torch.nn as nn


class ExternalValidator(nn.Module):
    """Thin wrapper. `forward(x)` takes a [0, 1] BCHW tensor and returns logits."""

    def __init__(self, module: nn.Module):
        super().__init__()
        self.module = module
        self.module.eval()
        for p in self.module.parameters():
            p.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.module(x)

    @torch.no_grad()
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.forward(x)
        if isinstance(logits, (tuple, list)):
            logits = logits[0]
        return logits.argmax(dim=1)

    @torch.no_grad()
    def logits(self, x: torch.Tensor) -> torch.Tensor:
        out = self.forward(x)
        return out[0] if isinstance(out, (tuple, list)) else out

    @torch.no_grad()
    def features(self, x: torch.Tensor) -> Optional[torch.Tensor]:
        """Penultimate features if the module exposes `features` / `penultimate`."""
        if hasattr(self.module, "features"):
            return self.module.features(x)
        if hasattr(self.module, "penultimate"):
            return self.module.penultimate(x)
        return None


def _load_entry(spec: str):
    """Load an object from 'package.module:Attr' or 'path/to/file.py:Attr'."""
    if ":" not in spec:
        raise ValueError(
            "external validator entry must look like 'module:ClassName' or 'file.py:factory'"
        )
    loc, attr = spec.split(":", 1)
    if loc.endswith(".py") and os.path.isfile(loc):
        name = os.path.splitext(os.path.basename(loc))[0]
        uspec = importlib.util.spec_from_file_location(name, loc)
        mod = importlib.util.module_from_spec(uspec)
        assert uspec.loader is not None
        uspec.loader.exec_module(mod)
    else:
        mod = importlib.import_module(loc)
    obj = getattr(mod, attr)
    return obj


def load_external_validator(
    checkpoint: Optional[str] = None,
    entry: Optional[str] = None,
    device: Optional[torch.device] = None,
) -> Optional[ExternalValidator]:
    """Load an optional external validator.

    Supported forms:
      1. A TorchScript file (`torch.jit.load`) that maps [0,1] images to logits.
      2. `--external_entry module:factory` that returns an nn.Module; if
         `--external_checkpoint` is also given, `load_state_dict` is applied
         when the object is not already a fully constructed module with weights.

    Returns None when neither argument is provided.
    """
    if not checkpoint and not entry:
        return None
    device = device or torch.device("cpu")
    module = None
    if entry:
        obj = _load_entry(entry)
        module = obj() if callable(obj) and not isinstance(obj, nn.Module) else obj
        if checkpoint:
            try:
                state = torch.load(checkpoint, map_location=device, weights_only=False)
            except TypeError:
                state = torch.load(checkpoint, map_location=device)
            if isinstance(state, dict) and "model" in state:
                state = state["model"]
            if isinstance(state, dict):
                module.load_state_dict(state, strict=False)
    elif checkpoint:
        try:
            module = torch.jit.load(checkpoint, map_location=device)
        except Exception as exc:
            raise RuntimeError(
                "Could not load the external validator as TorchScript. "
                "Pass --external_entry module:factory along with the checkpoint. "
                f"Original error: {exc}"
            ) from exc
    if module is None:
        return None
    module.to(device)
    module.eval()
    return ExternalValidator(module)
