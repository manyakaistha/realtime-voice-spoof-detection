"""Checkpoint IO for the LoRA + head weights.

Checkpoints store only the trainable tensors (LoRA adapters, per-layer LayerNorms and the head); the
frozen backbone is re-fetched from Hugging Face. A literal ``load_state_dict(strict=True)`` on the bare
checkpoint would therefore always fail on the missing base keys. :func:`load_trainable_state` instead
requires the checkpoint keys to equal the model's trainable keys exactly (same shapes), merges them over
the model's own state and loads that merged dict with ``strict=True``.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import torch
from torch import nn

from ..constants import BACKBONE_ALIASES, SUPPORTED_ARCHS
from .backbones import SSLDetector


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def trainable_keys(model: nn.Module) -> set[str]:
    return {name for name, p in model.named_parameters() if p.requires_grad}


def load_trainable_state(model: nn.Module, state: dict[str, torch.Tensor]) -> None:
    expected = trainable_keys(model)
    got = set(state)
    if got != expected:
        raise RuntimeError(
            f"Checkpoint keys differ from the model's trainable keys: "
            f"missing={sorted(expected - got)[:8]}, unexpected={sorted(got - expected)[:8]}"
        )
    own = model.state_dict()
    bad = [k for k in state if tuple(state[k].shape) != tuple(own[k].shape)]
    if bad:
        raise RuntimeError(f"Checkpoint shape mismatch for {bad[:8]}")
    model.load_state_dict({**own, **state}, strict=True)


def read_checkpoint(path: str | Path) -> dict:
    saved = torch.load(path, map_location="cpu", weights_only=False)  # trusted, SHA-256 checked by caller
    if not isinstance(saved, dict) or "model_state_dict" not in saved:
        raise ValueError(f"{path}: not a detector checkpoint")
    if saved.get("score_direction") != "higher_is_spoof":
        raise ValueError(f"{path}: score_direction must be higher_is_spoof")
    if saved.get("arch") not in SUPPORTED_ARCHS:
        raise ValueError(f"{path}: unsupported arch {saved.get('arch')!r}")
    if saved.get("mode", "lora") != "lora":
        raise ValueError(f"{path}: only LoRA checkpoints are supported")
    return saved


def build_from_checkpoint(saved: dict, *, backbone: nn.Module | None = None) -> SSLDetector:
    name = str(saved["backbone"])
    model = SSLDetector(
        arch=saved["arch"],
        backbone_name=BACKBONE_ALIASES.get(name, name),
        backbone=backbone,
        lora_r=int(saved.get("lora_r", 16)),
    )
    load_trainable_state(model, saved["model_state_dict"])
    return model.eval()
