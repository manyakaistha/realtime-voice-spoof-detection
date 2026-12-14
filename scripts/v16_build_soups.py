"""Build verified weight-space WiSE-FT soups from compatible V14/V15/V16 checkpoints."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch

from src.v14.models.backbone_utils import resolve_backbone_name
from src.v16.config import BACKBONE_ALIASES

DEFAULT_SOUPS_DIR = Path("<EXTERNAL_VOLUME> volume/v16/soups")

DEFAULT_PAIRS: list[tuple[str, Path, Path, float]] = [
    (
        "v16-w4-soup-wavlm-v14-mhfa50",
        Path("<EXTERNAL_VOLUME> volume/v15/v14_frozen_ckpts/v14-w2-wavlmlarge-mhfa/best_model.pt"),
        Path("<EXTERNAL_VOLUME> volume/v16/kaggle_downloads/v16-w3-wavlmlarge-mhfa-ft/production/best_model.pt"),
        0.50,
    ),
    (
        "v16-w4-soup-wavlm-v14-w4v15",
        Path("<EXTERNAL_VOLUME> volume/v15/v14_frozen_ckpts/v14-w2-wavlmlarge-mhfa/best_model.pt"),
        Path("<EXTERNAL_VOLUME> volume/v16/kaggle_downloads/v16-w4-wavlmlarge-v15banks-ft/production/best_model.pt"),
        0.50,
    ),
    (
        "v16-w4-soup-aasist-v14-w3ep1",
        Path("<EXTERNAL_VOLUME> volume/v15/v14_frozen_ckpts/v14-w2-xlsr-aasist/best_model.pt"),
        Path("<EXTERNAL_VOLUME> volume/v16/kaggle_downloads/v16-w3-xlsr-aasist-ft/production/epoch_01.pt"),
        0.50,
    ),
    (
        "v16-w4-soup-nes2net-v14-w3ep1",
        Path("<EXTERNAL_VOLUME> volume/v15/v14_frozen_ckpts/v14-w3-xlsr-nes2net-hard/best_model.pt"),
        Path("<EXTERNAL_VOLUME> volume/v16/kaggle_downloads/v16-w3-xlsr-nes2net-ft/production/epoch_01.pt"),
        0.50,
    ),
]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _canon_backbone(raw: str | None) -> str:
    alias = BACKBONE_ALIASES.get(str(raw or "facebook/wav2vec2-xls-r-300m"), str(raw or "facebook/wav2vec2-xls-r-300m"))
    return resolve_backbone_name(alias)


def build_wise_ft_soup(name: str, path_a: Path, path_b: Path, alpha: float, out_dir: Path) -> dict:
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    pa, pb = Path(path_a).resolve(strict=True), Path(path_b).resolve(strict=True)
    ca = torch.load(pa, map_location="cpu", weights_only=False)
    cb = torch.load(pb, map_location="cpu", weights_only=False)
    for tag, ck in (("A", ca), ("B", cb)):
        if not isinstance(ck, dict):
            raise TypeError(f"{name}: checkpoint {tag} is not a dict")
        if ck.get("score_direction") != "higher_is_spoof":
            raise ValueError(f"{name}: checkpoint {tag} score_direction={ck.get('score_direction')!r}")

    if ca.get("arch") != cb.get("arch"):
        raise ValueError(f"{name}: arch mismatch {ca.get('arch')!r} != {cb.get('arch')!r}")
    if _canon_backbone(ca.get("backbone")) != _canon_backbone(cb.get("backbone")):
        raise ValueError(f"{name}: backbone mismatch {ca.get('backbone')!r} != {cb.get('backbone')!r}")
    if (ca.get("mode") or "lora") != (cb.get("mode") or "lora"):
        raise ValueError(f"{name}: mode mismatch {ca.get('mode')!r} != {cb.get('mode')!r}")
    if int(ca.get("lora_r") or 16) != int(cb.get("lora_r") or 16):
        raise ValueError(f"{name}: lora_r mismatch {ca.get('lora_r')!r} != {cb.get('lora_r')!r}")
    if str(ca.get("short_policy") or "xfa") != str(cb.get("short_policy") or "xfa"):
        raise ValueError(f"{name}: short_policy mismatch {ca.get('short_policy')!r} != {cb.get('short_policy')!r}")

    sda = ca.get("model_state_dict") or ca.get("state_dict")
    sdb = cb.get("model_state_dict") or cb.get("state_dict")
    if not sda or not sdb or set(sda.keys()) != set(sdb.keys()):
        raise ValueError(f"{name}: model_state_dict keys mismatch")

    merged = {}
    n_float = 0
    n_other = 0
    for k in sda:
        ta, tb = sda[k], sdb[k]
        if ta.shape != tb.shape:
            raise ValueError(f"{name}: shape mismatch on {k}: {tuple(ta.shape)} vs {tuple(tb.shape)}")
        if ta.is_floating_point():
            if not (torch.isfinite(ta).all() and torch.isfinite(tb).all()):
                raise FloatingPointError(f"{name}: non-finite input weights in {k}")
            t = ((1.0 - alpha) * ta.float() + alpha * tb.float()).to(ta.dtype)
            if not torch.isfinite(t).all():
                raise FloatingPointError(f"{name}: non-finite soup weights in {k}")
            merged[k] = t
            n_float += 1
        else:
            merged[k] = ta.clone()
            n_other += 1

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{name}.pt"
    payload = {
        "version": 16,
        "exp_id": name,
        "arch": ca["arch"],
        "backbone": _canon_backbone(ca.get("backbone")),
        "mode": ca.get("mode") or "lora",
        "lora_r": int(ca.get("lora_r") or 16),
        "short_policy": str(ca.get("short_policy") or "xfa"),
        "score_direction": "higher_is_spoof",
        "eval_mil_alpha": ca.get("eval_mil_alpha", cb.get("eval_mil_alpha")),
        "epoch": 0,
        "best_epoch": 0,
        "model_state_dict": merged,
        "soup_sources": [
            {"exp_id": ca.get("exp_id"), "path": str(pa), "sha256": _sha256(pa), "weight": float(1.0 - alpha)},
            {"exp_id": cb.get("exp_id"), "path": str(pb), "sha256": _sha256(pb), "weight": float(alpha)},
        ],
    }
    tmp = out_path.with_name(out_path.name + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(out_path)
    return {
        "name": name,
        "path": str(out_path),
        "sha256": _sha256(out_path),
        "arch": payload["arch"],
        "backbone": payload["backbone"],
        "n_float_tensors": n_float,
        "n_buffer_tensors": n_other,
        "alpha_b": float(alpha),
    }


def _parse_pair(spec: str) -> tuple[str, Path, Path, float]:
    name, rest = spec.split("=", 1)
    parts = rest.split(",")
    if len(parts) not in (2, 3):
        raise ValueError(f"Expected NAME=PATH_A,PATH_B[,ALPHA], got {spec!r}")
    alpha = float(parts[2]) if len(parts) == 3 else 0.50
    return name.strip(), Path(parts[0].strip()), Path(parts[1].strip()), alpha


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir", default=str(DEFAULT_SOUPS_DIR))
    p.add_argument("--pair", action="append", default=[], metavar="NAME=PATH_A,PATH_B[,ALPHA]")
    args = p.parse_args(argv)
    pairs = [_parse_pair(s) for s in args.pair] if args.pair else DEFAULT_PAIRS
    out_dir = Path(args.out_dir)
    manifest = []
    for name, pa, pb, alpha in pairs:
        info = build_wise_ft_soup(name, pa, pb, alpha, out_dir)
        manifest.append(info)
        print(f"SOUP {info['name']}: arch={info['arch']} sha256={info['sha256']} tensors={info['n_float_tensors']}+{info['n_buffer_tensors']}")
    (out_dir / "soups_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
