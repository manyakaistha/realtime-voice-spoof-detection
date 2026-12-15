"""Shared fixtures. Tiny random backbones keep model tests independent of any download."""
from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch

torch.manual_seed(0)

REPO = Path(__file__).resolve().parents[1]


def tiny_wavlm():
    from transformers import WavLMConfig, WavLMModel

    cfg = WavLMConfig(
        hidden_size=32, num_hidden_layers=2, num_attention_heads=2, intermediate_size=64,
        conv_dim=(16, 16), conv_kernel=(10, 3), conv_stride=(5, 2), num_feat_extract_layers=2,
        num_conv_pos_embeddings=16, num_conv_pos_embedding_groups=2, num_buckets=8, max_bucket_distance=16,
        feat_extract_norm="layer", do_stable_layer_norm=True, mask_time_prob=0.0, mask_feature_prob=0.0,
        classifier_proj_size=16,
    )
    return WavLMModel(cfg).eval()


def tiny_wav2vec2():
    from transformers import Wav2Vec2Config, Wav2Vec2Model

    cfg = Wav2Vec2Config(
        hidden_size=32, num_hidden_layers=2, num_attention_heads=2, intermediate_size=64,
        conv_dim=(16, 16), conv_kernel=(10, 3), conv_stride=(5, 2), num_feat_extract_layers=2,
        num_conv_pos_embeddings=16, num_conv_pos_embedding_groups=2, feat_extract_norm="layer",
        do_stable_layer_norm=True, mask_time_prob=0.0, mask_feature_prob=0.0,
    )
    return Wav2Vec2Model(cfg).eval()


@pytest.fixture
def wave_batch():
    g = torch.Generator().manual_seed(1)
    wave = torch.randn(2, 8000, generator=g) * 0.05
    return wave, torch.ones_like(wave, dtype=torch.bool)


@pytest.fixture(scope="session")
def bundle_root():
    root = os.environ.get("RVSD_BUNDLE_DIR")
    if not root or not Path(root).is_dir():
        pytest.skip("RVSD_BUNDLE_DIR (directory with v14/ and v16/ bundles) not set")
    return Path(root)


@pytest.fixture(scope="session")
def hf_backbones_available():
    """Skip when the backbones cannot be resolved from the local Hugging Face cache."""
    try:
        from transformers import AutoModel

        for name in ("microsoft/wavlm-large", "facebook/wav2vec2-xls-r-300m"):
            AutoModel.from_pretrained(name, local_files_only=True)
    except Exception as exc:  # noqa: BLE001 - any resolution failure means "not available here"
        pytest.skip(f"HF backbones not in the local cache: {type(exc).__name__}")
