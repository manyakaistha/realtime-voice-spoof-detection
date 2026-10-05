"""V9: complementary WavLM and linear-frequency spectrogram detectors.

The two heads must each solve the bona fide/spoof task. Their raw logit margins
are fused at utterance level, avoiding saturated softmax probabilities.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import WavLMModel

from config import (AUX_WEIGHT, LABEL_SMOOTHING, LORA_ALPHA, LORA_LAYERS,
                    SSL_FEATURE_LAYERS,
                    LORA_R, WAVLM_NAME, MODEL_VARIANT)


class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, out_channels), nn.GELU(),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(8, out_channels), nn.GELU(),
        )
        self.skip = nn.Conv2d(in_channels, out_channels, 1, stride=2, bias=False)

    def forward(self, x):
        return self.layers(x) + self.skip(x)


class SpectralDetector(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("window", torch.hann_window(512), persistent=False)
        self.encoder = nn.Sequential(ConvBlock(1, 16), ConvBlock(16, 32),
                                     ConvBlock(32, 64), ConvBlock(64, 128))
        self.head = nn.Sequential(nn.Linear(256, 128), nn.GELU(),
                                  nn.Dropout(0.3), nn.Linear(128, 1))

    def forward(self, wave):
        # Keep FFT and log operations in float32 under CUDA mixed precision.
        with torch.autocast("cuda", enabled=False):
            spectrum = torch.stft(wave.float(), n_fft=512, hop_length=160,
                                  win_length=512, window=self.window,
                                  return_complex=True)
            spec = torch.log(spectrum.abs().clamp_min(1e-5)).unsqueeze(1)
            spec = (spec - spec.mean(dim=(2, 3), keepdim=True)) / \
                   spec.std(dim=(2, 3), keepdim=True).clamp_min(0.1)
        if self.training:
            # Per-example independent frequency/time masks. Only one mask of each
            # type, with modest width so narrow-band spoof cues can survive.
            for i in range(spec.shape[0]):
                if torch.rand(()) < 0.5:
                    width = int(torch.randint(1, 17, ()).item())
                    start = int(torch.randint(0, spec.shape[2] - width + 1, ()).item())
                    spec[i, :, start:start + width, :] = 0
                if torch.rand(()) < 0.5:
                    width = int(torch.randint(1, 33, ()).item())
                    start = int(torch.randint(0, spec.shape[3] - width + 1, ()).item())
                    spec[i, :, :, start:start + width] = 0
        features = self.encoder(spec)
        pooled = torch.cat((features.mean(dim=(2, 3)),
                            features.std(dim=(2, 3)).clamp_min(1e-5)), dim=1)
        return self.head(pooled).squeeze(1)


def normalize_ssl_wave(wave):
    # Match WavLM feature-extractor zero-mean/unit-variance preprocessing.
    with torch.autocast("cuda", enabled=False):
        wave = wave.float()
        return (wave - wave.mean(dim=-1, keepdim=True)) / torch.sqrt(
            wave.var(dim=-1, keepdim=True, unbiased=False) + 1e-7)


class SSLDetector(nn.Module):
    def __init__(self, pretrained=WAVLM_NAME):
        super().__init__()
        backbone = WavLMModel.from_pretrained(pretrained)
        for parameter in backbone.parameters():
            parameter.requires_grad = False
        self.wavlm = get_peft_model(backbone, LoraConfig(
            r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=0.0,
            target_modules=["intermediate_dense", "output_dense"], layers_to_transform=LORA_LAYERS,
            bias="none"))
        self.layer_logits = nn.Parameter(torch.zeros(len(SSL_FEATURE_LAYERS)))
        self.head = nn.Sequential(nn.LayerNorm(1536), nn.Linear(1536, 256),
                                  nn.GELU(), nn.Dropout(0.3), nn.Linear(256, 1))

    def forward(self, wave):
        # Frozen WavLM runs without pretrained dropout. PEFT LoRA remains
        # differentiable even while the module is in eval mode.
        self.wavlm.eval()
        states = self.wavlm(normalize_ssl_wave(wave), output_hidden_states=True).hidden_states
        weights = F.softmax(self.layer_logits, dim=0)
        h = sum(weight * states[layer] for weight, layer in
                zip(weights, SSL_FEATURE_LAYERS))
        if self.training:
            # Mask localized latent cues so the SSL head cannot rely on one
            # short artifact or a narrow group of channels.
            mask = torch.ones_like(h)
            for i in range(h.shape[0]):
                if torch.rand(()) < 0.5:
                    width = int(torch.randint(min(5, h.shape[1]),
                                              min(20, h.shape[1]) + 1, ()).item())
                    start = int(torch.randint(0, h.shape[1] - width + 1, ()).item())
                    mask[i, start:start + width, :] = 0
                if torch.rand(()) < 0.5:
                    width = int(torch.randint(min(16, h.shape[2]),
                                              min(64, h.shape[2]) + 1, ()).item())
                    start = int(torch.randint(0, h.shape[2] - width + 1, ()).item())
                    mask[i, :, start:start + width] = 0
            h = h * mask
        pooled = torch.cat((h.mean(dim=1), h.std(dim=1).clamp_min(1e-5)), dim=1)
        return self.head(pooled).squeeze(1)


class DetectorV9(nn.Module):
    def __init__(self, pretrained=WAVLM_NAME, variant=MODEL_VARIANT):
        super().__init__()
        if variant not in {"fusion", "ssl"}:
            raise ValueError(variant)
        self.variant = variant
        self.ssl = SSLDetector(pretrained)
        self.spectral = SpectralDetector() if variant == "fusion" else None

    def forward(self, wave):
        ssl_score = self.ssl(wave)
        spectral_score = self.spectral(wave) if self.spectral is not None else ssl_score
        return {"ssl": ssl_score, "spectral": spectral_score,
                "fused": (ssl_score + spectral_score) / 2, "variant": self.variant}


def training_loss(output, labels):
    target = labels.float() * (1 - LABEL_SMOOTHING) + LABEL_SMOOTHING / 2
    bce = F.binary_cross_entropy_with_logits
    if output.get("variant") == "ssl":
        return bce(output["ssl"], target)
    fused = bce(output["fused"], target)
    auxiliary = bce(output["ssl"], target) + bce(output["spectral"], target)
    return fused + AUX_WEIGHT * auxiliary


def trainable_state(model):
    names = {name for name, param in model.named_parameters() if param.requires_grad}
    return {name: value.detach().cpu() for name, value in model.state_dict().items()
            if name in names}


def load_trainable_state(model, state):
    missing, unexpected = model.load_state_dict(state, strict=False)
    trainable = {name for name, param in model.named_parameters() if param.requires_grad}
    if unexpected or trainable.intersection(missing):
        raise RuntimeError(f"Checkpoint mismatch: unexpected={unexpected}, "
                           f"missing_trainable={trainable.intersection(missing)}")
