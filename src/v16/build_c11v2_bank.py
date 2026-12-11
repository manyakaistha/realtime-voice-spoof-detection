"""Build V16 Bank 2A: symmetric C11_v2 narrowband physical/VoIP/BT proxy bank (16,000 rows)."""
from __future__ import annotations

import argparse
import math
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torchaudio.functional as AF

from src.v14.data_prep import TarShardWriter
from src.v15.codec_bank import DATA_ROOT, SR, stable_hash

from .bank_common import atomic_write_json, finalize_and_verify_v16_bank, select_balanced_asvspoof5_train_pairs, write_bank_row
from .config import V15_SCRATCH_ROOT, V16_BANKS_DIR

SUBMODES = {
    1: "C11_voip_plc",
    2: "C11_teams_nc",
    3: "C11_bt_hfp",
    4: "C11_analog_reverb",
}


def _match_rms(orig: np.ndarray, proc: np.ndarray) -> np.ndarray:
    o = float(np.sqrt(np.mean(orig.astype(np.float64) ** 2) + 1e-12))
    p = float(np.sqrt(np.mean(proc.astype(np.float64) ** 2) + 1e-12))
    return (proc * (o / p)).astype(np.float32)


def _nb_resample_roundtrip(wave: np.ndarray) -> np.ndarray:
    t = torch.from_numpy(wave.astype(np.float32))
    nb = AF.resample(t, SR, 8000)
    wb = AF.resample(nb, 8000, SR).numpy()
    if len(wb) < len(wave):
        wb = np.pad(wb, (0, len(wave) - len(wb)))
    return wb[: len(wave)].astype(np.float32)


def _bandpass_300_3400(wave: np.ndarray) -> np.ndarray:
    x = torch.from_numpy(wave.astype(np.float32)).unsqueeze(0)
    n_fft = 1 << math.ceil(math.log2(max(2, len(wave))))
    freqs = torch.fft.rfftfreq(n_fft, d=1.0 / SR)
    bp = torch.sigmoid((freqs - 300.0) / 40.0) * torch.sigmoid((3400.0 - freqs) / 120.0)
    out = torch.fft.irfft(torch.fft.rfft(x, n=n_fft) * bp.unsqueeze(0), n=n_fft)[0, : len(wave)]
    return out.numpy().astype(np.float32)


def _apply_rir(wave: np.ndarray, rir_bank: torch.Tensor, rng: np.random.Generator) -> np.ndarray:
    if rir_bank.numel() == 0:
        return wave
    x = torch.from_numpy(wave.astype(np.float32)).unsqueeze(0)
    r = rir_bank[int(rng.integers(0, rir_bank.shape[0]))].unsqueeze(0)
    n_fft = 1 << math.ceil(math.log2(x.shape[1] + r.shape[1] - 1))
    conv = torch.fft.irfft(torch.fft.rfft(x, n=n_fft) * torch.fft.rfft(r, n=n_fft), n=n_fft)[0, : len(wave)].numpy()
    return _match_rms(wave, conv)


def _apply_musan(wave: np.ndarray, musan_bank: torch.Tensor, rng: np.random.Generator, snr_lo: float, snr_hi: float) -> np.ndarray:
    if musan_bank.numel() == 0:
        return wave
    m = musan_bank[int(rng.integers(0, musan_bank.shape[0]))].float().numpy() / 32768.0
    if len(m) < len(wave):
        m = np.tile(m, math.ceil(len(wave) / len(m)))
    off = int(rng.integers(0, max(1, len(m) - len(wave) + 1))) if len(m) > len(wave) else 0
    m = m[off : off + len(wave)].astype(np.float32)
    snr = float(rng.uniform(snr_lo, snr_hi))
    sig_rms = max(float(np.sqrt(np.mean(wave.astype(np.float64) ** 2))), 1e-5)
    noi_rms = max(float(np.sqrt(np.mean(m.astype(np.float64) ** 2))), 1e-5)
    return (wave + m * (sig_rms / noi_rms) * (10.0 ** (-snr / 20.0))).astype(np.float32)


def render_c11v2(wave: np.ndarray, q: int, utt_id: str, rir_bank: torch.Tensor, musan_bank: torch.Tensor) -> np.ndarray:
    rng = np.random.default_rng(stable_hash("c11v2", q, utt_id) & 0xFFFFFFFF)
    orig = np.asarray(wave, dtype=np.float32)
    x = orig.copy()
    if q == 1:
        # C11_voip_plc: 8 kHz roundtrip + 2-10% 20ms packet-loss bursts (repeat + crossfade) + 300-3400Hz BP
        x = _nb_resample_roundtrip(x)
        frame = 320  # 20ms at 16kHz
        n_frames = len(x) // frame
        p_loss = float(rng.uniform(0.02, 0.10))
        fade = np.linspace(0.0, 1.0, 32, dtype=np.float32)
        for fi in range(1, n_frames):
            if rng.random() < p_loss:
                s = fi * frame
                prev = x[s - frame : s]
                cur = x[s : s + frame].copy()
                if rng.random() < 0.65:
                    # PLC frame-repeat with cosine edge blend
                    rep = prev * 0.92
                    rep[:32] = prev[:32] * (1.0 - fade) + rep[:32] * fade
                    x[s : s + frame] = rep
                else:
                    # Silence concealment burst
                    x[s : s + frame] = cur * 0.05
        x = _bandpass_300_3400(x)
    elif q == 2:
        # C11_teams_nc: 8 kHz + RIR + MUSAN (6-18 dB) + spectral-gate / Wiener denoiser proxy
        x = _apply_rir(x, rir_bank, rng)
        x = _apply_musan(x, musan_bank, rng, 6.0, 18.0)
        x = _nb_resample_roundtrip(x)
        xt = torch.from_numpy(x)
        stft = torch.stft(xt, n_fft=512, hop_length=160, win_length=400, window=torch.hann_window(400), return_complex=True)
        mag = stft.abs()
        floor = torch.quantile(mag, 0.25, dim=-1, keepdim=True) * float(rng.uniform(1.1, 1.8))
        gain = ((mag.square() - floor.square()).clamp_min(0.0) / mag.square().clamp_min(1e-8)).clamp(0.08, 1.0)
        x = torch.istft(stft * gain, n_fft=512, hop_length=160, win_length=400, window=torch.hann_window(400), length=len(orig)).numpy()
    elif q == 3:
        # C11_bt_hfp: 8 kHz + 300-3400Hz BP + soft Hammerstein nonlinear mic/earpiece + 8-bit mu-law quantization
        x = _nb_resample_roundtrip(x)
        x = _bandpass_300_3400(x)
        rms = max(float(np.sqrt(np.mean(x ** 2))), 1e-4)
        u = np.clip(x / rms, -4.0, 4.0)
        c2 = float(rng.uniform(-0.08, 0.08))
        c3 = float(rng.uniform(-0.06, 0.02))
        x = _match_rms(orig, (u + c2 * (u ** 2) + c3 * (u ** 3)).astype(np.float32))
        xt = torch.from_numpy(np.clip(x, -1.0, 1.0))
        q_mu = AF.mu_law_encoding(xt, quantization_channels=256)
        x = AF.mu_law_decoding(q_mu, quantization_channels=256).numpy().astype(np.float32)
    elif q == 4:
        # C11_analog_reverb: RIR + MUSAN (8-20 dB) + 8kHz + analog BP + light gain drift
        x = _apply_rir(x, rir_bank, rng)
        x = _apply_musan(x, musan_bank, rng, 8.0, 20.0)
        x = _nb_resample_roundtrip(x)
        x = _bandpass_300_3400(x)
        gain = float(rng.uniform(0.75, 1.25))
        x = x * gain
    else:
        raise ValueError(f"Unsupported C11_v2 submode q={q}")

    x = np.clip(_match_rms(orig, x), -1.0, 1.0).astype(np.float32)
    if np.max(np.abs(x)) < 1e-4:
        raise RuntimeError(f"Silent output on {utt_id} q={q}")
    return x


def build_c11v2_bank(
    out_dir: Path = V16_BANKS_DIR / "v16-train-bank-c11v2",
    *,
    count_per_class: int = 8000,
    seed: int = 2026,
    data_root: Path = DATA_ROOT,
) -> dict:
    out_dir = Path(out_dir).resolve()
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"Destination exists and is non-empty: {out_dir}")
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    rir_bank = torch.load(V15_SCRATCH_ROOT / "v14_banks/rir_bank.pt", map_location="cpu", weights_only=True).float()
    musan_bank = torch.load(V15_SCRATCH_ROOT / "v14_banks/musan_bank.pt", map_location="cpu", weights_only=True)

    pairs, waves = select_balanced_asvspoof5_train_pairs(count_per_class, seed=seed, data_root=data_root)
    rows = []
    with tempfile.TemporaryDirectory(dir=out_dir.parent, prefix=".c11v2-") as tmp:
        stage = Path(tmp) / "bank"
        stage.mkdir()
        atomic_write_json(stage / "excluded_sources.json", {"sources": ["T_0000000502"]})
        writer = TarShardWriter(stage / "shards", "train_codec", base_dir=stage)
        try:
            for idx, (bf_src, sp_src) in enumerate(pairs):
                q = (idx % 4) + 1
                submode = SUBMODES[q]
                for src in (bf_src, sp_src):
                    rendered = render_c11v2(waves[src.utt_id], q, src.utt_id, rir_bank, musan_bank)
                    rows.append(
                        write_bank_row(
                            writer,
                            utt_id=src.utt_id,
                            speaker_id=src.speaker_id,
                            label=src.label,
                            attack_id=src.attack_id,
                            codec_family="C11_v2",
                            codec_q=q,
                            codec_name=submode,
                            actual_encoder=submode,
                            tool_version=f"v16-c11v2-torch{torch.__version__}",
                            target_kbps=8.0,
                            observed_kbps=8.0,
                            observed_bandwidth="NB",
                            sample_rate_enc=8000,
                            is_proxy=True,
                            wave=rendered,
                        )
                    )
                if (idx + 1) % 1000 == 0 or idx + 1 == len(pairs):
                    print(f"[C11_v2] rendered {idx + 1}/{len(pairs)} pairs ({len(rows)} rows)", flush=True)
        finally:
            writer.close()

        df = pd.DataFrame(rows).sort_values(["utt_id", "codec_family", "codec_q"]).reset_index(drop=True)
        df.to_parquet(stage / "train_codec_shards.parquet", index=False)
        res = finalize_and_verify_v16_bank(
            stage,
            "train_codec_shards.parquet",
            require_symmetric=True,
            metadata={"seed": seed, "submodes": SUBMODES, "splits": {"train": {"train_subset_frac": 1.0}}},
        )
        stage.rename(out_dir)
    print(f"[C11_v2] COMPLETE & VERIFIED at {out_dir}: {res['verify']}", flush=True)
    return res


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", type=Path, default=V16_BANKS_DIR / "v16-train-bank-c11v2")
    p.add_argument("--count-per-class", type=int, default=8000)
    p.add_argument("--seed", type=int, default=2026)
    args = p.parse_args()
    build_c11v2_bank(args.out_dir, count_per_class=args.count_per_class, seed=args.seed)
