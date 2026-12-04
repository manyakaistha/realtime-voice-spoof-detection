"""Build protocol-matched ASVspoof 5 codec views with checked encoder provenance."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import ctypes
from ctypes.util import find_library
from dataclasses import asdict, dataclass
import errno
from functools import cache
import hashlib
from importlib.metadata import version as package_version
from itertools import chain
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from time import perf_counter
from typing import Iterable

ROOT = Path("<EXTERNAL_VOLUME> volume/v15")
TMP_ROOT = ROOT / "tmp"
DATA_ROOT = Path(__file__).resolve().parents[2] / "audio_deepfake_datasets/ASVspoof_5"
os.environ["WANDB_MODE"] = "offline"
os.environ.setdefault("TMPDIR", str(TMP_ROOT))
os.environ.setdefault("TORCH_HOME", str(ROOT / "torch_cache"))
os.environ.setdefault("HF_HOME", str(ROOT / "hf_cache"))
sys.dont_write_bytecode = True

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torchaudio.functional as AF

from src.v14.data_prep import TarShardWriter, _apply_deterministic_acoustic_proxy, _encode_flac_bytes
from src.v14.config import DEFAULT_WANDB_PROJECT

SR = 16000
ENCODEC_CHECKPOINT = "encodec_24khz-d7cc33bc.th"
ENCODEC_SHA256 = "d7cc33bcf1aad7f2dad9836f36431530744abeace3ca033005e3290ed4fa47bf"
MIMI_ID = "kyutai/mimi"
MIMI_REVISION = "89091b3e466eb6a9d11e537bf26b144f194978f7"
DAC_PYTHON = ROOT / "venv_codecs/bin/python"
DAC_WEIGHT = "weights_16khz_8kbps_0.0.5.pth"
DAC_URL = "https://github.com/descriptinc/descript-audio-codec/releases/download/0.0.5/weights_16khz.pth"
CACHE_TIMEOUT = 600
PROTOCOLS = {"train": "ASVspoof5.train.tsv", "dev": "ASVspoof5.dev.track_1.tsv"}
AUDIO_DIRS = {"train": "train/flac_T", "dev": "dev/flac_D"}
CODEC_NAMES = {
    "C01": "opus_wb", "C02": "amr_wb", "C03": "speex_wb", "C04": "encodec_wb",
    "C05": "mp3_wb", "C06": "m4a_wb", "C07": "mp3_encodec_wb", "C08": "opus_nb",
    "C09": "amr_nb", "C10": "speex_nb", "C11_proxy": "C11_proxy", "dac": "dac", "mimi": "mimi",
}
SINGLE_RATES = {
    "C01": (6, 12, 18, 24, 30),
    "C03": (5.75, 9.8, 16.8, 23.8, 34.2),
    "C04": (1.5, 3.0, 6.0, 12.0, 24.0),
    "C06": (16, 32, 64, 96, 128),
    "C08": (4, 8, 12, 16, 20),
    "C10": (3.95, 5.95, 11, 18.2, 24.6),
}
MP3_BINS = ((48, 56, 64, 80), (96, 112), (128,), (192,), (224, 256))
AMR_MODES = {
    "C02": {1: (6.60, 0), 2: (8.85, 1), 3: (14.25, 3), 4: (18.25, 5), 5: (23.05, 7)},
    "C09": {1: (4.75, 0), 2: (6.7, 3), 3: (7.95, 5), 4: (10.2, 6), 5: (12.2, 7)},
}
C7_MATRIX = (
    (1, 2, 2, 2, 3),
    (2, 2, 2, 3, 4),
    (2, 2, 3, 4, 4),
    (2, 3, 4, 4, 4),
    (3, 4, 4, 4, 5),
)
EXPECTED_ENCODERS = {
    "C01": {"libopus"}, "C02": {"libvo_amrwbenc"}, "C03": {"speexenc", "libspeex"},
    "C04": {"encodec"}, "C05": {"libmp3lame"}, "C06": {"aac"},
    "C07": {"libmp3lame+encodec"}, "C08": {"libopus"},
    "C09": {"libopencore_amrnb"}, "C10": {"speexenc", "libspeex"},
    "C11_proxy": {"v14_rir_musan_bandpass"}, "dac": {"dac"}, "mimi": {"MimiModel"},
}
IDENTITY_COLUMNS = ("utt_id", "speaker_id", "label", "attack_id")
REQUIRED_COLUMNS = (
    *IDENTITY_COLUMNS, "codec_family", "codec_q", "mp3_q", "encodec_q", "codec_name",
    "actual_encoder", "tool_version", "target_kbps", "observed_kbps", "observed_bandwidth",
    "sample_rate_enc", "is_proxy", "source_duration_sec", "decoded_duration_sec",
    "delay_trimmed_samples", "output_sha256", "shard_path", "byte_offset", "byte_length",
    "num_frames", "sample_rate", "duration_sec",
)
OPUS_6K_NOTE = "The 6 kbps wideband-input route can emit narrowband payloads despite the 8 kHz cutoff."
OFFLINE_MODES = ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "V15_CODECS_OFFLINE")
DEV_PARTITIONS = ("ckpt", "cal_0", "cal_1", "cal_2", "cal_3", "cal_4")
DEV_PARTITION_FOLDS = {"ckpt": -1, **{f"cal_{fold}": fold for fold in range(5)}}


def stable_hash(*parts: object) -> int:
    data = json.dumps(parts, separators=(",", ":")).encode()
    return int.from_bytes(hashlib.sha256(data).digest()[:8], "big")


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path: Path, payload: dict) -> None:
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, prefix=f".{path.name}-",
                                     delete=False, encoding="utf-8") as file:
        temp = Path(file.name)
        try:
            json.dump(payload, file, indent=2, sort_keys=True, allow_nan=False)
            file.write("\n")
            file.flush()
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)


def under_root(path: Path) -> Path:
    resolved = path.resolve()
    if not resolved.is_relative_to(ROOT.resolve()):
        raise ValueError(f"V15 outputs must be under {ROOT}: {resolved}")
    return resolved


def _run(*args: object, timeout: int = 90, **options) -> subprocess.CompletedProcess:
    command = [str(arg) for arg in args]
    for attempt in range(3):
        try:
            return subprocess.run(command, capture_output=True, check=True, timeout=timeout, **options)
        except subprocess.CalledProcessError as error:
            if error.returncode < 0 and attempt < 2:
                time.sleep(0.2 * (attempt + 1))
                continue
            stderr = error.stderr.decode(errors="replace") if isinstance(error.stderr, bytes) else error.stderr
            raise RuntimeError(f"{command[0]} exited {error.returncode}: {stderr.strip()}") from error
        except (OSError, subprocess.TimeoutExpired) as error:
            raise RuntimeError(f"{command[0]} failed: {error}") from error


@cache
def _tool(name: str, *, required: bool = True) -> str | None:
    path = shutil.which(name)
    if path is None:
        homebrew = Path("/opt/homebrew/bin") / name
        if homebrew.is_file() and os.access(homebrew, os.X_OK):
            path = str(homebrew)
    if required and path is None:
        raise RuntimeError(f"Required codec tool unavailable: {name}")
    return path


@cache
def _ffmpeg_inventory() -> tuple[str, frozenset[str]]:
    ffmpeg = _tool("ffmpeg")
    version = _run(ffmpeg, "-version", text=True).stdout.splitlines()[0]
    listing = _run(ffmpeg, "-hide_banner", "-encoders", text=True).stdout
    encoders = frozenset(re.findall(r"^\s*A\S{5}\s+(\w+)\s", listing, re.MULTILINE))
    return version, encoders


def _require_ffmpeg_encoder(encoder: str) -> str:
    version, encoders = _ffmpeg_inventory()
    if encoder not in encoders:
        raise RuntimeError(f"{version} lacks required encoder {encoder}")
    return version


def _ffmpeg(*args: object, **options) -> subprocess.CompletedProcess:
    return _run(_tool("ffmpeg"), "-y", "-nostdin", "-hide_banner", "-loglevel", "error",
                "-threads", "1", *args, **options)


def _probe(path: Path, *, packets: str = "") -> dict:
    args = ["-select_streams", "a:0", "-show_streams"]
    if packets == "first":
        args += ["-read_intervals", "%+#1", "-show_packets"]
    elif packets == "all":
        args += ["-show_packets", "-show_data"]
    return json.loads(_run(_tool("ffprobe"), "-v", "error", *args, "-of", "json", path).stdout)


def _stream(probe: dict, codec: str, rate: int) -> dict:
    streams = probe.get("streams", [])
    if len(streams) != 1:
        raise RuntimeError(f"Expected one {codec} audio stream, got {streams}")
    info = streams[0]
    got = (info.get("codec_name"), info.get("channels"), int(info.get("sample_rate", 0)))
    if got != (codec, 1, rate):
        raise RuntimeError(f"Expected {codec}, mono {rate} Hz, got {got}")
    return info


def _packet_configs(probe: dict) -> list[int]:
    packets = probe.get("packets", [])
    if not packets:
        raise RuntimeError("Opus stream contains no audio packets")
    return sorted({int(packet["data"].split()[1][:2], 16) >> 3 for packet in packets})


def opus_packet_configs(path: Path) -> list[int]:
    """Return unique RFC 6716 packet TOC configurations from an Ogg Opus file."""
    return _packet_configs(_probe(path, packets="all"))


def _opus_bandwidth(config: int) -> str:
    if config < 12:
        return ("NB", "MB", "WB")[config // 4]
    if config < 16:
        return "SWB" if config < 14 else "FB"
    return ("NB", "WB", "SWB", "FB")[(config - 16) // 4]


def _observed_rate(stream: dict) -> float:
    kbps = float(stream.get("bit_rate", 0)) / 1000
    if not math.isfinite(kbps) or kbps <= 0:
        raise RuntimeError(f"ffprobe did not report a positive bitrate: {stream}")
    return kbps


def _initial_skip(probe: dict, encoded_rate: int) -> int:
    first = next(iter(probe.get("packets", [])), {})
    skip = sum(int(item.get("skip_samples", 0)) for item in first.get("side_data_list", []))
    return round(skip * SR / encoded_rate)


def _validate_wave(wave: np.ndarray, description: str) -> np.ndarray:
    wave = np.asarray(wave, dtype=np.float32)
    if wave.ndim != 1 or not len(wave) or not np.isfinite(wave).all() or not np.any(wave):
        raise ValueError(f"{description}: expected finite, non-silent mono audio")
    return wave


def read_source_flac(path: Path) -> np.ndarray:
    try:
        with sf.SoundFile(path) as file:
            if file.format != "FLAC" or file.samplerate != SR or file.channels not in (1, 2):
                raise ValueError("expected a 16 kHz mono or stereo FLAC")
            wave = file.read(dtype="float32", always_2d=True)
            if len(wave) != file.frames:
                raise ValueError(f"decoded {len(wave)} of {file.frames} declared frames")
        if not np.isfinite(wave).all():
            raise ValueError("non-finite samples")
        return _validate_wave(wave.mean(axis=1), str(path))
    except (OSError, RuntimeError, ValueError) as error:
        raise ValueError(f"Invalid source FLAC {path}: {error}") from error


def _resample(wave: np.ndarray, rate: int) -> np.ndarray:
    if rate == SR:
        return wave
    return AF.resample(torch.from_numpy(wave), SR, rate).numpy()


def _align(wave: np.ndarray, frames: int, *, delay: int = 0) -> np.ndarray:
    wave = wave[delay:]
    if frames - 8 <= len(wave) < frames and len(wave):
        # Non-multiple sample counts can round down by a few samples (<= 0.5 ms) at narrowband resampling boundaries.
        wave = np.pad(wave, (0, frames - len(wave)))
    if not frames <= len(wave) <= frames + SR // 10:
        raise RuntimeError(f"Unexpected decoded length {len(wave)} for {frames} source samples")
    aligned = _validate_wave(wave[:frames], "decoded audio").clip(-1, 1)
    if np.max(np.abs(aligned)) < 1 / 32768:
        raise RuntimeError("Decoded audio would be silent after 16-bit FLAC encoding")
    return aligned


def _decode_ffmpeg(path: Path) -> np.ndarray:
    result = _ffmpeg("-i", path, "-map", "0:a:0", "-ac", "1", "-ar", SR,
                     "-c:a", "pcm_f32le", "-f", "f32le", "pipe:1")
    return np.frombuffer(result.stdout, dtype="<f4").copy()


@dataclass(frozen=True)
class Condition:
    codec_family: str
    codec_q: int = 0
    mp3_q: int = 0
    encodec_q: int = 0

    @classmethod
    def tandem(cls, mp3_q: int, encodec_q: int) -> Condition:
        if mp3_q not in range(1, 6) or encodec_q not in range(1, 6):
            raise ValueError("C07 stage qualities must both be in 1–5")
        return cls("C07", C7_MATRIX[mp3_q - 1][encodec_q - 1], mp3_q, encodec_q)

    @property
    def key(self) -> str:
        return f"{self.codec_family}:{self.codec_q}:{self.mp3_q}:{self.encodec_q}"

    @property
    def is_proxy(self) -> bool:
        return self.codec_family == "C11_proxy" or (self.codec_family, self.codec_q) == ("C09", 3)

    @property
    def codec_name(self) -> str:
        if (self.codec_family, self.codec_q) == ("C09", 3):
            return "C09_proxy_7950"
        return CODEC_NAMES[self.codec_family]


def conditions(*, allow_amrnb_q3_proxy: bool = False, include_held_neural: bool = False,
               include_c11_proxy: bool = True, families: Iterable[str] | None = None) -> list[Condition]:
    allowed = set(CODEC_NAMES)
    if families is not None:
        allowed = {str(name).strip() for name in families if str(name).strip()}
        unknown = sorted(allowed - set(CODEC_NAMES))
        if not allowed or unknown:
            raise ValueError(f"Invalid codec family selection: {sorted(allowed)} (unknown: {unknown})")
    result = []
    for family in CODEC_NAMES:
        if family not in allowed:
            continue
        if family == "C07":
            result.extend(Condition.tandem(mp3_q, eq) for mp3_q in range(1, 6) for eq in range(1, 6))
        elif family == "C11_proxy":
            if include_c11_proxy:
                result.append(Condition(family))
        elif family in ("dac", "mimi"):
            if include_held_neural:
                result.append(Condition(family))
        else:
            result.extend(Condition(family, q) for q in range(1, 6)
                          if allow_amrnb_q3_proxy or (family, q) != ("C09", 3))
    if not result:
        raise ValueError("Codec family filter produced no enabled conditions")
    return result


def _metadata(encoder: str, version: str, target: float, observed: float,
              band: str, rate: int, *, delay: int = 0, **extra) -> dict:
    return {
        "actual_encoder": encoder, "tool_version": version, "target_kbps": float(target),
        "observed_kbps": float(observed), "observed_bandwidth": band, "sample_rate_enc": rate,
        "delay_trimmed_samples": delay, "pad_samples_input": 0, **extra,
    }


def _ffmpeg_roundtrip(wave: np.ndarray, condition: Condition, utt_id: str, scratch: Path) -> tuple[np.ndarray, dict]:
    family, q = condition.codec_family, condition.codec_q
    if family in ("C01", "C08"):
        rate, encoder, codec, extension = (SR if family == "C01" else 8000), "libopus", "opus", ".ogg"
        target = SINGLE_RATES[family][q - 1]
        args = ["-cutoff", rate // 2, "-vbr", "off", "-frame_duration", 20]
    elif family == "C05":
        rate, encoder, codec, extension = 32000, "libmp3lame", "mp3", ".mp3"
        options = MP3_BINS[q - 1]
        target = options[stable_hash(utt_id, q) % len(options)]
        args = ["-write_xing", 1]
    else:
        rate, encoder, codec, extension = (32000 if q == 5 else SR), "aac", "aac", ".m4a"
        target = SINGLE_RATES[family][q - 1]
        args = ["-profile:a", "aac_low"]
    version = _require_ffmpeg_encoder(encoder)
    encoded = scratch / f"encoded{extension}"
    _ffmpeg("-f", "f32le", "-ar", SR, "-ac", "1", "-i", "pipe:0", "-ar", rate,
            "-c:a", encoder, "-b:a", f"{target}k", *args, encoded,
            input=wave.astype("<f4", copy=False).tobytes())
    probe = _probe(encoded, packets="all" if codec == "opus" else "first")
    stream_rate = 48000 if codec == "opus" else rate
    stream = _stream(probe, codec, stream_rate)
    configs, note = [], ""
    if codec == "opus":
        configs = _packet_configs(probe)
        if family == "C08" and any(_opus_bandwidth(config) != "NB" for config in configs):
            raise RuntimeError(f"C08 expected narrowband Opus TOC configurations, got {configs}")
        bands = {_opus_bandwidth(config) for config in configs}
        band = "+".join(sorted(bands))
        if family == "C01" and q == 1:
            note = OPUS_6K_NOTE
        elif family == "C08" and any(config >= 16 for config in configs):
            note = "RFC 6716 TOC 16–19 represents narrowband CELT."
        packets = probe["packets"]
        observed = sum(int(packet["size"]) for packet in packets) * 8 / (20 * len(packets))
        if abs(observed - target) > 0.4:
            raise RuntimeError(f"Opus payload rate {observed} kbps differs from {target} kbps")
    else:
        band, observed = "WB", _observed_rate(stream)
        if codec == "mp3" and abs(observed - target) > 0.1:
            raise RuntimeError(f"MP3 requested {target} kbps, ffprobe reported {observed}")
        if codec == "aac" and stream.get("profile") != "LC":
            raise RuntimeError(f"Expected AAC-LC, got profile {stream.get('profile')}")
    delay = _initial_skip(probe, stream_rate)
    decoded = _align(_decode_ffmpeg(encoded), len(wave))
    return decoded, _metadata(encoder, version, target, observed, band, rate, delay=delay,
                              opus_packet_configs=configs, bandwidth_note=note)


@dataclass(frozen=True)
class AmrSpec:
    encoder: str
    codec: str
    library: str
    prefix: str
    rate: int
    magic: bytes
    frame_sizes: tuple[int, ...]
    delay_16k: int

    @property
    def frame_samples(self) -> int:
        return self.rate // 50


AMR_SPECS = {
    "C02": AmrSpec("libvo_amrwbenc", "amr_wb", "vo-amrwbenc", "E_IF", SR,
                   b"#!AMR-WB\n", (18, 24, 33, 37, 41, 47, 51, 59, 61), 95),
    "C09": AmrSpec("libopencore_amrnb", "amr_nb", "opencore-amrnb", "Encoder_Interface", 8000,
                   b"#!AMR\n", (13, 14, 16, 18, 20, 21, 27, 32), 80),
}
_AMR_LOCK = threading.Lock()
DSP_PARALLEL_FAMILIES = frozenset({"C01", "C02", "C03", "C05", "C06", "C08", "C09", "C10"})


@cache
def _amr_library(spec: AmrSpec):
    if platform.system() == "Darwin":
        formula = "vo-amrwbenc" if spec.rate == SR else "opencore-amr"
        candidates = [str(Path(prefix) / formula / "lib" / f"lib{spec.library}.dylib")
                      for prefix in ("/opt/homebrew/opt", "/usr/local/opt")]
    else:
        candidates = [find_library(spec.library), f"lib{spec.library}.so.0", f"lib{spec.library}.so"]
    names = (f"{spec.prefix}_init", f"{spec.prefix}_{'encode' if spec.rate == SR else 'Encode'}",
             f"{spec.prefix}_exit")
    for candidate in filter(None, candidates):
        try:
            library = ctypes.CDLL(candidate)
            init, encode, exit_state = (getattr(library, name) for name in names)
        except (OSError, AttributeError):
            continue
        init.argtypes = [] if spec.rate == SR else [ctypes.c_int]
        init.restype = ctypes.c_void_p
        encode.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_short),
                           ctypes.POINTER(ctypes.c_ubyte), ctypes.c_int]
        encode.restype = ctypes.c_int
        exit_state.argtypes = [ctypes.c_void_p]
        exit_state.restype = None
        binary = Path(candidate)
        version = f"{spec.library} sha256:{sha256_file(binary)}" if binary.is_file() else str(candidate)
        return init, encode, exit_state, version
    return None


def _amr_frame_modes(data: bytes, spec: AmrSpec, mode: int, count: int) -> list[int]:
    if not data.startswith(spec.magic):
        raise RuntimeError(f"Invalid {spec.codec} header")
    frames = data[len(spec.magic):]
    size = spec.frame_sizes[mode]
    if len(frames) != count * size:
        raise RuntimeError(f"{spec.codec} mode {mode}: expected {count} complete {size}-byte frames")
    modes = {(header >> 3) & 0x0F for header in frames[::size]}
    if modes != {mode}:
        raise RuntimeError(f"{spec.codec} mode {mode}: actual AMR frame modes {sorted(modes)}")
    return sorted(modes)


def _amr_roundtrip(wave: np.ndarray, family: str, q: int, scratch: Path) -> tuple[np.ndarray, dict]:
    spec = AMR_SPECS[family]
    target, mode = AMR_MODES[family][q]
    library = _amr_library(spec)
    if library is None:
        version = _require_ffmpeg_encoder(spec.encoder)
    else:
        init, encode, exit_state, version = library
    samples = _resample(wave, spec.rate)
    pcm = np.rint(samples.clip(-1, 32767 / 32768) * 32768).astype("<i2")
    pad = (-len(pcm)) % spec.frame_samples
    # Leave a complete flush frame for the codec lookahead. Raw AMR has no gapless metadata.
    pcm = np.pad(pcm, (0, pad + spec.frame_samples))
    frames = len(pcm) // spec.frame_samples
    encoded = scratch / "encoded.amr"
    if library is None:
        _ffmpeg("-f", "s16le", "-ar", spec.rate, "-ac", "1", "-i", "pipe:0", "-c:a",
                spec.encoder, "-b:a", round(target * 1000), "-dtx", 0,
                "-frames:a", frames, "-f", "amr", encoded,
                input=pcm.tobytes())
    else:
        with _AMR_LOCK:
            state = init() if spec.rate == SR else init(0)
            if not state:
                raise RuntimeError(f"{spec.encoder} failed to allocate an encoder")
            try:
                with encoded.open("xb") as file:
                    file.write(spec.magic)
                    output = (ctypes.c_ubyte * 64)()
                    for frame in pcm.reshape(-1, spec.frame_samples):
                        speech = frame.ctypes.data_as(ctypes.POINTER(ctypes.c_short))
                        size = encode(state, mode, speech, output, 0)
                        if size != spec.frame_sizes[mode] or (output[0] >> 3) & 0x0F != mode:
                            raise RuntimeError(f"{spec.encoder} returned invalid mode {mode} frame")
                        file.write(bytes(output[:size]))
            finally:
                exit_state(state)
    modes = _amr_frame_modes(encoded.read_bytes(), spec, mode, frames)
    stream = _stream(_probe(encoded), spec.codec, spec.rate)
    decoded = _align(_decode_ffmpeg(encoded), len(wave), delay=spec.delay_16k)
    return decoded, _metadata(spec.encoder, version, 8.85 if family == "C09" and q == 3 else target,
                              spec.frame_sizes[mode] * 8 / 20, "WB" if spec.rate == SR else "NB", spec.rate,
                              delay=spec.delay_16k, pad_samples_input=pad, flush_samples_input=spec.frame_samples,
                              amr_mode=mode, amr_frame_modes=modes,
                              amr_mode_kbps=target, ffprobe_kbps=_observed_rate(stream))


@cache
def _speex_encoder() -> tuple[str, str]:
    cli = _tool("speexenc", required=False)
    if cli is None:
        return "libspeex", _require_ffmpeg_encoder("libspeex")
    version = _run(cli, "--version", text=True)
    return "speexenc", (version.stdout or version.stderr).splitlines()[0]


def _speex_roundtrip(wave: np.ndarray, family: str, q: int, scratch: Path) -> tuple[np.ndarray, dict]:
    wb = family == "C03"
    rate = SR if wb else 8000
    kbps = SINGLE_RATES[family][q - 1]
    bps = round(kbps * 1000)
    encoder, version = _speex_encoder()
    source, encoded = scratch / "input.wav", scratch / "encoded.spx"
    # speexenc's final granule can omit delayed speech when the input ends on a frame boundary.
    flush = rate // 50
    pcm = np.pad(_resample(wave, rate), (0, flush))
    sf.write(source, pcm, rate, subtype="PCM_16")
    frame_rates = []
    if encoder == "speexenc":
        result = _run(_tool("speexenc"), "--wideband" if wb else "--narrowband",
                      "--bitrate", bps, "-V", "--print-rate", source, encoded, text=True)
        frame_rates = sorted({int(line) for line in result.stdout.split()})
        if frame_rates != [bps]:
            raise RuntimeError(f"Speex requested {bps} bps, encoder reported {frame_rates}")
        _stream(_probe(encoded), "speex", rate)
    else:
        _ffmpeg("-i", source, "-c:a", "libspeex", "-b:a", bps, "-abr", 0, "-dtx", 0, "-vad", 0,
                "-frames_per_packet", 1, "-f", "ogg", encoded)
        probe = _probe(encoded, packets="all")
        _stream(probe, "speex", rate)
        sizes = {int(packet["size"]) for packet in probe.get("packets", [])}
        if sizes != {math.ceil(bps / (50 * 8))}:
            raise RuntimeError(f"Speex {bps} bps does not match encoded packet sizes {sizes}")
    decoder = _tool("speexdec", required=False) if encoder == "speexenc" else None
    if decoder is None:
        decoded = _decode_ffmpeg(encoded)
    else:
        output = scratch / "decoded.wav"
        _run(decoder, encoded, output)
        decoded, decoded_rate = sf.read(output, dtype="float32")
        if decoded_rate != rate or decoded.ndim != 1:
            raise RuntimeError("Speex decoder returned an unexpected sample rate or channel count")
        decoded = AF.resample(torch.from_numpy(decoded), rate, SR).numpy() if rate != SR else decoded
    return _align(decoded, len(wave)), _metadata(
        encoder, version, kbps, kbps, "WB" if wb else "NB", rate, speex_frame_bps=frame_rates,
        flush_samples_input=flush,
    )


def _device_available(device: str) -> bool:
    return device == "cpu" or (device == "mps" and torch.backends.mps.is_available()) or (
        device == "cuda" and torch.cuda.is_available()
    )


@cache
def _encodec_model(device: str):
    if not _device_available(device):
        raise RuntimeError(f"Requested EnCodec device {device} is unavailable")
    from encodec import EncodecModel

    checkpoint = Path(torch.hub.get_dir()) / "checkpoints" / ENCODEC_CHECKPOINT
    if not checkpoint.is_file():
        raise RuntimeError(f"Pinned EnCodec checkpoint missing: {checkpoint}")
    digest = sha256_file(checkpoint)
    if digest != ENCODEC_SHA256:
        raise RuntimeError(f"EnCodec checkpoint SHA-256 mismatch: {checkpoint}: {digest}")
    # A local repository bypasses the package's implicit download path.
    return EncodecModel.encodec_model_24khz(repository=checkpoint.parent).eval().to(device, dtype=torch.float32)


def _neural_batches(waves: list[np.ndarray], hop: int, max_batch: int = 2):
    """Pad to the codec frame boundary and batch clips sharing that boundary."""
    if max_batch < 1:
        raise ValueError(f"max_batch must be >= 1, got {max_batch}")
    groups = defaultdict(list)
    for index, wave in enumerate(waves):
        tensor = AF.resample(torch.from_numpy(wave), SR, 24000)
        length = math.ceil(tensor.numel() / hop) * hop
        tensor = torch.nn.functional.pad(tensor, (0, length - tensor.numel()))
        groups[length].append((index, tensor))
    for group in groups.values():
        for start in range(0, len(group), max_batch):
            chunk = group[start:start + max_batch]
            yield [index for index, _ in chunk], torch.stack([tensor for _, tensor in chunk]).unsqueeze(1)


@torch.inference_mode()
def _encodec_batch(waves: list[np.ndarray], bitrate: float, device: str) -> list[np.ndarray]:
    model = _encodec_model(device)
    model.set_target_bandwidth(bitrate)
    restored = [None] * len(waves)
    for indices, batch in _neural_batches(waves, model.encoder.hop_length):
        batch = batch.to(device=device, dtype=torch.float32)
        with torch.autocast(device_type=device, enabled=False):
            frames = model.encode(batch)
            expected_codebooks = round(bitrate * 1000 / (model.frame_rate * model.bits_per_codebook))
            if len(frames) != 1 or frames[0][0].shape[1] != expected_codebooks:
                raise RuntimeError(f"EnCodec emitted the wrong codebook count for {bitrate:g} kbps")
            decoded = model.decode(frames).cpu()
        for index, channel in zip(indices, decoded[:, 0]):
            decoded_16k = AF.resample(channel, 24000, SR).numpy()
            restored[index] = _align(decoded_16k, len(waves[index]))
        del batch, frames, decoded
        if device == "mps":
            torch.mps.synchronize()
            torch.mps.empty_cache()
    return restored


def check_encodec_cpu_mps_parity(
    waves_16k: Iterable[np.ndarray], bitrates=(1.5, 3.0, 24.0),
) -> dict:
    """Check waveform parity on every input and report rates from synchronized batches."""
    waves = [_validate_wave(wave, "parity input") for wave in waves_16k]
    if not waves or not bitrates:
        raise ValueError("Parity needs at least one input and one bitrate")
    if not _device_available("mps"):
        raise RuntimeError("MPS is unavailable for EnCodec CPU/MPS parity")
    for device in ("cpu", "mps"):
        _encodec_model(device)
    reports, elapsed = [], Counter()
    for bitrate in bitrates:
        outputs = {}
        for device in ("cpu", "mps"):
            start = perf_counter()
            outputs[device] = _encodec_batch(waves, bitrate, device)
            elapsed[device] += perf_counter() - start
        for i, (cpu, mps) in enumerate(zip(outputs["cpu"], outputs["mps"])):
            ref = cpu.astype(np.float64)
            diff = ref - mps
            mse = float(np.mean(diff ** 2))
            energy = float(np.mean(ref ** 2))
            snr = 10 * math.log10(energy / max(mse, 1e-30))
            peak = float(np.max(np.abs(diff)))
            if not all(map(math.isfinite, (mse, snr, peak))) or snr < 30:
                raise RuntimeError(f"EnCodec CPU/MPS parity failed at {bitrate:g} kbps on input {i}: "
                                   f"SNR={snr:.3f} dB, MSE={mse:.8g}, max_abs_diff={peak:.8g}")
            reports.append({"bitrate_kbps": bitrate, "input_index": i, "mse": mse,
                            "snr_db": snr, "max_abs_diff": peak})
    return {
        "comparisons": reports, "n_inputs": len(waves), "n_bitrates": len(bitrates),
        "seconds": dict(elapsed),
        "utts_per_sec": {device: len(reports) / seconds for device, seconds in elapsed.items()},
        "timing_scope": "single pass per device, loaded models, 16 kHz float32 round-trip including resampling",
    }


class WeightsUnavailableOffline(RuntimeError):
    """A held codec was requested offline with no local weights."""


def _offline() -> bool:
    return any(os.environ.get(name, "").upper() in {"1", "ON", "YES", "TRUE"} for name in OFFLINE_MODES)


def _network_unreachable(error: BaseException) -> bool:
    # Preserve HTTP, TLS, revision and checkpoint errors as hard failures.
    visited = set()
    while error is not None and id(error) not in visited:
        visited.add(id(error))
        if isinstance(error, (socket.gaierror, TimeoutError)) or getattr(error, "errno", None) in {
            errno.ENETDOWN, errno.ENETUNREACH, errno.EHOSTUNREACH, errno.ECONNREFUSED, errno.ETIMEDOUT,
        }:
            return True
        error = error.__cause__ or error.__context__
    return False


@cache
def _mimi_model(hf_home: Path):
    from huggingface_hub import try_to_load_from_cache
    from transformers import MimiModel

    hub_cache = hf_home / "hub"
    cached = all(isinstance(try_to_load_from_cache(MIMI_ID, name, cache_dir=hub_cache,
                                                   revision=MIMI_REVISION), str)
                 for name in ("config.json", "model.safetensors"))
    if _offline() and not cached:
        raise WeightsUnavailableOffline(f"Mimi snapshot {MIMI_REVISION} missing in {hub_cache}")
    try:
        return MimiModel.from_pretrained(MIMI_ID, revision=MIMI_REVISION, cache_dir=hub_cache,
                                         local_files_only=cached, use_safetensors=True).eval()
    except OSError as error:
        if not cached and _network_unreachable(error):
            raise WeightsUnavailableOffline(f"Mimi is uncached and Hugging Face is unreachable: {error}") from error
        raise


@torch.inference_mode()
def _mimi_batch(waves: list[np.ndarray], hf_home: Path) -> tuple[list[np.ndarray], float]:
    model = _mimi_model(hf_home)
    quantizers = 8
    restored = [None] * len(waves)
    hop = round(24000 / model.config.frame_rate)
    for indices, batch in _neural_batches(waves, hop):
        codes = model.encode(batch, num_quantizers=quantizers, return_dict=True).audio_codes
        decoded = model.decode(codes, return_dict=True).audio_values
        for index, channel in zip(indices, decoded[:, 0]):
            decoded_16k = AF.resample(channel, 24000, SR).numpy()
            restored[index] = _align(decoded_16k, len(waves[index]))
    rate = quantizers * model.config.frame_rate * math.log2(model.config.codebook_size) / 1000
    return restored, rate


# This runs under the separate DAC interpreter, with one model load for the whole batch.
_DAC_WORKER = """
import importlib.metadata
import json
from pathlib import Path
import sys

from audiotools import AudioSignal
import dac
import soundfile as sf
import torch

weights, batch = map(Path, sys.argv[1:])
torch.set_num_threads(min(4, torch.get_num_threads()))
model = dac.utils.load_model(model_type="16khz", load_path=str(weights)).eval()
with torch.inference_mode():
    for source in sorted(batch.glob("input-*.wav")):
        audio, sr = sf.read(source, dtype="float32")
        signal = AudioSignal(torch.from_numpy(audio)[None, None], sr)
        compressed = model.compress(signal)
        decoded = model.decompress(compressed)
        sf.write(source.with_name(source.name.replace("input-", "output-")),
                 decoded.audio_data.detach().cpu().numpy().reshape(-1),
                 decoded.sample_rate, subtype="FLOAT")
print(json.dumps({"version": importlib.metadata.version("descript-audio-codec")}))
"""


def _dac_weights(cache_dir: Path) -> Path:
    import urllib.error
    import urllib.request

    weight = cache_dir / DAC_WEIGHT
    if weight.is_file():
        return weight
    if _offline():
        raise WeightsUnavailableOffline(f"DAC 16 kHz checkpoint missing in {cache_dir}")
    cache_dir.mkdir(parents=True, exist_ok=True)
    try:
        with urllib.request.urlopen(DAC_URL, timeout=30) as response:
            with tempfile.NamedTemporaryFile(dir=cache_dir, prefix=".dac-", delete=False) as sink:
                temp = Path(sink.name)
                try:
                    shutil.copyfileobj(response, sink)
                    sink.flush()
                    os.replace(temp, weight)
                finally:
                    temp.unlink(missing_ok=True)
    except urllib.error.URLError as error:
        if not isinstance(error, urllib.error.HTTPError) and isinstance(error.reason, OSError) and _network_unreachable(error.reason):
            raise WeightsUnavailableOffline(f"DAC checkpoint download is unreachable: {error}") from error
        raise
    return weight


def _dac_batch(waves: list[np.ndarray], cache_dir: Path, scratch: Path) -> tuple[list[np.ndarray], str, str]:
    if not DAC_PYTHON.is_file() or not os.access(DAC_PYTHON, os.X_OK):
        raise RuntimeError(f"DAC requires the isolated interpreter at {DAC_PYTHON}")
    weights = _dac_weights(cache_dir)
    restored = []
    with tempfile.TemporaryDirectory(dir=scratch, prefix="dac-") as directory:
        batch = Path(directory)
        for i, wave in enumerate(waves):
            sf.write(batch / f"input-{i:04d}.wav", wave, SR, subtype="FLOAT")
        result = _run(DAC_PYTHON, "-B", "-c", _DAC_WORKER, weights, batch, timeout=CACHE_TIMEOUT,
                      text=True, cwd=batch, env={**os.environ, "TMPDIR": str(batch)})
        version = json.loads(result.stdout.splitlines()[-1])["version"]
        for i, wave in enumerate(waves):
            decoded, rate = sf.read(batch / f"output-{i:04d}.wav", dtype="float32")
            if rate != SR:
                raise RuntimeError(f"DAC decoded at {rate} Hz, expected {SR}")
            restored.append(_align(decoded, len(wave)))
    return restored, version, _cached_sha256(weights)


@cache
def _cached_sha256(path: Path) -> str:
    return sha256_file(path)


@cache
def _acoustic_banks() -> tuple[torch.Tensor, torch.Tensor, str]:
    paths = [ROOT / f"v14_banks/{name}_bank.pt" for name in ("rir", "musan")]
    tensors = [torch.load(path, map_location="cpu", weights_only=True) for path in paths]
    if any(tensor.ndim != 2 or not tensor.numel() or not torch.isfinite(tensor).all() for tensor in tensors):
        raise RuntimeError(f"Invalid V14 acoustic banks: {paths}")
    return tensors[0].float(), tensors[1], "+".join(_cached_sha256(path) for path in paths)


class CodecRunner:
    """Validate requested encoders and render batches of mono 16 kHz waveforms."""

    def __init__(self, *, encodec_device: str = "cpu", allow_amrnb_q3_proxy: bool = False,
                 scratch: Path = TMP_ROOT, hf_home: Path | None = None, dac_cache: Path | None = None):
        self.encodec_device = encodec_device
        self.scratch = under_root(scratch)
        self.scratch.mkdir(parents=True, exist_ok=True)
        self.hf_home = under_root(hf_home or Path(os.environ["HF_HOME"]))
        self.dac_cache = under_root(dac_cache or ROOT / "dac_cache")
        self.enabled = set(conditions(allow_amrnb_q3_proxy=allow_amrnb_q3_proxy, include_held_neural=True))

    def check_encoder(self, condition: Condition) -> None:
        if condition not in self.enabled:
            raise ValueError(f"Unknown or disabled condition: {condition.key}")
        family = condition.codec_family
        if family in {"C01", "C05", "C06", "C08"}:
            _tool("ffprobe")
            _require_ffmpeg_encoder(next(iter(EXPECTED_ENCODERS[family])))
        elif family in AMR_SPECS:
            _tool("ffprobe")
            _tool("ffmpeg")
            spec = AMR_SPECS[family]
            if _amr_library(spec) is None:
                _require_ffmpeg_encoder(spec.encoder)
        elif family in {"C03", "C10"}:
            _tool("ffprobe")
            _tool("ffmpeg")
            _speex_encoder()
        elif family in {"C04", "C07"}:
            if family == "C07":
                self.check_encoder(Condition("C05", condition.mp3_q))
            _encodec_model(self.encodec_device)
        elif family == "C11_proxy":
            _acoustic_banks()
        elif family == "mimi":
            _mimi_model(self.hf_home)
        elif family == "dac":
            if not DAC_PYTHON.is_file() or not os.access(DAC_PYTHON, os.X_OK):
                raise RuntimeError(f"DAC requires the isolated interpreter at {DAC_PYTHON}")
            _run(DAC_PYTHON, "-B", "-c", "import importlib.util; assert importlib.util.find_spec('dac')",
                 cwd=self.scratch)
            _dac_weights(self.dac_cache)

    def roundtrip(self, wave: np.ndarray, condition: Condition, utt_id: str) -> tuple[np.ndarray, dict]:
        return self.roundtrip_batch([(utt_id, wave)], condition)[0]

    def roundtrip_batch(self, inputs: list[tuple[str, np.ndarray]], condition: Condition) -> list[tuple[np.ndarray, dict]]:
        if not inputs:
            raise ValueError("Codec batch must be non-empty")
        if condition not in self.enabled:
            raise ValueError(f"Unknown or disabled condition: {condition.key}")
        ids, _ = zip(*inputs)
        waves = [_validate_wave(wave, utt_id) for utt_id, wave in inputs]
        family, q = condition.codec_family, condition.codec_q
        if family in {"C04", "C07"}:
            encodec_q = q if family == "C04" else condition.encodec_q
            kbps = SINGLE_RATES["C04"][encodec_q - 1]
            _encodec_model(self.encodec_device)
            version = f"encodec {package_version('encodec')}"
            mp3_metadata = []
            if family == "C07":
                mp3 = Condition("C05", condition.mp3_q)
                stages = [self._dsp(wave, mp3, utt_id) for utt_id, wave in zip(ids, waves)]
                waves, mp3_metadata = map(list, zip(*stages))
            decoded = _encodec_batch(waves, kbps, self.encodec_device)
            metadata = [
                _metadata("encodec", version, kbps, kbps, "WB", 24000,
                          encodec_kbps=kbps, model_sha256=ENCODEC_SHA256,
                          encodec_device=self.encodec_device)
                for _ in waves
            ]
            if family == "C07":
                for final, first in zip(metadata, mp3_metadata):
                    final.update(actual_encoder="libmp3lame+encodec",
                                 tool_version=f"{first['tool_version']} + {version}",
                                 mp3_kbps=first["target_kbps"], mp3_observed_kbps=first["observed_kbps"],
                                 delay_trimmed_samples=first["delay_trimmed_samples"])
        elif family == "mimi":
            decoded, kbps = _mimi_batch(waves, self.hf_home)
            from transformers import __version__
            metadata = [_metadata("MimiModel", f"transformers {__version__}", kbps, kbps, "WB", 24000,
                                  model_revision=MIMI_REVISION) for _ in waves]
        elif family == "dac":
            decoded, version, digest = _dac_batch(waves, self.dac_cache, self.scratch)
            metadata = [_metadata("dac", f"descript-audio-codec {version}", 8, 8, "WB", SR,
                                  model_revision="0.0.5", model_sha256=digest) for _ in waves]
        elif family == "C11_proxy":
            rir, musan, bank_hashes = _acoustic_banks()
            decoded = [_align(_apply_deterministic_acoustic_proxy(wave, rir, musan,
                                                                  stable_hash(utt_id)), len(wave))
                       for utt_id, wave in zip(ids, waves)]
            metadata = [_metadata("v14_rir_musan_bandpass", f"V14, torch {torch.__version__}",
                                  0, 0, "NB", SR, acoustic_bank_sha256=bank_hashes) for _ in waves]
        else:
            decoded, metadata = zip(*(self._dsp(wave, condition, utt_id) for utt_id, wave in zip(ids, waves)))
        return [(wave, {**details, **asdict(condition), "codec_name": condition.codec_name,
                        "is_proxy": condition.is_proxy}) for wave, details in zip(decoded, metadata)]

    def _dsp(self, wave: np.ndarray, condition: Condition, utt_id: str) -> tuple[np.ndarray, dict]:
        family, q = condition.codec_family, condition.codec_q
        with tempfile.TemporaryDirectory(dir=self.scratch, prefix=f"{family}-") as directory:
            scratch = Path(directory)
            if family in AMR_SPECS:
                return _amr_roundtrip(wave, family, q, scratch)
            if family in {"C03", "C10"}:
                return _speex_roundtrip(wave, family, q, scratch)
            return _ffmpeg_roundtrip(wave, condition, utt_id, scratch)


@dataclass(frozen=True)
class Source:
    utt_id: str
    speaker_id: str
    label: int
    attack_id: str


def read_protocol(protocol_dir: Path, split: str) -> dict[str, Source]:
    sources = {}
    with (protocol_dir / PROTOCOLS[split]).open(encoding="utf-8") as file:
        for number, line in enumerate(file, 1):
            fields = line.split()
            if len(fields) != 10:
                raise ValueError(f"{split} protocol line {number}: expected 10 fields")
            speaker, utt, attack, tag = fields[0], fields[1], fields[7], fields[8]
            if utt in sources or tag not in {"bonafide", "spoof"}:
                raise ValueError(f"{split} protocol line {number}: duplicate ID or invalid label")
            sources[utt] = Source(utt, speaker, int(tag == "spoof"), attack)
    if not sources:
        raise ValueError(f"{split} protocol is empty")
    return sources


def _source_path(data_root: Path, split: str, utt_id: str) -> Path:
    return data_root / AUDIO_DIRS[split] / f"{utt_id}.flac"


def _select_sources(sources: Iterable[Source], data_root: Path, split: str, count: int, seed: int,
                    timing: Timing | None = None):
    """Screen candidates until both classes reach their quota, cycling through spoof attacks."""
    pools = defaultdict(list)
    for source in sources:
        pools[(source.label, source.attack_id)].append(source)
    attacks = sorted(attack for label, attack in pools if label == 1)
    if not attacks or count < len(attacks):
        raise ValueError(f"{split}: {count} roots per class cannot cover spoof attacks {attacks}")

    excluded = []
    selected = {0: [], 1: []}

    def screen(source: Source) -> None:
        start = perf_counter()
        try:
            wave = read_source_flac(_source_path(data_root, split, source.utt_id))
        except ValueError as error:
            excluded.append({**asdict(source), "split": split, "reason": str(error)})
        else:
            selected[source.label].append((source, len(wave)))
        finally:
            if timing is not None:
                timing.record(perf_counter() - start, 1)

    def ordered(label: int, attack: str):
        return iter(sorted(pools[(label, attack)], key=lambda s: (
            stable_hash(seed, s.label, s.speaker_id, s.utt_id), s.utt_id,
        )))

    bona_fide = ordered(0, "bonafide")
    while len(selected[0]) < count:
        source = next(bona_fide, None)
        if source is None:
            break
        screen(source)
    spoof = {attack: ordered(1, attack) for attack in attacks}
    for index in range(count):
        # The attack with the scheduled quota gets first choice, with deterministic
        # redistribution if its entire valid pool is exhausted.
        for offset in range(len(attacks)):
            pool = spoof[attacks[(index + offset) % len(attacks)]]
            before = len(selected[1])
            for source in pool:
                screen(source)
                if len(selected[1]) > before:
                    break
            if len(selected[1]) > before:
                break
        else:
            break

    actual = min(len(selected[0]), len(selected[1]))
    for label in (0, 1):
        selected[label] = selected[label][:actual]
    if excluded:
        print(f"{split}: excluded {len(excluded)} invalid sources before scheduling", file=sys.stderr, flush=True)
    if {source.attack_id for source, _ in selected[1]} != set(attacks):
        raise RuntimeError(f"{split}: screened source pool cannot cover every spoof attack")
    return list(zip(selected[0], selected[1])), excluded


def _schedule(pairs: int, recipes: list[Condition], n_views: int, seed: int):
    """Assign equal recipes to both members of each class pair."""
    if not 1 <= n_views <= len(recipes) or pairs * n_views < len(recipes):
        raise ValueError(f"{pairs} pairs × {n_views} views cannot cover {len(recipes)} distinct recipes")
    ordered = sorted(recipes, key=lambda condition: stable_hash(seed, condition.key))
    unused = set(ordered)
    family_counts, quality_counts, condition_counts = Counter(), Counter(), Counter()
    rank = {condition: i for i, condition in enumerate(ordered)}

    def priority(condition: Condition):
        family = condition.codec_family
        return (family_counts[family], quality_counts[(family, condition.codec_q)],
                condition_counts[condition], rank[condition])

    for _ in range(pairs):
        available = set(ordered)
        chosen = []
        for _ in range(n_views):
            condition = min((available & unused) or available, key=priority)
            available.remove(condition)
            unused.discard(condition)
            family_counts[condition.codec_family] += 1
            quality_counts[(condition.codec_family, condition.codec_q)] += 1
            condition_counts[condition] += 1
            chosen.append(condition)
        yield chosen


def _write_view(writer: TarShardWriter, source: Source, source_frames: int, wave: np.ndarray,
                metadata: dict) -> dict:
    if len(wave) != source_frames:
        raise RuntimeError(f"{source.utt_id}: renderer changed duration")
    data = _encode_flac_bytes(wave)
    condition = Condition(*(metadata[name] for name in ("codec_family", "codec_q", "mp3_q", "encodec_q")))
    name = f"{source.utt_id}_{condition.key.replace(':', '_')}.flac"
    shard, offset, length = writer.add_bytes(name, data)
    return {
        **asdict(source), **metadata, "source_duration_sec": source_frames / SR,
        "decoded_duration_sec": len(wave) / SR, "output_sha256": hashlib.sha256(data).hexdigest(),
        "shard_path": shard, "byte_offset": offset, "byte_length": length,
        "num_frames": len(wave), "sample_rate": SR, "duration_sec": len(wave) / SR,
    }


def _clean_metadata() -> dict:
    return {**asdict(Condition("clean")), "codec_name": "clean", "is_proxy": False,
            **_metadata("identity", f"libsndfile {sf.__libsndfile_version__}", 0, 0, "WB", SR)}


def _read_batch(data_root: Path, split: str, pairs: list) -> dict[str, np.ndarray]:
    waves = {}
    for pair in pairs:
        for source, frames in pair:
            wave = read_source_flac(_source_path(data_root, split, source.utt_id))
            if len(wave) != frames:
                raise RuntimeError(f"{source.utt_id}: source length changed after screening")
            waves[source.utt_id] = wave
    return waves


@dataclass
class Timing:
    views: int = 0
    batches: int = 0
    seconds: float = 0.0
    min_seconds_per_view: float = math.inf
    max_seconds_per_view: float = 0.0

    def record(self, seconds: float, views: int) -> None:
        self.views += views
        self.batches += 1
        self.seconds += seconds
        average = seconds / views
        self.min_seconds_per_view = min(self.min_seconds_per_view, average)
        self.max_seconds_per_view = max(self.max_seconds_per_view, average)

    def summary(self) -> dict:
        return {**asdict(self), "utts_per_sec": self.views / self.seconds}


def _timed_roundtrip(runner: CodecRunner, inputs: list[tuple[str, np.ndarray]],
                    condition: Condition) -> tuple[list[tuple[np.ndarray, dict]], float]:
    start = perf_counter()
    return runner.roundtrip_batch(inputs, condition), perf_counter() - start


def _build_split(stage: Path, data_root: Path, split: str, pairs: list, recipes: list[Condition],
                 n_views: int, seed: int, batch_pairs: int, runner: CodecRunner, timings: dict,
                 *, plan=None, partition_of: dict[str, tuple[str, int]] | None = None,
                 dsp_workers: int = 1):
    """Render and index one split. `plan` yields one recipe list per pair (default: one global schedule);
    `partition_of` maps every utt_id to (dev_partition, cal_fold) and tags each index row."""
    plan = _schedule(len(pairs), recipes, n_views, seed) if plan is None else iter(plan)
    writer = TarShardWriter(stage / "shards", f"{split}_codec", base_dir=stage)
    clean_writer = TarShardWriter(stage / "shards", "dev_clean", base_dir=stage) if split == "dev" else None
    rows, clean = [], []
    split_start = perf_counter()
    executor = ThreadPoolExecutor(max_workers=dsp_workers) if dsp_workers > 1 else None

    def tag(row: dict) -> dict:
        if partition_of is None:
            return row
        partition, fold = partition_of[row["utt_id"]]
        return {**row, "dev_partition": partition, "cal_fold": int(fold)}

    try:
        for begin in range(0, len(pairs), batch_pairs):
            batch = pairs[begin:begin + batch_pairs]
            start = perf_counter()
            waves = _read_batch(data_root, split, batch)
            timings["source_read"].record(perf_counter() - start, len(waves))
            jobs = defaultdict(list)
            for pair in batch:
                for recipe in next(plan):
                    jobs[recipe].extend(pair)
                if clean_writer:
                    for source, frames in pair:
                        start = perf_counter()
                        clean.append(tag(_write_view(clean_writer, source, frames, waves[source.utt_id],
                                                     _clean_metadata())))
                        timings["clean"].record(perf_counter() - start, 1)
            batch_items = [
                (recipe, jobs_for_recipe, [(source.utt_id, waves[source.utt_id]) for source, _ in jobs_for_recipe])
                for recipe, jobs_for_recipe in jobs.items()
            ]
            futures = {}
            if executor is not None:
                for index, (recipe, _, inputs) in enumerate(batch_items):
                    if recipe.codec_family in DSP_PARALLEL_FAMILIES:
                        futures[index] = executor.submit(_timed_roundtrip, runner, inputs, recipe)
            non_dsp_results = {}
            for index, (recipe, _, inputs) in enumerate(batch_items):
                if index not in futures:
                    try:
                        non_dsp_results[index] = _timed_roundtrip(runner, inputs, recipe)
                    except (ValueError, RuntimeError) as error:
                        raise RuntimeError(f"{split} {recipe.key}, sources {[utt for utt, _ in inputs]}: {error}") from error
            for index, (recipe, jobs_for_recipe, inputs) in enumerate(batch_items):
                try:
                    if index in futures:
                        decoded, elapsed = futures[index].result()
                    else:
                        decoded, elapsed = non_dsp_results[index]
                    for (source, frames), (wave, meta) in zip(jobs_for_recipe, decoded, strict=True):
                        rows.append(tag(_write_view(writer, source, frames, wave, meta)))
                except (ValueError, RuntimeError) as error:
                    raise RuntimeError(f"{split} {recipe.key}, sources {[utt for utt, _ in inputs]}: {error}") from error
                timings[recipe.codec_family].record(elapsed, len(inputs))
            if len(pairs) > batch_pairs:
                print(
                    f"{split}: rendered {min(begin + batch_pairs, len(pairs))}/{len(pairs)} pairs "
                    f"({len(rows)} codec views, {perf_counter() - split_start:.1f}s)",
                    flush=True,
                )
    finally:
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)
        writer.close()
        if clean_writer:
            clean_writer.close()
    indexed = pd.DataFrame(rows).sort_values(["utt_id", "codec_family", "codec_q", "mp3_q", "encodec_q"])
    indexed.to_parquet(stage / f"{split}_codec_shards.parquet", index=False)
    if clean:
        pd.DataFrame(clean).sort_values("utt_id").to_parquet(stage / "dev_clean_index.parquet", index=False)
    print(f"{split}: wrote {len(rows)} codec views and {len(clean)} clean views from {2 * len(pairs)} roots", flush=True)
    summary = {
        "roots_per_class": len(pairs), "views_per_source": n_views, "codec_rows": len(rows),
        "clean_rows": len(clean), "conditions": [asdict(recipe) for recipe in recipes],
        "attacks": sorted({pair[1][0].attack_id for pair in pairs}),
    }
    if partition_of is not None:
        summary["dev_partitions"] = {}
        for partition in DEV_PARTITIONS:
            part_rows = [row for row in rows if row["dev_partition"] == partition]
            if part_rows:
                summary["dev_partitions"][partition] = {
                    "roots_per_class": len({row["utt_id"] for row in part_rows if row["label"] == 0}),
                    "n_speakers": len({row["speaker_id"] for row in part_rows}),
                    "attacks": sorted({row["attack_id"] for row in part_rows if row["label"] == 1}),
                    "conditions_covered": len({(row["codec_family"], row["codec_q"], row["mp3_q"],
                                                row["encodec_q"]) for row in part_rows}),
                }
    return summary


def _allocate_pairs(total: int, caps: dict[str, int]) -> dict[str, int]:
    """Split `total` pairs proportionally to `caps` by largest remainder, never exceeding a cap."""
    whole = sum(caps.values())
    if not 0 <= total <= whole or whole < 1:
        raise ValueError(f"Cannot allocate {total} pairs across capacities {caps}")
    quotas = {name: total * cap // whole for name, cap in caps.items()}
    order = sorted(caps, key=lambda name: -(total * caps[name] % whole))  # stable: partition order breaks ties
    deficit = total - sum(quotas.values())
    for name in order:
        if deficit and quotas[name] < caps[name]:
            quotas[name] += 1
            deficit -= 1
    if deficit or sum(quotas.values()) != total:
        raise RuntimeError(f"Pair allocation failed for capacities {caps}")
    return quotas


def dev_partition_ids(split_data: dict) -> dict[str, set]:
    """Return the six dev partitions (ckpt + cal_0..cal_4) declared by a dev_split.json payload."""
    try:
        parts = {"ckpt": set(split_data["dev_2400_panel"].keys())}
        for fold in ("0", "1", "2", "3", "4"):
            parts[f"cal_{fold}"] = set(split_data["dev_cal_folds"][fold]["utterance_ids"])
    except (KeyError, TypeError, AttributeError) as error:
        raise ValueError(f"Malformed dev split JSON: {error!r}") from error
    return parts


def _select_dev_partitions(sources: dict[str, Source], split_data: dict, data_root: Path, n_views: int,
                           max_dev_rows: int, seed: int, recipes: list[Condition], timing: Timing | None):
    """Select class-symmetric pairs inside each dev_split.json partition, failing closed on any leak.

    Returns (pairs in partition order, schedule spec [(n_pairs, seed)], partition_of, excluded)."""
    parts = dev_partition_ids(split_data)
    for name, ids in parts.items():
        missing = sorted(map(str, ids - sources.keys()))
        if missing:
            raise ValueError(f"dev split {name}: {len(missing)} utterances absent from the dev protocol, "
                             f"e.g. {missing[:3]}")
    speakers = {name: {sources[utt].speaker_id for utt in ids} for name, ids in parts.items()}
    for i, first in enumerate(DEV_PARTITIONS):
        for second in DEV_PARTITIONS[i + 1:]:
            if parts[first] & parts[second]:
                raise ValueError(f"dev split partitions {first} and {second} share utterance IDs, "
                                 f"e.g. {sorted(map(str, parts[first] & parts[second]))[:3]}")
            if speakers[first] & speakers[second]:
                raise ValueError(f"dev split partitions {first} and {second} share speakers, "
                                 f"e.g. {sorted(speakers[first] & speakers[second])[:3]}")
    part_sources, caps = {}, {}
    for name in DEV_PARTITIONS:
        part_sources[name] = [sources[utt] for utt in sorted(parts[name])]
        totals = Counter(source.label for source in part_sources[name])
        caps[name] = min(totals[0], totals[1])
    total = min(sum(caps.values()), max_dev_rows // (2 * (n_views + 1)))
    if total < 1:
        raise ValueError(f"dev split offers {caps} pairs and max_dev_rows={max_dev_rows} with {n_views} views; "
                         "no pairs can be built")
    quotas = _allocate_pairs(total, caps)
    if quotas["ckpt"] < 1:
        raise ValueError(f"dev ckpt partition received no pairs (quotas {quotas})")

    pairs, groups, partition_of, excluded = [], [], {}, []
    for idx, name in enumerate(DEV_PARTITIONS):
        if quotas[name] < 1:
            continue
        chosen, rejected = _select_sources(part_sources[name], data_root, "dev", quotas[name], seed + idx, timing)
        excluded.extend(rejected)
        groups.append((idx, len(chosen)))
        pairs.extend(chosen)
        for pair in chosen:
            for source, _ in pair:
                partition_of[source.utt_id] = (name, DEV_PARTITION_FOLDS[name])
    if all(count * n_views >= len(recipes) for _, count in groups):
        # Every partition can cover the recipe grid on its own: schedule each independently.
        spec = [(count, seed + idx) for idx, count in groups]
    else:
        if len(pairs) * n_views < len(recipes):
            raise ValueError(f"{len(pairs)} dev pairs × {n_views} views cannot cover {len(recipes)} recipes")
        # Shared recipes per pair keep every condition present in "ckpt" dual-class.
        spec = [(len(pairs), seed)]
    for count, spec_seed in spec:
        next(_schedule(count, recipes, n_views, spec_seed))
    return pairs, spec, partition_of, excluded


def _forecast(train_roots_per_class: int, max_dev_rows: int, n_views: int, frames: dict,
              timings: dict, free: int, seed: int, setup_seconds: float) -> dict:
    forecasts = {}
    for name, split, roots, clean in (
        ("dev", "dev", 2 * (max_dev_rows // (2 * (n_views + 1))), True),
        ("train_matched_25pct", "train", 2 * math.floor(train_roots_per_class * 0.25), False),
        ("train_full", "train", 2 * train_roots_per_class, False),
    ):
        frame = frames[split]
        recipes = [Condition(*row) for row in frame[["codec_family", "codec_q", "mp3_q", "encodec_q"]]
                   .drop_duplicates().itertuples(index=False, name=None)]
        # Estimate the downstream sampling mix, not exhaustive pilot frequency (which overweights C07).
        counts = Counter(recipe.codec_family
                         for selected in _schedule(max(roots // 2, math.ceil(len(recipes) / n_views)),
                                                   recipes, n_views, seed)
                         for recipe in selected)
        mix = {family: count / sum(counts.values()) for family, count in counts.items()}
        codec_rows = roots * n_views
        seconds = sum(mix[family] / timings[family].summary()["utts_per_sec"] for family in mix) * codec_rows
        sizes = frame.groupby("codec_family").byte_length.mean()
        nbytes = sum(mix[family] * sizes[family] for family in mix) * codec_rows
        if clean:
            clean_frame = frames["clean"]
            seconds += roots / timings["clean"].summary()["utts_per_sec"]
            nbytes += roots * clean_frame.byte_length.mean()
        shards_and_indices = math.ceil(nbytes + (codec_rows + int(clean) * roots) * 1024)
        forecasts[name] = {
            "rows": codec_rows + int(clean) * roots, "codec_rows": codec_rows, "roots": roots,
            "active_render_seconds": float(seconds), "estimated_disk_bytes": shards_and_indices,
            "estimated_wall_seconds": float(seconds + setup_seconds + roots * sum(
                timings[name].seconds / timings[name].views for name in ("source_read", "source_screen")
            )),
            "fits_free_disk": shards_and_indices <= free,
        }
    return forecasts


def _pilot_report(stage: Path, data_root: Path, run_root: Path, splits: dict, timings: dict,
                  runner: CodecRunner, train_roots: int, seed: int, n_views: int, max_dev_rows: int,
                  parity_inputs: list[np.ndarray], elapsed: float, excluded: list,
                  free_before: int) -> None:
    frames = {split: pd.read_parquet(stage / f"{split}_codec_shards.parquet") for split in splits}
    frames["clean"] = pd.read_parquet(stage / "dev_clean_index.parquet")
    all_rows = pd.concat(frames.values(), ignore_index=True)
    free = shutil.disk_usage(ROOT).free
    parity = check_encodec_cpu_mps_parity(parity_inputs) if _device_available("mps") else {
        "status": "unavailable", "reason": "MPS is unavailable on this host",
    }

    cpu_timings = dict(timings)
    if runner.encodec_device != "cpu":
        cpu = CodecRunner(scratch=runner.scratch)
        batch = [(f"parity-{i}", wave) for i, wave in enumerate(parity_inputs)]
        for family in ("C04", "C07"):
            cpu_timings[family] = Timing()
            for q in range(1, 6):
                recipe = Condition(family, q) if family == "C04" else Condition.tandem(q, q)
                start = perf_counter()
                for wave, _ in cpu.roundtrip_batch(batch, recipe):
                    _encode_flac_bytes(wave)
                cpu_timings[family].record(perf_counter() - start, len(batch))

    def summarize(measurements: dict) -> dict:
        return {family: timing.summary() for family, timing in sorted(measurements.items())
                if not family.startswith("source_")}

    setup = max(0.0, elapsed - sum(timing.seconds for timing in timings.values()))
    report = {
        "command": [sys.executable, *sys.argv], "dataset": str(data_root), "split_counts": splits,
        "run_count": 1, "status": "completed", "excluded_sources": len(excluded), "render_errors": 0,
        "cpu_throughput": summarize(cpu_timings), "build_device": runner.encodec_device,
        "build_throughput": summarize(timings), "encodec_cpu_mps": parity,
        "machine": platform.platform(), "cpu_count": os.cpu_count(), "torch_threads": torch.get_num_threads(),
        "load_average": list(os.getloadavg()),
        "timing_scope": "batched codec round-trip, validation, FLAC encode and shard write in the build",
        "cpu_neural_probe_scope": "same as build" if runner.encodec_device == "cpu" else
                                  "two dev clips at each C04 rate and each diagonal C07 pair, no shard writes",
        "limiter": "serial batches with native codec subprocesses, neural inference and synchronous shard writes",
        "pilot_build_seconds_before_parity_and_logging": elapsed,
        "flac_bytes_per_view": float(all_rows.byte_length.mean()),
        "bank_bytes_per_view": sum(path.stat().st_size for path in stage.rglob("*") if path.is_file()) / len(all_rows),
        "disk_free_bytes_before": free_before, "disk_free_bytes_after_build": free,
        "forecasts": _forecast(train_roots, max_dev_rows, n_views, frames, cpu_timings, free, seed, setup),
        "forecast_scope": "serial CPU estimates using measured mean batch time and family mix, "
                          "measured source read/screen time, and pilot setup and index overhead. "
                          "Disk uses measured FLAC bytes and 1 KiB per record for tar and index overhead. "
                          "Verification, logging and full-corpus duration variation are outside the forecast.",
    }

    from wandb import init

    run_root.mkdir(parents=True, exist_ok=True)
    run = init(project=DEFAULT_WANDB_PROJECT, name="v15-step1-codec-pilot", job_type="cache",
               group="v15-step1", tags=["asvspoof5", "codec-bank", runner.encodec_device],
               dir=str(run_root), mode="offline",
               config={"dataset": str(data_root), "seed": seed, "splits": splits, "n_views": n_views,
                       "device": runner.encodec_device, "max_dev_rows": max_dev_rows, "command": report["command"]})
    try:
        report["wandb"] = {"run_id": run.id, "run_dir": str(Path(run.dir).parent), "mode": "offline"}
        write_json(stage / "pilot_benchmark.json", report)
        shutil.copyfile(stage / "pilot_benchmark.json", Path(run.dir) / "pilot_benchmark.json")
        run.log({f"cpu_utts_per_sec/{family}": entry["utts_per_sec"]
                 for family, entry in report["cpu_throughput"].items()})
        run.summary.update({"run_status": "completed", "codec_views": int((all_rows.codec_family != "clean").sum()),
                            "excluded_sources": len(excluded), "disk_free_bytes": free})
    finally:
        run.finish()


def build_codec_bank(
    out_dir: Path, *, mode: str, data_root: Path = DATA_ROOT, protocols_dir: Path | None = None,
    n_views: int = 1, max_dev_rows: int = 12000, train_subset_frac: float = 1.0, pilot_per_class: int = 10,
    seed: int = 2026, encodec_device: str = "cpu", allow_amrnb_q3_proxy: bool = False,
    include_held_neural: bool = False, include_c11_proxy: bool | None = None, families: Iterable[str] | None = None,
    batch_pairs: int = 8, scratch: Path = TMP_ROOT, dev_split_json: Path | None = None, dsp_workers: int = 1,
) -> dict:
    """Stage a complete bank beside the destination, then publish by atomic rename.

    With `dev_split_json` (dev mode only) the dev bank is built from the six disjoint partitions
    `ckpt` (dev_2400_panel) and `cal_0`..`cal_4` (dev_cal_folds), each tagged in every index row."""
    if mode not in {"pilot", "train", "dev"}:
        raise ValueError(f"Unknown build mode {mode}")
    if (
        not 1 <= n_views
        or not 0 < train_subset_frac <= 1
        or not 1 <= batch_pairs
        or not 1 <= dsp_workers
        or max_dev_rows < 2
    ):
        raise ValueError("Invalid view count, train fraction, batch size, dsp_workers or dev cap")
    if include_held_neural and mode == "train":
        raise ValueError("Held neural codecs are reserved for dev")
    use_c11_proxy = (mode != "train") if include_c11_proxy is None else bool(include_c11_proxy)
    family_list = sorted({str(name).strip() for name in families if str(name).strip()}) if families is not None else None
    if families is not None and not family_list:
        raise ValueError("Codec family selection must be non-empty")
    dev_split_data = dev_split_sha256 = None
    if dev_split_json is not None:
        if mode != "dev":
            raise ValueError("dev_split_json is only valid with mode='dev'")
        dev_split_json = Path(dev_split_json).resolve()
        raw_split = dev_split_json.read_bytes()
        dev_split_sha256 = hashlib.sha256(raw_split).hexdigest()
        dev_split_data = json.loads(raw_split)
        dev_partition_ids(dev_split_data)  # fail before anything is created if the structure is wrong
    out = under_root(out_dir)
    if out == ROOT.resolve() or (out.exists() and (not out.is_dir() or any(out.iterdir()))):
        raise FileExistsError(f"Destination must be a new or empty bank directory: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    scratch = under_root(scratch)
    if scratch.is_relative_to(out):
        raise ValueError("Scratch directory must be outside the sealed bank")
    scratch.mkdir(parents=True, exist_ok=True)
    data_root = data_root.resolve()
    protocols_dir = (protocols_dir or data_root / "protocols").resolve()
    runner = CodecRunner(encodec_device=encodec_device, allow_amrnb_q3_proxy=allow_amrnb_q3_proxy,
                         scratch=scratch)
    timings, splits, excluded = defaultdict(Timing), {}, []
    protocol_hashes = {}
    start = perf_counter()
    free_before = shutil.disk_usage(out.parent).free
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=f".{out.name}-") as temp:
        stage = Path(temp) / "bank"
        stage.mkdir()
        selections = {}
        dev_plan = None
        train_roots = 0
        for split in (("train", "dev") if mode == "pilot" else (mode,)):
            protocol_hashes[split] = sha256_file(protocols_dir / PROTOCOLS[split])
            sources = read_protocol(protocols_dir, split)
            totals = Counter(source.label for source in sources.values())
            if split == "train":
                train_roots = min(totals[0], totals[1])
            if mode == "pilot":
                roots = pilot_per_class
            elif split == "train":
                roots = math.floor(train_roots * train_subset_frac)
            else:
                roots = min(totals[0], totals[1], max_dev_rows // (2 * (n_views + 1)))
            recipes = conditions(allow_amrnb_q3_proxy=allow_amrnb_q3_proxy,
                                 include_held_neural=include_held_neural and split == "dev",
                                 include_c11_proxy=use_c11_proxy, families=family_list)
            if n_views > len(recipes):
                raise ValueError(f"Requested {n_views} views for {split}, which has {len(recipes)} recipes")
            if dev_split_data is not None:
                pairs, spec, partition_of, rejected = _select_dev_partitions(
                    sources, dev_split_data, data_root, n_views, max_dev_rows, seed, recipes,
                    timings["source_screen"])
                excluded.extend(rejected)
                dev_plan = (spec, partition_of)
                selections[split] = (pairs, recipes, n_views)
                continue
            pairs, rejected = _select_sources(sources.values(), data_root, split, roots, seed,
                                              timings["source_screen"])
            excluded.extend(rejected)
            views = len(recipes) if mode == "pilot" else n_views
            # Validate the planned coverage before any encoding starts.
            next(_schedule(len(pairs), recipes, views, seed))
            selections[split] = (pairs, recipes, views)
        write_json(stage / "excluded_sources.json", {"sources": excluded})

        checked = set()
        for pairs, recipes, views in selections.values():
            for recipe in recipes:
                if recipe.codec_family not in checked:
                    runner.check_encoder(recipe)
                    checked.add(recipe.codec_family)
        for split, (pairs, recipes, views) in selections.items():
            options = {}
            if split == "dev" and dev_plan is not None:
                spec, partition_of = dev_plan
                options = {"plan": chain.from_iterable(_schedule(count, recipes, views, spec_seed)
                                                       for count, spec_seed in spec),
                           "partition_of": partition_of}
            splits[split] = _build_split(stage, data_root, split, pairs, recipes, views, seed,
                                         batch_pairs, runner, timings, dsp_workers=dsp_workers, **options)
        if dev_split_json is not None:
            splits["dev"].update(dev_split_json=str(dev_split_json), dev_split_sha256=dev_split_sha256)
        if mode == "train":
            splits["train"].update(train_subset_frac=float(train_subset_frac),
                                   train_pool_roots_per_class=int(train_roots))
        if mode == "pilot":
            parity_inputs = list(_read_batch(data_root, "dev", selections["dev"][0][:1]).values())
            with tempfile.TemporaryDirectory(dir=scratch, prefix="wandb-work-") as wandb_work:
                run_root = Path(tempfile.mkdtemp(dir=scratch, prefix="v15-step1-codec-pilot-"))
                locations = dict.fromkeys(("WANDB_CONFIG_DIR", "WANDB_DATA_DIR", "WANDB_CACHE_DIR",
                                           "WANDB_ARTIFACT_DIR"), wandb_work)
                locations["WANDB_DIR"] = str(run_root)
                previous = {name: os.environ.get(name) for name in locations}
                os.environ.update(locations)
                try:
                    _pilot_report(stage, data_root, run_root, splits, timings, runner, train_roots, seed,
                                  n_views, max_dev_rows, parity_inputs, perf_counter() - start, excluded,
                                  free_before)
                finally:
                    for name, value in previous.items():
                        if value is None:
                            os.environ.pop(name, None)
                        else:
                            os.environ[name] = value
        for split, digest in protocol_hashes.items():
            if sha256_file(protocols_dir / PROTOCOLS[split]) != digest:
                raise RuntimeError(f"{split} protocol changed during the build")
        if dev_split_json is not None and sha256_file(dev_split_json) != dev_split_sha256:
            raise RuntimeError("dev split JSON changed during the build")
        manifest = {
            "schema_version": 1, "dataset": str(data_root), "protocols_dir": str(protocols_dir),
            "protocol_sha256": protocol_hashes, "mode": mode, "seed": seed,
            "allow_amrnb_q3_proxy": allow_amrnb_q3_proxy, "include_held_neural": include_held_neural,
            "include_c11_proxy": use_c11_proxy,
            **({"families": family_list} if family_list is not None else {}),
            "disk_free_bytes_before": free_before,
            "splits": splits,
            "files": {path.relative_to(stage).as_posix(): sha256_file(path)
                      for path in sorted(stage.rglob("*")) if path.is_file()},
        }
        write_json(stage / "complete.json", manifest)
        stage.rename(out)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("pilot", "dev", "train"), default="pilot")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--protocols-dir", type=Path)
    parser.add_argument("--n-views", type=int, default=1, help="Coded views per source in full modes and forecasts")
    parser.add_argument("--max-dev-rows", type=int, default=12000, help="Includes clean index rows in dev mode")
    parser.add_argument("--train-subset-frac", type=float, default=1.0)
    parser.add_argument("--pilot-per-class", type=int, default=10)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--encodec-device", choices=("cpu", "mps", "cuda"), default="cpu")
    parser.add_argument("--allow-amrnb-q3-proxy", action="store_true")
    parser.add_argument("--include-held-neural", action="store_true")
    parser.add_argument(
        "--include-c11-proxy", action=argparse.BooleanOptionalAction, default=None,
        help="Include C11_proxy in the grid (default: False in train mode, True in dev/pilot)",
    )
    parser.add_argument("--families", default=None,
                        help="Optional comma-separated codec families subset, e.g. C04,C07,C08,C10")
    parser.add_argument("--batch-pairs", type=int, default=8)
    parser.add_argument("--dsp-workers", type=int, default=1)
    parser.add_argument("--dev-split-json", type=Path, default=None,
                        help="dev_split.json with dev_2400_panel (ckpt) and dev_cal_folds (cal_0..cal_4); dev mode only")
    parser.add_argument("--torch-threads", type=int, default=4)
    args = vars(parser.parse_args())
    if args["families"] is not None:
        args["families"] = [item.strip() for item in args["families"].split(",") if item.strip()]
        if not args["families"]:
            parser.error("--families requires at least one codec family")
    torch.set_num_threads(args.pop("torch_threads"))
    out_dir = args.pop("out_dir")
    build_codec_bank(out_dir, **args)
    print(f"Complete: {out_dir / 'complete.json'}")


if __name__ == "__main__":
    main()
