"""Build V16 Bank 2B: RAM-safe streaming symmetric neural-codec bank (8,000 rows default).

Streams in small chunks (default 250 pairs = 500 clips) with lazy FLAC reads and
<= 8.0s deterministic crop for long utterances so peak system RAM stays < 3.5 GB.
Runs three concurrent persistent worker pools:
  - EnCodec-48k (35%): CPU workers in primary `.venv` (`transformers`)
  - SpeechTokenizer (30%): CPU worker processes in `venv_codecs`
  - SNAC-24k (35%): MPS + CPU worker processes in `venv_codecs`
Never includes held-out `dac` or `mimi`.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import subprocess
import tempfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio.functional as AF

ENCODEC_BW_MAP = {1: 3.0, 2: 6.0, 3: 12.0, 4: 24.0}
SPEECHTOK_NQS = (4, 6, 8)
MAX_RENDER_SAMPLES = 16000 * 8  # <= 8.0s cap (2x 4s crop margin, prevents OOM outliers)
DEFAULT_VENV_CODECS = Path("<EXTERNAL_VOLUME> volume/v15/venv_codecs/bin/python")
DEFAULT_HF_HUB_CACHE = Path("<EXTERNAL_VOLUME> volume/v15/hf_cache/hub")

_ENCODEC_MODEL = None


@dataclass(frozen=True)
class SourceRow:
    utt_id: str
    speaker_id: str
    label: int
    attack_id: str
    audio_path: str


def _match_rms_clip(orig: np.ndarray, proc: np.ndarray) -> np.ndarray:
    if len(proc) < len(orig):
        proc = np.pad(proc, (0, len(orig) - len(proc)))
    proc = np.asarray(proc[: len(orig)], dtype=np.float32)
    if not np.isfinite(proc).all():
        raise FloatingPointError("Non-finite audio from neural codec")
    o = float(np.sqrt(np.mean(orig.astype(np.float64) ** 2) + 1e-12))
    p = float(np.sqrt(np.mean(proc.astype(np.float64) ** 2) + 1e-12))
    out = np.clip((proc * (o / p)).astype(np.float32), -1.0, 1.0)
    if float(np.max(np.abs(out))) < 1e-4:
        raise RuntimeError("Silent output after neural codec roundtrip")
    return out


def _init_encodec_worker(hf_cache_dir: str) -> None:
    global _ENCODEC_MODEL
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    torch.set_num_threads(1)
    from transformers import EncodecModel

    _ENCODEC_MODEL = EncodecModel.from_pretrained(
        "facebook/encodec_48khz", cache_dir=hf_cache_dir, local_files_only=True
    ).eval().to("cpu")


def _render_encodec_item(item: tuple[int, np.ndarray, float]) -> tuple[int, np.ndarray]:
    idx, wave, bw = item
    t = torch.from_numpy(wave.astype(np.float32))
    w48 = AF.resample(t, 16000, 48000)
    inp = w48.unsqueeze(0).unsqueeze(0).expand(1, 2, -1).contiguous()
    with torch.inference_mode():
        enc = _ENCODEC_MODEL.encode(inp, bandwidth=float(bw))
        dec48 = _ENCODEC_MODEL.decode(enc.audio_codes, enc.audio_scales).audio_values[0].mean(dim=0).cpu()
    dec16 = AF.resample(dec48, 48000, 16000).numpy()
    return idx, _match_rms_clip(wave, dec16)


def _persistent_worker_loop(role: str, dev_req: str, hf_cache_dir: Path) -> None:
    """Line-delimited JSON stdin protocol for persistent SNAC or SpeechTokenizer rendering."""
    import sys

    os.environ.setdefault("HF_HOME", str(hf_cache_dir.parent))
    if dev_req == "cpu":
        torch.set_num_threads(1)
    device = torch.device("mps" if (dev_req == "mps" and torch.backends.mps.is_available()) else "cpu")

    snac_m = None
    st_m = None
    if role == "snac":
        from snac import SNAC
        snac_m = SNAC.from_pretrained("hubertsiuzdak/snac_24khz").eval().to(device)
    elif role == "speechtokenizer":
        from huggingface_hub import snapshot_download
        from speechtokenizer import SpeechTokenizer
        snap = Path(snapshot_download("fnlp/SpeechTokenizer", cache_dir=str(hf_cache_dir), local_files_only=True))
        cfg = next(snap.rglob("*config*.json"))
        ckpt = next(snap.rglob("*.pt"))
        st_m = SpeechTokenizer.load_from_checkpoint(str(cfg), str(ckpt)).eval().to(device)
    else:
        raise ValueError(f"Unknown worker role {role!r}")

    print("READY", flush=True)
    for line in sys.stdin:
        msg = line.strip()
        if not msg:
            continue
        if msg == "QUIT":
            break
        req = json.loads(msg)
        items = json.loads(Path(req["manifest"]).read_text())
        in_bin = Path(req["in_bin"])
        out_bin = Path(req["out_bin"])
        with in_bin.open("rb") as fin, out_bin.open("wb") as fout:
            for it in items:
                n = int(it["n_samples"])
                wave = np.fromfile(fin, dtype="<f4", count=n).astype(np.float32)
                if len(wave) != n:
                    raise EOFError(f"Short read in {role}: {len(wave)} != {n}")
                q = int(it["q"])
                if role == "snac":
                    w24 = AF.resample(torch.from_numpy(wave), 16000, 24000)[None, None, :].to(device)
                    with torch.inference_mode():
                        dec24 = snac_m.decode(snac_m.encode(w24))[0, 0].cpu()
                    dec16 = AF.resample(dec24, 24000, 16000).numpy()
                else:
                    wav = torch.from_numpy(wave)[None, None, :].to(device)
                    with torch.inference_mode():
                        codes = st_m.encode(wav, n_q=q)
                        dec16 = st_m.decode(codes)[0, 0].cpu().numpy()
                _match_rms_clip(wave, dec16).astype("<f4").tofile(fout)
        print(f"OK {len(items)}", flush=True)


def _plan_pair_specs(count_per_class: int) -> list[dict]:
    n_enc = round(0.35 * count_per_class)
    n_snac = round(0.35 * count_per_class)
    n_st = count_per_class - n_enc - n_snac
    bws = sorted(ENCODEC_BW_MAP.items())
    specs: list[dict] = []
    for i in range(n_enc):
        q, bw = bws[i % len(bws)]
        specs.append({
            "codec_family": "encodec_48k",
            "codec_q": q,
            "codec_name": f"encodec_48k_{int(bw)}k",
            "actual_encoder": "encodec_48khz",
            "target_kbps": float(bw),
            "observed_kbps": float(bw),
            "observed_bandwidth": "SWB",
            "sample_rate_enc": 48000,
        })
    for _ in range(n_snac):
        specs.append({
            "codec_family": "snac_24k",
            "codec_q": 1,
            "codec_name": "snac_24k",
            "actual_encoder": "snac_24khz",
            "target_kbps": 0.98,
            "observed_kbps": 0.98,
            "observed_bandwidth": "SWB",
            "sample_rate_enc": 24000,
        })
    for i in range(n_st):
        n_q = SPEECHTOK_NQS[i % len(SPEECHTOK_NQS)]
        kbps = float(n_q) * 0.5
        specs.append({
            "codec_family": "speechtokenizer",
            "codec_q": n_q,
            "codec_name": f"speechtokenizer_q{n_q}",
            "actual_encoder": "speechtokenizer_16khz",
            "target_kbps": kbps,
            "observed_kbps": kbps,
            "observed_bandwidth": "WB",
            "sample_rate_enc": 16000,
        })
    return specs


def _select_pair_metadata(count_per_class: int, seed: int) -> list[tuple[SourceRow, SourceRow]]:
    import pandas as pd
    from src.v14.config import TRAIN_ATTACKS
    from src.v15.codec_bank import DATA_ROOT
    from .bank_common import load_sealed_ids_and_speakers
    from .config import CORRUPT_ASVSPOOF5_TRAIN_ROOTS, REPO_ROOT

    idx_path = REPO_ROOT / "experiments/v14-cache-cpu-<KAGGLE_ACCOUNT_ALT>/production/full_train_index.parquet"
    df = pd.read_parquet(idx_path, columns=["utt_id", "speaker_id", "label", "attack_id", "filename"])
    sealed = load_sealed_ids_and_speakers()
    sealed_utts = set(sealed.get("dev_utts", ())) | set(sealed.get("eval_utts", ()))
    sealed_spks = set(sealed.get("dev_spks", ())) | set(sealed.get("eval_spks", ()))
    df = df.loc[
        (~df["utt_id"].astype(str).isin(set(CORRUPT_ASVSPOOF5_TRAIN_ROOTS) | sealed_utts))
        & (~df["speaker_id"].astype(str).isin(sealed_spks))
    ].reset_index(drop=True)

    flac_dir = DATA_ROOT / "train/flac_T"
    if not flac_dir.is_dir():
        flac_dir = DATA_ROOT
    rng = np.random.default_rng(seed)
    bf_df = df.loc[df["label"] == 0].reset_index(drop=True)
    bf_idx = rng.permutation(len(bf_df))[:count_per_class]
    bf_rows = [
        SourceRow(
            utt_id=str(r.utt_id), speaker_id=str(r.speaker_id), label=0,
            attack_id=str(r.attack_id or "bonafide"), audio_path=str(flac_dir / str(r.filename)),
        )
        for r in bf_df.iloc[bf_idx].itertuples(index=False)
    ]

    by_atk: dict[str, list[SourceRow]] = defaultdict(list)
    sp_df = df.loc[df["label"] == 1].reset_index(drop=True)
    for r in sp_df.itertuples(index=False):
        atk = str(r.attack_id)
        if atk in TRAIN_ATTACKS:
            by_atk[atk].append(SourceRow(
                utt_id=str(r.utt_id), speaker_id=str(r.speaker_id), label=1,
                attack_id=atk, audio_path=str(flac_dir / str(r.filename)),
            ))

    sp_rows: list[SourceRow] = []
    per_atk = count_per_class // len(TRAIN_ATTACKS)
    rem = count_per_class - per_atk * len(TRAIN_ATTACKS)
    for i, atk in enumerate(sorted(TRAIN_ATTACKS)):
        pool = by_atk[atk]
        take = per_atk + (1 if i < rem else 0)
        pick = rng.permutation(len(pool))[:take]
        sp_rows.extend(pool[int(j)] for j in pick.tolist())
    rng.shuffle(sp_rows)
    if len(bf_rows) < count_per_class or len(sp_rows) < count_per_class:
        raise RuntimeError(f"Insufficient roots: bf={len(bf_rows)} sp={len(sp_rows)} < {count_per_class}")
    return list(zip(bf_rows, sp_rows))


def _load_crop_wave(path: str, utt_id: str) -> np.ndarray:
    from src.v15.codec_bank import stable_hash
    w, sr = sf.read(path, dtype="float32", always_2d=False)
    if w.ndim == 2:
        w = w.mean(axis=1)
    if int(sr) != 16000:
        w = AF.resample(torch.from_numpy(w), int(sr), 16000).numpy()
    if len(w) > MAX_RENDER_SAMPLES:
        rng = np.random.default_rng(stable_hash("nc8s", utt_id) & 0xFFFFFFFF)
        start = int(rng.integers(0, len(w) - MAX_RENDER_SAMPLES + 1))
        w = w[start : start + MAX_RENDER_SAMPLES]
    return np.asarray(w, dtype=np.float32)


def _spawn_worker(venv_codecs: Path, role: str, device: str, hf_cache_dir: Path) -> subprocess.Popen:
    env = {**os.environ, "HF_HOME": str(hf_cache_dir.parent), "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    proc = subprocess.Popen(
        [
            str(venv_codecs),
            str(Path(__file__).resolve()),
            "--persistent-role", role,
            "--worker-device", device,
            "--hf-cache-dir", str(hf_cache_dir),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        bufsize=1,
        env=env,
    )
    ready = proc.stdout.readline().strip()
    if ready != "READY":
        raise RuntimeError(f"Persistent worker {role}({device}) failed startup: {ready!r}")
    return proc


def _dispatch_worker_chunk(proc: subprocess.Popen, tmp_dir: Path, tag: str, items: list[tuple[int, int, np.ndarray]]) -> list[tuple[int, np.ndarray]]:
    if not items:
        return []
    man_p = tmp_dir / f"{tag}.json"
    in_p = tmp_dir / f"{tag}.in.bin"
    out_p = tmp_dir / f"{tag}.out.bin"
    meta = [{"rec_idx": idx, "q": q, "n_samples": len(w)} for idx, q, w in items]
    man_p.write_text(json.dumps(meta))
    with in_p.open("wb") as f:
        for _, _, w in items:
            w.astype("<f4").tofile(f)
    proc.stdin.write(json.dumps({"manifest": str(man_p), "in_bin": str(in_p), "out_bin": str(out_p)}) + "\n")
    proc.stdin.flush()
    ack = proc.stdout.readline().strip()
    if not ack.startswith("OK "):
        raise RuntimeError(f"Worker {tag} failed: {ack!r}")
    out: list[tuple[int, np.ndarray]] = []
    with out_p.open("rb") as f:
        for idx, _, w in items:
            arr = np.fromfile(f, dtype="<f4", count=len(w)).astype(np.float32)
            if len(arr) != len(w):
                raise EOFError(f"Short read from {tag} worker for rec {idx}")
            out.append((idx, arr))
    for p in (man_p, in_p, out_p):
        p.unlink(missing_ok=True)
    return out


def build_neural_codec_bank(
    out_dir: Path,
    *,
    count_per_class: int = 4000,
    chunk_pairs: int = 250,
    seed: int = 2027,
    encodec_workers: int = 3,
    st_workers: int = 3,
    snac_devices: tuple[str, ...] = ("mps", "cpu"),
    venv_codecs: Path = DEFAULT_VENV_CODECS,
    hf_cache_dir: Path = DEFAULT_HF_HUB_CACHE,
) -> dict:
    import pandas as pd
    from src.v14.data_prep import TarShardWriter
    from .bank_common import atomic_write_json, finalize_and_verify_v16_bank, write_bank_row

    out_dir = Path(out_dir).resolve()
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"Destination exists and is non-empty: {out_dir}")
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    if not Path(venv_codecs).is_file():
        raise FileNotFoundError(f"venv_codecs python missing: {venv_codecs}")

    from transformers import EncodecModel
    _ = EncodecModel.from_pretrained("facebook/encodec_48khz", cache_dir=str(hf_cache_dir))

    pairs = _select_pair_metadata(count_per_class, seed)
    pair_specs = _plan_pair_specs(len(pairs))
    rng = np.random.default_rng(seed)
    pair_specs = [pair_specs[int(i)] for i in rng.permutation(len(pair_specs)).tolist()]

    workers: list[subprocess.Popen] = []
    with tempfile.TemporaryDirectory(dir=out_dir.parent, prefix=".nc-") as tmp:
        tmp_path = Path(tmp)
        stage = tmp_path / "bank"
        stage.mkdir()
        atomic_write_json(stage / "excluded_sources.json", {"sources": ["T_0000000502"]})
        writer = TarShardWriter(stage / "shards", "train_codec", base_dir=stage)
        rows = []

        st_procs = [_spawn_worker(venv_codecs, "speechtokenizer", "cpu", hf_cache_dir) for _ in range(max(1, int(st_workers)))]
        snac_procs = [_spawn_worker(venv_codecs, "snac", d, hf_cache_dir) for d in snac_devices]
        workers = st_procs + snac_procs

        try:
            with concurrent.futures.ProcessPoolExecutor(
                max_workers=max(1, int(encodec_workers)),
                initializer=_init_encodec_worker,
                initargs=(str(hf_cache_dir),),
            ) as enc_ex, concurrent.futures.ThreadPoolExecutor(max_workers=len(st_procs) + len(snac_procs)) as io_ex:
                total_chunks = (len(pairs) + chunk_pairs - 1) // chunk_pairs
                for chunk_i, start in enumerate(range(0, len(pairs), chunk_pairs), 1):
                    end = min(len(pairs), start + chunk_pairs)
                    records: list[tuple[SourceRow, dict]] = []
                    enc_tasks: list[tuple[int, np.ndarray, float]] = []
                    st_buckets: list[list[tuple[int, int, np.ndarray]]] = [[] for _ in st_procs]
                    snac_items: list[tuple[int, int, np.ndarray]] = []
                    st_rr = 0

                    for p_idx in range(start, end):
                        spec = pair_specs[p_idx]
                        for src in pairs[p_idx]:
                            rec_idx = len(records)
                            records.append((src, spec))
                            w = _load_crop_wave(src.audio_path, src.utt_id)
                            fam = spec["codec_family"]
                            if fam == "encodec_48k":
                                enc_tasks.append((rec_idx, w, spec["target_kbps"]))
                            elif fam == "speechtokenizer":
                                st_buckets[st_rr % len(st_procs)].append((rec_idx, spec["codec_q"], w))
                                st_rr += 1
                            elif fam == "snac_24k":
                                snac_items.append((rec_idx, spec["codec_q"], w))
                            else:
                                raise ValueError(fam)

                    # Balance SNAC ~56% MPS / ~44% CPU across available SNAC workers
                    snac_buckets: list[list[tuple[int, int, np.ndarray]]] = [[] for _ in snac_procs]
                    if len(snac_procs) == 2 and snac_devices == ("mps", "cpu"):
                        for k, it in enumerate(snac_items):
                            snac_buckets[0 if (k % 9) < 5 else 1].append(it)
                    else:
                        for k, it in enumerate(snac_items):
                            snac_buckets[k % len(snac_procs)].append(it)

                    futs = []
                    for wi, (proc, bucket) in enumerate(zip(st_procs, st_buckets)):
                        futs.append(io_ex.submit(_dispatch_worker_chunk, proc, tmp_path, f"st_c{chunk_i}_w{wi}", bucket))
                    for wi, (proc, bucket) in enumerate(zip(snac_procs, snac_buckets)):
                        futs.append(io_ex.submit(_dispatch_worker_chunk, proc, tmp_path, f"sn_c{chunk_i}_w{wi}", bucket))

                    rendered: dict[int, np.ndarray] = {}
                    if enc_tasks:
                        for rec_idx, arr in enc_ex.map(_render_encodec_item, enc_tasks, chunksize=4):
                            rendered[rec_idx] = arr
                    for fut in concurrent.futures.as_completed(futs):
                        for rec_idx, arr in fut.result():
                            rendered[rec_idx] = arr

                    for rec_idx, (src, spec) in enumerate(records):
                        rows.append(
                            write_bank_row(
                                writer,
                                utt_id=src.utt_id,
                                speaker_id=src.speaker_id,
                                label=src.label,
                                attack_id=src.attack_id,
                                codec_family=spec["codec_family"],
                                codec_q=spec["codec_q"],
                                codec_name=spec["codec_name"],
                                actual_encoder=spec["actual_encoder"],
                                tool_version=f"v16-neural-torch{torch.__version__}",
                                target_kbps=spec["target_kbps"],
                                observed_kbps=spec["observed_kbps"],
                                observed_bandwidth=spec["observed_bandwidth"],
                                sample_rate_enc=spec["sample_rate_enc"],
                                is_proxy=False,
                                wave=rendered[rec_idx],
                            )
                        )
                    print(f"[neural-codecs] chunk {chunk_i}/{total_chunks} complete ({len(rows)}/{2 * len(pairs)} rows)", flush=True)
        finally:
            writer.close()
            for p in workers:
                try:
                    if p.poll() is None and p.stdin:
                        p.stdin.write("QUIT\n")
                        p.stdin.flush()
                        p.wait(timeout=10)
                except Exception:
                    p.kill()

        df = pd.DataFrame(rows).sort_values(["utt_id", "codec_family", "codec_q"]).reset_index(drop=True)
        df.to_parquet(stage / "train_codec_shards.parquet", index=False)
        res = finalize_and_verify_v16_bank(
            stage,
            "train_codec_shards.parquet",
            require_symmetric=True,
            metadata={"seed": seed, "max_render_sec": 8.0, "families": ["encodec_48k", "snac_24k", "speechtokenizer"]},
        )
        stage.rename(out_dir)
    print(f"[neural-codecs] COMPLETE & VERIFIED at {out_dir}: {res['verify']}", flush=True)
    return res


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", type=Path, default=Path("<EXTERNAL_VOLUME> volume/v16/banks/v16-train-bank-neural-codecs"))
    p.add_argument("--count-per-class", type=int, default=4000)
    p.add_argument("--chunk-pairs", type=int, default=250)
    p.add_argument("--seed", type=int, default=2027)
    p.add_argument("--encodec-workers", type=int, default=3)
    p.add_argument("--st-workers", type=int, default=3)
    p.add_argument("--hf-cache-dir", type=Path, default=DEFAULT_HF_HUB_CACHE)
    p.add_argument("--persistent-role", choices=("snac", "speechtokenizer"), default=None)
    p.add_argument("--worker-device", default="cpu")
    args = p.parse_args()
    if args.persistent_role:
        _persistent_worker_loop(args.persistent_role, args.worker_device, args.hf_cache_dir)
    else:
        build_neural_codec_bank(
            args.out_dir,
            count_per_class=args.count_per_class,
            chunk_pairs=args.chunk_pairs,
            seed=args.seed,
            encodec_workers=args.encodec_workers,
            st_workers=args.st_workers,
            hf_cache_dir=args.hf_cache_dir,
        )
