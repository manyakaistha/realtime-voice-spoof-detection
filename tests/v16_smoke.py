"""End-to-end V16 verification tests (Gate A, sampler quotas, single-transform aug, train smoke, calibration, deploy bench)."""
from __future__ import annotations

import hashlib
import json
import math
import re
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch

from src.v14.data_prep import TarShardWriter
from src.v16.calibrate_v16 import V14_DEFAULT_CONTROLS, main as calibrate_main
from src.v16.config import DEV_SPLIT_PATH, F1_MANIFEST_PATH, OPERATIONAL_MIL_ALPHA, SAMPLE_RATE
from src.v16.data_loader import (
    VIEW_CACHED,
    VIEW_CLEAN,
    VIEW_LIVE_AUG,
    V16SingleTransformGpuAug,
    V16StratifiedViewSampler,
    V16TrainDataset,
    V16V14GpuAug,
    _parse_dfadd_meta,
    load_dfadd_ext_bank,
    run_gate_a_leakage_audit,
)
from src.v16.deploy_bench import run_v16_deploy_benchmark
from src.v16.eval_dev import build_v16_detector_from_meta, load_v16_checkpoint
from src.v16.train import main as train_main


def _assert_raises(exc_cls, pattern: str, fn):
    try:
        fn()
    except exc_cls as exc:
        if not re.search(pattern, str(exc)):
            raise AssertionError(f"Expected regex {pattern!r} in {exc!s}")
        return
    raise AssertionError(f"Expected {exc_cls.__name__} matching {pattern!r}, but no exception raised")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _make_base_train_df(n_per_group: int = 8) -> pd.DataFrame:
    rows = []
    idx = 0
    for corp, atk_prefix in (("asv5", "A01"), ("dfadd", "dfadd:fastspeech"), ("asv19la", "asv19:A01"), ("mlaad_en", "mlaad:vits")):
        for lbl in (0, 1):
            for i in range(n_per_group):
                uid = f"u_{corp}_{lbl}_{i}_{idx}"
                rows.append({
                    "utt_id": uid,
                    "speaker_id": f"spk_{corp}_{i}",
                    "label": lbl,
                    "attack_id": "bonafide" if lbl == 0 else f"{atk_prefix}_{i % 2}",
                    "corpus": corp,
                    "bank_tag": "clean_root",
                    "codec_family": "clean",
                    "codec_q": 0,
                    "path": f"/tmp/nonexistent/{uid}.flac",
                    "shard_path": "",
                    "byte_offset": 0,
                    "byte_length": 0,
                    "num_frames": 32000,
                    "sample_rate": SAMPLE_RATE,
                    "duration_sec": 2.0,
                    "raw_utt_id": uid,
                    "raw_speaker_id": f"spk_{corp}_{i}",
                })
                idx += 1
    for btag, fams in (
        ("v15_full", ("C01", "C10")),
        ("v15_priority", ("C04", "C07")),
        ("c11v2", ("C11_v2",)),
        ("neural_codecs", ("encodec_48k", "snac_24k", "speechtokenizer")),
    ):
        for lbl in (0, 1):
            for f in fams:
                for i in range(n_per_group // 2):
                    uid = f"b_{btag}_{f}_{lbl}_{i}_{idx}"
                    rows.append({
                        "utt_id": uid,
                        "speaker_id": f"spk_bank_{i}",
                        "label": lbl,
                        "attack_id": "bonafide" if lbl == 0 else f"A0{(i % 4) + 1}",
                        "corpus": "asv5_cached",
                        "bank_tag": btag,
                        "codec_family": f,
                        "codec_q": i % 2,
                        "path": "",
                        "shard_path": f"/tmp/nonexistent/{uid}.tar",
                        "byte_offset": 0,
                        "byte_length": 100,
                        "num_frames": 32000,
                        "sample_rate": SAMPLE_RATE,
                        "duration_sec": 2.0,
                        "raw_utt_id": uid,
                        "raw_speaker_id": f"spk_bank_{i}",
                    })
                    idx += 1
    return pd.DataFrame(rows)


def test_gate_a_leakage_fail_closed():
    df = _make_base_train_df(4)
    res = run_gate_a_leakage_audit([df])
    assert res["gate_a"] == "PASS"
    assert res["utt_overlap"] == 0
    assert res["speaker_overlap"] == 0
    assert res["banned_codecs"] == 0
    assert res["banned_generators"] == 0

    dev_raw = json.loads(DEV_SPLIT_PATH.read_text())
    dev_utt = next(iter(dev_raw["dev_2400_panel"].keys()))
    bad_utt = df.copy()
    bad_utt.loc[0, "utt_id"] = str(dev_utt)
    _assert_raises(RuntimeError, r"GATE A FAIL.*utterance", lambda: run_gate_a_leakage_audit([bad_utt]))

    if F1_MANIFEST_PATH.is_file():
        f1 = pd.read_csv(F1_MANIFEST_PATH, nrows=5, dtype=str)
        spk_col = next(c for c in ("speaker_id", "spk", "speaker") if c in f1.columns)
        bad_spk = df.copy()
        bad_spk.loc[0, "speaker_id"] = str(f1.loc[0, spk_col]).strip()
        _assert_raises(RuntimeError, r"GATE A FAIL.*speaker", lambda: run_gate_a_leakage_audit([bad_spk]))

    bad_codec = df.copy()
    bad_codec.loc[len(bad_codec) - 1, "codec_family"] = "mimi"
    _assert_raises(RuntimeError, r"GATE A FAIL.*banned codec", lambda: run_gate_a_leakage_audit([bad_codec]))

    bad_gen = df.copy()
    ml_idx = bad_gen.index[bad_gen["corpus"] == "mlaad_en"][0]
    bad_gen.loc[ml_idx, "attack_id"] = "mlaad:xtts_v2"
    _assert_raises(RuntimeError, r"GATE A FAIL.*banned generator", lambda: run_gate_a_leakage_audit([bad_gen]))

    assert _parse_dfadd_meta("p236_274_GradTTS.flac", "spoofed") == ("dfadd:GradTTS", "dfadd:p236", 1)
    assert _parse_dfadd_meta("p236_274.flac", "bonafide") == ("dfadd_bf", "dfadd:p236", 0)
    assert _parse_dfadd_meta("GradTTS_p236_274.flac", 1) == ("dfadd:GradTTS", "dfadd:p236", 1)
    _assert_raises(ValueError, r"Unsupported DFADD label", lambda: _parse_dfadd_meta("x.flac", "unknown"))

    with tempfile.TemporaryDirectory(prefix="v16_dfadd_unit_") as td:
        import io as _io
        bdir = Path(td) / "bank"
        bdir.mkdir()
        writer = TarShardWriter(bdir / "shards", "ext_dfadd", base_dir=bdir)
        rows = []
        try:
            for k in range(4):
                w = (0.1 * np.sin(2.0 * math.pi * (220 + 20 * k) * np.arange(SAMPLE_RATE) / SAMPLE_RATE)).astype(np.float32)
                buf = _io.BytesIO()
                sf.write(buf, w, SAMPLE_RATE, format="FLAC", subtype="PCM_16")
                blob = buf.getvalue()
                sp, off, blen = writer.add_bytes(f"u_{k}.flac", blob)
                lbl = k % 2
                rows.append({
                    "utt_id": f"dfadd:p236_{k}" if lbl == 0 else f"dfadd:p236_{k}_GradTTS.flac",
                    "speaker_id": "dfadd:p236",
                    "label": lbl,
                    "attack_id": "dfadd_bf" if lbl == 0 else "dfadd:GradTTS",
                    "corpus": "dfadd",
                    "bank_tag": "clean_root",
                    "codec_family": "clean",
                    "codec_q": 0,
                    "shard_path": sp,
                    "byte_offset": off,
                    "byte_length": blen,
                    "num_frames": SAMPLE_RATE,
                    "sample_rate": SAMPLE_RATE,
                    "duration_sec": 1.0,
                    "raw_utt_id": f"p236_{k}.flac",
                    "raw_speaker_id": "p236",
                })
        finally:
            writer.close()
        pd.DataFrame(rows).to_parquet(bdir / "ext_dfadd_shards.parquet", index=False)
        (bdir / "verify_report.json").write_text(json.dumps({"status": "verified", "banned_codecs": 0, "sealed_overlap": 0}))
        loaded_df = load_dfadd_ext_bank(bdir)
        assert len(loaded_df) == 4
        assert (loaded_df["corpus"] == "dfadd").all()
        assert all(Path(p).is_file() for p in loaded_df["shard_path"])
        # Also test flat Kaggle *.tar.bin resolution
        bin_path = bdir / "ext_dfadd_000.tar.bin"
        (bdir / "shards" / "ext_dfadd_000.tar").rename(bin_path)
        loaded_flat = load_dfadd_ext_bank(bdir)
        assert all(Path(p) == bin_path.resolve() for p in loaded_flat["shard_path"])
        ga = run_gate_a_leakage_audit([loaded_flat])
        assert ga["gate_a"] == "PASS"


def test_stratified_view_sampler_quotas():
    df = _make_base_train_df(6)
    sampler = V16StratifiedViewSampler(df, draws_per_class=1000, view_probs=(0.40, 0.25, 0.35), seed=42)
    audit = sampler.describe_epoch(0)
    assert audit["total_planned"] == 2000
    assert audit["by_class_view"] == {
        "0:clean": 400, "0:live_aug": 250, "0:cached": 350,
        "1:clean": 400, "1:live_aug": 250, "1:cached": 350,
    }
    assert audit["by_class_corpus"]["0:asv5"] == round(650 * 0.80)
    assert audit["by_class_corpus"]["1:asv5"] == round(650 * 0.80)
    assert audit["by_class_corpus"]["0:dfadd"] == round(650 * 0.10)
    assert audit["by_class_corpus"]["0:asv19la"] == round(650 * 0.07)
    assert audit["by_class_corpus"]["0:mlaad_en"] == 650 - audit["by_class_corpus"]["0:asv5"] - audit["by_class_corpus"]["0:dfadd"] - audit["by_class_corpus"]["0:asv19la"]
    assert audit["by_class_bank"]["0:v15_full"] == 105
    assert audit["by_class_bank"]["0:v15_priority"] in (122, 123)
    assert audit["by_class_bank"]["0:neural_codecs"] == 70

    r0 = list(V16StratifiedViewSampler(df, draws_per_class=1000, seed=42, rank=0, world_size=2))
    r1 = list(V16StratifiedViewSampler(df, draws_per_class=1000, seed=42, rank=1, world_size=2))
    assert len(r0) == 1000 and len(r1) == 1000


def test_single_transform_gpu_aug_and_crop_aligned_pair(tmp_path: Path):
    torch.manual_seed(7)
    aug = V16SingleTransformGpuAug(
        rir_bank=torch.randn(4, 4000) * 0.1,
        musan_bank=torch.randn(4, 16000) * 0.1,
        musan_snr_min=10.0,
        musan_snr_max=25.0,
    )
    waves = torch.randn(12, 64000) * 0.1
    views = torch.tensor([VIEW_CLEAN] * 4 + [VIEW_LIVE_AUG] * 4 + [VIEW_CACHED] * 4, dtype=torch.long)
    out, counts = aug(waves, views)
    assert torch.equal(out[:4], waves[:4]), "clean view must be untouched"
    assert torch.equal(out[8:], waves[8:]), "cached view must be untouched"
    assert sum(counts.values()) == 4, "each live_aug row receives exactly 1 transform"
    assert torch.isfinite(out).all() and (out.abs() <= 1.0 + 1e-6).all()

    wav_path = tmp_path / "root_pair.flac"
    t = np.linspace(0, 6.0, 6 * SAMPLE_RATE, endpoint=False, dtype=np.float32)
    sig = 0.25 * np.sin(2 * np.pi * 330.0 * t + 0.01 * t**2)
    sf.write(wav_path, sig, SAMPLE_RATE, format="FLAC", subtype="PCM_16")
    writer = TarShardWriter(tmp_path / "shards", "pair", base_dir=tmp_path)
    buf = wav_path.read_bytes()
    sp_rel, off, blen = writer.add_bytes("pair.flac", buf)
    writer.close()

    df_pair = pd.DataFrame([
        {
            "utt_id": "T_SYNTH_001", "speaker_id": "SPK_SYNTH_01", "label": 1, "attack_id": "A01",
            "corpus": "asv5", "bank_tag": "clean_root", "codec_family": "clean", "codec_q": 0,
            "path": str(wav_path), "shard_path": "", "byte_offset": 0, "byte_length": 0,
            "num_frames": len(sig), "sample_rate": SAMPLE_RATE, "duration_sec": 6.0,
            "raw_utt_id": "T_SYNTH_001", "raw_speaker_id": "SPK_SYNTH_01",
        },
        {
            "utt_id": "T_SYNTH_001", "speaker_id": "SPK_SYNTH_01", "label": 1, "attack_id": "A01",
            "corpus": "asv5_cached", "bank_tag": "c11v2", "codec_family": "C11_v2", "codec_q": 1,
            "path": "", "shard_path": str((tmp_path / sp_rel).resolve()), "byte_offset": off, "byte_length": blen,
            "num_frames": len(sig), "sample_rate": SAMPLE_RATE, "duration_sec": 6.0,
            "raw_utt_id": "T_SYNTH_001", "raw_speaker_id": "SPK_SYNTH_01",
        },
    ])
    ds = V16TrainDataset(df_pair, paired_kl_frac=1.0, seed=99)
    item = ds[(1, VIEW_CACHED)]
    assert item["has_pair"] is True
    assert torch.allclose(item["wave"], item["pair_wave"], atol=1e-6)


def test_nonssl_end_to_end_train_eval_and_deploy_bench(tmp_path: Path):
    flac_dir = tmp_path / "asv5_flac"
    flac_dir.mkdir()
    rng = np.random.default_rng(123)
    train_rows = []
    for i in range(12):
        lbl = i % 2
        uid = f"T_UNIT_{i:04d}"
        dur_s = 3.0 if i % 3 else 4.5
        sig = (0.2 * rng.standard_normal(int(dur_s * SAMPLE_RATE))).astype(np.float32)
        sf.write(flac_dir / f"{uid}.flac", sig, SAMPLE_RATE, format="FLAC", subtype="PCM_16")
        train_rows.append({
            "utt_id": uid,
            "speaker_id": f"SPK_TR_{i % 4}",
            "label": lbl,
            "attack_id": "-" if lbl == 0 else f"A0{(i % 3) + 1}",
            "partition": "train",
            "filename": f"{uid}.flac",
            "num_frames": len(sig),
            "sample_rate": SAMPLE_RATE,
            "duration_sec": dur_s,
        })
    train_idx_p = tmp_path / "full_train_index.parquet"
    pd.DataFrame(train_rows).to_parquet(train_idx_p, index=False)

    # Synthetic ckpt + cal dev files so validation & EMA apply/restore run end-to-end
    dev_dir = tmp_path / "dev_12k"
    dev_dir.mkdir()
    dev_rows = []
    panel_map = {}
    cal_folds = {"0": {"speaker_ids": ["SPK_CAL_0"], "utterance_ids": []}}
    for i in range(8):
        lbl = i % 2
        uid = f"D_UNIT_{i:04d}"
        is_ckpt = i < 6
        spk = f"SPK_CK_{i % 2}" if is_ckpt else "SPK_CAL_0"
        sig = (0.15 * rng.standard_normal(4 * SAMPLE_RATE)).astype(np.float32)
        fp = dev_dir / f"{uid}.flac"
        sf.write(fp, sig, SAMPLE_RATE, format="FLAC", subtype="PCM_16")
        dev_rows.append({
            "utt_id": uid, "speaker_id": spk, "label": lbl,
            "attack_id": "-" if lbl == 0 else "A09", "condition": "clean",
            "path": str(fp), "num_frames": len(sig), "sample_rate": SAMPLE_RATE,
        })
        if is_ckpt:
            panel_map[uid] = spk
        else:
            cal_folds["0"]["utterance_ids"].append(uid)

    dev_clean_p = dev_dir / "dev_clean_index.parquet"
    pd.DataFrame(dev_rows).to_parquet(dev_clean_p, index=False)
    dev_split_p = tmp_path / "dev_split.json"
    dev_split_p.write_text(json.dumps({"dev_2400_panel": panel_map, "dev_cal_folds": cal_folds}))

    musan_p = tmp_path / "musan_bank.pt"
    rir_p = tmp_path / "rir_bank.pt"
    torch.save(torch.randn(4, 16000) * 0.05, musan_p)
    torch.save(torch.randn(4, 4000) * 0.05, rir_p)

    out_dir = tmp_path / "run_out" / "production"
    rep = train_main([
        "--exp-id", "v16-smoke-nonssl",
        "--arch", "non_ssl_cqt_phase",
        "--epochs", "1",
        "--draws-per-class", "8",
        "--batch-size", "4",
        "--grad-accum", "1",
        "--grad-ckpt",
        "--val-epochs", "1",
        "--eval-batch-size", "4",
        "--num-workers", "0",
        "--device", "cpu",
        "--view-probs", "0.0,0.5,0.5",
        "--paired-kl-frac", "1.0",
        "--pcl-kl-weight", "0.25",
        "--pcl-cos-weight", "0.25",
        "--label-smoothing", "0.02",
        "--input-root", str(tmp_path),
        "--train-index", str(train_idx_p),
        "--asv5-flac-dir", str(flac_dir),
        "--dev-split-json", str(dev_split_p),
        "--musan-bank", str(musan_p),
        "--rir-bank", str(rir_p),
        "--skip-dfadd", "--skip-asv19", "--skip-mlaad", "--skip-banks",
        "--out-dir", str(out_dir),
    ])
    assert rep["gate_a"]["gate_a"] == "PASS"
    assert rep["best_val"] is not None and math.isfinite(rep["best_val"]["selection_composite"])
    ckpt_p = out_dir / "best_model.pt"
    assert ckpt_p.is_file() and (out_dir / "epoch_01.pt").is_file() and (out_dir / "last_model.pt").is_file() and (out_dir / "train_report.json").is_file()
    comp = json.loads((out_dir / "complete.json").read_text())
    assert comp["status"] == "completed"
    assert "production/epoch_01.pt" in comp["hashes"]
    for rel, exp_sha in comp["hashes"].items():
        fp = (out_dir.parent / rel) if rel.startswith("production/") else (out_dir / rel)
        assert _sha256_file(fp) == exp_sha

    wandb_runs = list((out_dir.parent / "wandb").glob("offline-run-*"))
    assert wandb_runs and list(wandb_runs[0].glob("run-*.wandb"))
    assert (wandb_runs[0] / "files" / "config.yaml").is_file()
    assert (wandb_runs[0] / "files" / "wandb-summary.json").is_file()

    state, meta = load_v16_checkpoint("v16-smoke-nonssl", ckpt_p, comp["hashes"]["production/best_model.pt"])
    model = build_v16_detector_from_meta(meta, state).eval()
    assert math.isclose(meta["eval_mil_alpha"], OPERATIONAL_MIL_ALPHA["non_ssl_cqt_phase"])
    with torch.inference_mode():
        y = model(torch.randn(2, 64000) * 0.1, torch.ones(2, 64000, dtype=torch.bool))
    assert y["logit"].shape == (2,) and y["mil_logit"].shape == (2,) and torch.isfinite(y["logit"]).all()

    # CPU deploy_bench parity smoke test using trained NonSSL checkpoint
    manifest_p = dev_dir / "bench_manifest.csv"
    pd.DataFrame([{"utt_id": r["utt_id"], "label": r["label"], "path": Path(r["path"]).name} for r in dev_rows[:4]]).to_csv(manifest_p, index=False)
    cal_p = tmp_path / "bench_cal.json"
    cal_p.write_text(json.dumps({
        "schema_version": 16,
        "score_direction": "higher_is_spoof",
        "model_names": ["v16-smoke-nonssl"],
        "feature_names": ["v16-smoke-nonssl"],
        "means": [0.0],
        "stds": [1.0],
        "weights": [1.0],
        "bias": 0.0,
        "mil_alpha": {"v16-smoke-nonssl": 0.0},
    }))
    bench_out = tmp_path / "bench_out"
    bench_rep = run_v16_deploy_benchmark(
        manifest=manifest_p,
        out_dir=bench_out,
        variants=("distinct_3bb_trio_fp16",),
        device_name="cpu",
        input_root=tmp_path,
        calibrator_path=cal_p,
        calibrator_sha256=_sha256_file(cal_p),
        checkpoint_paths={"v16-smoke-nonssl": str(ckpt_p)},
        checkpoint_sha256s={"v16-smoke-nonssl": comp["hashes"]["production/best_model.pt"]},
        warmup=1,
        clips_per_run=4,
        runs=1,
        disable_wandb=True,
    )
    assert bench_rep["status"] == "completed"
    assert bench_rep["variants"]["distinct_3bb_trio_fp16"]["passes_score_parity"] is True
    return ckpt_p


def test_wave3_v14_gpu_aug_and_init_checkpoint(tmp_path: Path, init_ckpt: Path):
    # Direct V16V14GpuAug mask zeroing check
    aug = V16V14GpuAug(
        rir_bank=torch.randn(2, 4000) * 0.05,
        musan_bank=torch.randn(2, 16000) * 0.05,
        p_gpu_on_cached=1.0,
    )
    waves = torch.randn(4, 32000) * 0.1
    mask = torch.ones(4, 32000, dtype=torch.bool)
    mask[:, 24000:] = False
    vc = torch.tensor([VIEW_CLEAN, VIEW_LIVE_AUG, VIEW_CACHED, VIEW_LIVE_AUG])
    out, counts = aug(waves, vc, mask=mask)
    assert counts["live_v14_gpu"] == 2 and counts["cached_v14_gpu"] == 1
    assert torch.allclose(out[0, :24000], waves[0, :24000], atol=1e-6)
    assert torch.allclose(out[:, 24000:], torch.zeros(4, 8000), atol=1e-7)

    # Synthetic train with v14_gpu + bank_weights + jitter_silence + init_checkpoint round-trip
    flac_dir = tmp_path / "asv5_flac"
    flac_dir.mkdir()
    rng = np.random.default_rng(77)
    train_rows = []
    for i in range(8):
        lbl = i % 2
        uid = f"T_W3_{i:04d}"
        sig = (0.2 * rng.standard_normal(4 * SAMPLE_RATE)).astype(np.float32)
        sf.write(flac_dir / f"{uid}.flac", sig, SAMPLE_RATE, format="FLAC", subtype="PCM_16")
        train_rows.append({
            "utt_id": uid, "speaker_id": f"SPK_W3_{i % 2}", "label": lbl,
            "attack_id": "-" if lbl == 0 else "A01", "partition": "train",
            "filename": f"{uid}.flac", "num_frames": len(sig), "sample_rate": SAMPLE_RATE, "duration_sec": 4.0,
        })
    train_idx_p = tmp_path / "full_train_index.parquet"
    pd.DataFrame(train_rows).to_parquet(train_idx_p, index=False)

    dev_dir = tmp_path / "dev_12k"
    dev_dir.mkdir()
    dev_rows = []
    panel_map = {}
    cal_folds = {"0": {"speaker_ids": ["SPK_CALW3_0"], "utterance_ids": []}}
    for i in range(8):
        lbl = i % 2
        uid = f"D_W3_{i:04d}"
        is_ckpt = i < 6
        spk = f"SPK_CKW3_{i % 2}" if is_ckpt else "SPK_CALW3_0"
        sig = (0.15 * rng.standard_normal(4 * SAMPLE_RATE)).astype(np.float32)
        fp = dev_dir / f"{uid}.flac"
        sf.write(fp, sig, SAMPLE_RATE, format="FLAC", subtype="PCM_16")
        dev_rows.append({
            "utt_id": uid, "speaker_id": spk, "label": lbl,
            "attack_id": "-" if lbl == 0 else "A09", "condition": "clean",
            "path": str(fp), "num_frames": len(sig), "sample_rate": SAMPLE_RATE,
        })
        if is_ckpt:
            panel_map[uid] = spk
        else:
            cal_folds["0"]["utterance_ids"].append(uid)
    dev_clean_p = dev_dir / "dev_clean_index.parquet"
    pd.DataFrame(dev_rows).to_parquet(dev_clean_p, index=False)
    dev_split_p = tmp_path / "dev_split.json"
    dev_split_p.write_text(json.dumps({"dev_2400_panel": panel_map, "dev_cal_folds": cal_folds}))

    musan_p, rir_p = tmp_path / "musan_bank.pt", tmp_path / "rir_bank.pt"
    torch.save(torch.randn(4, 16000) * 0.05, musan_p)
    torch.save(torch.randn(4, 4000) * 0.05, rir_p)

    out_dir = tmp_path / "w3_out" / "production"
    rep = train_main([
        "--exp-id", "v16-smoke-w3",
        "--arch", "non_ssl_cqt_phase",
        "--init-checkpoint", str(init_ckpt),
        "--epochs", "1",
        "--draws-per-class", "4",
        "--batch-size", "4",
        "--grad-accum", "1",
        "--grad-ckpt",
        "--val-epochs", "1",
        "--eval-batch-size", "4",
        "--num-workers", "0",
        "--device", "cpu",
        "--view-probs", "0.0,0.55,0.45",
        "--bank-weights", "v15_full=0.50,v15_priority=0.25,c11v2=0.10,neural_codecs=0.15",
        "--aug-mode", "v14_gpu",
        "--p-rawboost", "0.45", "--p-rir", "0.30", "--p-musan", "0.35", "--p-voip-bt", "0.15",
        "--p-compound-rir-musan-bt", "0.12", "--p-gpu-on-cached", "0.15", "--jitter-silence",
        "--paired-kl-frac", "1.0", "--pcl-kl-weight", "0.25", "--pcl-cos-weight", "0.25",
        "--label-smoothing", "0.0",
        "--input-root", str(tmp_path),
        "--train-index", str(train_idx_p),
        "--asv5-flac-dir", str(flac_dir),
        "--dev-split-json", str(dev_split_p),
        "--musan-bank", str(musan_p),
        "--rir-bank", str(rir_p),
        "--skip-dfadd", "--skip-asv19", "--skip-mlaad", "--skip-banks",
        "--out-dir", str(out_dir),
    ])
    assert rep["history"][0]["live_aug_counts"].get("live_v14_gpu", 0) > 0
    assert (out_dir / "best_model.pt").is_file()


def test_calibrate_v16_synthetic_and_archived(tmp_path: Path):
    dev_raw = json.loads(DEV_SPLIT_PATH.read_text())
    rng = np.random.default_rng(2026)
    rows = []
    atks = ("A09", "A10", "A11", "A12", "A13")
    conds = ("clean", "C01", "C07", "mimi")
    spks_by_fold = {int(k): v["speaker_ids"][:6] for k, v in dev_raw["dev_cal_folds"].items()}
    u_i = 0
    for f, spks in spks_by_fold.items():
        for spk in spks:
            for lbl in (0, 1):
                atk = "-" if lbl == 0 else atks[u_i % len(atks)]
                uid = f"SYNTH_CAL_{u_i:05d}"
                u_i += 1
                base_mu = 2.0 if lbl == 1 else -2.0
                for cond in conds:
                    logit_v = float(base_mu + 0.6 * rng.standard_normal())
                    mil_v = float(base_mu + 0.6 * rng.standard_normal())
                    blended_v = 0.85 * logit_v + 0.15 * mil_v
                    rows.append({
                        "utt_id": uid,
                        "speaker_id": str(spk),
                        "label": lbl,
                        "attack_id": atk,
                        "condition": cond,
                        "codec_id": cond,
                        "dev_partition": f"cal_{f}",
                        "cal_fold": f,
                        "logit": logit_v,
                        "mil_logit": mil_v,
                        "blended": blended_v,
                    })
    df_synth = pd.DataFrame(rows)
    cal_folds_json = {
        str(f): {
            "speaker_ids": sorted(set(df_synth.loc[df_synth["cal_fold"] == f, "speaker_id"].astype(str))),
            "utterance_ids": sorted(set(df_synth.loc[df_synth["cal_fold"] == f, "utt_id"].astype(str))),
        }
        for f in range(5)
    }
    synth_split_p = tmp_path / "synth_dev_split.json"
    synth_split_p.write_text(json.dumps({
        "dev_2400_panel": {"SYNTH_CKPT_0": "SYNTH_CKPT_SPK_0"},
        "dev_ckpt_panel_speakers": ["SYNTH_CKPT_SPK_0"],
        "dev_cal_folds": cal_folds_json,
    }))
    p1 = tmp_path / "m1.parquet"
    p2 = tmp_path / "m2.parquet"
    df_c2 = df_synth.copy()
    delta = np.where(df_c2["label"] == 1, 0.5, -0.5)
    for col in ("logit", "mil_logit", "blended"):
        df_c2[col] = df_c2[col] + delta
    df_synth.to_parquet(p1, index=False)
    df_c2.to_parquet(p2, index=False)

    cal_out = tmp_path / "cal_synth"
    rep = calibrate_main([
        "--exp-id", "v16-cal-synth-smoke",
        "--out-dir", str(cal_out),
        "--control", f"ctrl_a={p1}",
        "--control", f"ctrl_b={p1}",
        "--member", f"cand_a={p2}",
        "--member", f"cand_b={p2}",
        "--portfolio", "synth_duo=cand_a,cand_b",
        "--dev-split-json", str(synth_split_p),
        "--n-boot", "40",
        "--disable-wandb",
    ])
    assert rep["panel"] == "cal"
    assert (cal_out / "stage6_v16_calibrator_frozen.json").is_file()
    assert (cal_out / "complete.json").is_file()
    cal_json = json.loads((cal_out / "stage6_v16_calibrator_frozen.json").read_text())
    assert cal_json["schema_version"] == 16
    assert cal_json["model_names"] == ["cand_a", "cand_b"]

    if all(p.is_file() for p in V14_DEFAULT_CONTROLS.values()):
        v14_out = tmp_path / "cal_v14_check"
        rep_v14 = calibrate_main([
            "--exp-id", "v16-v14-control-check",
            "--out-dir", str(v14_out),
            "--portfolio", "v14_check=" + ",".join(V14_DEFAULT_CONTROLS.keys()),
            "--n-boot", "100",
            "--disable-wandb",
        ])
        assert rep_v14["n_cal_rows"] == 9008
        assert math.isclose(rep_v14["v14_control"]["pooled"]["min_dcf"], 0.11867229, abs_tol=1e-4)
        assert math.isclose(rep_v14["v14_control"]["pooled"]["act_dcf"], 0.15484014, abs_tol=1e-4)


def run_all() -> None:
    print("[1/6] test_gate_a_leakage_fail_closed...")
    test_gate_a_leakage_fail_closed()
    print("[2/6] test_stratified_view_sampler_quotas...")
    test_stratified_view_sampler_quotas()
    with tempfile.TemporaryDirectory(prefix="v16_smoke_") as td:
        tp = Path(td)
        print("[3/6] test_single_transform_gpu_aug_and_crop_aligned_pair...")
        (tp / "t3").mkdir()
        test_single_transform_gpu_aug_and_crop_aligned_pair(tp / "t3")
        print("[4/6] test_nonssl_end_to_end_train_eval_and_deploy_bench...")
        (tp / "t4").mkdir()
        init_ckpt = test_nonssl_end_to_end_train_eval_and_deploy_bench(tp / "t4")
        print("[5/6] test_calibrate_v16_synthetic_and_archived...")
        (tp / "t5").mkdir()
        test_calibrate_v16_synthetic_and_archived(tp / "t5")
        print("[6/6] test_wave3_v14_gpu_aug_and_init_checkpoint...")
        (tp / "t6").mkdir()
        test_wave3_v14_gpu_aug_and_init_checkpoint(tp / "t6", init_ckpt)
    print("ALL 6 V16 SMOKE TESTS PASSED!")


if __name__ == "__main__":
    run_all()
