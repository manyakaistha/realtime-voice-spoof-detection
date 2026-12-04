"""Gate B smoke for matched training, shared deployment, and the Kaggle package."""
from __future__ import annotations

import ast
import errno
import io
import json
import math
import os
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

os.environ["WANDB_MODE"] = "offline"
sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
SMOKE_ROOT = Path("<EXTERNAL_VOLUME> volume/v15/tmp")

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from transformers import Wav2Vec2Config, Wav2Vec2Model, WavLMConfig, WavLMModel

from src.v14.audio_ops import IndexedAudioReader
from src.v14.data_prep import TarShardWriter
from src.v14.metrics import min_dcf
from src.v14.models import build_detector, load_trainable_state, trainable_state
from src.v14.train import V14EvalDataset, score_eval_dataset
from src.v15 import deploy_bench, eval_dev, kaggle_ops_v15 as kaggle, metrics_v15, train


def _tiny_config(cls):
    return cls(
        hidden_size=32, num_hidden_layers=2, num_attention_heads=4, intermediate_size=64,
        conv_dim=(16, 16, 16, 16), conv_stride=(5, 4, 4, 4), conv_kernel=(10, 5, 5, 5),
        num_conv_pos_embeddings=16, num_conv_pos_embedding_groups=4, mask_time_prob=0.0,
    )


def _tiny_backbone(name, **_kwargs):
    model, config = ((WavLMModel, WavLMConfig) if name == deploy_bench.WAVLM_BACKBONE
                     else (Wav2Vec2Model, Wav2Vec2Config))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(61)
        return model(_tiny_config(config))


def _flac(path, index, seconds):
    samples = np.arange(round(16000 * seconds), dtype=np.float32) / 16000
    pcm = 0.10 * np.sin(2 * np.pi * (205 * samples + (7 + index) * samples**2))
    pcm += 0.025 * np.sin(2 * np.pi * (180 + index * 13) * samples)
    sf.write(path, pcm, 16000)
    return len(pcm)


def _split(root, name, attacks):
    rows = []
    for index, attack in enumerate(attacks):
        uid = f"{name}_{index:02d}"
        path = root / f"{uid}.flac"
        frames = _flac(path, index, 5.1 if index in (0, 2) else 2.1)
        rows.append({
            "utt_id": uid, "speaker_id": f"{name}_speaker_{index:02d}", "label": int(bool(attack)),
            "attack_id": attack, "path": str(path), "num_frames": frames,
            "sample_rate": 16000, "duration_sec": frames / 16000,
        })
    return pd.DataFrame(rows)


def _bank(root, name, originals, *, codec_family, codec_q, encoder):
    writer = TarShardWriter(root / f"{name}_shards", name, base_dir=root)
    rows = []
    try:
        for i, row in enumerate(originals.to_dict("records")):
            source, rate = sf.read(row.pop("path"), dtype="float32")
            # Encode a different, valid rendered view with identical identity and frame count.
            buf = io.BytesIO()
            sf.write(buf, source * 0.75 + 0.003 * np.roll(source, i + 1), rate, format="FLAC")
            path, offset, length = writer.add_bytes(f"{row['utt_id']}.flac", buf.getvalue())
            rows.append({
                **row, "shard_path": path, "byte_offset": offset, "byte_length": length,
                "codec_family": codec_family, "codec_q": codec_q, "codec_name": codec_family,
                "actual_encoder": encoder, "is_proxy": False,
            })
    finally:
        writer.close()
    return pd.DataFrame(rows)


def _read_json(path):
    return json.loads(path.read_text())


def _wandb_complete(out, status="completed"):
    runs = list((out / "wandb").glob("offline-run-*"))
    assert len(runs) == 1, runs
    run = runs[0]
    assert (run / "files/config.yaml").stat().st_size > 0
    assert _read_json(run / "files/wandb-summary.json")["run_status"] == status
    stream, = run.glob("run-*.wandb")
    assert stream.stat().st_size > 500


def _complete(out):
    hashes = _read_json(out / "complete.json")["hashes"]
    assert hashes
    for name, digest in hashes.items():
        assert name.startswith("production/")
        assert train.sha256_file(out / name.removeprefix("production/")) == digest


def _training_fixture(root):
    train_df = _split(root, "train", ["", "", *(f"A{i:02d}" for i in range(1, 9)), "A01"])
    # The explicitly excluded final root is corrupt. Both arms must ignore it before scheduling.
    Path(train_df["path"].iloc[-1]).write_bytes(b"Not a FLAC")
    clean = _split(root, "dev", ["", "", "A09", "A10", "", "A11"])
    panel = clean.iloc[:4].reset_index(drop=True)
    for path in clean["path"].iloc[4:]:
        Path(path).write_bytes(b"Calibration audio must never be opened")
    legacy = _bank(root, "legacy", train_df.iloc[:3], codec_family="mp3", codec_q=1, encoder="libmp3lame")
    treatment = _bank(root, "treat", train_df.iloc[:-1], codec_family="C05", codec_q=1, encoder="libmp3lame")
    channel = _bank(root, "dev_channel", panel, codec_family="C04", codec_q=1, encoder="encodec")
    channel["condition"] = "C04"
    for name, rows in (("train", train_df), ("dev", clean), ("legacy", legacy),
                       ("treatment", treatment), ("channels", channel)):
        rows.to_parquet(root / f"{name}.parquet", index=False)
    (root / "splits.json").write_text(json.dumps({
        "dev_ckpt_panel_speakers": panel["speaker_id"].tolist(),
        "dev_cal_folds": {"0": {"speaker_ids": clean["speaker_id"].iloc[4:].tolist()}},
    }))
    (root / "excluded_sources.json").write_text(json.dumps({
        "sources": [{"utt_id": train_df["utt_id"].iloc[-1], "split": "train", "reason": "corrupt"}],
    }))
    return train_df, panel


def test_matched_training(root):
    root.mkdir()
    source, panel = _training_fixture(root)
    common = [
        "--arch", "nes2net_x", "--mode", "lora", "--lora-r", "4",
        "--epochs", "1", "--batch-size", "4", "--eval-batch-size", "4",
        "--num-workers", "0", "--spoof-per-epoch", "8", "--pilot-subset-frac", "1.0",
        "--paired-pcl", "--adv-fir-prob", "0.5", "--adv-fir-start-epoch", "1",
        "--val-epochs", "1", "--p-cached-codec", "0.75", "--p-gpu-on-cached", "0.40",
        "--train-table", str(root / "train.parquet"), "--dev-table", str(root / "dev.parquet"),
        "--dev-channels-table", str(root / "channels.parquet"), "--dev-split-json", str(root / "splits.json"),
        "--corrupt-root-list", str(root / "excluded_sources.json"), "--device", "cpu", "--save-resume-state",
    ]
    schedules, exposures, source_pools = [], [], []
    for arm, bank in (("legacy_control", "legacy"), ("v15_treatment", "treatment")):
        out = root / arm
        with patch("transformers.AutoModel.from_pretrained", side_effect=_tiny_backbone):
            result = train.main([
                *common, "--arm-policy", arm, "--train-codec-table", str(root / f"{bank}.parquet"),
                "--exp-id", f"v15-smoke-{bank}", "--out-dir", str(out),
            ])
            assert result["run_status"] == "completed" and result["optimizer_steps"] == 2
            assert result["eval_mil_alpha"] == 0.15 and result["io_error_count"] == 0
            source_pools.append(result["train_root_pool_sha256"])
            assert _read_json(out / "preflight.json")["lora_tensors_checked"] == 24
            history, = _read_json(out / "training_history.json")
            assert math.isfinite(history["loss"]) and history["loss"] > 0
            assert history["ema_updates"] == 2 and history["lora_delta_norm"] > 0
            for filename in ("best_model.pt", "last_model.pt"):
                saved = torch.load(out / filename, map_location="cpu", weights_only=True)
                assert saved["ema_applied"] and saved["epoch"] == 1 and saved["eval_mil_alpha"] == 0.15
                fresh = build_detector(arch=saved["arch"], backbone_name=saved["backbone"],
                                       mode=saved["mode"], lora_r=saved["lora_r"])
                load_trainable_state(fresh, saved["model_state_dict"])
            live = torch.load(out / "resume_state.pt", map_location="cpu", weights_only=True)
            assert not live["ema_applied"] and live["optimizer"]["state"] and live["global_step"] == 2
            lora_keys = [key for key in saved["model_state_dict"] if ".lora_B." in key]
            assert any(torch.count_nonzero(saved["model_state_dict"][key]) for key in lora_keys)
            assert any(not torch.equal(saved["model_state_dict"][key], live["model_state_dict"][key])
                       for key in lora_keys)
            rescored, _ = score_eval_dataset(fresh, V14EvalDataset(panel), torch.device("cpu"),
                                             batch_size=4, num_workers=0)
        utterance = pd.read_parquet(out / "dev_scores/epoch_01_utt.parquet")
        windows = pd.read_parquet(out / "dev_scores/epoch_01_win.parquet")
        assert len(utterance) == len(panel) * 2
        assert set(utterance["speaker_id"]) == set(panel["speaker_id"])
        assert set(utterance["condition"]) == {"clean", "C04"}
        deployed = utterance.loc[utterance.condition == "clean"]
        np.testing.assert_allclose(deployed["logit"], rescored["logit"], atol=1e-6, rtol=0)
        np.testing.assert_allclose(deployed["mil_logit"], rescored["mil_logit"], atol=1e-6, rtol=0)
        for score_frame in (utterance, windows):
            np.testing.assert_allclose(score_frame["blended"],
                                       .85 * score_frame["logit"] + .15 * score_frame["mil_logit"], atol=1e-12)
        assert set(windows["win"]) == {0, 1}
        first = windows[windows["win"] == 0]
        report = history["validation"]
        assert report["first_window_min_dcf"] == min_dcf(first["label"], first["blended"])[0]
        assert report["selection_min_dcf"] == .5 * (report["blended"]["equal_attack_macro_min_dcf"]
                                                   + report["blended"]["equal_condition_macro_min_dcf"])
        assert "min_dcf" in report["logit"] and "min_dcf" in report["mil_logit"]
        schedule = pd.read_parquet(out / "schedule_epoch_01.parquet")
        assert len(schedule) == 16 and schedule["label"].value_counts().to_dict() == {0: 8, 1: 8}
        assert source["utt_id"].iloc[-1] not in set(schedule["utt_id"])
        np.testing.assert_array_equal(schedule["need_gpu_aug"], (
            (schedule["planned_use_cached"] == 0) | (schedule["gpu_aug_on_cached_roll"] < .4)
        ))
        assert schedule["need_gpu_aug"].any() and not schedule["need_gpu_aug"].all()
        schedules.append(schedule)
        exposure, = _read_json(out / "exposure_history.json")
        exposures.append(exposure)
        assert exposure["io_error_count"] == 0 and exposure["fir_triggered_steps"] > 0
        _wandb_complete(out)
        _complete(out)
    left, right = schedules
    assert source_pools[0] == source_pools[1]
    fields = ["slot_idx", "row_idx", "utt_id", "target_samples", "crop_seed", "jitter_seed",
              "need_gpu_aug", "gpu_aug_seed", "gpu_aug_on_cached_roll", "planned_use_cached", "fir_triggered"]
    pd.testing.assert_frame_equal(left[fields], right[fields])
    assert ((left["label"] == 1) & (left["planned_use_cached"] == 1) & (left["realized_use_cached"] == 0)).any()
    assert (right["planned_use_cached"] == right["realized_use_cached"]).all()
    for label in train.CLASS_NAMES:
        control, treatment = (record["by_class"][label] for record in exposures)
        assert control["planned_cached_rate"] == treatment["planned_cached_rate"]
        assert control["realized_gpu_aug_rate"] == treatment["realized_gpu_aug_rate"]
        assert control["fir_triggered_steps"] == treatment["fir_triggered_steps"]
    print("PASS Gate B matched legacy_control and v15_treatment training, strict reload and offline W&B")

    out = root / "throughput"
    with patch("transformers.AutoModel.from_pretrained", side_effect=_tiny_backbone):
        result = train.main([
            *common, "--arm-policy", "v15_treatment", "--train-codec-table", str(root / "treatment.parquet"),
            "--exp-id", "v15-smoke-throughput", "--out-dir", str(out),
            "--throughput-pilot-steps", "1", "--pilot-dev-rows", "4", "--cleanup-resume-on-finish",
        ])
    telemetry = result["throughput_pilot"]
    assert telemetry["optimizer_steps"] == 1 and telemetry["examples"] == 4
    assert telemetry["validation_sec"] > 0 and telemetry["usable_examples_per_sec"] > 0
    assert not (out / "resume_state.pt").exists()
    _wandb_complete(out)
    _complete(out)
    print("PASS throughput pilot performs an optimizer update and representative dev scoring")


def test_bonafide_attack_id_join(root):
    """V14 tables store attack_id='' for bona fide; V15 shards store 'bonafide'. Both must join."""
    root.mkdir()
    source, panel = _training_fixture(root)
    assert (source.loc[source["label"] == 0, "attack_id"] == "").all()
    assert train._canonical_attack_id(0, "bonafide") == train._canonical_attack_id(0, "") == ""
    assert train._canonical_attack_id(0, None) == train._canonical_attack_id(0, float("nan")) == ""
    assert train._canonical_attack_id(0, " BonaFide ") == train._canonical_attack_id(0, "-") == ""
    assert train._canonical_attack_id(1, " A01 ") == "A01"
    for label, attack in ((0, "A01"), (1, ""), (1, "bonafide"), (1, "-"), (1, None), (2, "A01"), (None, "")):
        try:
            train._canonical_attack_id(label, attack)
            raise AssertionError(f"({label!r}, {attack!r}) must be rejected")
        except ValueError:
            pass

    def bonafide_token(frame):
        frame = frame.copy()
        frame.loc[frame["label"] == 0, "attack_id"] = "bonafide"
        return frame

    def load(name, *, train_frame=None, dev_frame=None, channels=None, bank=None):
        tables = {"train": train_frame, "dev": dev_frame, "channels": channels, "bank": bank}
        paths = {}
        for key, default in (("train", "train"), ("dev", "dev"), ("channels", "channels"), ("bank", "treatment")):
            frame = tables[key]
            if frame is None:
                paths[key] = root / f"{default}.parquet"
                continue
            paths[key] = root / f"{name}_{key}.parquet"
            frame.to_parquet(paths[key], index=False)
        args = train._parser().parse_args([
            "--arch", "nes2net_x", "--arm-policy", "v15_treatment", "--p-cached-codec", "0.75",
            "--pilot-subset-frac", "1.0", "--input-root", str(root / "no_discovery"),
            "--train-table", str(paths["train"]), "--dev-table", str(paths["dev"]),
            "--dev-channels-table", str(paths["channels"]), "--dev-split-json", str(root / "splits.json"),
            "--corrupt-root-list", str(root / "excluded_sources.json"),
            "--train-codec-table", str(paths["bank"]), "--out-dir", str(root / "unused"),
        ])
        return train._load_inputs(args)

    legacy_train, legacy_dev, legacy_lookup, *_ = load("legacy_style")
    channels = pd.read_parquet(root / "channels.parquet")
    treatment = pd.read_parquet(root / "treatment.parquet")
    assert (channels.loc[channels["label"] == 0, "attack_id"] == "").all()
    # The V15 codec bank and dev channel shards use "bonafide"; train/dev stay V14-style.
    joined_train, joined_dev, joined_lookup, *_ = load(
        "v15_shards", channels=bonafide_token(channels), bank=bonafide_token(treatment),
    )
    assert (bonafide_token(channels).loc[lambda f: f["label"] == 0, "attack_id"] == "bonafide").all()
    assert (bonafide_token(treatment).loc[lambda f: f["label"] == 0, "attack_id"] == "bonafide").all()
    assert set(joined_dev["condition"]) == {"clean", "C04"}
    pd.testing.assert_frame_equal(joined_train, legacy_train)
    pd.testing.assert_frame_equal(joined_dev, legacy_dev)
    assert joined_lookup.keys() == legacy_lookup.keys() and joined_lookup
    assert (joined_dev.loc[joined_dev["label"] == 0, "attack_id"] == "").all()
    assert any(row["label"] == 0 for rows in joined_lookup.values() for row in rows)
    assert all(row["attack_id"] == "" if row["label"] == 0 else row["attack_id"].startswith("A")
               for rows in joined_lookup.values() for row in rows)
    # Every table may use the V15 token, and the join is still clean.
    both = load("all_v15", train_frame=bonafide_token(source), dev_frame=bonafide_token(pd.read_parquet(root / "dev.parquet")),
                channels=bonafide_token(channels), bank=bonafide_token(treatment))
    pd.testing.assert_frame_equal(both[0], legacy_train)
    pd.testing.assert_frame_equal(both[1], legacy_dev)

    def rejects(label, expected, **tables):
        try:
            load(label, **tables)
        except ValueError as exc:
            assert expected in str(exc), (label, str(exc))
        else:
            raise AssertionError(f"{label}: expected ValueError")

    spoof_row = treatment.index[(treatment["label"] == 1) & (treatment["attack_id"] == "A01")][0]
    bona_row = treatment.index[treatment["label"] == 0][0]
    wrong_attack = bonafide_token(treatment)
    wrong_attack.loc[spoof_row, "attack_id"] = "A02"
    rejects("bank_attack_mismatch", "attack_id", bank=wrong_attack)
    wrong_label = bonafide_token(treatment)
    wrong_label.loc[bona_row, "label"] = 1
    wrong_label.loc[bona_row, "attack_id"] = "A01"
    rejects("bank_label_mismatch", "label", bank=wrong_label)
    spoofed_bonafide = bonafide_token(treatment)
    spoofed_bonafide.loc[bona_row, "attack_id"] = "A01"
    rejects("bank_bonafide_with_attack", "attack_id", bank=spoofed_bonafide)
    wrong_speaker = bonafide_token(treatment)
    wrong_speaker.loc[bona_row, "speaker_id"] = "someone_else"
    rejects("bank_speaker_mismatch", "speaker_id", bank=wrong_speaker)
    dev_bad = bonafide_token(channels)
    dev_bad.loc[dev_bad.index[dev_bad["label"] == 1][0], "attack_id"] = "A99"
    rejects("channel_attack_mismatch", "does not match", channels=dev_bad)
    dev_bad = bonafide_token(channels)
    dev_bad.loc[dev_bad.index[dev_bad["label"] == 0][0], "attack_id"] = "A01"
    rejects("channel_bonafide_with_attack", "Bona fide row carries spoof", channels=dev_bad)
    dev_bad = bonafide_token(channels)
    dev_bad.loc[dev_bad.index[0], "label"] = 2
    rejects("channel_bad_label", "Label must be 0 or 1", channels=dev_bad)
    train_bad = source.copy()
    train_bad.loc[train_bad.index[0], "attack_id"] = "A01"
    rejects("train_bonafide_with_attack", "Bona fide row carries spoof", train_frame=train_bad)
    print("PASS bona fide attack_id '' / 'bonafide' joins cleanly while real mismatches still fail closed")


def test_corrupt_audio(root):
    root.mkdir()
    rows = _split(root, "io", ["", "A01"])
    lookup = _bank(root, "bad_cache", rows.iloc[1:], codec_family="mp3", codec_q=1, encoder="libmp3lame")
    variants = lookup.to_dict("records")
    for variant in variants:
        variant["shard_path"] = str(root / variant["shard_path"])
        variant["byte_length"] += 10_000_000
    bad = Path(rows.iloc[1]["path"])
    ds = train.V15TrainDataset(rows, {rows.iloc[1]["utt_id"]: variants}, paired_pcl=True)
    slot = train.EpochSlot(0, 1, 64000, 1, 2, 1, 3, 0.2, True)
    try:
        ds[slot]
        raise AssertionError("Cached read should terminate immediately")
    except RuntimeError as exc:
        assert "Cached read failed" in str(exc)
    bad.write_bytes(b"Broken FLAC")
    try:
        ds[slot]
        raise AssertionError("Primary read should terminate immediately")
    except RuntimeError as exc:
        assert "Primary read failed" in str(exc)
    assert ds.io_error_count == 2 and ds.errors[:] == [0, 2]
    print("PASS primary and cached I/O failures are fail-closed and counted by class")


def _models():
    return {
        arch: build_detector(arch=arch, backbone_name=(
            deploy_bench.WAVLM_BACKBONE if arch == "mhfa_disp" else deploy_bench.XLSR_BACKBONE
        ), lora_r=4).eval()
        for arch in ("mhfa_disp", "sls_aasist", "nes2net_x")
    }


def _different_adapters(models):
    with torch.no_grad():
        for index, model in enumerate(models.values()):
            for name, parameter in model.named_parameters():
                if ".lora_B." in name:
                    parameter.normal_(0, .01 * (index + 1))


def test_shared_parity_and_deploy(root):
    root.mkdir()
    with patch("transformers.AutoModel.from_pretrained", side_effect=_tiny_backbone):
        models = _models()
        _different_adapters(models)
        aasist, nes2net = models["sls_aasist"], models["nes2net_x"]
        original_hash = deploy_bench.frozen_backbone_sha256(aasist.ssl.backbone)
        assert original_hash == deploy_bench.frozen_backbone_sha256(nes2net.ssl.backbone)
        first_lora = next(module for module in aasist.modules() if isinstance(module, deploy_bench.AttnLoraLinear))
        second_lora = next(module for module in nes2net.modules() if isinstance(module, deploy_bench.AttnLoraLinear))
        dual = deploy_bench.DualSlotAttnLoraLinear(first_lora, second_lora).eval()
        feature = torch.randn(3, first_lora.in_features)
        for slot, original in (("aasist", first_lora), ("nes2net", second_lora)):
            dual.active_slot = slot
            assert dual.base_layer is first_lora.base_layer
            torch.testing.assert_close(dual(feature), original(feature), atol=0, rtol=0)
            torch.testing.assert_close(dual.weight, original.weight, atol=0, rtol=0)

        checkpoints, digests = {}, {}
        for name, detector in models.items():
            path = root / f"{name}.pt"
            torch.save({
                "score_direction": "higher_is_spoof", "version": 15, "arch": name, "exp_id": name,
                "backbone": detector.backbone_name, "mode": detector.mode, "lora_r": 4,
                "model_state_dict": trainable_state(detector),
            }, path)
            checkpoints[name] = path
            digests[name] = train.sha256_file(path)

        files = [root / f"bench_{index}.flac" for index in range(2)]
        for index, path in enumerate(files):
            _flac(path, index + 10, 4.0)
        pair = (("aasist", aasist), ("nes2net", nes2net))
        samples = [deploy_bench._decode(files[0], 0)[None, :length] for length in (32000, 64000)]
        masks = [torch.arange(wave.shape[1])[None, :] < wave.shape[1] - 320 for wave in samples]
        with torch.inference_mode():
            expected = [{slot: model(wave, mask) for slot, model in pair} for wave, mask in zip(samples, masks)]
            shared = deploy_bench.SharedXLSRDualHead(aasist, nes2net, expected_base_sha256=original_hash)
            assert deploy_bench.frozen_backbone_sha256(shared.ssl.backbone) == original_hash
            for wave, mask, reference in zip(samples, masks, expected):
                result = shared(wave, mask)
                for slot, baseline in reference.items():
                    for key in ("logit", "mil_logit"):
                        assert float((result[slot][key] - baseline[key]).abs().max()) < 1e-5

        manifest = root / "clips.parquet"
        pd.DataFrame({"utt_id": ["clip0", "clip1"], "label": [0, 1],
                      "path": [path.name for path in files]}).to_parquet(manifest, index=False)
        cal_path = root / "calibrator.json"
        names = list(models)
        cal_path.write_text(json.dumps({
            "model_names": names, "feature_names": names, "means": [0.0] * 3, "stds": [1.0] * 3,
            "weights": [0.5, 0.4, 0.3], "bias": 0.0, "score_direction": "higher_is_spoof",
            "mil_alpha": {"mhfa_disp": 0.0, "sls_aasist": .15, "nes2net_x": .15},
        }))
        out = root / "production"
        result = deploy_bench.run_deploy_benchmark(
            manifest=manifest, out_dir=out, calibrator_path=cal_path,
            calibrator_sha256=train.sha256_file(cal_path), checkpoint_paths=checkpoints,
            checkpoint_sha256s=digests, expected_base_sha256=original_hash, device_name="cpu",
            warmup=1, clips_per_run=2, runs=2,
        )
    assert result["status"] == "completed" and result["shared_xlsr_parity"]["base_sha256"] == original_hash
    assert set(result["variants"]) == set(deploy_bench.VARIANTS)
    assert all(row["passes_score_parity"] and row["error_count"] == 0 for row in result["variants"].values())
    assert not any(row["passes_release_gate"] for row in result["variants"].values())
    _wandb_complete(out)
    _complete(out)
    print("PASS dual-slot LoRA and complete CPU deployment paths match separate Stage 5 scorers")


def test_kaggle_packager(root):
    root.mkdir()
    stage = root / "stage"
    quota_log = root / "quota.jsonl"
    with patch.object(kaggle, "SCRATCH_ROOT", root), patch.object(kaggle, "QUOTA_LOG_PATH", quota_log):
        bundle = kaggle.build_v15_zip_bytes(REPO)
        assert bundle == kaggle.build_v15_zip_bytes(REPO)
        with zipfile.ZipFile(io.BytesIO(bundle)) as archive:
            assert {"src/v14/train.py", "src/v15/train.py", "src/v15/deploy_bench.py"} <= set(archive.namelist())
            assert not any("__pycache__" in item for item in archive.namelist())
        plan = kaggle.package_v15_kaggle_job(
            repo_root=REPO, stage_dir=stage, account="<KAGGLE_ACCOUNT_ALT>", slug="v15-smoke", title="V15 Smoke",
            entry_args=["--throughput-pilot-steps", "1"], use_ddp=True,
        )
        bootstrap = (stage / "train.py").read_text()
        ast.parse(bootstrap)
        assert len(bootstrap.encode()) == plan["train_py_bytes"] < 1_000_000
        assert 'os.environ["WANDB_DIR"] = "/kaggle/working"' in bootstrap
        assert '"torch.distributed.run"' in bootstrap and '"-u", "-m", ENTRY_MODULE' in bootstrap
        with patch.object(kaggle, "verify_account_and_quota",
                          return_value={"username": "<KAGGLE_ACCOUNT_ALT>", "remaining_hours": 1.2}) as check:
            with patch.object(kaggle, "run_uvx_kaggle") as remote:
                try:
                    kaggle.push_v15_job(stage, planned_cap_hours=.3)
                    raise AssertionError("Quota guard should block this push")
                except RuntimeError as exc:
                    assert "Quota guard refused" in str(exc)
                remote.assert_not_called()
            check.assert_called_once_with("<KAGGLE_ACCOUNT_ALT>")
        assert not (stage / "launch_v15-smoke.json").exists()
        assert _read_json_lines(quota_log)[0]["info"]["planned_cap_hours"] == .3
        replies = [SimpleNamespace(returncode=0, stdout="ref,title\n", stderr=""),
                   SimpleNamespace(returncode=0, stdout="Kernel version 1 successfully pushed", stderr="")]
        with patch.object(kaggle, "verify_account_and_quota", return_value={"remaining_hours": 4.0}):
            with patch.object(kaggle, "run_uvx_kaggle", side_effect=replies) as remote:
                accepted = kaggle.push_v15_job(stage, planned_cap_hours=.3)
                assert accepted["status"] == "PUSH_ACCEPTED"
                assert kaggle.push_v15_job(stage, planned_cap_hours=.3) == accepted
                assert remote.call_count == 2

        def download_fixture(_account, args):
            assert args[:3] == ["kernels", "output", "<KAGGLE_ACCOUNT_ALT>/v15-smoke"]
            destination = Path(args[args.index("-p") + 1])
            pattern = args[args.index("--file-pattern") + 1]
            remote_files = {
                "production/run_summary.json": b"{}", "production/best_model.pt": b"ckpt",
                "v15-smoke.log": b"[]", "wandb/offline-run-smoke/files/config.yaml": b"test: {}",
                "wandb/offline-run-smoke/files/wandb-summary.json": b"{}",
                "wandb/offline-run-smoke/run-smoke.wandb": b"test stream",
            }
            import hashlib
            import re

            hashes = {key: hashlib.sha256(value).hexdigest() for key, value in remote_files.items()
                      if key != "v15-smoke.log"}
            remote_files["production/complete.json"] = json.dumps({"hashes": hashes}).encode()
            for name, content in remote_files.items():
                if re.fullmatch(pattern, name):
                    file = destination / name
                    file.parent.mkdir(parents=True, exist_ok=True)
                    file.write_bytes(content)

        with patch.object(kaggle, "run_uvx_kaggle", side_effect=download_fixture):
            with patch.object(kaggle, "verify_account_and_quota", return_value={"remaining_hours": 3.7}):
                results = kaggle.download_and_verify_v15_outputs("<KAGGLE_ACCOUNT_ALT>", "v15-smoke", root / "output")
        assert results["status"] == "VERIFIED" and len(results["verified_files"]) == 4
        assert _read_json_lines(quota_log)[-1]["event"] == "post_job"
        assert not (root / "output/production/best_model.pt").exists()

        data_file = root / "fixture.tar"
        data_file.write_bytes(b"fixture")

        def upload_fixture(_account, args):
            assert args[:2] == ["datasets", "create"] and "--public" not in args
            directory = Path(args[args.index("-p") + 1])
            assert (directory / data_file.name).stat().st_ino == data_file.stat().st_ino
            assert _read_json(directory / "dataset-metadata.json")["isPrivate"] is True

        with patch.object(kaggle, "run_uvx_kaggle", side_effect=upload_fixture):
            with patch.object(kaggle, "_dataset_state",
                              side_effect=[None, {"isPrivate": True, "status": "ready", "version": 1}]):
                uploaded = kaggle.stage_and_upload_private_dataset(
                    account="<KAGGLE_ACCOUNT_ALT>", slug="fixture-data", title="Fixture Data", files=[data_file],
                )
        assert uploaded["version"] == 1 and uploaded["isPrivate"]
    print("PASS Kaggle bootstrap, quota guard, idempotent launch, verified download and private staging")


# ---------------------------------------------------------------------------------------------
# Batch 2 regressions: Kaggle .tar.bin staging, nested-subset guard, AMP skips, wall limit/resume,
# dev-score schema, and the batch Step 2 dev scorer.
# ---------------------------------------------------------------------------------------------

def _write_manifest(bank_dir, *, train_subset_frac=None, verified=True):
    files = {path.relative_to(bank_dir).as_posix(): train.sha256_file(path)
             for path in sorted(bank_dir.rglob("*"))
             if path.is_file() and path.name not in {"complete.json", "verify_report.json"}}
    splits = {} if train_subset_frac is None else {"train": {"train_subset_frac": train_subset_frac}}
    (bank_dir / "complete.json").write_text(json.dumps({"schema_version": 1, "splits": splits, "files": files}))
    (bank_dir / "verify_report.json").write_text(json.dumps({"status": "verified" if verified else "failed"}))
    return files


def _stage_bank(root, bank_dir, name):
    captured = root / f"uploaded_{name}"

    def upload(_account, args):
        assert args[:2] == ["datasets", "create"] and "--public" not in args
        shutil.copytree(Path(args[args.index("-p") + 1]), captured)

    ready = {"isPrivate": True, "status": "ready", "version": 1}
    with patch.object(kaggle, "SCRATCH_ROOT", root), patch.object(kaggle, "run_uvx_kaggle", side_effect=upload), \
            patch.object(kaggle, "_dataset_state", side_effect=[None, ready]):
        result = kaggle.stage_codec_bank_dataset(
            bank_dir=bank_dir, account="<KAGGLE_ACCOUNT_ALT>", slug=f"{name}-bank", title=f"{name} bank",
        )
    return captured, result


def test_codec_bank_tar_bin_staging(root):
    root.mkdir()
    source = root / "src"
    source.mkdir()
    originals = _split(source, "train", ["", "A01", "", "A02"])
    bank = root / "bank"
    rows = _bank(bank, "train_codec", originals, codec_family="C05", codec_q=1, encoder="libmp3lame")
    rows.to_parquet(bank / "train_codec_shards.parquet", index=False)
    (bank / "excluded_sources.json").write_text("{}")
    files = _write_manifest(bank, train_subset_frac=0.25)
    assert "train_codec_shards/train_codec_000.tar" in files

    uploaded, result = _stage_bank(root, bank, "good")
    names = {path.name for path in uploaded.iterdir()}
    assert {"train_codec_000.tar.bin", "train_codec_shards.parquet", "excluded_sources.json",
            "complete.json", "verify_report.json", "dataset-metadata.json"} == names, names
    assert not any(name.endswith(".tar") for name in names)
    assert sorted(result["staged_files"]) == sorted(names - {"dataset-metadata.json"})
    assert train.sha256_file(uploaded / "train_codec_000.tar.bin") == files["train_codec_shards/train_codec_000.tar"]

    table = train._portable_table(uploaded / "train_codec_shards.parquet")
    assert all(str(value).endswith("train_codec_000.tar.bin") and Path(value).is_file() for value in table["shard_path"])
    for row in table.to_dict("records"):
        flat = IndexedAudioReader.read_full(shard_path=row["shard_path"], byte_offset=int(row["byte_offset"]),
                                            byte_length=int(row["byte_length"]))
        nested = IndexedAudioReader.read_full(shard_path=str(bank / "train_codec_shards/train_codec_000.tar"),
                                              byte_offset=int(row["byte_offset"]), byte_length=int(row["byte_length"]))
        assert flat.numel() > 0 and torch.isfinite(flat).all() and torch.equal(flat, nested)
    # .shard fallback and the unchanged-path fallback.
    (uploaded / "train_codec_000.tar.bin").rename(uploaded / "train_codec_000.tar.shard")
    shifted = train._portable_table(uploaded / "train_codec_shards.parquet")
    assert all(str(value).endswith(".tar.shard") for value in shifted["shard_path"])

    # Direct rename flag; the default still stages the original name.
    fixture = root / "direct.tar"
    fixture.write_bytes(b"fixture")
    captured = {}

    def upload(_account, args):
        captured["names"] = sorted(path.name for path in Path(args[args.index("-p") + 1]).iterdir())

    for flag, expected in ((True, ["dataset-metadata.json", "direct.tar.bin"]),
                           (False, ["dataset-metadata.json", "direct.tar"])):
        with patch.object(kaggle, "SCRATCH_ROOT", root), patch.object(kaggle, "run_uvx_kaggle", side_effect=upload), \
                patch.object(kaggle, "_dataset_state",
                             side_effect=[None, {"isPrivate": True, "status": "ready", "version": 1}]):
            kaggle.stage_and_upload_private_dataset(account="<KAGGLE_ACCOUNT_ALT>", slug="direct-data", title="Direct",
                                                    files=[fixture], rename_tar_to_bin=flag)
        assert captured["names"] == expected, captured
    with patch.object(kaggle, "SCRATCH_ROOT", root), patch.object(kaggle, "run_uvx_kaggle"), \
            patch.object(kaggle, "_dataset_state", side_effect=[None]):
        try:
            kaggle.stage_and_upload_private_dataset(
                account="<KAGGLE_ACCOUNT_ALT>", slug="direct-data", title="Direct", rename_tar_to_bin=True,
                files={"a.tar": fixture, "a.tar.bin": fixture},
            )
            raise AssertionError("A renamed .tar must not silently overwrite an existing .tar.bin")
        except ValueError as exc:
            assert "collision" in str(exc)

    def rejects(label, expected, mutate):
        broken = root / label
        shutil.copytree(bank, broken)
        mutate(broken)
        try:
            kaggle.stage_codec_bank_dataset(bank_dir=broken, account="<KAGGLE_ACCOUNT_ALT>", slug=f"{label}-bank", title=label)
        except (ValueError, RuntimeError) as exc:
            assert expected in str(exc), (label, str(exc))
        else:
            raise AssertionError(f"{label}: expected rejection")

    rejects("unverified", "not verified", lambda path: _write_manifest(path, verified=False))
    rejects("tampered", "SHA-256", lambda path: (path / "excluded_sources.json").write_text("{\"x\": 1}"))

    def collide(path):
        (path / "sub").mkdir()
        (path / "sub" / "excluded_sources.json").write_text("{}")
        _write_manifest(path)

    rejects("collision", "collision", collide)
    print("PASS codec bank stages .tar as .tar.bin with verified SHAs and portable reads from the flat copy")


def test_nested_subset_guard(root):
    root.mkdir()
    _training_fixture(root)
    pool = root / "pool"
    pool.mkdir()
    pd.read_parquet(root / "treatment.parquet").to_parquet(pool / "train_codec_shards.parquet", index=False)
    (pool / "complete.json").write_text(json.dumps({"splits": {"train": {"train_subset_frac": 0.5}}, "files": {}}))

    def load(*extra):
        args = train._parser().parse_args([
            "--arch", "nes2net_x", "--arm-policy", "v15_treatment", "--p-cached-codec", "0.75",
            "--input-root", str(root / "no_discovery"), "--train-table", str(root / "train.parquet"),
            "--dev-table", str(root / "dev.parquet"), "--dev-channels-table", str(root / "channels.parquet"),
            "--dev-split-json", str(root / "splits.json"), "--corrupt-root-list", str(root / "excluded_sources.json"),
            "--train-codec-table", str(root / "treatment.parquet"),
            "--train-root-pool-table", str(pool / "train_codec_shards.parquet"),
            "--out-dir", str(root / "unused"), *extra,
        ])
        return train._load_inputs(args)[0]

    try:
        load("--pilot-subset-frac", "0.5")
        raise AssertionError("Nested subsampling must be rejected")
    except ValueError as exc:
        assert "double-shrink" in str(exc) and "train_subset_frac=0.5" in str(exc) and "--allow-nested-subset" in str(exc)
    full = load("--pilot-subset-frac", "1.0")
    nested = load("--pilot-subset-frac", "0.5", "--allow-nested-subset")
    # Every stratum holds one root here, so subsampling keeps all of them; the guard is what is under test.
    assert 0 < len(nested) <= len(full)
    (pool / "complete.json").write_text(json.dumps({"splits": {"train": {"train_subset_frac": 1.0}}}))
    assert len(load("--pilot-subset-frac", "0.5")) == len(nested)

    # A treatment arm without any verified coverage tells the operator how to supply the pool table.
    try:
        train.main([
            "--arm-policy", "v15_treatment", "--p-cached-codec", "0.75", "--pilot-subset-frac", "1.0",
            "--input-root", str(root / "no_discovery"), "--train-table", str(root / "train.parquet"),
            "--dev-table", str(root / "dev.parquet"), "--dev-channels-table", str(root / "channels.parquet"),
            "--dev-split-json", str(root / "splits.json"), "--corrupt-root-list", str(root / "excluded_sources.json"),
            "--train-codec-table", str(root / "legacy.parquet"), "--device", "cpu", "--out-dir", str(root / "no_coverage"),
        ])
        raise AssertionError("Treatment must reject a bank without verified coverage")
    except ValueError as exc:
        assert "lacks verified coverage" in str(exc) and "--train-root-pool-table" in str(exc), str(exc)
    print("PASS nested --pilot-subset-frac is rejected on a subsampled bank and the treatment-bank hint is explicit")


def _train_args(root, out, *extra, epochs=2, arm="legacy_control", bank="legacy"):
    return [
        "--arch", "nes2net_x", "--mode", "lora", "--lora-r", "4",
        "--epochs", str(epochs), "--batch-size", "4", "--eval-batch-size", "4",
        "--num-workers", "0", "--spoof-per-epoch", "8", "--pilot-subset-frac", "1.0",
        "--paired-pcl", "--adv-fir-prob", "0.5", "--adv-fir-start-epoch", "1",
        "--val-epochs", "1", "--p-cached-codec", "0.75", "--p-gpu-on-cached", "0.40",
        "--train-table", str(root / "train.parquet"), "--dev-table", str(root / "dev.parquet"),
        "--dev-channels-table", str(root / "channels.parquet"), "--dev-split-json", str(root / "splits.json"),
        "--corrupt-root-list", str(root / "excluded_sources.json"), "--device", "cpu", "--save-resume-state",
        "--arm-policy", arm, "--train-codec-table", str(root / f"{bank}.parquet"),
        "--exp-id", f"v15-smoke-{out.name}", "--out-dir", str(out), *extra,
    ]


def test_throughput_pilot_tolerates_amp_skip(root):
    root.mkdir()
    _training_fixture(root)

    class SkipFirstScaler(torch.amp.GradScaler):
        """Disabled CPU scaler that reports one FP16 backoff on its first update."""

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **{**kwargs, "enabled": False})
            self.fake_scale, self.calls = 1024.0, 0

        def get_scale(self):
            return self.fake_scale

        def update(self, new_scale=None):
            self.calls += 1
            if self.calls == 1:
                self.fake_scale /= 2

    out = root / "pilot_skip"
    with patch("transformers.AutoModel.from_pretrained", side_effect=_tiny_backbone), \
            patch.object(torch.amp, "GradScaler", SkipFirstScaler):
        result = train.main(_train_args(root, out, "--throughput-pilot-steps", "2", "--pilot-dev-rows", "4",
                                        epochs=1, arm="v15_treatment", bank="treatment"))
    history, = _read_json(out / "training_history.json")
    assert history["optimizer_steps"] >= 1 and history["amp_skipped_steps"] == 1
    assert history["optimizer_steps"] + history["amp_skipped_steps"] == 2
    assert result["throughput_pilot"]["optimizer_steps"] == 1 and result["run_status"] == "completed"
    _wandb_complete(out)
    _complete(out)
    print("PASS throughput pilot tolerates an initial GradScaler backoff (updates + skipped == requested steps)")


def test_wall_limit_and_resume(root):
    root.mkdir()
    _training_fixture(root)
    assert train._wall_limit_reached(0.0, 0.0, torch.device("cpu"), 0, 1) is False

    def run(name, *extra, **kwargs):
        out = root / name
        with patch("transformers.AutoModel.from_pretrained", side_effect=_tiny_backbone):
            result = train.main(_train_args(root, out, *extra, **kwargs))
        return out, result

    # 1. Mid-epoch stop: the tightest positive limit trips after the first optimizer update.
    out1, partial = run("wall_mid", "--max-wall-minutes", "1e-9", "--cleanup-resume-on-finish")
    assert partial["run_status"] == "wall_limit_reached" and partial["optimizer_steps"] == 1
    assert partial["completed_epochs"] == 0 and partial["partial_epoch"] == 1
    assert partial["checkpoint_path"] == "last_model.pt" and partial["best_selection_min_dcf"] is None
    assert (out1 / "last_model.pt").is_file() and not (out1 / "best_model.pt").exists()
    assert (out1 / "resume_state.pt").is_file(), "--cleanup-resume-on-finish must never delete a wall-limit resume state"
    summary = _read_json(out1 / "run_summary.json")
    assert summary["run_status"] == "wall_limit_reached"
    history, = _read_json(out1 / "training_history.json")
    assert history["wall_limit_hit"] is True and "validation" not in history
    assert len(pd.read_parquet(out1 / "schedule_epoch_01.parquet")) == 8
    state = torch.load(out1 / "resume_state.pt", map_location="cpu", weights_only=True)
    assert state["epoch"] == 0 and state["global_step"] == 1 and len(state["best_key"]) == 2
    assert json.dumps(state["args"]) and state["args"]["max_wall_minutes"] == 1e-9
    _wandb_complete(out1, "wall_limit_reached")
    _complete(out1)

    # 2. Resume that interrupted run to the final epoch.
    out2, resumed = run("resume_mid", "--resume-from", str(out1 / "resume_state.pt"))
    assert resumed["run_status"] == "completed" and resumed["start_epoch"] == 1 and resumed["completed_epochs"] == 2
    assert resumed["optimizer_steps"] == 4
    assert [row["epoch"] for row in _read_json(out2 / "training_history.json")] == [1, 2]
    final = torch.load(out2 / "resume_state.pt", map_location="cpu", weights_only=True)
    assert final["epoch"] == 2 and final["global_step"] == 5 and all(math.isfinite(v) for v in final["best_key"])
    for name in ("best_model.pt", "last_model.pt"):
        assert (out2 / name).is_file()
    _wandb_complete(out2)
    _complete(out2)

    # 3. Epoch-boundary stop: the third check (start of epoch 2) trips; epoch 1 was validated.
    checks = {"n": 0}
    real = train._wall_limit_reached

    def trip_at_epoch_two(*args, **kwargs):
        checks["n"] += 1
        return checks["n"] >= 3

    with patch.object(train, "_wall_limit_reached", trip_at_epoch_two):
        out3, boundary = run("wall_boundary", "--max-wall-minutes", "5", "--cleanup-resume-on-finish")
    assert train._wall_limit_reached is real
    assert boundary["run_status"] == "wall_limit_reached" and boundary["completed_epochs"] == 1
    assert boundary["partial_epoch"] is None and boundary["checkpoint_path"] == "best_model.pt"
    assert (out3 / "best_model.pt").is_file() and (out3 / "last_model.pt").is_file()
    assert torch.load(out3 / "resume_state.pt", map_location="cpu", weights_only=True)["epoch"] == 1
    assert (out3 / "dev_scores/epoch_01_utt.parquet").is_file()
    _complete(out3)

    # 3b. Mid-epoch 2 stop: preserve clean epoch-1 boundary resume_state.pt instead of overwriting with partial weights.
    mid_checks = {"n": 0}

    def trip_mid_epoch_two(*args, **kwargs):
        mid_checks["n"] += 1
        return mid_checks["n"] >= 4

    with patch.object(train, "_wall_limit_reached", trip_mid_epoch_two):
        out_mid2, mid2 = run("wall_mid_epoch_two", "--max-wall-minutes", "5", "--cleanup-resume-on-finish")
    assert mid2["run_status"] == "wall_limit_reached" and mid2["completed_epochs"] == 1
    assert mid2["partial_epoch"] == 2 and mid2["optimizer_steps"] == 3
    state_mid2 = torch.load(out_mid2 / "resume_state.pt", map_location="cpu", weights_only=True)
    state_boundary = torch.load(out3 / "resume_state.pt", map_location="cpu", weights_only=True)
    assert state_mid2["epoch"] == 1 and state_mid2["global_step"] == 2
    assert set(state_mid2["model_state_dict"]) == set(state_boundary["model_state_dict"])
    assert all(torch.equal(state_mid2["model_state_dict"][k], state_boundary["model_state_dict"][k])
               for k in state_mid2["model_state_dict"])
    _complete(out_mid2)

    out_mid2_resumed, mid2_resumed = run("resume_mid_epoch_two", "--resume-from", str(out_mid2 / "resume_state.pt"))
    assert mid2_resumed["run_status"] == "completed" and mid2_resumed["start_epoch"] == 2
    assert mid2_resumed["completed_epochs"] == 2
    final_mid2 = torch.load(out_mid2_resumed / "resume_state.pt", map_location="cpu", weights_only=True)
    assert final_mid2["epoch"] == 2 and final_mid2["global_step"] == 4
    _complete(out_mid2_resumed)

    # 4. Resume from the boundary; the sibling best checkpoint is carried forward.
    out4, finished = run("resume_boundary", "--resume-from", str(out3 / "resume_state.pt"))
    assert finished["run_status"] == "completed" and finished["start_epoch"] == 2 and finished["best_epoch"] >= 1
    assert [row["epoch"] for row in _read_json(out4 / "training_history.json")] == [2]
    assert (out4 / "best_model.pt").is_file() and (out4 / "last_model.pt").is_file()
    _wandb_complete(out4)
    _complete(out4)

    # 5. Nothing left to train, a missing file and a negative limit all fail closed.
    for label, extra, exception in (
        ("exhausted", ["--resume-from", str(out4 / "resume_state.pt")], ValueError),
        ("missing", ["--resume-from", str(root / "nope.pt")], FileNotFoundError),
    ):
        try:
            run(f"fail_{label}", *extra)
            raise AssertionError(f"{label}: expected {exception.__name__}")
        except exception:
            pass
    try:
        train.main(_train_args(root, root / "negative", "--max-wall-minutes", "-1"))
        raise AssertionError("Negative wall limit must be rejected")
    except SystemExit:
        pass
    print("PASS --max-wall-minutes stops mid-epoch and at boundaries, keeps resume state, and --resume-from finishes")
    return out2


def test_dev_scores_pair_with_metrics(out):
    for epoch in (1, 2):
        path = out / f"dev_scores/epoch_{epoch:02d}_utt.parquet"
        if not path.exists():
            continue
        utterances = pd.read_parquet(path)
        windows = pd.read_parquet(out / f"dev_scores/epoch_{epoch:02d}_win.parquet")
        for frame in (utterances, windows):
            assert (frame["codec_id"] == frame["condition"]).all()
        for condition, rows in utterances.groupby("condition"):
            shifted = rows.assign(blended=rows["blended"] + 0.5)
            left, right = metrics_v15.prepare_paired_frames(rows, shifted, "blended", "blended")
            assert len(left) == len(rows) and set(left["codec_id"]) == {condition}
    print("PASS dev_scores utterance/window frames carry codec_id for prepare_paired_frames")


def _ckpt(root, name, arch, seed):
    with patch("transformers.AutoModel.from_pretrained", side_effect=_tiny_backbone):
        model = build_detector(arch=arch, backbone_name=deploy_bench.XLSR_BACKBONE, lora_r=4).eval()
    torch.manual_seed(seed)
    with torch.no_grad():
        for parameter_name, parameter in model.named_parameters():
            if ".lora_B." in parameter_name:
                parameter.normal_(0, 0.01 * seed)
    path = root / f"{name}.pt"
    torch.save({
        "score_direction": "higher_is_spoof", "version": 15, "arch": arch, "exp_id": name,
        "backbone": model.backbone_name, "mode": model.mode, "lora_r": 4,
        "model_state_dict": trainable_state(model),
    }, path)
    return path


def _dev_bank_fixture(root):
    audio = root / "audio"
    audio.mkdir()
    attacks = ["", "", "A09", "A10", "", "", "A11", "A09", "", "", "A10", "A11"]
    clean = _split(audio, "dev", attacks)
    bank = root / "dev_bank"
    channel = _bank(bank, "dev_codec", clean, codec_family="C04", codec_q=1, encoder="encodec")
    channel["condition"] = "C04"
    channel.to_parquet(bank / "dev_codec_shards.parquet", index=False)
    _write_manifest(bank)
    uploaded, _ = _stage_bank(root, bank, "dev")
    clean.to_parquet(root / "dev_clean_index.parquet", index=False)
    ids, speakers = clean["utt_id"].tolist(), clean["speaker_id"].tolist()
    (root / "dev_split.json").write_text(json.dumps({
        "dev_2400_panel": dict(zip(ids[:4], speakers[:4])),
        "dev_cal_folds": {
            "0": {"speaker_ids": speakers[4:8], "utterance_ids": ids[4:8]},
            "1": {"speaker_ids": speakers[8:], "utterance_ids": ids[8:]},
        },
    }))
    return clean, uploaded


def test_eval_dev_batch_scorer(root):
    root.mkdir()
    clean, uploaded = _dev_bank_fixture(root)
    ckpts = {"ckpt_a": _ckpt(root, "ckpt_a", "sls_aasist", 1), "ckpt_b": _ckpt(root, "ckpt_b", "nes2net_x", 2)}
    digests = {name: train.sha256_file(path) for name, path in ckpts.items()}
    calibrator = root / "calibrator.json"
    calibrator.write_text(json.dumps({
        "model_names": ["ckpt_a", "ckpt_b"], "feature_names": ["ckpt_a", "ckpt_b"], "means": [0.1, -0.2],
        "stds": [2.0, 4.0], "weights": [0.5, 0.4], "bias": 0.3, "method": "smoke", "score_direction": "higher_is_spoof",
        "mil_alpha": {"ckpt_a": 0.15, "ckpt_b": 0.15}, "optimal_threshold": 0.64,
    }))
    cal_sha = train.sha256_file(calibrator)
    base = [
        "--input-root", str(root / "no_discovery"), "--dev-table", str(root / "dev_clean_index.parquet"),
        "--dev-channels-table", str(uploaded / "dev_codec_shards.parquet"), "--dev-split-json", str(root / "dev_split.json"),
        "--device", "cpu", "--num-workers", "0", "--eval-batch-size", "4",
    ]
    checkpoints = [arg for name in ckpts for arg in ("--checkpoint", f"{name}={ckpts[name]}:{digests[name]}")]

    out = root / "eval_all"
    with patch("transformers.AutoModel.from_pretrained", side_effect=_tiny_backbone):
        report = eval_dev.main([*base, *checkpoints, "--calibrator-path", str(calibrator),
                                "--expected-calibrator-sha256", cal_sha, "--out-dir", str(out)])
    assert report["version"] == 15 and set(report["models"]) == {"ckpt_a", "ckpt_b", "fused"}
    saved = _read_json(out / "dev_eval_report.json")
    assert saved["partition"] == "all" and saved["dev_rows"] == 24 and saved["dev_utterances"] == 12
    assert saved["dev_partitions"] == {"ckpt": 8, "cal_0": 8, "cal_1": 8}
    assert saved["dev_conditions"] == {"C04": 12, "clean": 12}
    assert saved["dev_split_sha256"] == train.sha256_file(root / "dev_split.json")
    assert {name: meta["sha256"] for name, meta in saved["checkpoints"].items()} == digests
    assert saved["calibrator"]["sha256"] == cal_sha and set(saved["models"]) == {"ckpt_a", "ckpt_b", "fused"}
    for name, block in saved["models"].items():
        assert set(block) == {"overall", "ckpt", "cal", "cal_0", "cal_1"}, (name, set(block))
        for key, metrics in block.items():
            assert "error" not in metrics, (name, key, metrics)
            for field in ("eer", "min_dcf", "act_dcf", "cllr", "equal_attack_macro_min_dcf",
                          "equal_condition_macro_min_dcf", "per_condition_min_dcf", "per_attack"):
                assert field in metrics, (name, key, field)
            assert set(metrics["per_condition_min_dcf"]) == {"clean", "C04"} and math.isfinite(metrics["min_dcf"])
        assert block["overall"]["n_rows"] == 24 and block["ckpt"]["n_rows"] == 8 and block["cal"]["n_rows"] == 16
    frames = {name: pd.read_parquet(out / f"scores/{name}_utt.parquet") for name in ("ckpt_a", "ckpt_b", "fused")}
    for name, frame in frames.items():
        assert set(eval_dev.OUTPUT_COLUMNS) <= set(frame.columns) and len(frame) == 24
        assert (frame["codec_id"] == frame["condition"]).all()
        assert set(frame["dev_partition"]) == {"ckpt", "cal_0", "cal_1"} and set(frame["cal_fold"]) == {-1, 0, 1}
    for name in ("ckpt_a", "ckpt_b"):
        frame = frames[name]
        np.testing.assert_allclose(frame["blended"], .85 * frame["logit"] + .15 * frame["mil_logit"], atol=1e-9)
        assert len(pd.read_parquet(out / f"scores/{name}_win.parquet")) >= 24
    expected = ((frames["ckpt_a"]["blended"] - .1) / 2 * .5 + (frames["ckpt_b"]["blended"] + .2) / 4 * .4 + .3)
    np.testing.assert_allclose(frames["fused"]["blended"], expected, atol=1e-9)
    assert not np.allclose(frames["ckpt_a"]["blended"], frames["ckpt_b"]["blended"])
    # Re-score the deployed Stage 5 path independently for one checkpoint.
    with patch("transformers.AutoModel.from_pretrained", side_effect=_tiny_backbone):
        fresh = build_detector(arch="sls_aasist", backbone_name=deploy_bench.XLSR_BACKBONE, lora_r=4)
    load_trainable_state(fresh, torch.load(ckpts["ckpt_a"], map_location="cpu", weights_only=True)["model_state_dict"])
    rescored, _ = score_eval_dataset(fresh, V14EvalDataset(clean.iloc[:4]), torch.device("cpu"), batch_size=4, num_workers=0)
    ckpt_clean = frames["ckpt_a"].loc[(frames["ckpt_a"]["condition"] == "clean") & (frames["ckpt_a"]["dev_partition"] == "ckpt")]
    np.testing.assert_allclose(ckpt_clean["logit"].to_numpy(), rescored["logit"].to_numpy(), atol=1e-6, rtol=0)
    _wandb_complete(out)
    _complete(out)
    manifest = _read_json(out / "complete.json")["hashes"]
    assert {"production/dev_eval_report.json", "production/scores/fused_utt.parquet",
            "production/scores/ckpt_a_utt.parquet"} <= set(manifest)

    # Partition filter and clean-only mode.
    out_ckpt = root / "eval_ckpt"
    with patch("transformers.AutoModel.from_pretrained", side_effect=_tiny_backbone):
        ckpt_report = eval_dev.main([*base, *checkpoints[:2], "--partition", "ckpt", "--out-dir", str(out_ckpt)])
    assert ckpt_report["dev_rows"] == 8 and set(ckpt_report["models"]["ckpt_a"]) == {"overall", "ckpt"}
    _complete(out_ckpt)
    out_clean = root / "eval_clean"
    with patch("transformers.AutoModel.from_pretrained", side_effect=_tiny_backbone):
        clean_report = eval_dev.main([*base, *checkpoints[:2], "--clean-only", "--out-dir", str(out_clean)])
    assert clean_report["dev_conditions"] == {"clean": 12} and clean_report["dev_rows"] == 12

    # Fail-closed checks: wrong digests, leakage, calibrator/checkpoint mismatches.
    bad_sha = "0" * 64
    try:
        eval_dev._load_checkpoint("ckpt_a", ckpts["ckpt_a"], bad_sha)
        raise AssertionError("A wrong checkpoint digest must fail")
    except RuntimeError as exc:
        assert "SHA-256" in str(exc)
    frozen = "v14-w2-xlsr-aasist"
    spec = eval_dev.parse_checkpoint_specs([f"{frozen}={ckpts['ckpt_a']}"])
    assert spec[frozen][1] == eval_dev.V14_FROZEN_SPECS[frozen]["ckpt_sha256"]
    try:
        eval_dev._load_checkpoint(frozen, *spec[frozen])
        raise AssertionError("A frozen V14 name must enforce its digest")
    except RuntimeError as exc:
        assert "SHA-256" in str(exc)
    try:
        eval_dev.parse_checkpoint_specs([f"{frozen}={ckpts['ckpt_a']}:{bad_sha}"])
        raise AssertionError("A conflicting frozen digest must fail")
    except ValueError:
        pass

    def load(*extra, table=None, split=None):
        args = eval_dev._parser().parse_args([
            *base, "--checkpoint", f"ckpt_a={ckpts['ckpt_a']}", "--out-dir", str(root / "unused"), *extra,
        ])
        if table is not None:
            args.dev_table = str(table)
        if split is not None:
            args.dev_split_json = str(split)
        return eval_dev.load_dev_frame(args)

    dev, _ = load()
    assert len(dev) == 24 and (dev["codec_id"] == dev["condition"]).all()
    leaked = clean.copy()
    leaked.loc[0, "utt_id"] = "dev_outside_split"
    leaked.to_parquet(root / "leaked.parquet", index=False)
    try:
        load("--clean-only", table=root / "leaked.parquet")
        raise AssertionError("Rows outside the frozen split must be rejected")
    except ValueError as exc:
        assert "outside the frozen dev split" in str(exc)
    mislabeled = clean.assign(dev_partition="ckpt", cal_fold=-1)
    mislabeled.to_parquet(root / "mislabeled.parquet", index=False)
    try:
        load(table=root / "mislabeled.parquet")
        raise AssertionError("A conflicting dev_partition column must be rejected")
    except ValueError as exc:
        assert "dev_partition" in str(exc)
    swapped = json.loads((root / "dev_split.json").read_text())
    swapped["dev_2400_panel"][clean["utt_id"].iloc[0]] = "someone_else"
    (root / "swapped_split.json").write_text(json.dumps(swapped))
    try:
        load(split=root / "swapped_split.json")
        raise AssertionError("A speaker disagreeing with the panel must be rejected")
    except ValueError as exc:
        assert "speaker_id disagrees" in str(exc)
    one_class = clean.loc[clean["label"] == 0]
    one_class.to_parquet(root / "one_class.parquet", index=False)
    try:
        load("--clean-only", table=root / "one_class.parquet")
        raise AssertionError("A single-class condition must be rejected")
    except ValueError as exc:
        assert "both classes" in str(exc) or "outside" in str(exc) or "unique" in str(exc)
    try:
        eval_dev._load_calibrator(calibrator, "f" * 64, ckpts)
        raise AssertionError("A calibrator digest mismatch must fail")
    except RuntimeError:
        pass
    try:
        eval_dev._load_calibrator(calibrator, None, {"ckpt_a": None})
        raise AssertionError("Calibrator members must all have checkpoints")
    except ValueError as exc:
        assert "ckpt_b" in str(exc)
    print("PASS eval_dev scores two checkpoints plus a frozen calibrator on a .tar.bin dev bank with split/leakage guards")


def test_exdev_link_fallback(root):
    root.mkdir()
    fixture = root / "shard.tar"
    fixture.write_bytes(b"cross-volume payload")
    seen = {}

    def upload(_account, args):
        staged = Path(args[args.index("-p") + 1])
        seen["names"] = sorted(path.name for path in staged.iterdir())
        seen["payload"] = (staged / "shard.tar.bin").read_bytes()
        seen["linked"] = (staged / "shard.tar.bin").stat().st_nlink > 1

    ready = [None, {"isPrivate": True, "status": "ready", "version": 1}]
    exdev = OSError(errno.EXDEV, "Invalid cross-device link")
    with patch.object(kaggle, "SCRATCH_ROOT", root), patch.object(kaggle, "run_uvx_kaggle", side_effect=upload), \
            patch.object(kaggle, "_dataset_state", side_effect=ready), \
            patch.object(kaggle.os, "link", side_effect=exdev) as link:
        kaggle.stage_and_upload_private_dataset(account="<KAGGLE_ACCOUNT_ALT>", slug="xvol", title="Xvol", files=[fixture],
                                                rename_tar_to_bin=True)
    assert link.call_count == 1
    assert seen["names"] == ["dataset-metadata.json", "shard.tar.bin"], seen
    assert seen["payload"] == b"cross-volume payload" and seen["linked"] is False
    assert fixture.read_bytes() == b"cross-volume payload"
    # Any other link failure still propagates.
    with patch.object(kaggle, "SCRATCH_ROOT", root), patch.object(kaggle, "run_uvx_kaggle"), \
            patch.object(kaggle, "_dataset_state", side_effect=[None]), \
            patch.object(kaggle.os, "link", side_effect=OSError(errno.EPERM, "denied")):
        try:
            kaggle.stage_and_upload_private_dataset(account="<KAGGLE_ACCOUNT_ALT>", slug="xvol", title="Xvol", files=[fixture])
            raise AssertionError("Non-EXDEV link errors must not be swallowed")
        except OSError as exc:
            assert exc.errno == errno.EPERM
    print("PASS stage_and_upload_private_dataset copies instead of hard-linking on EXDEV and re-raises other errors")


def _write_tree(base, spec):
    for relative, text in spec.items():
        path = base / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)


def test_resolve_input_file(root):
    root.mkdir()
    inputs = root / "input"
    _write_tree(inputs, {
        "ds-split/dev_split.json": "{}",
        "ds-split/audio/dev_split.json": "decoy skipped directory",
        "ds-clips/deploy_manifest_50.csv": "utt_id\n",
        "kernel-arm-a/production/best_model.pt": "a",
        "kernel-arm-b/production/best_model.pt": "b",
        "twin-1/twin.json": "1",
        "twin-2/twin.json": "2",
        "shared/x/model.pt": "x1",
        "other/y/model.pt": "y1",
    })
    resolve = train._resolve_input_file
    assert train.resolve_input_file is resolve
    # Bare filenames, including a decoy under a skipped ``audio`` directory.
    assert resolve("dev_split.json", inputs) == (inputs / "ds-split/dev_split.json").resolve()
    assert resolve(Path("deploy_manifest_50.csv"), str(inputs)) == (inputs / "ds-clips/deploy_manifest_50.csv").resolve()
    # Hint skips the intermediate ``production`` directory and disambiguates the arms.
    assert resolve("kernel-arm-a/best_model.pt", inputs) == (inputs / "kernel-arm-a/production/best_model.pt").resolve()
    assert resolve("kernel-arm-b/best_model.pt", inputs).read_text() == "b"
    assert resolve("kernel-arm-a/production/best_model.pt", inputs).read_text() == "a"
    assert resolve("./kernel-arm-b/production/best_model.pt", inputs).read_text() == "b"
    # An existing file wins even when the root holds lookalikes.
    existing = root / "best_model.pt"
    existing.write_text("local")
    assert resolve(existing, inputs) == existing.resolve()
    for raw, error in (
        ("twin.json", ValueError),                    # ambiguous bare name
        ("best_model.pt", ValueError),                # ambiguous bare name
        ("production/best_model.pt", ValueError),     # ambiguous hint
        ("missing.json", FileNotFoundError),
        ("kernel-arm-c/best_model.pt", FileNotFoundError),
        ("x/y/model.pt", FileNotFoundError),          # hint parts must appear in order
        ("/foreign/root/kernel-arm-b/production/best_model.pt", FileNotFoundError),  # foreign prefix is not in the tree
    ):
        try:
            resolve(raw, inputs)
            raise AssertionError(f"{raw}: expected {error.__name__}")
        except error:
            pass
    try:
        resolve("dev_split.json", root / "no_such_root")
        raise AssertionError("A missing input root must fail closed")
    except FileNotFoundError:
        pass
    # train wiring: unset flags stay None for discovery fallbacks; "none" is cleared; lists are resolved.
    args = SimpleNamespace(input_root=str(inputs), train_table=None, train_root_pool_table=None, dev_table=None,
                           dev_channels_table=None, dev_split_json="dev_split.json", rir_bank=None, musan_bank=None,
                           resume_from="none", train_codec_table=["twin-1/twin.json"])
    train._resolve_args(args)
    assert args.train_table is None and args.dev_table is None and args.resume_from is None
    assert args.dev_split_json == str((inputs / "ds-split/dev_split.json").resolve())
    assert args.train_codec_table == [str((inputs / "twin-1/twin.json").resolve())]
    train._resolve_args(args)  # idempotent
    assert args.dev_split_json == str((inputs / "ds-split/dev_split.json").resolve())
    print("PASS _resolve_input_file resolves bare names and subpath hints and fails closed on ambiguous or missing files")


def test_eval_dev_resolves_input_root(root):
    root.mkdir()
    clean, uploaded = _dev_bank_fixture(root)
    inputs = root / "input"
    inputs.mkdir()
    shutil.copy2(root / "dev_clean_index.parquet", inputs / "dev_clean_index.parquet")
    (inputs / "frozen").mkdir()
    shutil.copy2(root / "dev_split.json", inputs / "frozen" / "dev_split.json")
    shutil.copytree(uploaded, inputs / "dev-bank")
    ckpts = {"ckpt_a": _ckpt(root, "ckpt_a", "sls_aasist", 1), "ckpt_b": _ckpt(root, "ckpt_b", "nes2net_x", 2)}
    for arm, name in (("kernel-arm-a", "ckpt_a"), ("kernel-arm-b", "ckpt_b")):
        (inputs / arm / "production").mkdir(parents=True)
        shutil.copy2(ckpts[name], inputs / arm / "production" / "best_model.pt")
    (inputs / "cal").mkdir()
    shutil.copy2(root / "dev_split.json", inputs / "cal" / "unrelated.json")
    (inputs / "cal" / "calibrator.json").write_text(json.dumps({
        "model_names": ["ckpt_a", "ckpt_b"], "feature_names": ["ckpt_a", "ckpt_b"], "means": [0.1, -0.2],
        "stds": [2.0, 4.0], "weights": [0.5, 0.4], "bias": 0.3, "method": "smoke", "score_direction": "higher_is_spoof",
        "mil_alpha": {"ckpt_a": 0.15, "ckpt_b": 0.15}, "optimal_threshold": 0.64,
    }))
    digest_a = train.sha256_file(ckpts["ckpt_a"])
    argv = [
        "--input-root", str(inputs), "--dev-table", "dev_clean_index.parquet",
        "--dev-channels-table", "dev_codec_shards.parquet", "--dev-split-json", "dev_split.json",
        "--checkpoint", f"ckpt_a=kernel-arm-a/best_model.pt:{digest_a}", "--checkpoint", "ckpt_b=kernel-arm-b/best_model.pt",
        "--calibrator-path", "calibrator.json", "--partition", "ckpt",
        "--device", "cpu", "--num-workers", "0", "--eval-batch-size", "4",
    ]
    out = root / "eval_resolved"
    with patch("transformers.AutoModel.from_pretrained", side_effect=_tiny_backbone):
        report = eval_dev.main([*argv, "--out-dir", str(out)])
    assert report["dev_rows"] == 8 and set(report["models"]) == {"ckpt_a", "ckpt_b", "fused"}
    assert report["checkpoints"]["ckpt_a"]["sha256"] == digest_a
    for name, arm in (("ckpt_a", "kernel-arm-a"), ("ckpt_b", "kernel-arm-b")):
        assert report["checkpoints"][name]["path"].endswith(f"{arm}/production/best_model.pt"), report["checkpoints"][name]
    assert report["dev_split_sha256"] == train.sha256_file(root / "dev_split.json")
    assert report["calibrator"]["path"].endswith("cal/calibrator.json")
    _wandb_complete(out)
    # An ambiguous checkpoint hint fails closed before any scoring.
    try:
        eval_dev.main([*argv[:argv.index("--checkpoint")], "--checkpoint", "ckpt_a=best_model.pt",
                       *argv[argv.index("--calibrator-path"):], "--out-dir", str(root / "eval_ambiguous")])
        raise AssertionError("An ambiguous checkpoint name must be rejected")
    except ValueError as exc:
        assert "Ambiguous" in str(exc)
    print("PASS eval_dev resolves dev tables, split, checkpoints and calibrator against --input-root")


def test_deploy_bench_resolves_input_root(root):
    root.mkdir()
    inputs = root / "input"
    clips = inputs / "ds-clips"
    clips.mkdir(parents=True)
    with patch("transformers.AutoModel.from_pretrained", side_effect=_tiny_backbone):
        models = _models()
        _different_adapters(models)
        original_hash = deploy_bench.frozen_backbone_sha256(models["sls_aasist"].ssl.backbone)
        digests = {}
        for name, detector in models.items():
            path = inputs / f"kernel-{name}" / "production" / "best_model.pt"
            path.parent.mkdir(parents=True)
            torch.save({
                "score_direction": "higher_is_spoof", "version": 15, "arch": name, "exp_id": name,
                "backbone": detector.backbone_name, "mode": detector.mode, "lora_r": 4,
                "model_state_dict": trainable_state(detector),
            }, path)
            digests[name] = train.sha256_file(path)
        names = list(models)
        for index in range(2):
            _flac(clips / f"bench_{index}.flac", index + 10, 4.0)
        # Relative clip paths sit next to the resolved manifest, not next to the CLI argument.
        (clips / "deploy_manifest_50.csv").write_text("utt_id,label,path\nclip0,0,bench_0.flac\nclip1,1,bench_1.flac\n")
        (inputs / "cal").mkdir()
        cal_path = inputs / "cal" / "calibrator.json"
        cal_path.write_text(json.dumps({
            "model_names": names, "feature_names": names, "means": [0.0] * 3, "stds": [1.0] * 3,
            "weights": [0.5, 0.4, 0.3], "bias": 0.0, "score_direction": "higher_is_spoof",
            "mil_alpha": {"mhfa_disp": 0.0, "sls_aasist": .15, "nes2net_x": .15},
        }))
        out = root / "production"
        result = deploy_bench.main([
            "--manifest", "deploy_manifest_50.csv", "--input-root", str(inputs), "--out-dir", str(out),
            "--calibrator-path", "calibrator.json", "--calibrator-sha256", train.sha256_file(cal_path),
            *[arg for name in names for arg in ("--checkpoint", f"{name}=kernel-{name}/best_model.pt",
                                                "--checkpoint-sha256", f"{name}={digests[name]}")],
            "--expected-base-sha256", original_hash, "--device", "cpu", "--warmup", "1", "--clips-per-run", "2",
            "--runs", "2",
        ])
        assert result["status"] == "completed" and set(result["variants"]) == set(deploy_bench.VARIANTS)
        assert result["manifest"] == str((clips / "deploy_manifest_50.csv").resolve())
        assert all(row["passes_score_parity"] and row["error_count"] == 0 for row in result["variants"].values())
        _wandb_complete(out)
        _complete(out)
        # Explicit --checkpoint paths fail closed instead of falling back to V14 discovery.
        try:
            deploy_bench.main([
                "--manifest", "deploy_manifest_50.csv", "--input-root", str(inputs), "--out-dir", str(root / "missing"),
                "--calibrator-path", "calibrator.json", "--calibrator-sha256", train.sha256_file(cal_path),
                "--checkpoint", "mhfa_disp=kernel-nope/best_model.pt",
                "--device", "cpu", "--warmup", "1", "--clips-per-run", "2", "--runs", "1",
            ])
            raise AssertionError("An unresolvable explicit checkpoint must fail")
        except FileNotFoundError:
            pass
    print("PASS deploy_bench resolves manifest, calibrator and checkpoints against --input-root with clips next to the manifest")


def _read_json_lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_warmup_ema():
    assert train._parser().parse_args(["--ema-warmup"]).ema_warmup is True
    assert train._parser().parse_args([]).ema_warmup is False

    layer = torch.nn.Linear(1, 1, bias=False)
    torch.nn.init.zeros_(layer.weight)
    ema = train.WarmupModelEMA(layer, decay=0.997)
    assert ema.num_updates == 0

    with torch.no_grad():
        layer.weight.fill_(1.0)
    ema.update(layer)
    assert ema.num_updates == 1
    expected_1 = 1.0 - (2.0 / 11.0)
    assert math.isclose(float(ema.shadow["weight"].item()), expected_1, abs_tol=1e-6)

    ema.num_updates = 99
    prev = float(ema.shadow["weight"].item())
    with torch.no_grad():
        layer.weight.fill_(2.0)
    ema.update(layer)
    assert ema.num_updates == 100
    d_100 = 101.0 / 110.0
    expected_100 = d_100 * prev + (1.0 - d_100) * 2.0
    assert math.isclose(float(ema.shadow["weight"].item()), expected_100, rel_tol=0.0, abs_tol=1e-6)

    ema.num_updates = 5000
    prev = float(ema.shadow["weight"].item())
    with torch.no_grad():
        layer.weight.fill_(4.0)
    ema.update(layer)
    assert ema.num_updates == 5001
    expected_cap = 0.997 * prev + 0.003 * 4.0
    assert math.isclose(float(ema.shadow["weight"].item()), expected_cap, rel_tol=0.0, abs_tol=1e-6)

    saved = ema.state_dict()
    assert saved["num_updates"] == 5001
    restored = train.WarmupModelEMA(layer, decay=0.997)
    restored.load_state_dict(saved)
    assert restored.num_updates == 5001
    assert torch.equal(restored.shadow["weight"], ema.shadow["weight"])
    print("PASS WarmupModelEMA computes min(decay, (1+n)/(10+n)) warmup and persists num_updates")


def test_save_val_checkpoints(root):
    root.mkdir()
    parser = train._parser()
    assert not parser.parse_args([]).save_val_checkpoints
    assert parser.parse_args(["--save-val-checkpoints"]).save_val_checkpoints
    _training_fixture(root)
    out = root / "out"
    with patch("transformers.AutoModel.from_pretrained", side_effect=_tiny_backbone):
        result = train.main([
            "--arch", "nes2net_x", "--mode", "lora", "--lora-r", "4",
            "--epochs", "1", "--batch-size", "4", "--eval-batch-size", "4",
            "--num-workers", "0", "--spoof-per-epoch", "8", "--pilot-subset-frac", "1.0",
            "--paired-pcl", "--val-epochs", "1", "--save-val-checkpoints",
            "--train-table", str(root / "train.parquet"), "--dev-table", str(root / "dev.parquet"),
            "--dev-channels-table", str(root / "channels.parquet"), "--dev-split-json", str(root / "splits.json"),
            "--corrupt-root-list", str(root / "excluded_sources.json"),
            "--train-codec-table", str(root / "treatment.parquet"), "--arm-policy", "v15_treatment",
            "--exp-id", "v15-smoke-save-val-ckpt", "--out-dir", str(out), "--device", "cpu",
        ])
    assert result["run_status"] == "completed"
    epoch_ckpt = out / "epoch_01.pt"
    assert epoch_ckpt.is_file()
    saved = torch.load(epoch_ckpt, map_location="cpu", weights_only=True)
    assert saved["epoch"] == 1 and saved["best_epoch"] == 1 and saved["ema_applied"]
    with patch("transformers.AutoModel.from_pretrained", side_effect=_tiny_backbone):
        fresh = build_detector(arch=saved["arch"], backbone_name=saved["backbone"],
                               mode=saved["mode"], lora_r=saved["lora_r"])
        load_trainable_state(fresh, saved["model_state_dict"])
    complete = _read_json(out / "complete.json")
    assert "production/epoch_01.pt" in complete["hashes"]
    assert complete["hashes"]["production/epoch_01.pt"] == train.sha256_file(epoch_ckpt)
    print("PASS --save-val-checkpoints persists epoch_XX.pt, reloads strictly, and hashes into complete.json")


def main():
    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory(dir=SMOKE_ROOT, prefix="v15-train-smoke-") as temporary:
        root = Path(temporary)
        for variable, directory in (("WANDB_CACHE_DIR", "wandb-cache"), ("WANDB_DATA_DIR", "wandb-data"),
                                    ("WANDB_CONFIG_DIR", "wandb-config"), ("TORCH_HOME", "torch-cache")):
            os.environ[variable] = str(root / directory)
        test_matched_training(root / "training")
        test_codec_bank_tar_bin_staging(root / "tar_bin")
        test_nested_subset_guard(root / "nested_subset")
        test_throughput_pilot_tolerates_amp_skip(root / "amp_skip")
        resumed_out = test_wall_limit_and_resume(root / "wall_resume")
        test_dev_scores_pair_with_metrics(resumed_out)
        test_eval_dev_batch_scorer(root / "eval_dev")
        test_bonafide_attack_id_join(root / "attack_id_join")
        test_corrupt_audio(root / "corruption")
        test_shared_parity_and_deploy(root / "deployment")
        test_kaggle_packager(root / "kaggle")
        test_exdev_link_fallback(root / "exdev")
        test_resolve_input_file(root / "resolve")
        test_eval_dev_resolves_input_root(root / "eval_resolve")
        test_deploy_bench_resolves_input_root(root / "deploy_resolve")
        test_warmup_ema()
        test_save_val_checkpoints(root / "save_val")
    print("V15 TRAIN SMOKE PASSED")


if __name__ == "__main__":
    main()
