"""Synthetic CPU smoke for V15 Step 5 (calibrate_v15) and Step 6 (eval_confirm, compare_confirm)."""
from __future__ import annotations

import json
import math
import os
import shutil
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

os.environ["WANDB_MODE"] = "offline"
sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
SMOKE_ROOT = Path(os.environ.get("TMPDIR") or "<EXTERNAL_VOLUME> volume/v15/tmp")

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from transformers import Wav2Vec2Config, Wav2Vec2Model, WavLMConfig, WavLMModel

from src.v14.config import DCF_LLR_THRESHOLD, EVAL_FAMILIES, V8_DEV_IDS_PATH
from src.v14.data_prep import TarShardWriter
from src.v14.metrics import evaluate_condition_metrics
from src.v14.models import build_detector, trainable_state
from src.v15 import calibrate_v15, config as v15_config, deploy_bench, eval_dev, train

V14_AASIST, V14_WAVLM, V14_NES2NET = calibrate_v15.V14_TRIO
CAND = "v15-nes2net-cand"
ARCHS = {V14_AASIST: "sls_aasist", V14_WAVLM: "mhfa_disp", V14_NES2NET: "nes2net_x", CAND: "nes2net_x"}
ALPHA = {name: v15_config.OPERATIONAL_MIL_ALPHA[arch] for name, arch in ARCHS.items()}
SEPARATION = {V14_AASIST: 1.3, V14_WAVLM: 1.2, V14_NES2NET: 0.9, CAND: 1.6}
# Shared per-condition score offsets that a global fusion cannot remove but a channel router can.
CONDITION_OFFSET = {"clean": 0.0, "C08": 2.5, "C01": -1.5, "C04": -2.5, "C11_proxy": 1.5}
DEV_ATTACKS = tuple(f"A{i:02d}" for i in range(9, 17))
SR = 16000


# ---------------------------------------------------------------------------------------------- tiny models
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


def _tiny_patch():
    return patch("transformers.AutoModel.from_pretrained", side_effect=_tiny_backbone)


def _checkpoints(root):
    root.mkdir(parents=True)
    paths = {}
    with _tiny_patch():
        for seed, (name, arch) in enumerate(ARCHS.items(), start=1):
            backbone = deploy_bench.WAVLM_BACKBONE if arch == "mhfa_disp" else deploy_bench.XLSR_BACKBONE
            model = build_detector(arch=arch, backbone_name=backbone, lora_r=4).eval()
            torch.manual_seed(100 + seed)
            with torch.no_grad():
                for pname, parameter in model.named_parameters():
                    if ".lora_B." in pname:
                        parameter.normal_(0, 0.02 * seed)
            path = root / name / "best_model.pt"
            path.parent.mkdir()
            torch.save({
                "score_direction": "higher_is_spoof", "version": 15 if name == CAND else 14, "arch": arch,
                "exp_id": name, "backbone": model.backbone_name, "mode": model.mode, "lora_r": 4,
                "short_policy": "xfa", "model_state_dict": trainable_state(model),
            }, path)
            paths[name] = path
    return paths, {name: train.sha256_file(path) for name, path in paths.items()}


def _frozen_specs(digests):
    return patch.dict(v15_config.V14_FROZEN_SPECS, {
        name: {"kernel_slug": f"kernel-{name}", "ckpt_sha256": digests[name]} for name in calibrate_v15.V14_TRIO
    })


# ---------------------------------------------------------------------------------------------- audio
def _lowpass(x, cutoff, *, high=False):
    spectrum = np.fft.rfft(x)
    freqs = np.fft.rfftfreq(len(x), 1 / SR)
    spectrum[(freqs < cutoff) if high else (freqs > cutoff)] = 0
    return np.fft.irfft(spectrum, n=len(x))


def _speech(rng, seconds):
    t = np.arange(int(SR * seconds)) / SR
    f0 = rng.uniform(100, 220)
    x = sum(np.sin(2 * np.pi * k * f0 * t + rng.uniform(0, 6.28)) / np.sqrt(k) for k in range(1, int(7600 / f0)))
    envelope = np.clip(np.sin(2 * np.pi * rng.uniform(3, 5) * t), 0, None) ** 0.5
    x = x * envelope + 0.05 * rng.standard_normal(len(t))
    return 0.3 * x / np.max(np.abs(x))


def _render(x, condition, rng):
    if condition == "clean":
        y = x + 0.004 * rng.standard_normal(len(x))
    elif condition == "C08":
        y = _lowpass(x, 3400)
    elif condition == "C01":  # wideband DSP: band-limited 300-7000 Hz
        y = _lowpass(_lowpass(x, 300, high=True), 7000)
    elif condition == "C04":  # neural: smeared low band plus a synthetic 5-8 kHz noise floor
        y = _lowpass(x, 4500) + 0.08 * _lowpass(rng.standard_normal(len(x)), 5000, high=True)
    elif condition == "C11_proxy":  # compound: reverberant and hard-clipped
        tail = rng.standard_normal(int(0.25 * SR)) * np.exp(-np.arange(int(0.25 * SR)) / (0.05 * SR))
        wet = np.convolve(x, tail, mode="same")
        y = np.clip(3.0 * wet / np.max(np.abs(wet)), -1, 1)
    else:
        raise ValueError(condition)
    return y.astype(np.float32)


# ---------------------------------------------------------------------------------------------- dev fixture
CKPT_SPEAKERS, SPEAKERS_PER_FOLD = 8, int(os.environ.get("V15_SMOKE_SPEAKERS_PER_FOLD", "24"))


def _dev_fixture(root, digests):
    """8 checkpoint-panel speakers + 5 cal folds of speakers, 4 utterances each, in five dev conditions."""
    rng = np.random.default_rng(1337)
    audio = root / "audio"
    audio.mkdir(parents=True)
    rows, panel, folds = [], {}, {k: {"speaker_ids": [], "utterance_ids": []} for k in range(5)}
    spoof_index = 0
    for s in range(CKPT_SPEAKERS + 5 * SPEAKERS_PER_FOLD):
        speaker = f"D_S{s:03d}"
        part = "ckpt" if s < CKPT_SPEAKERS else (s - CKPT_SPEAKERS) // SPEAKERS_PER_FOLD
        if part != "ckpt":
            folds[part]["speaker_ids"].append(speaker)
        for u in range(4):
            uid = f"D_{s:03d}_{u}"
            label = int(u >= 2)
            attack = DEV_ATTACKS[spoof_index % len(DEV_ATTACKS)] if label else ""
            spoof_index += label
            rows.append({"utt_id": uid, "speaker_id": speaker, "label": label, "attack_id": attack, "part": part})
            if part == "ckpt":
                panel[uid] = speaker
            else:
                folds[part]["utterance_ids"].append(uid)
    clean_rows, channel_rows = [], []
    for row in rows:
        base = _speech(rng, 1.0)
        for condition in CONDITION_OFFSET:
            rel = f"{row['utt_id']}__{condition}.flac"
            sf.write(audio / rel, _render(base, condition, rng), SR)
            record = {k: row[k] for k in ("utt_id", "speaker_id", "label", "attack_id")}
            record.update({"path": f"audio/{rel}", "num_frames": SR, "sample_rate": SR, "duration_sec": 1.0})
            (clean_rows if condition == "clean" else channel_rows).append({**record, "condition": condition})
    clean = pd.DataFrame(clean_rows).drop(columns="condition")
    clean.to_parquet(root / "dev_clean_index.parquet", index=False)
    pd.DataFrame(channel_rows).to_parquet(root / "dev_channels.parquet", index=False)
    split = {
        "dev_2400_panel": panel, "dev_ckpt_panel_speakers": sorted(set(panel.values())),
        "dev_cal_folds": {str(k): v for k, v in folds.items()}, "seed": 1337,
    }
    (root / "dev_split.json").write_text(json.dumps(split, indent=1))

    # eval_dev-format score parquets. Checkpoint-panel rows carry NaN: any use of them would fail loudly.
    meta = pd.DataFrame(rows)
    for directory, names in (("v14_scores", calibrate_v15.V14_TRIO), ("v15_scores", (CAND,))):
        (root / directory / "scores").mkdir(parents=True)
        for name in names:
            frames = []
            for condition, offset in CONDITION_OFFSET.items():
                frame = meta.copy()
                y = frame["label"].to_numpy()
                logit = SEPARATION[name] * (2 * y - 1) + offset - 1.0 + rng.standard_normal(len(y))
                mil = logit + 0.3 * rng.standard_normal(len(y))
                ckpt = (frame["part"] == "ckpt").to_numpy()
                logit[ckpt] = np.nan
                mil[ckpt] = np.nan
                frame["logit"], frame["mil_logit"] = logit, mil
                frame["blended"] = (1 - ALPHA[name]) * logit + ALPHA[name] * mil
                frame["condition"] = frame["codec_id"] = condition
                frame["dev_partition"] = ["ckpt" if p == "ckpt" else f"cal_{p}" for p in frame["part"]]
                frame["cal_fold"] = [-1 if p == "ckpt" else int(p) for p in frame["part"]]
                frames.append(frame.drop(columns="part"))
            pd.concat(frames, ignore_index=True)[eval_dev.OUTPUT_COLUMNS].to_parquet(
                root / directory / "scores" / f"{name}_utt.parquet", index=False)
        (root / directory / "dev_eval_report.json").write_text(json.dumps({
            "version": 15, "dev_split_sha256": train.sha256_file(root / "dev_split.json"),
            "checkpoints": {name: {"sha256": digests[name]} for name in names},
        }))
    return meta


def _read_json(path):
    return json.loads(Path(path).read_text())


def _check_complete(out):
    hashes = _read_json(out / "complete.json")["hashes"]
    assert hashes
    for name, digest in hashes.items():
        assert name.startswith("production/"), name
        assert train.sha256_file(out / name.removeprefix("production/")) == digest, name
    runs = list((out / "wandb").glob("offline-run-*"))
    assert len(runs) == 1 and any(runs[0].glob("run-*.wandb")), runs


def _raises(exc_type, fn, *, contains=""):
    try:
        fn()
    except exc_type as exc:
        assert contains in str(exc), (contains, str(exc))
        return exc
    raise AssertionError(f"Expected {exc_type.__name__} containing {contains!r}")


# ---------------------------------------------------------------------------------------------- Step 5
def _calibrate_args(root, ckpts, digests, out, *extra):
    return [
        "--dev-split-json", str(root / "dev_split.json"),
        "--expected-dev-split-sha256", train.sha256_file(root / "dev_split.json"),
        "--dev-table", str(root / "dev_clean_index.parquet"), "--dev-channels-table", str(root / "dev_channels.parquet"),
        "--v14-scores-dir", str(root / "v14_scores"),
        "--v15-candidate", f"{CAND}={root / 'v15_scores' / 'scores' / f'{CAND}_utt.parquet'}",
        *[arg for name in ARCHS for arg in ("--checkpoint", f"{name}={ckpts[name]}:{digests[name]}")],
        "--input-root", str(root / "no_input_root"), "--out-dir", str(out), *extra,
    ]


def test_quality_features():
    rng = np.random.default_rng(7)
    x = _speech(rng, 4.0)
    features = calibrate_v15.extract_quality_features(x)
    assert set(calibrate_v15.QUALITY_FEATURES) <= set(features) and calibrate_v15.quality_supported(features)
    assert all(math.isfinite(features[k]) for k in calibrate_v15.QUALITY_FEATURES)
    nb = calibrate_v15.extract_quality_features(_lowpass(x, 3400))
    assert nb["high_band_ratio_4_8k"] < 1e-3 < features["high_band_ratio_4_8k"]
    assert nb["spectral_rolloff_85_hz"] <= 3400 < features["spectral_rolloff_85_hz"] + 3400
    clipped = calibrate_v15.extract_quality_features(np.clip(8 * x, -1, 1))
    assert clipped["clipping_frac"] > 0.01 and features["clipping_frac"] == 0.0
    silent = calibrate_v15.extract_quality_features(np.zeros(64000))
    assert all(math.isfinite(silent[k]) for k in calibrate_v15.QUALITY_FEATURES)
    assert not calibrate_v15.quality_supported(silent)
    assert not calibrate_v15.quality_supported(calibrate_v15.extract_quality_features(x[:4000]))
    assert not calibrate_v15.quality_supported(calibrate_v15.extract_quality_features(np.full(16000, np.nan)))
    long = calibrate_v15.extract_quality_features(np.concatenate([x, x, x]))
    assert long["n_samples"] == 64000
    with _raises_ctx(ValueError):
        calibrate_v15.extract_quality_features(x, sr=8000)
    print("PASS quality features are finite, label-free, band-sensitive and flag unsupported PCM")


def test_router_unit():
    rng = np.random.default_rng(3)
    feats = rng.standard_normal((40, len(calibrate_v15.QUALITY_FEATURES)))
    groups = np.where(feats[:, 0] > 0, "dsp_nb", "clean").astype(object)
    y = rng.integers(0, 2, 40)
    s = 2.0 * (2 * y - 1) + rng.standard_normal(40) + np.where(groups == "dsp_nb", 2.0, 0.0)
    router = calibrate_v15.fit_router(s, y, groups, feats, np.ones(40, bool), confidence_threshold=0.8, shrinkage=0.01)
    assert router["maps"]["dsp_nb"]["intercept"] < router["maps"]["clean"]["intercept"]
    out, info = calibrate_v15.apply_router(router, s, feats, np.ones(40, bool))
    low = info["router_confidence"] < 0.8
    np.testing.assert_array_equal(out[low], s[low])
    assert info["router_applied"].any() and (out[info["router_applied"]] != s[info["router_applied"]]).all()
    bad = feats.copy()
    bad[0, 2] = np.nan
    supported = np.ones(40, bool)
    supported[1] = False
    out2, info2 = calibrate_v15.apply_router(router, s, bad, supported)
    assert out2[0] == s[0] and out2[1] == s[1] and not info2["router_applied"][:2].any()
    # A fold-specific offset leaves within-fold ranking intact but breaks the pooled per-condition guard.
    folds = np.repeat(np.arange(4), 50)
    yy = np.tile(np.r_[np.zeros(25, int), np.ones(25, int)], 4)
    base = 1.5 * (2 * yy - 1) + rng.standard_normal(200)
    cand = base + np.where(folds % 2 == 0, 3.0, -3.0)
    cond = np.full(200, "C08", dtype=object)
    guard = calibrate_v15.subgroup_guards(yy, base, cand, cond, np.where(yy == 1, "A09", ""), folds)
    cell = guard["groups"]["condition:C08"]
    assert cell["min_dcf_within_fold_pass"] and not cell["min_dcf_pooled_pass"]
    assert "condition:C08:min_dcf_pooled" in guard["breaches"] and not guard["all_pass"]
    print("PASS router falls back on low confidence/unsupported/NaN features; pooled per-condition minDCF guard is binding")


class _raises_ctx:
    def __init__(self, exc_type):
        self.exc_type = exc_type

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type is None:
            raise AssertionError(f"Expected {self.exc_type.__name__}")
        return issubclass(exc_type, self.exc_type)


def test_calibrate(root, ckpts, digests):
    meta = _dev_fixture(root, digests)
    n_cal_rows = int((meta["part"] != "ckpt").sum()) * len(CONDITION_OFFSET)
    n_ckpt_rows = int((meta["part"] == "ckpt").sum()) * len(CONDITION_OFFSET)

    out = root / "cal_router"
    report = calibrate_v15.main(_calibrate_args(root, ckpts, digests, out))
    assert report["partitions_used"] == list(calibrate_v15.CAL_PARTITIONS)
    assert report["n_cal_rows"] == n_cal_rows and all(v == n_ckpt_rows for v in report["ckpt_rows_ignored"].values())
    oof = pd.read_parquet(out / "oof_scores.parquet")
    assert len(oof) == n_cal_rows and set(oof["dev_partition"]) == set(calibrate_v15.CAL_PARTITIONS)
    assert not set(oof["speaker_id"]) & set(meta.loc[meta["part"] == "ckpt", "speaker_id"])
    hyp = report["hypotheses"]
    assert {"H1", "H2", "H3", "H4"} <= set(hyp) and hyp["H3"]["status"] == "accepted", hyp["H3"]["status"]
    assert hyp["H3"]["pooled"]["act_dcf"] < hyp["H2"]["pooled"]["act_dcf"]
    assert hyp["H3"]["pooled"]["cllr"] < hyp["H2"]["pooled"]["cllr"] and hyp["H3"]["guards_vs_H2"]["all_pass"]
    assert all(f"{m}_pass" in hyp["H3"]["guards_vs_H2"]["groups"]["condition:C04"] for m in calibrate_v15.GUARD_METRICS)
    assert hyp["H2"]["pooled"]["min_dcf"] <= hyp["H1"]["pooled"]["min_dcf"]
    assert "vs_H2" in hyp["H4"] and report["winner"] == "H3"
    q = pd.read_parquet(out / "quality_features_cal.parquet")
    assert len(q) == n_cal_rows and q["quality_supported"].all()

    calibrator = _read_json(out / "stage5_v15_calibrator_frozen.json")
    lock = _read_json(out / "candidate_lock.json")
    cal_sha = train.sha256_file(out / "stage5_v15_calibrator_frozen.json")
    assert calibrator["schema_version"] == calibrate_v15.SCHEMA_VERSION and calibrator["hypothesis"] == "H3"
    assert calibrator["model_names"] == sorted((V14_AASIST, V14_WAVLM, CAND)) == calibrator["feature_names"]
    assert all(w >= 0 for w in calibrator["weights"]) and calibrator["router"]["confidence_threshold"] in (0.6, 0.8, 0.9)
    assert calibrator["mil_alpha"] == {name: ALPHA[name] for name in calibrator["model_names"]}
    assert lock["calibrator"]["sha256"] == cal_sha == report["calibrator_sha256"]
    assert lock["router"]["enabled"] and lock["hypothesis"] == "H3" and lock["deploy_variant"] == "default_trio_fp16"
    assert {n: m["sha256"] for n, m in lock["members"].items()} == {n: digests[n] for n in calibrator["model_names"]}
    assert lock["dev_split_sha256"] == train.sha256_file(root / "dev_split.json")
    # The top level stays score-only, so the V15 deploy/dev loaders accept the artifact unchanged.
    deploy_bench._load_fusion(out / "stage5_v15_calibrator_frozen.json", cal_sha)
    eval_dev._load_calibrator(out / "stage5_v15_calibrator_frozen.json", cal_sha, {n: None for n in ARCHS})
    _check_complete(out)

    out_h2 = root / "cal_global"
    report_h2 = calibrate_v15.main(_calibrate_args(root, ckpts, digests, out_h2, "--disable-router"))
    cal_h2 = _read_json(out_h2 / "stage5_v15_calibrator_frozen.json")
    assert report_h2["winner"] == "H2" and report_h2["hypotheses"]["H3"]["status"] == "disabled"
    assert cal_h2["router"] is None and _read_json(out_h2 / "candidate_lock.json")["router"] is None
    np.testing.assert_allclose(report_h2["hypotheses"]["H2"]["pooled"]["act_dcf"], hyp["H2"]["pooled"]["act_dcf"])
    _check_complete(out_h2)

    # Leakage and lock guards.
    args = _calibrate_args(root, ckpts, digests, root / "bad_sha", "--disable-router")
    args[3] = "0" * 64
    _raises(ValueError, lambda: calibrate_v15.main(args), contains="SHA-256")
    split = _read_json(root / "dev_split.json")
    split["dev_cal_folds"]["1"]["speaker_ids"].append(split["dev_cal_folds"]["0"]["speaker_ids"][0])
    bad_split = root / "dev_split_overlap.json"
    bad_split.write_text(json.dumps(split))
    args = _calibrate_args(root, ckpts, digests, root / "bad_overlap", "--disable-router")
    args[1], args[3] = str(bad_split), train.sha256_file(bad_split)
    _raises(ValueError, lambda: calibrate_v15.main(args), contains="share speakers")
    tampered = root / "tampered.pt"
    shutil.copy(ckpts[CAND], tampered)
    with tampered.open("ab") as stream:
        stream.write(b"\0")
    args = _calibrate_args(root, ckpts, digests, root / "bad_ckpt", "--disable-router")
    args[args.index(f"{CAND}={ckpts[CAND]}:{digests[CAND]}")] = f"{CAND}={tampered}:{digests[CAND]}"
    _raises(RuntimeError, lambda: calibrate_v15.main(args), contains="SHA-256")
    stray = pd.read_parquet(root / "v15_scores" / "scores" / f"{CAND}_utt.parquet")
    stray.loc[0, "utt_id"] = "D_OUTSIDE_SPLIT"
    stray_path = root / "stray" / f"{CAND}_utt.parquet"
    stray_path.parent.mkdir()
    stray.to_parquet(stray_path, index=False)
    args = _calibrate_args(root, ckpts, digests, root / "bad_rows", "--disable-router")
    args[args.index("--v15-candidate") + 1] = f"{CAND}={stray_path}"
    _raises(ValueError, lambda: calibrate_v15.main(args), contains="outside the frozen dev split")
    print(f"PASS calibrate_v15 fits only cal_0..cal_4 ({n_cal_rows} rows, {n_ckpt_rows} ckpt rows ignored), "
          f"H3 accepted (OOF actDCF {hyp['H2']['pooled']['act_dcf']:.4f} -> {hyp['H3']['pooled']['act_dcf']:.4f}), "
          "H2 under --disable-router, and split/SHA guards fail closed")
    return out, out_h2


# ---------------------------------------------------------------------------------------------- Step 6 scorer
EVAL_ATTACKS = tuple(f"A{i:02d}" for i in range(17, 33))
EVAL_CODECS = ("", "C01", "C04", "C08", "C11")


def _eval_rows(prefix, n_speakers, rng, audio_dir, ext=".flac"):
    audio_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for s in range(n_speakers):
        for label in (0, 1):
            uid = f"{prefix}_{s:03d}_{label}"
            seconds = 5.0 if (s + label) % 3 == 0 else 2.5  # some utterances span two Stage 5 windows
            sf.write(audio_dir / f"{uid}{ext}", _speech(rng, seconds).astype(np.float32), SR)
            rows.append({"utt_id": uid, "speaker_id": f"{prefix}_SPK{s:03d}", "label": label,
                         "attack_id": EVAL_ATTACKS[s % len(EVAL_ATTACKS)] if label else "",
                         "codec_id": EVAL_CODECS[(s + label) % len(EVAL_CODECS)], "file": f"{uid}{ext}"})
    return pd.DataFrame(rows)


def _step6_fixture(root):
    rng = np.random.default_rng(2026)
    panels = {}
    # 18k layout: manifests/eval_manifest.csv with audio/<utt>.flac paths next to manifests/.
    e18 = _eval_rows("E18", 8, rng, root / "eval18k" / "audio")
    (root / "eval18k" / "manifests").mkdir()
    manifest = e18.assign(path="audio/" + e18["file"], partition="eval").drop(columns="file")
    manifest.to_csv(root / "eval18k" / "manifests" / "eval_manifest.csv", index=False)
    reference = manifest[["utt_id", "speaker_id", "label", "attack_id", "codec_id"]].assign(
        ensemble_llr=rng.standard_normal(len(manifest)))
    reference.to_parquet(root / "eval18k" / "stage5_eval_utt_scores.parquet", index=False)
    panels["eval_18k"] = root / "eval18k" / "manifests" / "eval_manifest.csv"
    # F1: exact F1_v15_confirm.csv columns, audio discovered under --input-root.
    f1 = _eval_rows("F1", 8, rng, root / "f1_input" / "asvspoof5-eval" / "flac_E_eval")
    pd.DataFrame({
        "utt": f1["utt_id"], "spk": f1["speaker_id"], "gender": "F", "codec": f1["codec_id"].replace("", "-"),
        "codec_q": 0, "seed": "-", "attack_tag": np.where(f1["label"] == 1, "AC1", "-"),
        "attack": np.where(f1["label"] == 1, f1["attack_id"], "bonafide"),
        "key": np.where(f1["label"] == 1, "spoof", "bonafide"),
    }).to_csv(root / "F1_v15_confirm.csv", index=False)
    panels["f1"] = root / "F1_v15_confirm.csv"
    # In-the-Wild: the frozen manifest header (utterance_id,speaker,speaker_key,label) with .wav audio.
    itw = _eval_rows("ITW", 6, rng, root / "itw_audio", ext=".wav")
    pd.DataFrame({"utterance_id": itw["utt_id"], "speaker": itw["speaker_id"].str.replace("_", " "),
                  "speaker_key": itw["speaker_id"], "label": itw["label"]}).to_csv(
        root / "external_itw_frozen_manifest.csv", index=False)
    panels["external_itw"] = root / "external_itw_frozen_manifest.csv"
    return panels


def _confirm_args(root, panels, panel, out, lock_dir, *extra, lock=True):
    cal = lock_dir / "stage5_v15_calibrator_frozen.json"
    args = ["--panel", panel, "--manifest", str(panels[panel]), "--expected-calibrator-sha256", train.sha256_file(cal),
            "--device", "cpu", "--num-workers", "0", "--eval-batch-size", "4", "--out-dir", str(out),
            "--input-root", str(root / "f1_input")]
    if lock:
        args += ["--candidate-lock", str(lock_dir / "candidate_lock.json")]
    if panel != "eval_18k":
        args += ["--expected-manifest-sha256", train.sha256_file(panels[panel])]
    if panel == "eval_18k":
        args += ["--reference-scores", str(root / "eval18k" / "stage5_eval_utt_scores.parquet")]
    if panel == "external_itw":
        args += ["--audio-dir", str(root / "itw_audio"), "--min-speakers-per-class", "3"]
    return args + list(extra)


def _check_confirm_output(out, panel, calibrator, *, router):
    from src.v15 import eval_confirm

    utt = pd.read_parquet(out / f"{panel}_utt_scores.parquet")
    win = pd.read_parquet(out / f"{panel}_win_scores.parquet")
    report = _read_json(out / "confirm_eval_report.json")
    names = calibrator["model_names"]
    stage5 = ["row", "utt_id", "speaker_id", "label", "attack_id", "codec_id", "ensemble_llr"]
    assert set(stage5 + [f"{n}__{k}" for n in names for k in ("logit", "mil_logit", "blended")]) <= set(utt.columns)
    assert np.isfinite(utt["ensemble_llr"]).all() and np.isfinite(win["window_llr"]).all()
    assert report["nonfinite_count"] == 0 and report["io_error_count"] == 0 and report["router_enabled"] == router
    assert (win.groupby("row")["win"].max() >= 1).any(), "multi-window utterances must be scored"
    overrides = report["frozen_default_overrides"]
    assert overrides["min_speakers_per_class_relaxed"] == (panel == "external_itw")
    assert (overrides["expected_manifest_sha256"] is not None) == (panel in ("f1", "external_itw"))
    blended ={n: utt[f"{n}__blended"].to_numpy() for n in names}
    quality = None
    if router:
        quality = utt[[f"q_{f}" for f in (*eval_confirm.QUALITY_FEATURES, "quality_supported")]].rename(
            columns=lambda c: c[2:])
        assert {"router_applied", "router_confidence", "router_group", "global_llr"} <= set(utt.columns)
    expected = calibrate_v15.apply_v15_calibrator(calibrator, blended, quality)[0]
    np.testing.assert_allclose(utt["ensemble_llr"], expected, atol=1e-9)
    for n in names:
        np.testing.assert_allclose(utt[f"{n}__blended"], (1 - ALPHA[n]) * utt[f"{n}__logit"] + ALPHA[n] * utt[f"{n}__mil_logit"], atol=1e-12)
    first = win.loc[win["win"] == 0].set_index("row")["window_llr"]
    np.testing.assert_allclose(utt["first_window_llr"], first.loc[utt["row"]].to_numpy(), atol=1e-12)
    _check_complete(out)
    return utt, report


def test_eval_confirm(root, step5_router, step5_global, ckpts, digests):
    from src.v15 import eval_confirm

    root.mkdir()
    panels = _step6_fixture(root)
    cal = _read_json(step5_router / "stage5_v15_calibrator_frozen.json")
    with _tiny_patch():
        out18 = root / "out_18k"
        report = eval_confirm.main(_confirm_args(root, panels, "eval_18k", out18, step5_router))
        utt18, _ = _check_confirm_output(out18, "eval_18k", cal, router=True)
        assert utt18["router_applied"].any(), "router-enabled scoring must apply the router to some rows"
        assert (utt18.loc[utt18["router_applied"], "ensemble_llr"] != utt18.loc[utt18["router_applied"], "global_llr"]).all()
        assert report["pre_scoring_checks"]["stage5_alignment"]["n_matched"] == len(utt18)
        assert report["pre_scoring_checks"]["leakage"]["v8_dev"]["reference_ids"] > 0
        assert report["members"][CAND]["sha256"] == digests[CAND] and report["deploy_variant"] == "default_trio_fp16"

        out_shared = root / "out_18k_shared"
        shared = eval_confirm.main(_confirm_args(root, panels, "eval_18k", out_shared, step5_router,
                                                 "--deploy-variant", "shared_xlsr_trio_fp16"))
        utt_shared, _ = _check_confirm_output(out_shared, "eval_18k", cal, router=True)
        assert shared["deploy_variant_override"] and shared["shared_xlsr_base_sha256"]
        for column in [c for c in utt18.columns if c.endswith(("__logit", "__mil_logit"))] + ["ensemble_llr"]:
            np.testing.assert_allclose(utt_shared[column], utt18[column], atol=1e-4, rtol=0)

        out_f1 = root / "out_f1"
        eval_confirm.main(_confirm_args(root, panels, "f1", out_f1, step5_router))
        utt_f1, _ = _check_confirm_output(out_f1, "f1", cal, router=True)
        assert set(utt_f1["codec_id"]) == set(EVAL_CODECS) and set(utt_f1.loc[utt_f1["label"] == 0, "attack_id"]) == {""}

        # Packed .tar.bin audio-index mode matches file-path mode with router ON.
        f1_bin = root / "f1_packed"
        f1_bin.mkdir()
        writer = TarShardWriter(f1_bin, "f1", base_dir=f1_bin)
        idx_rows = []
        for path in sorted((root / "f1_input" / "asvspoof5-eval" / "flac_E_eval").glob("*.flac")):
            raw_bytes = path.read_bytes()
            info = sf.info(path)
            shard_rel, offset, length = writer.add_bytes(path.name, raw_bytes)
            idx_rows.append({
                "utt_id": path.stem, "shard_path": shard_rel, "byte_offset": offset, "byte_length": length,
                "num_frames": info.frames, "sample_rate": info.samplerate, "audio_sha256": train.sha256_file(path),
            })
        writer.close()
        bin_hashes = {}
        for tar_path in sorted(f1_bin.glob("*.tar")):
            renamed = tar_path.with_suffix(".tar.bin")
            tar_path.rename(renamed)
            bin_hashes[renamed.name] = train.sha256_file(renamed)
        (f1_bin / "complete.json").write_text(json.dumps({"hashes": bin_hashes}))
        pd.DataFrame(idx_rows).to_parquet(f1_bin / "audio_index.parquet", index=False)
        out_f1_idx = root / "out_f1_idx"
        rep_idx = eval_confirm.main(_confirm_args(root, panels, "f1", out_f1_idx, step5_router,
                                                  "--audio-index", str(f1_bin / "audio_index.parquet")))
        utt_f1_idx, _ = _check_confirm_output(out_f1_idx, "f1", cal, router=True)
        assert rep_idx["frozen_default_overrides"]["audio_index"] == str(f1_bin / "audio_index.parquet")
        for col in [c for c in utt_f1.columns if c.endswith(("__logit", "__mil_logit"))] + ["ensemble_llr", "first_window_llr"]:
            np.testing.assert_allclose(utt_f1_idx[col], utt_f1[col], atol=1e-6, rtol=0)
        assert utt_f1_idx["router_applied"].equals(utt_f1["router_applied"])

        out_itw = root / "out_itw_v15"
        eval_confirm.main(_confirm_args(root, panels, "external_itw", out_itw, step5_router))
        utt_itw, _ = _check_confirm_output(out_itw, "external_itw", cal, router=True)
        assert set(utt_itw.loc[utt_itw["label"] == 1, "attack_id"]) == {eval_confirm.ITW_SPOOF_ATTACK}

        # V14-style baseline: frozen calibrator over the frozen digests, no candidate lock.
        v14_cal = root / "v14_calibrator.json"
        names = sorted(calibrate_v15.V14_TRIO)
        v14_cal.write_text(json.dumps({
            "model_names": names, "feature_names": names, "means": [0.0] * 3, "stds": [1.0] * 3,
            "weights": [0.5, 0.4, 0.3], "bias": 0.0, "method": "bosaris_ridge_recalib:lam=5e-4",
            "score_direction": "higher_is_spoof", "optimal_threshold": DCF_LLR_THRESHOLD,
            "mil_alpha": {n: ALPHA[n] for n in names},
        }))
        out_v14 = root / "out_itw_v14"
        base_args = ["--panel", "external_itw", "--manifest", str(panels["external_itw"]),
                     "--expected-manifest-sha256", train.sha256_file(panels["external_itw"]),
                     "--calibrator-path", str(v14_cal), "--expected-calibrator-sha256", train.sha256_file(v14_cal),
                     *[a for n in names for a in ("--checkpoint", f"{n}={ckpts[n]}")],
                     "--audio-dir", str(root / "itw_audio"), "--min-speakers-per-class", "3", "--device", "cpu",
                     "--num-workers", "0", "--eval-batch-size", "4", "--input-root", str(root / "f1_input")]
        eval_confirm.main([*base_args, "--out-dir", str(out_v14)])
        _check_confirm_output(out_v14, "external_itw", json.loads(v14_cal.read_text()), router=False)

        # Global (H2) lock path scores without quality features.
        out_h2 = root / "out_itw_h2"
        eval_confirm.main(_confirm_args(root, panels, "external_itw", out_h2, step5_global))
        _check_confirm_output(out_h2, "external_itw", _read_json(step5_global / "stage5_v15_calibrator_frozen.json"), router=False)

    # Fail-closed guards; none of these reaches model construction.
    def fails(exc, contains, *argv, panel="eval_18k", name):
        args = _confirm_args(root, panels, panel, root / f"neg_{name}", step5_router, *argv)
        _raises(exc, lambda: eval_confirm.main(args), contains=contains)

    with patch.object(eval_confirm, "_build", side_effect=AssertionError("model built before a guard fired")):
        bad_cal = _confirm_args(root, panels, "eval_18k", root / "neg_cal", step5_router)
        bad_cal[bad_cal.index("--expected-calibrator-sha256") + 1] = "f" * 64
        _raises(RuntimeError, lambda: eval_confirm.main(bad_cal), contains="Calibrator SHA-256")
        tampered = root / "tampered.pt"
        shutil.copy(ckpts[CAND], tampered)
        with tampered.open("ab") as stream:
            stream.write(b"\0")
        fails(RuntimeError, "locked digest", "--checkpoint", f"{CAND}={tampered}", name="ckpt")
        fails(ValueError, "conflicts", "--deploy-variant", "duo_fp16", name="variant")
        leak = pd.read_csv(panels["eval_18k"], dtype=str, keep_default_na=False)
        leak.loc[0, "utt_id"] = sorted(Path(V8_DEV_IDS_PATH).read_text().split())[0]
        leak_path = root / "eval18k" / "manifests" / "leak_manifest.csv"
        leak.to_csv(leak_path, index=False)
        panels_leak = {**panels, "eval_18k": leak_path}
        _raises(ValueError, lambda: eval_confirm.main(_confirm_args(root, panels_leak, "eval_18k", root / "neg_leak", step5_router)),
                contains="Leakage")
        dup = leak.copy()
        dup.loc[0, "utt_id"] = dup.loc[1, "utt_id"]
        dup.to_csv(leak_path, index=False)
        _raises(ValueError, lambda: eval_confirm.main(_confirm_args(root, panels_leak, "eval_18k", root / "neg_dup", step5_router)),
                contains="Duplicate")
        f1_bad = pd.read_csv(panels["f1"], dtype=str, keep_default_na=False)
        f1_bad.loc[f1_bad["key"] == "spoof", "attack"] = "A09"
        f1_bad_path = root / "F1_bad.csv"
        f1_bad.to_csv(f1_bad_path, index=False)
        _raises(ValueError, lambda: eval_confirm.main(_confirm_args(root, {**panels, "f1": f1_bad_path}, "f1",
                                                                    root / "neg_f1_attack", step5_router)), contains="A17-A32")
        frozen_f1 = _confirm_args(root, panels, "f1", root / "neg_f1_sha", step5_router)
        cut = frozen_f1.index("--expected-manifest-sha256")
        del frozen_f1[cut:cut + 2]
        _raises(RuntimeError, lambda: eval_confirm.main(frozen_f1), contains="manifest SHA-256")
        no_ref = _confirm_args(root, panels, "eval_18k", root / "neg_ref", step5_router)
        cut = no_ref.index("--reference-scores")
        del no_ref[cut:cut + 2]
        _raises(ValueError, lambda: eval_confirm.main(no_ref), contains="reference-scores")
        itw_floor = _confirm_args(root, panels, "external_itw", root / "neg_itw", step5_router)
        itw_floor[itw_floor.index("--min-speakers-per-class") + 1] = "30"
        _raises(ValueError, lambda: eval_confirm.main(itw_floor), contains="speakers with both classes")
        short_idx = pd.read_parquet(f1_bin / "audio_index.parquet").iloc[1:].copy()
        short_idx_path = root / "f1_short_index.parquet"
        short_idx.to_parquet(short_idx_path, index=False)
        fails(ValueError, "differs from manifest", "--audio-index", str(short_idx_path), panel="f1", name="idx_missing")
        bin_file = next(iter(f1_bin.glob("*.tar.bin")))
        orig_byte = bin_file.read_bytes()
        bin_file.write_bytes(bytes([orig_byte[0] ^ 0xFF]) + orig_byte[1:])
        try:
            fails(RuntimeError, "SHA-256 mismatch", "--audio-index", str(f1_bin / "audio_index.parquet"), panel="f1", name="idx_sha")
        finally:
            bin_file.write_bytes(orig_byte)
    print("PASS eval_confirm scores eval_18k/F1/ITW with the frozen lock (router on), shared-XLSR parity, a V14 "
          "baseline without a lock, and rejects SHA, variant, leakage, duplicate, attack and support violations pre-inference")
    return {"itw_v15": out_itw, "itw_v14": out_v14, "eval_18k": out18}



# ---------------------------------------------------------------------------------------------- Step 6 comparator
def _panel_scores(n_speakers=60, seed=5):
    """Stage 5 schema with every required family and codec cell populated by every speaker."""
    rng = np.random.default_rng(seed)
    codecs = ("",) + tuple(f"C{i:02d}" for i in range(1, 12))
    rows = []
    for s in range(n_speakers):
        for c, codec in enumerate(codecs):
            for label in (0, 1):
                rows.append({"utt_id": f"E_{s:03d}_{c:02d}_{label}", "speaker_id": f"E_SPK{s:03d}", "label": label,
                             "attack_id": EVAL_ATTACKS[(s * 12 + c) % 16] if label else "", "codec_id": codec})
    frame = pd.DataFrame(rows)
    y = frame["label"].to_numpy()
    noise = rng.standard_normal(len(frame))
    base = frame.assign(ensemble_llr=1.4 * (2 * y - 1) + 1.2 * noise - 1.0)
    better = frame.assign(ensemble_llr=1.9 * (2 * y - 1) + 1.2 * noise - 1.0)
    regress = better.copy()
    c05 = (regress["codec_id"] == "C05").to_numpy()
    regress.loc[c05, "ensemble_llr"] = (0.3 * (2 * y - 1) + 1.2 * noise - 1.0)[c05]
    return base, better, regress


def _stage5_report(path, baseline):
    y, s = baseline["label"].to_numpy(), baseline["ensemble_llr"].to_numpy()
    metrics = evaluate_condition_metrics(y, s, baseline["attack_id"].to_numpy(), EVAL_FAMILIES)
    path.write_text(json.dumps({
        "stage": "v14-stage5-frozen-eval", "n_utterances": int(len(baseline)),
        "calibrator_sha256": v15_config.V14_CALIBRATOR_SHA256, "calibrator": {"optimal_threshold": DCF_LLR_THRESHOLD},
        "v14_ensemble": {k: metrics[k] for k in ("eer", "min_dcf", "act_dcf_llr", "cllr")},
    }))


def test_compare_confirm(root, step5_router, step5_global, confirm_outs):
    from src.v15 import compare_confirm

    root.mkdir()
    base, better, regress = _panel_scores()
    for name, frame in (("baseline", base), ("better", better), ("regress", regress)):
        (root / name).mkdir()
        frame.to_parquet(root / name / "scores.parquet", index=False)
    _stage5_report(root / "stage5_eval_report.json", base)
    cal = step5_router / "stage5_v15_calibrator_frozen.json"

    def run(candidate, panel, out, *extra, baseline=root / "baseline" / "scores.parquet"):
        return compare_confirm.main(["--panel", panel, "--baseline-parquet", str(baseline), "--candidate-parquet",
                                     str(candidate), "--calibrator-path", str(cal), "--out-json", str(out), *extra])

    win = run(root / "better" / "scores.parquet", "eval_18k", root / "pass_18k.json",
              "--v14-stage5-report", str(root / "stage5_eval_report.json"))
    saved = _read_json(root / "pass_18k.json")
    assert win["verdict"] == saved["verdict"] == "PASS", win["fail_reasons"]
    assert win["primary"]["n_valid_boot"] >= 950 and win["primary"]["delta_ci95_high"] < 0
    assert win["stage5_replay"]["pass"] and win["eer_no_regression"]["pass"] and win["subgroups"]["all_point_pass"]
    assert set(win["subgroups"]["groups"]) == {f"family:{f}" for f in v15_config.REQUIRED_EVAL_FAMILIES} | {
        f"codec:{c}" for c in v15_config.REQUIRED_EVAL_CODECS}
    assert win["subgroups"]["n_joint_valid"] >= 950 and "A28" in win["per_attack_diagnostics"]
    for side in ("baseline", "candidate"):
        assert {"act_dcf_frozen_threshold", "cllr", "cllr_min", "fpr_at_1fnr", "classwise_costs"} <= set(win[side])
        assert win[side]["first_window"]["status"] == "unavailable"

    lose = run(root / "regress" / "scores.parquet", "eval_18k", root / "fail_18k.json",
               "--v14-stage5-report", str(root / "stage5_eval_report.json"))
    assert lose["verdict"] == "FAIL" and "codec:C05" in lose["subgroups"]["point_failures"], lose["fail_reasons"]
    assert lose["subgroups"]["groups"]["codec:C05"]["rel_ratio"] > 1.10

    # Same candidate on F1 (no Stage 5 replay), and an EER regression: the baseline beats the candidate.
    f1 = run(root / "better" / "scores.parquet", "f1", root / "pass_f1.json", "--n-boot", "200")
    assert f1["verdict"] == "PASS" and f1["min_valid_draws"] == 190 and "stage5_replay" not in f1
    flipped = run(root / "baseline" / "scores.parquet", "f1", root / "fail_f1.json", "--n-boot", "200",
                  baseline=root / "better" / "scores.parquet")
    assert flipped["verdict"] == "FAIL" and not flipped["eer_no_regression"]["pass"] and not flipped["primary"]["primary_pass"]

    # Stage 5 replay sanity rejects an archived report that the baseline parquet does not reproduce.
    tampered = _read_json(root / "stage5_eval_report.json")
    tampered["v14_ensemble"]["min_dcf"] += 1e-3
    (root / "tampered_report.json").write_text(json.dumps(tampered))
    assert not compare_confirm.stage5_replay(base, "ensemble_llr", root / "tampered_report.json")["pass"]

    # Exact 1:1 join is enforced before any bootstrap, and the failure is recorded.
    (root / "short").mkdir()
    better.iloc[1:].to_parquet(root / "short" / "scores.parquet", index=False)
    _raises(ValueError, lambda: run(root / "short" / "scores.parquet", "f1", root / "join.json"), contains="1:1")
    assert _read_json(root / "join.json")["verdict"] == "FAIL"
    relabeled = better.copy()
    relabeled.loc[0, "codec_id"] = "C02"
    (root / "relabeled").mkdir()
    relabeled.to_parquet(root / "relabeled" / "scores.parquet", index=False)
    _raises(ValueError, lambda: run(root / "relabeled" / "scores.parquet", "f1", root / "meta.json"), contains="codec_id")

    # End to end: Step 5 lock -> eval_confirm (V14 baseline and V15 candidate) -> compare_confirm on ITW.
    itw = run(confirm_outs["itw_v15"] / "external_itw_utt_scores.parquet", "external_itw", root / "itw.json",
              "--non-inferiority-margin", "0.05", baseline=confirm_outs["itw_v14"] / "external_itw_utt_scores.parquet")
    assert itw["verdict"] in ("PASS", "FAIL") and itw["primary"]["n_valid_boot"] >= 950
    assert itw["non_inferiority"]["margin"] == 0.05 and itw["external_limitations"] and "subgroups" not in itw
    assert itw["candidate"]["first_window"]["status"] == "ok" and itw["calibrator_hypothesis"] == "H3"
    _raises(ValueError, lambda: compare_confirm.main([
        "--panel", "external_itw", "--baseline-parquet", str(confirm_outs["itw_v14"] / "external_itw_utt_scores.parquet"),
        "--candidate-parquet", str(confirm_outs["itw_v15"] / "external_itw_utt_scores.parquet"),
        "--calibrator-path", str(step5_global / "stage5_v15_calibrator_frozen.json"), "--out-json", str(root / "wrongcal.json"),
    ]), contains="different calibrator")
    print(f"PASS compare_confirm: winning candidate PASS (delta minDCF CI high {win['primary']['delta_ci95_high']:.4f}, "
          f"{win['primary']['n_valid_boot']}/1000 draws), C05 regression FAIL (ratio "
          f"{lose['subgroups']['groups']['codec:C05']['rel_ratio']:.2f}), EER regression FAIL, join/replay/calibrator "
          f"guards, and the end-to-end ITW verdict {itw['verdict']}")



def main():
    torch.set_num_threads(2)
    SMOKE_ROOT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=SMOKE_ROOT, prefix="v15-step56-smoke-") as temporary:
        root = Path(temporary)
        for variable, directory in (("WANDB_CACHE_DIR", "wandb-cache"), ("WANDB_DATA_DIR", "wandb-data"),
                                    ("WANDB_CONFIG_DIR", "wandb-config")):
            os.environ[variable] = str(root / directory)
        ckpts, digests = _checkpoints(root / "ckpts")
        with _frozen_specs(digests):
            test_quality_features()
            test_router_unit()
            step5_router, step5_global = test_calibrate(root / "step5", ckpts, digests)
            outs = test_eval_confirm(root / "step6", step5_router, step5_global, ckpts, digests)
            test_compare_confirm(root / "compare", step5_router, step5_global, outs)
    print("V15 STEP 5-6 SMOKE PASSED")


if __name__ == "__main__":
    main()
