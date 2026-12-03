"""Run V15 Step 0 from frozen V14 scores and metadata on the local CPU."""
from __future__ import annotations

import hashlib
import io
import json
import math
import re
import struct
import unicodedata
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.model_selection import StratifiedGroupKFold

from src.v14.calibrate_ensemble import apply_calibrator
from src.v14.metrics import act_dcf, cllr, eer, min_dcf, per_codec, per_family

from .config import (
    BOOT_SEED, DCF_LLR_THRESHOLD, DEV_ATTACKS, EVAL_FAMILIES, EVAL_SUBGROUP_REL_MAX,
    IN_THE_WILD_DATASET_ID, IN_THE_WILD_REVISION, KAGGLE_CAPS_HOURS, KAGGLE_RESERVE_HOURS_PER_ACCOUNT,
    MIN_VALID_BOOT_DRAWS, N_BOOT_DRAWS, OPERATIONAL_MIL_ALPHA, PILOT_CLEAN_DELTA_MAX,
    PILOT_GATE_CODECS, PILOT_RIR_REL_MAX, REPO_ROOT, REQUIRED_EVAL_CODECS, REQUIRED_EVAL_FAMILIES,
    V14_CALIBRATOR_PATH, V14_CALIBRATOR_SHA256, V14_FROZEN_SPECS, V15_CKPT_CACHE_DIR,
    V15_EXPERIMENTS_DIR, V15_SCRATCH_ROOT, V8_DEV_IDS_PATH, load_id_set,
)
from .metrics_v15 import compute_blended_score, paired_min_dcf_bootstrap, simultaneous_subgroup_bounds
from .tracking import _write_atomic, _write_json, init_v15_wandb, write_run_record

EXP_ID = "v15-step0-prereg"
EXPERIMENTS = REPO_ROOT / "experiments"
STAGE5 = EXPERIMENTS / "v14-stage5-frozen-eval" / "production"
PROTOCOLS = REPO_ROOT / "audio_deepfake_datasets" / "ASVspoof_5" / "protocols"
PROTOCOL_COLUMNS = ("spk", "utt", "gender", "codec", "codec_q", "seed", "attack_tag", "attack", "key", "tmp")
FRESH_DIR = EXPERIMENTS / "v15-council" / "analysis" / "orchestrator"
FRESH_SHA256 = {
    "F1_v15_confirm": "9a3cef86810c61519be2679db5e5192c7e908ef96dcebcb9f83b17427ac8bbab",
    "F2_reserve": "55b5414720d3854d1be893caa0373d4dcd8f66a243e47e7f0a19094209739f32",
}
EVAL_ID = re.compile(r"E_\d{10}")
SEALED_NAME = re.compile(r"(?<![a-z0-9])f[12](?![a-z0-9])", re.IGNORECASE)
EXTERNAL_SPEAKER_FLOOR = 30
EXTERNAL_LIMIT = 8000


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _require(predicate, message):
    if not predicate:
        raise ValueError(message)


def _check_hash(path: Path, expected: str) -> str:
    actual = _sha256(path)
    _require(actual == expected, f"SHA-256 mismatch: {path} ({actual} != {expected})")
    return actual


def _assert_close(actual, expected, name):
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0, err_msg=name)


def replay_v14():
    score_path = STAGE5 / "stage5_eval_utt_scores.parquet"
    report_path = STAGE5 / "stage5_eval_report.json"
    report = _read_json(report_path)
    file_hash = _check_hash(V14_CALIBRATOR_PATH, V14_CALIBRATOR_SHA256)
    _require(file_hash == report["calibrator_sha256"], "Stage 5 report calibrator hash differs")
    calibrator = _read_json(V14_CALIBRATOR_PATH)
    freeze = _read_json(EXPERIMENTS / "v14-stage4-calibration" / "freeze_manifest.json")
    _require(freeze["members"] == V14_FROZEN_SPECS, "Frozen V14 member specifications differ")
    _require(freeze["calibrator_sha256"] == file_hash, "Stage 4 freeze references a different calibrator")
    _require(calibrator["score_direction"] == "higher_is_spoof", "Unexpected V14 score direction")
    for key in ("optimal_threshold", "clean_dev_eer_threshold", "clean_dev_min_dcf_threshold"):
        _require(math.isfinite(calibrator[key]), f"Missing finite V14 cutoff {key}")

    scores = pd.read_parquet(score_path)
    labels = scores["label"]
    _require(len(scores) == report["n_utterances"] == 18000, "Unexpected Stage 5 count")
    _require((labels == 0).sum() == report["n_bona_fide"] == 6000, "Unexpected Stage 5 bona fide count")
    _require((labels == 1).sum() == report["n_spoof"] == 12000, "Unexpected Stage 5 spoof count")
    names = calibrator["model_names"]
    _require(len(names) == len(V14_FROZEN_SPECS) and set(names) == set(V14_FROZEN_SPECS),
             "Unexpected frozen model set")
    logits, mil = {}, {}
    arch_by_name = {
        "v14-w2-xlsr-aasist": "sls_aasist",
        "v14-w2-wavlmlarge-mhfa": "mhfa_disp",
        "v14-w3-xlsr-nes2net-hard": "nes2net_x",
    }
    for name in names:
        logits[name] = scores[f"{name}__logit"].to_numpy(dtype=np.float64)
        mil[name] = scores[f"{name}__mil_logit"].to_numpy(dtype=np.float64)
        _require(np.isfinite(logits[name]).all() and np.isfinite(mil[name]).all(), f"Non-finite {name} readout")
        arch = arch_by_name[name]
        _require(OPERATIONAL_MIL_ALPHA[arch] == calibrator["mil_alpha"][name], f"MIL alpha mismatch for {name}")
        _assert_close(compute_blended_score(logits[name], mil[name], arch), scores[f"{name}__blended"], name)
    llr = apply_calibrator(calibrator, logits, model_mil_scores_dict=mil)
    _assert_close(llr, scores["ensemble_llr"], "Frozen V14 LLR")
    observed = {
        "eer": eer(labels, llr)[0], "min_dcf": min_dcf(labels, llr)[0],
        "act_dcf_llr": act_dcf(labels, llr), "cllr": cllr(labels, llr),
    }
    expected = report["v14_ensemble"]
    _assert_close(observed["eer"], 0.02041666666666664, "Pinned pooled EER")
    _assert_close(observed["min_dcf"], 0.05254999999999996, "Pinned pooled minDCF")
    for key, value in observed.items():
        _assert_close(value, expected[key], key)
    _require(set(scores.loc[labels.eq(1), "attack_id"]) == EVAL_FAMILIES.keys(),
             "Unexpected Stage 5 spoof attacks")
    groups = {
        "per_family": per_family(labels, llr, scores["attack_id"], EVAL_FAMILIES),
        "per_codec": per_codec(labels, llr, scores["codec_id"]),
    }
    for key, required in (("per_family", REQUIRED_EVAL_FAMILIES), ("per_codec", REQUIRED_EVAL_CODECS)):
        _require(groups[key].keys() == expected[key].keys() == set(required), f"Required {key} keys differ")
        for group, metrics in groups[key].items():
            for metric, value in metrics.items():
                _assert_close(value, expected[key][group][metric], f"{key}/{group}/{metric}")

    replay = scores.assign(replayed_llr=llr)
    paired = paired_min_dcf_bootstrap(scores, replay, "ensemble_llr", "replayed_llr")
    _require(paired["n_valid_boot"] == N_BOOT_DRAWS, "Unexpected discarded V14 identity draws")
    for key in ("point_delta_cand_minus_base", "delta_ci95_low", "delta_ci95_high"):
        _assert_close(paired[key], 0.0, f"V14 paired identity/{key}")

    # At a 1x margin the identity contrast is exactly zero in every group and draw.
    subgroup = simultaneous_subgroup_bounds(scores, replay, "ensemble_llr", "replayed_llr", rel_margin=1.0)
    _require(subgroup["n_joint_valid"] == N_BOOT_DRAWS and subgroup["all_point_pass"],
             "V14 subgroup identity lost draw support or failed a point gate")
    _assert_close(subgroup["q95_sup_offset"], 0, "V14 subgroup identity offset")
    for name, group in subgroup["groups"].items():
        _assert_close(group["D_obs"], 0, f"{name} subgroup identity point")
        _assert_close(group["sim_ub95"], 0, f"{name} subgroup identity bound")

    return {
        "command": ".venv/bin/python -m src.v15.preregister",
        "dataset": "<ACCOUNT_SLUG>/asvspoof5-v8-voice-deepfake-export",
        "source_manifest": "v8_kaggle_export/manifests/eval_manifest.csv",
        "source_manifest_sha256": _sha256(REPO_ROOT / "v8_kaggle_export/manifests/eval_manifest.csv"),
        "scores_path": str(score_path.relative_to(REPO_ROOT)), "scores_sha256": _sha256(score_path),
        "report_sha256": _sha256(report_path), "calibrator_sha256": file_hash, "atol": 1e-12,
        "n_bona_fide": 6000, "n_spoof": 12000, "n_utterances": len(scores),
        "n_speakers": scores["speaker_id"].nunique(), "cpu_replay_runs": 1, "archived_inference_runs": 1,
        "limiter": "Replays frozen scores on the held-out-informed 18k panel. Audio inference is outside Step 0.",
        "score_direction": calibrator["score_direction"], "bayes_llr_threshold": DCF_LLR_THRESHOLD,
        "calibrator_optimal_threshold": calibrator["optimal_threshold"],
        "metrics": observed, **groups, "paired_identity": paired, "subgroup_identity": subgroup,
    }


def _protocol(name, columns):
    return pd.read_csv(
        PROTOCOLS / f"ASVspoof5.{name}.tsv", sep=r"\s+", header=None, names=PROTOCOL_COLUMNS,
        usecols=columns, dtype=str, keep_default_na=False,
    )


def _nested_eval_ids(value):
    if isinstance(value, str):
        yield from EVAL_ID.findall(value)
    elif isinstance(value, bytes):
        yield from EVAL_ID.findall(value.decode("utf-8", errors="replace"))
    elif isinstance(value, dict):
        for key, item in value.items():
            yield from _nested_eval_ids(key)
            yield from _nested_eval_ids(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _nested_eval_ids(item)


def _prior_eval_ids():
    manifests = {}
    seen = set()
    for data_dir in ("v6_dataset", "v8_dataset", "v8_kaggle_export"):
        relative = f"{data_dir}/manifests/eval_manifest.csv"
        ids = set(EVAL_ID.findall((REPO_ROOT / relative).read_text(encoding="utf-8")))
        _require(bool(ids), f"No eval IDs in {relative}")
        seen.update(ids)
        manifests[relative] = len(ids)
    parquet_count, parquet_hits = 0, 0
    parquet_ids = set()
    for path in sorted(EXPERIMENTS.rglob("*.parquet")):
        if SEALED_NAME.search(path.relative_to(EXPERIMENTS).as_posix()):
            continue
        with pq.ParquetFile(path) as file:
            ids = set(_nested_eval_ids(file.metadata.metadata))
            columns = [
                field.name for field in file.schema_arrow
                if pa.types.is_nested(field.type) or pa.types.is_dictionary(field.type)
                or str(field.type) in {"string", "large_string", "binary", "large_binary"}
            ]
            for batch in file.iter_batches(columns=columns):
                for col in batch.columns:
                    for value in col.to_pylist():
                        ids.update(_nested_eval_ids(value))
            parquet_count += 1
            parquet_hits += bool(ids)
            parquet_ids.update(ids)
    seen.update(parquet_ids)
    return seen, {
        "manifests": manifests, "parquets_scanned": parquet_count,
        "parquets_with_eval_ids": parquet_hits, "unique_parquet_eval_ids": len(parquet_ids),
    }


def _codec_roots(frame):
    coded = frame["codec"].ne("-")
    roots = frame["seed"].where(coded, frame["utt"])
    _require(roots.str.fullmatch(EVAL_ID).all(), "Invalid eval codec seed root")
    return roots


def audit_fresh_slice_disjointness():
    seen, sources = _prior_eval_ids()
    protocol = _protocol("eval.track_1", ["utt", "codec", "seed"])
    _require(protocol["utt"].is_unique, "Duplicate IDs in the official eval protocol")
    root_of = _codec_roots(protocol).set_axis(protocol["utt"])
    _require(seen <= set(root_of.index), "Some archived eval IDs lack an official codec seed root")
    seen_roots = seen | set(root_of.loc[sorted(seen)])
    audited, slices = {}, {}
    for name, expected in FRESH_SHA256.items():
        path = FRESH_DIR / f"{name}.csv"
        digest = _check_hash(path, expected)
        # Sealed inputs are metadata-only here: use only the identifiers and codec seed keys.
        frame = pd.read_csv(path, usecols=["utt", "codec", "seed"], dtype=str, keep_default_na=False)
        _require(len(frame) == 24000 and frame["utt"].is_unique, f"Invalid sealed utterance set: {name}")
        roots = _codec_roots(frame)
        _require(roots.is_unique, f"Duplicate codec seed roots in {name}")
        _require(np.array_equal(roots, root_of.loc[frame["utt"]]), f"Official seed keys differ in {name}")
        ids, roots = set(frame["utt"]), set(roots)
        overlap, root_overlap = len(ids & seen), len(roots & seen_roots)
        _require(overlap == root_overlap == 0, f"{name}: {overlap} prior utterances and {root_overlap} roots overlap")
        audited[name] = {
            "sha256": digest, "n_utterances": len(ids), "n_roots": len(roots),
            "prior_utterance_overlap": overlap, "prior_codec_root_overlap": root_overlap,
        }
        slices[name] = ids, roots
    (ids_1, roots_1), (ids_2, roots_2) = slices.values()
    _require(not ids_1 & ids_2 and not roots_1 & roots_2, "F1 and F2 overlap")
    return {
        **sources, "seen_utterances": len(seen), "seen_roots": len(seen_roots),
        "f1_f2_utterance_overlap": 0, "f1_f2_codec_root_overlap": 0, "slices": audited,
    }


def _split_hash(text):
    return hashlib.sha256(text.encode()).hexdigest()


def create_dev_split():
    dev_ids = load_id_set(V8_DEV_IDS_PATH)
    dev = _protocol("dev.track_1", ["spk", "utt", "attack", "key"])
    dev = dev[dev["utt"].isin(dev_ids)].sort_values("utt").reset_index(drop=True)
    _require(len(dev_ids) == len(dev) == 10000 and dev["utt"].is_unique, "Unexpected V8 dev set")
    _require(set(dev["key"]) == {"bonafide", "spoof"}, "Unexpected dev class labels")
    strata = ("bonafide", *DEV_ATTACKS)
    dev["stratum"] = dev["attack"].where(dev["key"].eq("spoof"), "bonafide")
    _require(dev["stratum"].isin(strata).all(), "Invalid dev attack")
    speakers = sorted(set(dev["spk"]), key=lambda spk: (_split_hash(f"v15_dev_split:{spk}"), spk))
    checkpoint = set(speakers[:round(len(speakers) / 4)])
    train = set(_protocol("train", ["spk"])["spk"])
    eval_ = set(_protocol("eval.track_1", ["spk"])["spk"])
    _require(not train & eval_ and not set(speakers) & (train | eval_), "ASVspoof 5 split speaker overlap")
    ckpt_rows = dev[dev["spk"].isin(checkpoint)].copy()
    cal = dev[~dev["spk"].isin(checkpoint)].reset_index(drop=True)
    _require(set(ckpt_rows["stratum"]) == set(strata) and len(ckpt_rows) >= 2400,
             "The hashed checkpoint speakers cannot supply the 2,400-row panel")

    # Allocate the panel proportionally to the available checkpoint rows in each stratum.
    targets = ckpt_rows["stratum"].value_counts().reindex(strata) * (2400 / len(ckpt_rows))
    quotas = targets.astype(int)
    for name in (targets - quotas).sort_values(ascending=False, kind="stable").index[:2400 - quotas.sum()]:
        quotas[name] += 1
    ckpt_rows["hash"] = ckpt_rows["utt"].map(lambda utt: _split_hash(f"v15_dev_panel:{BOOT_SEED}:{utt}"))
    panel = pd.concat([
        rows.sort_values(["hash", "utt"]).head(quotas[name]) for name, rows in ckpt_rows.groupby("stratum")
    ]).sort_values("utt")

    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=BOOT_SEED)
    folds, assigned = {}, set(checkpoint)
    for fold_no, (_, indices) in enumerate(splitter.split(cal, cal["stratum"], groups=cal["spk"])):
        fold = cal.iloc[indices]
        fold_speakers = set(fold["spk"])
        _require(not (fold_speakers & assigned), f"Speaker overlap in dev fold {fold_no}")
        _require(set(fold["stratum"]) == set(strata), f"Dev fold {fold_no} lacks BF or A09–A16 support")
        assigned.update(fold_speakers)
        folds[str(fold_no)] = {
            "speaker_ids": sorted(fold_speakers), "utterance_ids": sorted(fold["utt"]),
            "stratum_counts": fold["stratum"].value_counts().to_dict(),
        }
    _require(assigned == set(speakers) and len(panel) == 2400, "Incomplete dev split or panel")
    return {
        "seed": BOOT_SEED, "n_dev_speakers": len(speakers), "n_dev_utterances": len(dev),
        "n_train_speakers": len(train), "n_eval_speakers": len(eval_),
        "v8_dev_ids_sha256": _sha256(V8_DEV_IDS_PATH),
        "dev_protocol_sha256": _sha256(PROTOCOLS / "ASVspoof5.dev.track_1.tsv"),
        "dev_ckpt_panel_speakers": sorted(checkpoint),
        "dev_ckpt_partition_utterance_ids": sorted(ckpt_rows["utt"]),
        "dev_2400_panel": dict(zip(panel["utt"], panel["spk"])),
        "dev_2400_stratum_counts": panel["stratum"].value_counts().to_dict(),
        "dev_cal_folds": folds,
    }


def _base_parameter_counts():
    """Build the two public backbone architectures on the meta device (configuration only)."""
    import torch
    from transformers import Wav2Vec2Config, Wav2Vec2Model, WavLMConfig, WavLMModel

    # Parameter-bearing dimensions from the published XLS-R-300M and WavLM-Large configurations.
    common = {
        "hidden_size": 1024, "intermediate_size": 4096, "num_hidden_layers": 24,
        "num_attention_heads": 16, "feat_extract_norm": "layer", "mask_time_prob": 0.075,
        "do_stable_layer_norm": True, "conv_dim": [512] * 7, "conv_kernel": [10, 3, 3, 3, 3, 2, 2],
        "conv_stride": [5, 2, 2, 2, 2, 2, 2], "num_conv_pos_embedding_groups": 16,
        "num_conv_pos_embeddings": 128,
    }
    with torch.device("meta"):
        models = {
            "facebook/wav2vec2-xls-r-300m": Wav2Vec2Model(Wav2Vec2Config(**common, conv_bias=True)),
            "microsoft/wavlm-large": WavLMModel(WavLMConfig(
                **common, conv_bias=False, num_buckets=320, max_bucket_distance=800,
            )),
        }
    return {name: sum(p.numel() for p in model.parameters()) for name, model in models.items()}


def _weight_bytes(params):
    return {
        precision: {"bytes": size * params, "gb_dec": size * params / 1e9, "gib": size * params / 1024**3}
        for precision, size in (("fp32", 4), ("fp16", 2))
    }


def inspect_frozen_checkpoints():
    import torch

    counts = _base_parameter_counts()
    members = {}
    for name, spec in V14_FROZEN_SPECS.items():
        path = V15_CKPT_CACHE_DIR / name / "best_model.pt"
        if not path.is_file():
            members[name] = {"status": "missing", "path": str(path), "expected_sha256": spec["ckpt_sha256"]}
            continue
        digest = _check_hash(path, spec["ckpt_sha256"])
        # The pinned checkpoint includes NumPy scalars in its dev metadata.
        safe_types = [
            (np.core.multiarray.scalar, "numpy._core.multiarray.scalar"), np.dtype,
            np.dtypes.Float64DType, np.dtypes.StrDType, np.dtypes.Int64DType,
        ]
        with torch.serialization.safe_globals(safe_types):
            saved = torch.load(path, map_location="meta", weights_only=True)
        _require(saved["version"] == 14 and saved["exp_id"] == name and saved["mode"] == "lora"
                 and saved["score_direction"] == "higher_is_spoof", f"Unexpected checkpoint identity: {name}")
        state = saved["model_state_dict"]
        _require(bool(state) and all(isinstance(t, torch.Tensor) for t in state.values()),
                 f"Invalid checkpoint state for {name}")
        lora = sum(t.numel() for k, t in state.items() if ".lora_A." in k or ".lora_B." in k)
        norms = sum(t.numel() for k, t in state.items() if k.startswith("ssl.per_layer_ln."))
        head = sum(t.numel() for k, t in state.items() if k.startswith("head."))
        trainable = sum(t.numel() for t in state.values())
        _require(min(lora, norms, head) > 0 and lora + norms + head == trainable,
                 f"Unclassified trainable tensors in {name}")
        base = counts[saved["backbone"]]
        members[name] = {
            "status": "verified", "path": str(path), "sha256": digest, "arch": saved["arch"],
            "backbone": saved["backbone"], "lora_rank": saved["lora_r"],
            "base_params": base, "trainable_params": trainable,
            "lora_params": lora, "per_layer_norm_params": norms, "head_params": head,
            "total_params": base + trainable, "state_keys": sorted(state),
        }
    report = {
        "members": members, "base_params_by_backbone": counts,
        "limiter": "Weight tensors only. Shared residency assumes one common XLS-R base and retains both adapters and heads.",
    }
    if all(m["status"] == "verified" for m in members.values()):
        separate = sum(m["total_params"] for m in members.values())
        shared = sum(counts.values()) + sum(m["trainable_params"] for m in members.values())
        report.update({
            "status": "verified", "three_separate_models": _weight_bytes(separate),
            "two_backbones_shared_xlsr": _weight_bytes(shared),
        })
    else:
        report["status"] = "incomplete_checkpoint_cache"
    return report


def _http_range(url, interval):
    """Read one exact HTTP range and reject any response that ignores it."""
    request = Request(url, headers={"Range": f"bytes={interval}", "Accept-Encoding": "identity"})
    with urlopen(request, timeout=15) as response:
        match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
        if response.status != 206 or match is None:
            raise OSError("Pinned mirror did not serve an exact HTTP byte range")
        start, end, total = map(int, match.groups())
        expected = f"{total - 8}-{total - 1}" if interval == "-8" else interval
        if f"{start}-{end}" != expected:
            raise OSError(f"Pinned mirror returned range {start}-{end} for {interval}")
        length = end - start + 1
        data = response.read(length)
        if len(data) != length:
            raise OSError("Truncated metadata byte range")
        return data, total


class _MetadataRanges(io.RawIOBase):
    """Expose only prefetched notes column chunks at their original parquet offsets."""

    def __init__(self, length, chunks):
        super().__init__()
        self.length = length
        self.chunks = chunks
        self.offset = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.offset

    def seek(self, offset, whence=io.SEEK_SET):
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.offset, io.SEEK_END: self.length}
        self.offset = base[whence] + offset
        return self.offset

    def read(self, size=-1):
        end = self.offset + size
        for start, data in self.chunks.items():
            if size >= 0 and start <= self.offset <= end <= start + len(data):
                result = data[self.offset - start:end - start]
                self.offset = end
                return result
        raise OSError("Reader requested bytes outside the approved metadata projection")


def _read_remote_notes(url):
    tail, size = _http_range(url, "-8")
    footer_length, magic = struct.unpack("<I4s", tail)
    if magic != b"PAR1" or not 0 < footer_length <= min(size - 12, 1024 * 1024):
        raise ValueError("Invalid parquet metadata footer")
    footer_start = size - footer_length - 8
    footer, _ = _http_range(url, f"{footer_start}-{size - 9}")
    metadata = pq.read_metadata(pa.BufferReader(b"PAR1" + footer + tail))
    chunks = {}
    for i in range(metadata.num_row_groups):
        group = metadata.row_group(i)
        columns = [group.column(j) for j in range(group.num_columns)]
        notes = [col for col in columns if col.path_in_schema == "notes"]
        _require(len(notes) == 1, "Pinned shard lacks a unique notes column")
        notes = notes[0]
        start = notes.dictionary_page_offset if notes.has_dictionary_page else notes.data_page_offset
        stop = start + notes.total_compressed_size
        _require(4 <= start < stop <= footer_start, "Invalid notes chunk bounds")
        for col in columns:
            if col.path_in_schema.split(".", 1)[0] == "audio":
                audio_start = col.dictionary_page_offset if col.has_dictionary_page else col.data_page_offset
                audio_stop = audio_start + col.total_compressed_size
                _require(stop <= audio_start or start >= audio_stop, "Notes byte range intersects audio")
        chunks[start], _ = _http_range(url, f"{start}-{stop - 1}")
    with pq.ParquetFile(_MetadataRanges(size, chunks), metadata=metadata, pre_buffer=False) as source:
        return source.read(columns=["notes"], use_threads=False)["notes"].to_pylist()


def _identity_key(value):
    return "".join(c for c in unicodedata.normalize("NFKC", value).casefold() if c.isalnum())


def _round_robin_metadata(frame, limit=EXTERNAL_LIMIT):
    def order(value):
        return _split_hash(f"v15_itw:{BOOT_SEED}:{value}"), value

    by_cell = {
        cell: deque(sorted(rows["utterance_id"], key=order))
        for cell, rows in frame.groupby(["label", "speaker_key"])
    }
    # Alternate classes and walk the active speakers once per round within each class.
    active = {
        label: deque(sorted((k for k in by_cell if k[0] == label), key=lambda k: order(k[1])))
        for label in (0, 1)
    }
    selected = []
    while len(selected) < limit and (active[0] or active[1]):
        for queue in active.values():
            if not queue or len(selected) == limit:
                continue
            cell = queue.popleft()
            selected.append(by_cell[cell].popleft())
            if by_cell[cell]:
                queue.append(cell)
    return frame.set_index("utterance_id").loc[selected].reset_index()


def _external_speaker_notes(cache_path, offline):
    from huggingface_hub import hf_hub_url
    from huggingface_hub.errors import OfflineModeIsEnabled

    if cache_path.is_file():
        return _read_json(cache_path)
    if offline:
        raise OfflineModeIsEnabled("HF_HUB_OFFLINE prevents projecting mirror speaker metadata")
    # The pinned mirror stores notes in a separate physical column from the audio.
    urls = [
        hf_hub_url(IN_THE_WILD_DATASET_ID, f"data/test-{shard:05d}-of-00008.parquet",
                   repo_type="dataset", revision=IN_THE_WILD_REVISION)
        for shard in range(8)
    ]
    with ThreadPoolExecutor(max_workers=4) as workers:
        return [json.loads(note) for shard in workers.map(_read_remote_notes, urls) for note in shard]


def inspect_external_metadata():
    import httpx
    from huggingface_hub import hf_hub_download
    from huggingface_hub.constants import HF_HUB_OFFLINE
    from huggingface_hub.errors import HfHubHTTPError, LocalEntryNotFoundError, OfflineModeIsEnabled

    report = {
        "dataset": IN_THE_WILD_DATASET_ID, "revision": IN_THE_WILD_REVISION, "seed": BOOT_SEED,
        "speaker_support_floor": EXTERNAL_SPEAKER_FLOOR, "panel_limit": EXTERNAL_LIMIT,
        "class_mapping": {"bona-fide": 0, "spoof": 1},
        "fallback": {"dataset": "ASVspoof 2021 DF", "status": "requires_eligibility_checks"},
        "diagnostic": {"dataset": "DFADD", "status": "diagnostic_only", "reported_test_speakers": 2},
    }
    cache = V15_SCRATCH_ROOT / "hf_cache" / "hub"
    label_file = "data/labels.parquet"
    hub_args = {"repo_type": "dataset", "revision": IN_THE_WILD_REVISION}
    try:
        path = Path(hf_hub_download(
            IN_THE_WILD_DATASET_ID, label_file, cache_dir=cache, etag_timeout=10, **hub_args,
        ))
    except (HfHubHTTPError, OfflineModeIsEnabled, LocalEntryNotFoundError, httpx.TransportError, OSError) as exc:
        return {**report, "status": "labels_unavailable", "error": f"{type(exc).__name__}: {exc}"}
    labels = pd.read_parquet(path, columns=["utterance_id", "label"])
    _require(labels["utterance_id"].is_unique and labels["utterance_id"].notna().all()
             and labels["label"].isin([0, 1]).all(), "Invalid pinned external labels")
    report.update({"labels_sha256": _sha256(path), "n_utterances": len(labels)})
    notes_path = cache.parent / f"itw-notes-{IN_THE_WILD_REVISION}.json"
    try:
        notes = _external_speaker_notes(notes_path, HF_HUB_OFFLINE)
    except (OfflineModeIsEnabled, URLError, TimeoutError, OSError) as exc:
        return {**report, "status": "speaker_metadata_unavailable", "error": f"{type(exc).__name__}: {exc}"}
    people = pd.DataFrame(notes, columns=["utterance_id", "speaker", "label"])
    _require(people["utterance_id"].is_unique and set(people["utterance_id"]) == set(labels["utterance_id"]),
             "External notes and pinned labels have different utterance IDs")
    aligned = labels.merge(people.rename(columns={"label": "label_raw"}), on="utterance_id", validate="one_to_one")
    _require(aligned["label_raw"].map(report["class_mapping"]).eq(aligned["label"]).all(),
             "External notes and pinned labels disagree")
    _require(aligned["speaker"].notna().all(), "External speaker metadata is incomplete")
    aligned["speaker_key"] = aligned["speaker"].map(_identity_key)
    _require(aligned["speaker_key"].ne("").all(), "External speaker key is empty")
    if not notes_path.is_file():
        _write_atomic(notes_path, json.dumps(notes, separators=(",", ":"), sort_keys=True) + "\n")
    project_speakers = {
        _identity_key(spk)
        for split in ("train", "dev.track_1", "eval.track_1")
        for spk in _protocol(split, ["spk"])["spk"].unique()
    }
    project_ids = r"[TDE]_\d{10}"
    matched = aligned["speaker_key"].isin(project_speakers) | aligned["utterance_id"].str.fullmatch(project_ids)
    eligible = aligned.loc[~matched].copy()
    def both(frame):
        return int(frame.groupby("speaker_key")["label"].nunique().eq(2).sum())

    both_eligible = both(eligible)
    panel = _round_robin_metadata(eligible)[["utterance_id", "speaker", "speaker_key", "label"]]
    manifest = V15_EXPERIMENTS_DIR / "external_itw_frozen_manifest.csv"
    _write_atomic(manifest, panel.to_csv(index=False, lineterminator="\n"))
    return {
        **report, "status": "metadata_frozen" if both_eligible >= EXTERNAL_SPEAKER_FLOOR else "insufficient_speaker_support",
        "speaker_metadata_source": "Pinned mirror notes column only, joined 1:1 to pinned labels.parquet",
        "speaker_metadata_sha256": _sha256(notes_path),
        "n_speakers": aligned["speaker_key"].nunique(), "n_both_class_speakers": both(aligned),
        "n_eligible_speakers": eligible["speaker_key"].nunique(),
        "n_eligible_both_class_speakers": both_eligible, "n_project_metadata_matches": int(matched.sum()),
        "n_excluded_speakers": aligned.loc[matched, "speaker_key"].nunique(),
        "identity_check": "Exact normalized speaker name/ID against official ASVspoof 5 protocol speaker IDs and protocol-format clip IDs.",
        "identity_limiter": "ASVspoof 5 uses pseudonymous IDs. Alias, content and pretraining overlap are unresolved.",
        "manifest_path": str(manifest.relative_to(REPO_ROOT)), "manifest_sha256": _sha256(manifest),
        "n_frozen_utterances": len(panel), "n_frozen_speakers": panel["speaker_key"].nunique(),
        "n_frozen_both_class_speakers": both(panel), "frozen_class_counts": panel["label"].value_counts().to_dict(),
    }


def run_preregistration():
    """Replay the baseline, freeze dev/external metadata, and flush the offline run."""
    config = {
        "dataset_name": "ASVspoof 5 Track 1",
        "score_direction": "higher_is_spoof", "device": "cpu", "seed": BOOT_SEED,
        "epochs": 0, "deterministic": True, "n_boot_draws": N_BOOT_DRAWS,
        "min_valid_boot_draws": MIN_VALID_BOOT_DRAWS, "n_splits": 5, "group_col": "speaker_id",
        "ckpt_panel_speaker_fraction": 0.25, "operational_mil_alpha": OPERATIONAL_MIL_ALPHA,
        "pilot_codecs": PILOT_GATE_CODECS, "pilot_clean_delta_max": PILOT_CLEAN_DELTA_MAX,
        "pilot_rir_rel_max": PILOT_RIR_REL_MAX, "eval_subgroup_rel_max": EVAL_SUBGROUP_REL_MAX,
        "required_families": REQUIRED_EVAL_FAMILIES, "required_codecs": REQUIRED_EVAL_CODECS,
        "frozen_calibrator_sha256": V14_CALIBRATOR_SHA256, "frozen_members": V14_FROZEN_SPECS,
        "sealed_confirm_metadata_sha256": FRESH_SHA256, "external_revision": IN_THE_WILD_REVISION,
        "kaggle_caps_hours": KAGGLE_CAPS_HOURS, "kaggle_reserve_hours_per_account": KAGGLE_RESERVE_HOURS_PER_ACCOUNT,
        "test_access": {"18k": "archived V14 score replay", "F1": "ID and codec seed audit only", "F2": "ID and codec seed audit only"},
    }
    run = init_v15_wandb(
        exp_id=EXP_ID, run_name=EXP_ID, group="v15", job_type="eval", config=config,
        tags=["step0", "preregistration", "v14-replay", "cpu"],
        notes="Verify the frozen V14 score path and freeze the V15 partitions before candidate scoring.",
    )
    run_files = Path(run.dir)
    try:
        print("Step 0 · replaying frozen V14 Stage 5 scores", flush=True)
        replay = replay_v14()
        print("Step 0 · auditing sealed F1/F2 IDs and codec roots", flush=True)
        fresh = audit_fresh_slice_disjointness()
        print("Step 0 · freezing speaker-grouped development partitions", flush=True)
        dev = create_dev_split()
        dev_path = _write_json(V15_EXPERIMENTS_DIR / "dev_split.json", dev)
        print("Step 0 · inspecting frozen checkpoints and external metadata", flush=True)
        checkpoints = inspect_frozen_checkpoints()
        external = inspect_external_metadata()
        result = {
            "exp_id": EXP_ID, "status": "completed",
            "config_sha256": run.config["config_sha256"], "config": config,
            "v14_replay": replay, "fresh_slice_audit": fresh,
            "dev_split": {
                "path": str(dev_path.relative_to(REPO_ROOT)), "sha256": _sha256(dev_path),
                "n_dev_speakers": dev["n_dev_speakers"], "n_dev_utterances": dev["n_dev_utterances"],
                "n_ckpt_panel_speakers": len(dev["dev_ckpt_panel_speakers"]),
                "n_panel_utterances": len(dev["dev_2400_panel"]),
                "cal_folds": {k: v["stratum_counts"] for k, v in dev["dev_cal_folds"].items()},
            },
            "checkpoint_residency": checkpoints, "external_itw": external,
            "wandb_run_id": run.id, "wandb_dir": str(run_files.parent), "charged_gpu_hours": 0.0,
        }
        history = {
            **{f"v14_replay/{k}": v for k, v in replay["metrics"].items()},
            "v14_replay/paired_valid_draws": replay["paired_identity"]["n_valid_boot"],
            "v14_replay/subgroup_valid_draws": replay["subgroup_identity"]["n_joint_valid"],
            "audit/prior_eval_utterances": fresh["seen_utterances"],
            "dev/n_speakers": dev["n_dev_speakers"], "dev/n_checkpoint_panel_utterances": len(dev["dev_2400_panel"]),
        }
        summary = {
            "run_status": "completed", "external_status": external["status"],
            "checkpoint_status": checkpoints["status"], "charged_gpu_hours": 0.0,
        }
        run.log(history)
        run.summary.update(summary)
        run_config = dict(run.config)
    except Exception:
        run.summary["run_status"] = "failed"
        run.finish(exit_code=1)
        raise
    else:
        run.finish()
    # Recent W&B versions keep these records in the offline event file only.
    # Write matching readable sidecars when the SDK does not produce them.
    if not (run_files / "config.yaml").is_file():
        import yaml

        _write_atomic(run_files / "config.yaml", yaml.safe_dump({
            key: {"value": value} for key, value in run_config.items()
        }))
    if not (run_files / "wandb-summary.json").is_file():
        _write_json(run_files / "wandb-summary.json", {**history, **summary})
    _write_json(V15_EXPERIMENTS_DIR / "preregistration.json", result)
    write_run_record(EXP_ID, result)
    return result


if __name__ == "__main__":
    run_preregistration()
