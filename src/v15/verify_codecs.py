"""Verify a V15 codec bank against its artifacts and the ASVspoof 5 protocols."""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import sys
import tarfile

sys.dont_write_bytecode = True
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
import numpy as np
import soundfile as sf

from src.v15.codec_bank import (
    AMR_MODES, AMR_SPECS, DEV_PARTITION_FOLDS, ENCODEC_SHA256, EXPECTED_ENCODERS, IDENTITY_COLUMNS,
    MIMI_REVISION, MP3_BINS, OPUS_6K_NOTE, PROTOCOLS, REQUIRED_COLUMNS, SINGLE_RATES, SR, Condition,
    _opus_bandwidth, conditions, dev_partition_ids, read_protocol, sha256_file, under_root, write_json,
)

KEY_COLUMNS = ("codec_family", "codec_q", "mp3_q", "encodec_q")


class VerificationError(RuntimeError):
    """The encoded bank failed an integrity, protocol or coverage check."""


def _require(test: bool, message: str) -> None:
    if not test:
        raise VerificationError(message)


def _verified_files(root: Path, files: dict) -> None:
    _require(isinstance(files, dict) and bool(files), "Completion manifest contains no artifacts")
    observed = set()
    for path in root.rglob("*"):
        relative = path.relative_to(root).as_posix()
        _require(not path.is_symlink(), f"Symlink inside sealed bank: {relative}")
        if path.is_file() and relative not in {"complete.json", "verify_report.json"}:
            observed.add(relative)
    named = set(files)
    _require(named == observed, f"File inventory mismatch. Missing: {sorted(named - observed)}. "
                                f"Unlisted: {sorted(observed - named)}.")
    for filename, digest in files.items():
        _require(isinstance(digest, str) and sha256_file(root / filename) == digest,
                 f"SHA-256 mismatch: {filename}")


def _check_identity(row, protocol: dict, where: str) -> None:
    source = protocol.get(row.utt_id)
    _require(source is not None, f"{where}: unknown utterance {row.utt_id}")
    for field in IDENTITY_COLUMNS:
        got, expected = getattr(row, field), getattr(source, field)
        _require(got == expected, f"{where}: {field}={got!r}, protocol has {expected!r}")


def _validate_provenance(row, recipe: Condition, where: str) -> None:
    family, q = recipe.codec_family, recipe.codec_q
    allowed = EXPECTED_ENCODERS[family] if family != "clean" else {"identity"}
    _require(row.actual_encoder in allowed,
             f"{where}: actual_encoder={row.actual_encoder!r}, expected one of {sorted(allowed)}")
    expected_name = recipe.codec_name if family != "clean" else "clean"
    _require(row.codec_name == expected_name and isinstance(row.is_proxy, bool)
             and row.is_proxy == recipe.is_proxy, f"{where}: incorrect codec name or proxy label")
    _require(isinstance(row.tool_version, str) and bool(row.tool_version.strip()),
             f"{where}: missing tool version")
    numbers = (row.target_kbps, row.observed_kbps, row.source_duration_sec, row.decoded_duration_sec,
               row.duration_sec, row.delay_trimmed_samples, row.byte_offset, row.byte_length, row.num_frames)
    _require(all(math.isfinite(value) and value >= 0 for value in numbers), f"{where}: invalid numeric provenance")
    _require(row.byte_offset >= 512 and row.byte_offset % 512 == 0 and row.byte_length > 0 and row.num_frames > 0,
             f"{where}: invalid tar location or frame count")
    seconds = row.num_frames / SR
    _require(row.sample_rate == SR and all(math.isclose(value, seconds, rel_tol=0, abs_tol=1e-9)
             for value in (row.source_duration_sec, row.decoded_duration_sec, row.duration_sec)),
             f"{where}: duration or sample-rate mismatch")
    _require(isinstance(row.output_sha256, str) and re.fullmatch(r"[0-9a-f]{64}", row.output_sha256),
             f"{where}: invalid FLAC digest")
    if family in {"C01", "C08"}:
        configs = set(row.opus_packet_configs)
        _require(bool(configs) and all(isinstance(config, (int, np.integer)) and 0 <= config <= 31
                                      for config in configs), f"{where}: invalid Opus TOC evidence")
        bands = {_opus_bandwidth(config) for config in configs}
        _require(row.observed_bandwidth == "+".join(sorted(bands)), f"{where}: inconsistent Opus bandwidth")
        _require(family != "C08" or bands == {"NB"}, f"{where}: C08 packets are not narrowband")
        _require((family, q) != ("C01", 1) or row.bandwidth_note == OPUS_6K_NOTE,
                 f"{where}: missing 6 kbps Opus bandwidth note")
        _require(abs(row.observed_kbps - row.target_kbps) <= 0.4, f"{where}: Opus bitrate mismatch")
    if family in AMR_MODES:
        kbps, mode = AMR_MODES[family][q]
        target = 8.85 if recipe.is_proxy else kbps
        spec = AMR_SPECS[family]
        _require(row.target_kbps == target and row.amr_mode_kbps == kbps and row.amr_mode == mode
                 and set(row.amr_frame_modes) == {mode} and row.delay_trimmed_samples == spec.delay_16k,
                 f"{where}: AMR mode or delay metadata mismatch")
        _require(isinstance(row.pad_samples_input, int) and 0 <= row.pad_samples_input < spec.frame_samples,
                 f"{where}: invalid AMR padding count")
    if family in SINGLE_RATES:
        _require(row.target_kbps == SINGLE_RATES[family][q - 1], f"{where}: incorrect target bitrate")
    if family in {"C03", "C10"}:
        _require(row.observed_kbps == row.target_kbps, f"{where}: Speex bitrate mismatch")
        if row.actual_encoder == "speexenc":
            _require(set(row.speex_frame_bps) == {round(row.target_kbps * 1000)}, f"{where}: Speex frame-rate mismatch")
    if family == "C05":
        _require(row.target_kbps in MP3_BINS[q - 1] and abs(row.observed_kbps - row.target_kbps) <= 0.1,
                 f"{where}: MP3 bitrate mismatch")
    if family in {"C04", "C07"}:
        eq = q if family == "C04" else recipe.encodec_q
        rate = SINGLE_RATES["C04"][eq - 1]
        _require(row.model_sha256 == ENCODEC_SHA256 and row.encodec_kbps == rate
                 and row.target_kbps == row.observed_kbps == rate, f"{where}: EnCodec weight or bitrate mismatch")
    if family == "C07":
        _require(row.mp3_kbps in MP3_BINS[recipe.mp3_q - 1] and abs(row.mp3_kbps - row.mp3_observed_kbps) <= 0.1,
                 f"{where}: tandem MP3 bitrate mismatch")
    if family == "mimi":
        _require(row.model_revision == MIMI_REVISION, f"{where}: unexpected Mimi revision")
    expected_rate = {
        "C01": SR, "C02": SR, "C03": SR, "C04": 24000, "C05": 32000,
        "C06": 32000 if q == 5 else SR, "C07": 24000, "C08": 8000, "C09": 8000,
        "C10": 8000, "C11_proxy": SR, "clean": SR, "dac": SR, "mimi": 24000,
    }[family]
    _require(row.sample_rate_enc == expected_rate, f"{where}: wrong encoder sample rate")
    _require(row.observed_bandwidth == ("NB" if family in {"C09", "C10", "C11_proxy"} else "WB")
             or family in {"C01", "C08"}, f"{where}: wrong encoded bandwidth")
    _require(row.observed_kbps > 0 or family in {"C11_proxy", "clean"}, f"{where}: zero encoded bitrate")


def _sample_rows(frame: pd.DataFrame, n: int) -> set:
    selected = set()
    for _, group in frame.groupby(list(KEY_COLUMNS), sort=False):
        candidates = [iter(group[group.label == label].sort_values("utt_id").index) for label in (0, 1)]
        for i in range(min(n, len(group))):
            index = next(candidates[i % 2], None)
            if index is None:
                index = next(candidates[1 - (i % 2)])
            selected.add(index)
    return selected


def _decode(data: bytes, row, where: str) -> None:
    try:
        with sf.SoundFile(io.BytesIO(data)) as file:
            _require(file.format == "FLAC" and file.samplerate == SR and file.channels == 1,
                     f"{where}: shard payload is not a mono 16 kHz FLAC")
            pcm = file.read(dtype="float32")
    except (OSError, RuntimeError) as error:
        raise VerificationError(f"{where}: FLAC decode failed: {error}") from error
    _require(len(pcm) == row.num_frames and np.isfinite(pcm).all() and np.any(pcm),
             f"{where}: decoded frame count, finite-sample or energy check failed")


def _verify_table(root: Path, filename: str, files: dict, protocol: dict, expected: set[Condition],
                  n_decode: int, symmetry: bool, views_per_source: int, seen_offsets: set,
                  *, allowed_shard_prefix: str) -> tuple[dict, dict]:
    _require(filename in files, f"Required index missing from manifest: {filename}")
    table = pd.read_parquet(root / filename)
    _require(not table.empty and set(REQUIRED_COLUMNS) <= set(table), f"{filename}: empty index or missing columns")
    _require(not table[list(REQUIRED_COLUMNS)].isna().any().any(), f"{filename}: null required provenance")
    for name in (*KEY_COLUMNS[1:], "num_frames", "sample_rate", "byte_offset", "byte_length",
                 "delay_trimmed_samples", "label"):
        _require(pd.api.types.is_integer_dtype(table[name]), f"{filename}: {name} is not integral")
    _require(pd.api.types.is_bool_dtype(table["is_proxy"]), f"{filename}: is_proxy must be boolean")
    _require(not table.duplicated(["utt_id", *KEY_COLUMNS]).any(), f"{filename}: duplicate utterance recipe")
    _require((table.groupby("utt_id").size() == views_per_source).all(), f"{filename}: wrong views per source")
    decoded = _sample_rows(table, n_decode)
    counts = Counter()
    roots = {}
    descriptors = {}
    with ExitStack() as stack:
        for row in table.itertuples():
            recipe = Condition(*(getattr(row, key) for key in KEY_COLUMNS))
            where = f"{filename} {row.utt_id} {recipe.key}"
            _check_identity(row, protocol, where)
            _require(recipe in expected, f"{where}: recipe outside enabled grid")
            _validate_provenance(row, recipe, where)
            counts[(recipe, row.label)] += 1
            _require(roots.setdefault(row.utt_id, (row.label, row.num_frames)) == (row.label, row.num_frames),
                     f"{where}: inconsistent source length")
            path = row.shard_path
            _require(path in files and re.fullmatch(rf"shards/{allowed_shard_prefix}_\d{{3,}}\.tar", path),
                     f"{where}: undeclared or wrong shard: {path}")
            key = (path, row.byte_offset)
            _require(key not in seen_offsets, f"{where}: duplicate shard offset {key}")
            seen_offsets.add(key)
            if path not in descriptors:
                fd = os.open(root / path, os.O_RDONLY)
                stack.callback(os.close, fd)
                descriptors[path] = fd
            fd = descriptors[path]
            header = os.pread(fd, 512, row.byte_offset - 512)
            info = tarfile.TarInfo.frombuf(header, "utf-8", "strict")
            member_name = f"{row.utt_id}_{recipe.key.replace(':', '_')}.flac"
            _require(info.isfile() and info.name == member_name and info.size == row.byte_length,
                     f"{where}: FLAC tar header disagrees with index")
            audio = os.pread(fd, row.byte_length, row.byte_offset)
            _require(len(audio) == row.byte_length and hashlib.sha256(audio).hexdigest() == row.output_sha256,
                     f"{where}: FLAC payload size or SHA-256 mismatch")
            if row.Index in decoded:
                _decode(audio, row, where)
    coverage = {}
    for recipe in sorted(expected, key=lambda condition: condition.key):
        bona_fide, spoof = (counts[(recipe, label)] for label in (0, 1))
        _require(bona_fide > 0 and spoof > 0, f"{filename}: missing class at {recipe.key}")
        _require(not symmetry or bona_fide == spoof, f"{filename}: asymmetric {recipe.key} ({bona_fide}/{spoof})")
        coverage[recipe.key] = {"0": bona_fide, "1": spoof}
    return {"rows": len(table), "payloads_hashed": len(table), "decoded": len(decoded), "conditions": coverage}, roots


def _partition_table(root: Path, filename: str) -> pd.DataFrame:
    """Load an index and check its dev_partition/cal_fold columns are present, complete and consistent."""
    table = pd.read_parquet(root / filename)
    _require({"dev_partition", "cal_fold"} <= set(table), f"{filename}: missing dev_partition or cal_fold")
    _require(not table[["dev_partition", "cal_fold"]].isna().any().any(),
             f"{filename}: null dev_partition or cal_fold")
    _require(pd.api.types.is_integer_dtype(table["cal_fold"]), f"{filename}: cal_fold is not integral")
    expected = table["dev_partition"].map(DEV_PARTITION_FOLDS)
    _require(bool(expected.notna().all()), f"{filename}: unknown dev_partition")
    _require(bool((expected == table["cal_fold"]).all()), f"{filename}: dev_partition and cal_fold disagree")
    _require(bool((table.groupby("utt_id")["dev_partition"].nunique() == 1).all()),
             f"{filename}: utterance assigned to several dev partitions")
    return table


def _verify_dev_partitions(root: Path, info: dict, protocol: dict, codec_file: str, clean_file: str) -> dict:
    """Check the dev_split.json partition provenance recorded in the manifest and both dev indexes."""
    declared = info.get("dev_partitions")
    _require(all(key in info for key in ("dev_split_json", "dev_split_sha256")) and isinstance(declared, dict)
             and "ckpt" in declared and set(declared) <= set(DEV_PARTITION_FOLDS),
             "dev: incomplete dev_partitions manifest record")
    codec, clean = _partition_table(root, codec_file), _partition_table(root, clean_file)
    owner = lambda table: table.drop_duplicates("utt_id").set_index("utt_id")["dev_partition"].to_dict()
    _require(owner(codec) == owner(clean), "dev: coded and clean indexes assign different partitions")
    _require(set(codec["dev_partition"]) == set(declared), "dev: indexed partitions differ from the manifest")

    split_path, source_ids = Path(info["dev_split_json"]), None
    if split_path.is_file():
        _require(sha256_file(split_path) == info["dev_split_sha256"], "dev_split.json SHA-256 mismatch")
        try:
            source_ids = dev_partition_ids(json.loads(split_path.read_text()))
        except ValueError as error:
            raise VerificationError(f"dev_split.json is unusable: {error}") from error
        _require(sum(map(len, source_ids.values())) == len(set().union(*source_ids.values())),
                 "dev_split.json partitions share utterance IDs")
        for partition, rows in codec.groupby("dev_partition"):
            stray = sorted(set(rows["utt_id"]) - source_ids[partition])
            _require(not stray, f"{codec_file}: {len(stray)} utterances are outside their declared "
                                f"dev_split.json partition {partition}, e.g. {stray[:3]}")

    speakers = {partition: set(rows["speaker_id"]) for partition, rows in codec.groupby("dev_partition")}
    for first, second in ((a, b) for i, a in enumerate(sorted(speakers)) for b in sorted(speakers)[i + 1:]):
        shared = sorted(speakers[first] & speakers[second])
        _require(not shared, f"dev partitions {first} and {second} share speakers, e.g. {shared[:3]}")
    for key, rows in codec[codec["dev_partition"] == "ckpt"].groupby(list(KEY_COLUMNS)):
        _require(set(rows["label"]) == {0, 1}, f"dev ckpt condition {key} is missing a class")

    report = {}
    for partition, entry in declared.items():
        rows = codec[codec["dev_partition"] == partition]
        observed = {
            "rows": len(rows), "cal_fold": DEV_PARTITION_FOLDS[partition],
            "roots_per_class": int(rows.loc[rows["label"] == 0, "utt_id"].nunique()),
            "n_speakers": int(rows["speaker_id"].nunique()),
            "attacks": sorted(rows.loc[rows["label"] == 1, "attack_id"].unique()),
            "conditions_covered": int(rows.groupby(list(KEY_COLUMNS)).ngroups),
        }
        _require(all(observed[name] == entry[name]
                     for name in ("roots_per_class", "n_speakers", "attacks", "conditions_covered")),
                 f"dev partition {partition}: manifest statistics disagree with the index")
        report[partition] = observed
        if partition.startswith("cal_") and entry["roots_per_class"] >= 30:
            fold_speakers = None if source_ids is None else {
                protocol[utt].speaker_id for utt in source_ids[partition] if utt in protocol}
            if fold_speakers is None or len(fold_speakers) >= 30:
                _require(observed["n_speakers"] >= 30,
                         f"dev partition {partition}: only {observed['n_speakers']} speakers for "
                         f"{entry['roots_per_class']} roots per class")
    return report


def verify_codec_bank(bank_dir: Path, *, sample_decode_per_condition: int = 3,
                      require_class_symmetry: bool = True) -> dict:
    """Verify every listed file and FLAC payload, then decode deterministic class-stratified samples."""
    root = under_root(bank_dir)
    report = {"status": "failed", "sample_decode_per_condition": sample_decode_per_condition,
              "require_class_symmetry": require_class_symmetry, "tables": {}}
    try:
        _require(root.is_dir(), f"Bank directory missing: {root}")
        _require(sample_decode_per_condition > 0, "sample_decode_per_condition must be positive")
        complete = root / "complete.json"
        _require(complete.is_file() and not complete.is_symlink(), "complete.json missing or unsafe")
        manifest = json.loads(complete.read_text())
        _require(manifest["schema_version"] == 1, "Unsupported codec bank schema")
        files = manifest["files"]
        _verified_files(root, files)
        report["files_verified"] = len(files)
        mode = manifest["mode"]
        split_names = {"pilot": {"train", "dev"}, "train": {"train"}, "dev": {"dev"}}
        _require(mode in split_names and set(manifest["splits"]) == split_names[mode], "Wrong splits for build mode")
        _require(type(manifest["allow_amrnb_q3_proxy"]) is bool and type(manifest["include_held_neural"]) is bool,
                 "Invalid codec enable flags")
        if "include_c11_proxy" in manifest:
            _require(type(manifest["include_c11_proxy"]) is bool, "Invalid codec enable flags")
        if "families" in manifest:
            fams = manifest["families"]
            _require(isinstance(fams, list) and bool(fams) and all(isinstance(name, str) for name in fams),
                     "Invalid codec families list")
        _require("excluded_sources.json" in files, "Missing source screening log")
        _require(mode != "pilot" or "pilot_benchmark.json" in files, "Missing pilot benchmark")
        protocol_dir = Path(manifest["protocols_dir"])
        seen_offsets = set()
        split_roots = {}
        for split, info in manifest["splits"].items():
            _require(sha256_file(protocol_dir / PROTOCOLS[split]) == manifest["protocol_sha256"][split],
                     f"{split} protocol SHA-256 mismatch")
            protocol = read_protocol(protocol_dir, split)
            expected = set(conditions(allow_amrnb_q3_proxy=manifest["allow_amrnb_q3_proxy"],
                                      include_held_neural=split == "dev" and manifest["include_held_neural"],
                                      include_c11_proxy=manifest.get("include_c11_proxy", True),
                                      families=manifest.get("families")))
            _require(set(Condition(**entry) for entry in info["conditions"]) == expected,
                     f"{split}: manifest grid does not match enabled conditions")
            views = info["views_per_source"]
            _require(1 <= views <= len(expected) and (mode != "pilot" or views == len(expected)),
                     f"{split}: invalid views per source")
            filename = f"{split}_codec_shards.parquet"
            table_report, roots = _verify_table(root, filename, files, protocol, expected,
                                                sample_decode_per_condition, require_class_symmetry, views,
                                                seen_offsets, allowed_shard_prefix=f"{split}_codec")
            report["tables"][filename] = table_report
            split_roots[split] = roots
            labels = Counter(label for label, _ in roots.values())
            target = info["roots_per_class"]
            _require(table_report["rows"] == info["codec_rows"] == 2 * target * views,
                     f"{split}: manifest codec row or root count mismatch")
            _require(not require_class_symmetry or labels == {0: target, 1: target},
                     f"{split}: class root counts mismatch")
            attacks = {protocol[utt].attack_id for utt, (label, _) in roots.items() if label == 1}
            official_attacks = {source.attack_id for source in protocol.values() if source.label == 1}
            _require(attacks == set(info["attacks"]) == official_attacks, f"{split}: missing spoof attacks")
            if split == "dev":
                filename = "dev_clean_index.parquet"
                clean_report, clean_roots = _verify_table(root, filename, files, protocol, {Condition("clean")},
                                                          sample_decode_per_condition, require_class_symmetry, 1,
                                                          seen_offsets, allowed_shard_prefix="dev_clean")
                report["tables"][filename] = clean_report
                _require(clean_roots == roots and clean_report["rows"] == info["clean_rows"],
                         "Dev clean and coded roots or lengths differ")
                if mode == "dev" and ("dev_split_sha256" in info or "dev_partitions" in info):
                    report["dev_partitions"] = _verify_dev_partitions(
                        root, info, protocol, "dev_codec_shards.parquet", "dev_clean_index.parquet")
            if mode == "train" and "train_subset_frac" in info:
                _require(0 < info["train_subset_frac"] <= 1
                         and 1 <= info["roots_per_class"] <= info["train_pool_roots_per_class"],
                         "train: inconsistent subset fraction or pool size")
        if set(split_roots) == {"train", "dev"}:
            _require(not (split_roots["train"].keys() & split_roots["dev"].keys()), "Train/dev utterance overlap")
        referenced = {shard for shard, _ in seen_offsets}
        _require(referenced == {filename for filename in files if filename.endswith(".tar")}, "Unindexed tar shards")
    except Exception as error:
        report["error"] = str(error)
        if root.is_dir():
            write_json(root / "verify_report.json", report)
        if isinstance(error, VerificationError):
            raise
        raise VerificationError(str(error)) from error
    report["status"] = "verified"
    write_json(root / "verify_report.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bank_dir", type=Path)
    parser.add_argument("--sample-decode-per-condition", type=int, default=3)
    parser.add_argument("--allow-class-asymmetry", action="store_true")
    args = parser.parse_args()
    try:
        report = verify_codec_bank(args.bank_dir, sample_decode_per_condition=args.sample_decode_per_condition,
                                   require_class_symmetry=not args.allow_class_asymmetry)
    except VerificationError as error:
        parser.exit(1, f"Verification failed: {error}\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
