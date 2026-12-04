"""Exercise the real V15 encode, shard, verification and offline tracking paths."""

from __future__ import annotations

import csv
import io
import json
import os
from pathlib import Path
import sys
import tempfile

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ["WANDB_MODE"] = "offline"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"

import numpy as np
import pandas as pd
import soundfile as sf
import torch

from src.v15 import codec_bank as bank
from src.v15.verify_codecs import VerificationError, verify_codec_bank


UTT_ID = "T_0000122171"


def assert_render(wave: np.ndarray, decoded: np.ndarray) -> None:
    payload = bank._encode_flac_bytes(decoded)
    pcm, sr = sf.read(io.BytesIO(payload), dtype="float32")
    assert sr == bank.SR and pcm.ndim == 1 and len(pcm) == len(wave)
    assert np.isfinite(pcm).all() and np.any(pcm)


def test_official_codecs(wave: np.ndarray, runner: bank.CodecRunner) -> None:
    protocol = bank.DATA_ROOT / "protocols/ASVspoof5.codec.config.csv"
    with protocol.open(newline="") as source:
        table = list(csv.reader(source))
    start = next(i for i, row in enumerate(table) if row and row[0] == "C7 CODEC_Q")
    official = {(int(mp3), int(encodec)): int(q) for q, mp3, encodec, _ in table[start + 1:]}
    assert len(official) == 25
    assert all(bank.Condition.tandem(mp3, encodec).codec_q == q for (mp3, encodec), q in official.items())
    recipes = [recipe for recipe in bank.conditions(allow_amrnb_q3_proxy=True)
               if recipe.codec_family != "C07"]
    recipes.append(bank.Condition.tandem(2, 4))
    verified = set()
    for recipe in recipes:
        decoded, meta = runner.roundtrip(wave, recipe, UTT_ID)
        assert_render(wave, decoded)
        assert meta["actual_encoder"] in bank.EXPECTED_ENCODERS[recipe.codec_family]
        assert meta["is_proxy"] == recipe.is_proxy
        if recipe.codec_family in bank.AMR_MODES:
            _, mode = bank.AMR_MODES[recipe.codec_family][recipe.codec_q]
            assert meta["amr_frame_modes"] == [mode]
        if recipe.codec_family == "C07":
            assert (meta["mp3_q"], meta["encodec_q"], meta["codec_q"]) == (2, 4, 3)
            assert meta["mp3_kbps"] in bank.MP3_BINS[1] and meta["encodec_kbps"] == 12
            first, _ = runner.roundtrip(wave, bank.Condition("C05", 2), UTT_ID)
            manual, _ = runner.roundtrip(first, bank.Condition("C04", 4), UTT_ID)
            np.testing.assert_array_equal(decoded, manual)
        if recipe == bank.Condition("C01", 1):
            assert meta["observed_bandwidth"] == "NB" and meta["bandwidth_note"]
        if recipe.codec_family == "C08":
            assert meta["observed_bandwidth"] == "NB"
        verified.add(recipe.codec_family)
    assert verified == {f"C{i:02d}" for i in range(1, 11)} | {"C11_proxy"}
    assert bank.Condition("C09", 3) not in bank.conditions()
    print(f"PASS real FLAC {UTT_ID}: {len(recipes)} round-trips across C01–C10 and C11_proxy")
    print("PASS AMR-WB modes 0/1/3/5/7, AMR-NB modes 0/3/6/7, explicit mode-5 proxy")


def test_parity(wave: np.ndarray) -> None:
    if sys.platform != "darwin" and not torch.backends.mps.is_available():
        print("SKIP EnCodec CPU/MPS parity: MPS is unavailable on this non-Mac host")
        return
    result = bank.check_encodec_cpu_mps_parity([wave])
    assert len(result["comparisons"]) == 3
    print("PASS EnCodec CPU/MPS waveform parity: 1.5, 3, 24 kbps, all at least 30 dB")


def test_held(wave: np.ndarray, scratch: Path) -> None:
    # Load already provisioned caches read-only. An online cache miss is downloaded inside this fixture.
    hf_home = Path(os.environ["HF_HOME"])
    from huggingface_hub import try_to_load_from_cache
    if not all(isinstance(try_to_load_from_cache(bank.MIMI_ID, name, cache_dir=hf_home / "hub",
                                                 revision=bank.MIMI_REVISION), str)
               for name in ("config.json", "model.safetensors")):
        hf_home = scratch / "hf_cache"
    dac_cache = bank.ROOT / "dac_cache"
    if not (dac_cache / bank.DAC_WEIGHT).is_file():
        dac_cache = scratch / "dac_cache"
    runner = bank.CodecRunner(scratch=scratch, hf_home=hf_home, dac_cache=dac_cache)
    for family in ("dac", "mimi"):
        try:
            outputs = runner.roundtrip_batch([(UTT_ID, wave), (f"{UTT_ID}-excerpt", wave[16000:40005])],
                                             bank.Condition(family))
        except bank.WeightsUnavailableOffline as error:
            print(f"SKIP {family}: {error}")
            continue
        for source, (decoded, meta) in zip((wave, wave[16000:40005]), outputs, strict=True):
            assert_render(source, decoded)
            assert meta["actual_encoder"] in bank.EXPECTED_ENCODERS[family]
        print(f"PASS held {family}: full {UTT_ID} and odd-length excerpt")


def test_bad_input(wave: np.ndarray, scratch: Path) -> None:
    bad = scratch / "corrupt.flac"
    bad.write_bytes(b"fLaCcorrupt audio")
    try:
        bank.read_source_flac(bad)
    except ValueError as error:
        assert "Invalid source FLAC" in str(error)
    else:
        raise AssertionError("Corrupt FLAC was accepted")
    runner = bank.CodecRunner(scratch=scratch)
    try:
        runner.roundtrip(wave, bank.Condition("C09", 3), UTT_ID)
    except ValueError as error:
        assert "disabled" in str(error)
    else:
        raise AssertionError("C09 Q3 proxy was enabled implicitly")
    print("PASS corrupt source rejection and disabled-by-default C09 Q3 proxy")


def _mini_dataset(scratch: Path) -> tuple[Path, str]:
    fixture = scratch / "dataset"
    protocols = fixture / "protocols"
    protocols.mkdir(parents=True)
    corrupt = "T_0000000507"
    train = {"T_0000000486", corrupt, "T_0000000394", "T_0000000449", "T_0000000141"}
    dev = {"D_0001392679", "D_0002694448", "D_0000003508", "D_0000004894"}
    for split, ids in (("train", train), ("dev", dev)):
        filename = bank.PROTOCOLS[split]
        with (bank.DATA_ROOT / "protocols" / filename).open() as official:
            rows = [line for line in official if line.split()[1] in ids]
        assert len(rows) == len(ids)
        (protocols / filename).write_text("".join(rows))
        audio_dir = fixture / bank.AUDIO_DIRS[split]
        audio_dir.mkdir(parents=True)
        for utt in ids:
            path = audio_dir / f"{utt}.flac"
            if utt == corrupt:
                path.write_bytes(b"fLaCcorrupt audio")
            else:
                path.symlink_to(bank.DATA_ROOT / bank.AUDIO_DIRS[split] / path.name)
    return fixture, corrupt


def test_bank(scratch: Path) -> None:
    out = scratch / "pilot"
    fixture, corrupt = _mini_dataset(scratch)
    manifest = bank.build_codec_bank(out, mode="pilot", data_root=fixture, pilot_per_class=2, scratch=scratch)
    exclusions = json.loads((out / "excluded_sources.json").read_text())["sources"]
    assert [row["utt_id"] for row in exclusions] == [corrupt]
    verified = verify_codec_bank(out, sample_decode_per_condition=3)
    assert verified["status"] == "verified"
    expected = len(bank.conditions())
    for split in ("train", "dev"):
        index = verified["tables"][f"{split}_codec_shards.parquet"]
        assert len(index["conditions"]) == expected
        assert index["rows"] == index["payloads_hashed"] == 4 * expected
        assert index["decoded"] == 3 * expected
        assert len([key for key in index["conditions"] if key.startswith("C07:")]) == 25
    assert verified["tables"]["dev_clean_index.parquet"]["rows"] == 4
    assert verified["files_verified"] == len(manifest["files"])

    pilot = json.loads((out / "pilot_benchmark.json").read_text())
    run = Path(pilot["wandb"]["run_dir"])
    assert run.is_relative_to(scratch) and run.name.startswith("offline-run-")
    assert (run / f"run-{pilot['wandb']['run_id']}.wandb").stat().st_size > 0
    assert (run / "files/pilot_benchmark.json").read_bytes() == (out / "pilot_benchmark.json").read_bytes()
    print(f"PASS mini pilot: {8 * expected} coded FLACs, 4 clean FLACs, 25 tandem pairs per split, offline W&B")

    # Re-seal the edited parquet to test provenance checks independently of its file hash.
    index_name = "train_codec_shards.parquet"
    index_path = out / index_name
    original = index_path.read_bytes()
    table = pd.read_parquet(index_path)
    row = table.index[table.codec_family == "C09"][0]
    table.loc[row, "actual_encoder"] = "aac"
    table.to_parquet(index_path, index=False)
    broken = {**manifest, "files": {**manifest["files"], index_name: bank.sha256_file(index_path)}}
    bank.write_json(out / "complete.json", broken)
    try:
        verify_codec_bank(out)
    except VerificationError as error:
        assert "actual_encoder='aac'" in str(error) and "libopencore_amrnb" in str(error)
        assert json.loads((out / "verify_report.json").read_text())["status"] == "failed"
    else:
        raise AssertionError("Verifier accepted AAC masquerading as C09")
    finally:
        index_path.write_bytes(original)
        bank.write_json(out / "complete.json", manifest)
    assert verify_codec_bank(out)["status"] == "verified"
    print("PASS verifier rejects re-hashed AAC-for-AMR metadata and accepts the restored bank")


def _dev_split_fixture(scratch: Path) -> tuple[Path, Path, dict[str, set[str]]]:
    """Six one-pair partitions (ckpt + cal_0..cal_4) on six distinct real dev speakers."""
    fixture = scratch / "dataset_dev_split"
    protocols = fixture / "protocols"
    protocols.mkdir(parents=True)
    audio_dir = fixture / bank.AUDIO_DIRS["dev"]
    audio_dir.mkdir(parents=True)
    found: dict[str, dict[int, str]] = {}
    lines: dict[str, str] = {}
    with (bank.DATA_ROOT / "protocols" / bank.PROTOCOLS["dev"]).open() as official:
        for line in official:
            fields = line.split()
            speaker, utt, label = fields[0], fields[1], int(fields[8] == "spoof")
            if not (bank.DATA_ROOT / bank.AUDIO_DIRS["dev"] / f"{utt}.flac").is_file():
                continue
            slot = found.setdefault(speaker, {})
            if label not in slot:
                slot[label] = utt
                lines[utt] = line
            if sum(len(entry) == 2 for entry in found.values()) == 6:
                break
    speakers = [speaker for speaker, entry in found.items() if len(entry) == 2][:6]
    assert len(speakers) == 6
    names = list(bank.DEV_PARTITIONS)
    ids = {name: {found[speaker][0], found[speaker][1]} for name, speaker in zip(names, speakers)}
    kept = {utt for pair in ids.values() for utt in pair}
    (protocols / bank.PROTOCOLS["dev"]).write_text("".join(lines[utt] for utt in sorted(kept)))
    for utt in kept:
        (audio_dir / f"{utt}.flac").symlink_to(bank.DATA_ROOT / bank.AUDIO_DIRS["dev"] / f"{utt}.flac")
    split = {"dev_2400_panel": {utt: {} for utt in sorted(ids["ckpt"])},
             "dev_cal_folds": {str(k): {"utterance_ids": sorted(ids[f"cal_{k}"])} for k in range(5)}}
    split_path = scratch / "dev_split.json"
    split_path.write_text(json.dumps(split))
    return fixture, split_path, ids


def _expect_failure(call, needle: str, message: str) -> None:
    try:
        call()
    except (ValueError, VerificationError) as error:
        assert needle in str(error), f"{message}: unexpected error {error}"
    else:
        raise AssertionError(message)


def _check_dev_partition_tables(out: Path, ids: dict[str, set[str]]) -> dict[str, pd.DataFrame]:
    folds = {name: (-1 if name == "ckpt" else int(name[-1])) for name in ids}
    tables = {name: pd.read_parquet(out / f"{name}.parquet") for name in ("dev_codec_shards", "dev_clean_index")}
    for name, table in tables.items():
        assert not table[["dev_partition", "cal_fold"]].isna().any().any(), name
        assert pd.api.types.is_integer_dtype(table.cal_fold), name
        for row in table.itertuples():  # every row belongs to dev_split.json with exact partition and fold
            assert row.utt_id in ids[row.dev_partition] and row.cal_fold == folds[row.dev_partition], (name, row)
        assert set(table.dev_partition) == set(ids), name
        speakers = {part: set(group.speaker_id) for part, group in table.groupby("dev_partition")}
        for first in speakers:
            for second in speakers:
                assert first == second or not speakers[first] & speakers[second], (name, first, second)
    codec = tables["dev_codec_shards"]
    for key, group in codec[codec.dev_partition == "ckpt"].groupby(list(("codec_family", "codec_q", "mp3_q",
                                                                         "encodec_q"))):
        assert set(group.label) == {0, 1}, key
    return tables


def test_dev_split(scratch: Path) -> None:
    quotas = bank._allocate_pairs(5, {"a": 3, "b": 3, "c": 1})
    assert quotas == {"a": 2, "b": 2, "c": 1}, quotas
    assert bank._allocate_pairs(4, {"a": 1, "b": 1, "c": 1, "d": 1}) == dict.fromkeys("abcd", 1)

    fixture, split_path, ids = _dev_split_fixture(scratch)
    views = len(bank.conditions())
    cap = 6 * 2 * (views + 1)
    out = scratch / "dev_split_bank"
    manifest = bank.build_codec_bank(out, mode="dev", data_root=fixture, n_views=views, max_dev_rows=cap,
                                     scratch=scratch, dev_split_json=split_path)
    info = manifest["splits"]["dev"]
    assert info["dev_split_sha256"] == bank.sha256_file(split_path) and info["dev_split_json"] == str(split_path.resolve())
    assert set(info["dev_partitions"]) == set(ids) and info["roots_per_class"] == 6
    for stats in info["dev_partitions"].values():
        assert (stats["roots_per_class"], stats["n_speakers"], stats["conditions_covered"]) == (1, 1, views), stats
    tables = _check_dev_partition_tables(out, ids)
    assert len(tables["dev_codec_shards"]) == 12 * views and len(tables["dev_clean_index"]) == 12
    verified = verify_codec_bank(out)
    assert verified["status"] == "verified" and set(verified["dev_partitions"]) == set(ids)
    print(f"PASS dev split build: {12 * views} coded + 12 clean rows tagged across 6 partitions, "
          "no utterance or speaker leakage, dual-class ckpt, verifier accepts")

    # Re-seal tampered indexes so the semantic partition checks, not the file hashes, must catch them.
    def tampered(edit, files: tuple[str, ...], needle: str, label: str) -> None:
        originals = {name: (out / name).read_bytes() for name in files}
        try:
            for name in files:
                table = pd.read_parquet(out / name)
                edit(table)
                table.to_parquet(out / name, index=False)
            bank.write_json(out / "complete.json", {**manifest, "files": {
                **manifest["files"], **{name: bank.sha256_file(out / name) for name in files}}})
            try:
                verify_codec_bank(out)
            except VerificationError as error:
                assert needle in str(error), f"{label}: wrong failure {error}"
                assert json.loads((out / "verify_report.json").read_text())["status"] == "failed"
            else:
                raise AssertionError(f"Verifier accepted {label}")
        finally:
            for name, data in originals.items():
                (out / name).write_bytes(data)
            bank.write_json(out / "complete.json", manifest)

    def relabel_partition_only(table: pd.DataFrame) -> None:
        table.loc[table.index[table.dev_partition == "ckpt"][0], "dev_partition"] = "cal_0"

    def move_ckpt_utterance(table: pd.DataFrame) -> None:  # consistent partition and fold, wrong source partition
        mask = table.utt_id == sorted(ids["ckpt"])[0]
        table.loc[mask, "dev_partition"], table.loc[mask, "cal_fold"] = "cal_0", 0

    tampered(relabel_partition_only, ("dev_codec_shards.parquet",), "dev_partition and cal_fold disagree",
             "dev_partition changed without cal_fold")
    tampered(move_ckpt_utterance, ("dev_codec_shards.parquet", "dev_clean_index.parquet"),
             "outside their declared dev_split.json partition", "utterance moved to another partition")
    split_text = split_path.read_text()
    split_path.write_text(split_text + "\n")
    try:
        _expect_failure(lambda: verify_codec_bank(out), "dev_split.json SHA-256 mismatch", "edited split accepted")
    finally:
        split_path.write_text(split_text)
    assert verify_codec_bank(out)["status"] == "verified"
    print("PASS verifier rejects re-hashed partition tampering and an edited dev_split.json, then re-accepts")

    # Fail-closed builder inputs.
    split = json.loads(split_text)
    leak = {**split, "dev_cal_folds": {**split["dev_cal_folds"], "1": {"utterance_ids": [
        *split["dev_cal_folds"]["1"]["utterance_ids"], *sorted(ids["ckpt"])[:1]]}}}
    unknown = {**split, "dev_cal_folds": {**split["dev_cal_folds"], "2": {"utterance_ids": ["D_9999999999"]}}}
    for name, payload, needle in (("leak", leak, "share"), ("unknown", unknown, "absent from the dev protocol")):
        bad = scratch / f"bad_{name}.json"
        bad.write_text(json.dumps(payload))
        _expect_failure(lambda: bank.build_codec_bank(scratch / f"bad_{name}_bank", mode="dev", data_root=fixture,
                                                      n_views=views, max_dev_rows=cap, scratch=scratch,
                                                      dev_split_json=bad), needle, f"{name} split built")
    _expect_failure(lambda: bank.build_codec_bank(scratch / "train_bank", mode="train", data_root=fixture,
                                                  scratch=scratch, dev_split_json=split_path),
                    "only valid with mode='dev'", "train mode accepted dev_split_json")
    assert not (scratch / "train_bank").exists()
    print("PASS builder rejects overlapping and unknown-utterance partitions and non-dev --dev-split-json")

    # Too few pairs per partition to cover the grid alone: one shared schedule, ckpt still dual-class.
    shared_views = 12
    shared = scratch / "dev_split_shared"
    shared_manifest = bank.build_codec_bank(shared, mode="dev", data_root=fixture, n_views=shared_views,
                                            max_dev_rows=6 * 2 * (shared_views + 1), scratch=scratch,
                                            dev_split_json=split_path)
    assert shared_manifest["splits"]["dev"]["roots_per_class"] == 6
    _check_dev_partition_tables(shared, ids)
    assert verify_codec_bank(shared)["status"] == "verified"
    print("PASS dev split with a combined recipe schedule: partition tags, dual-class ckpt, verifier accepts")


def test_run_signal_retry(scratch: Path) -> None:
    import signal

    marker_recover = scratch / "retry_recover.count"
    script_recover = (
        "import os, pathlib, signal; "
        f"p = pathlib.Path({str(marker_recover)!r}); "
        "n = int(p.read_text()) + 1 if p.exists() else 1; "
        "p.write_text(str(n)); "
        "os.kill(os.getpid(), signal.SIGKILL) if n == 1 else print('OK')"
    )
    res = bank._run(sys.executable, "-c", script_recover, text=True)
    assert res.stdout.strip() == "OK" and marker_recover.read_text() == "2"

    marker_exhaust = scratch / "retry_exhaust.count"
    script_exhaust = (
        "import os, pathlib, signal; "
        f"p = pathlib.Path({str(marker_exhaust)!r}); "
        "n = int(p.read_text()) + 1 if p.exists() else 1; "
        "p.write_text(str(n)); "
        "os.kill(os.getpid(), signal.SIGKILL)"
    )
    try:
        bank._run(sys.executable, "-c", script_exhaust, text=True)
    except RuntimeError as error:
        assert "exited -" in str(error) and marker_exhaust.read_text() == "3"
    else:
        raise AssertionError("Expected exhausted signal retry to raise RuntimeError")

    marker_pos = scratch / "retry_pos.count"
    script_pos = (
        "import pathlib, sys; "
        f"p = pathlib.Path({str(marker_pos)!r}); "
        "n = int(p.read_text()) + 1 if p.exists() else 1; "
        "p.write_text(str(n)); "
        "sys.exit(1)"
    )
    try:
        bank._run(sys.executable, "-c", script_pos, text=True)
    except RuntimeError as error:
        assert "exited 1" in str(error) and marker_pos.read_text() == "1"
    else:
        raise AssertionError("Expected positive exit code to fail immediately")
    print("PASS _run retries negative signal exits up to 3x and never retries positive exits")


def test_parallel_dsp_determinism(scratch: Path) -> None:
    det = scratch / "parallel_dsp_det"
    det.mkdir(parents=True, exist_ok=True)
    fixture, split_path, _ = _dev_split_fixture(det)
    serial = det / "serial"
    parallel = det / "parallel"
    m_serial = bank.build_codec_bank(
        serial, mode="dev", data_root=fixture, n_views=12, max_dev_rows=156,
        batch_pairs=4, dsp_workers=1, scratch=scratch, dev_split_json=split_path,
    )
    m_parallel = bank.build_codec_bank(
        parallel, mode="dev", data_root=fixture, n_views=12, max_dev_rows=156,
        batch_pairs=4, dsp_workers=4, scratch=scratch, dev_split_json=split_path,
    )
    assert m_serial["files"] == m_parallel["files"], (
        f"Hash mismatch between serial and parallel DSP: {m_serial['files']} vs {m_parallel['files']}"
    )
    assert verify_codec_bank(serial)["status"] == "verified"
    assert verify_codec_bank(parallel)["status"] == "verified"
    _expect_failure(
        lambda: bank.build_codec_bank(
            det / "invalid_workers", mode="dev", data_root=fixture, n_views=12, max_dev_rows=156,
            dsp_workers=0, scratch=scratch, dev_split_json=split_path,
        ),
        "dsp_workers",
        "accepted dsp_workers=0",
    )
    print("PASS dsp_workers=4 produces bit-identical tar/parquet SHAs to dsp_workers=1")


def test_train_excludes_c11_proxy(scratch: Path) -> None:
    from src.v15.train import V15TrainDataset

    c01_c10 = bank.conditions(include_c11_proxy=False)
    assert len(c01_c10) == 69 and bank.Condition("C11_proxy") not in c01_c10
    sub = scratch / "train_c01_c10_fixture"
    sub.mkdir()
    fixture, _ = _mini_dataset(sub)
    train_out = scratch / "train_c01_c10"
    manifest = bank.build_codec_bank(
        train_out, mode="train", data_root=fixture, n_views=35, scratch=scratch,
    )
    assert manifest["include_c11_proxy"] is False
    assert verify_codec_bank(train_out, sample_decode_per_condition=1)["status"] == "verified"

    table = pd.read_parquet(train_out / "train_codec_shards.parquet")
    assert (table["codec_family"] == "C11_proxy").sum() == 0
    assert set(table["codec_family"]) == {f"C{i:02d}" for i in range(1, 11)}
    roots = table.drop_duplicates("utt_id")[["utt_id", "speaker_id", "label", "attack_id"]].sort_values("utt_id")
    lookup = {uid: grp.astype(object).where(grp.notna(), None).to_dict("records") for uid, grp in table.groupby("utt_id")}
    ds = V15TrainDataset(roots, lookup, arm_policy="v15_treatment", paired_pcl=True)
    assert all(bool(ds.variants.get(row["utt_id"])) for row in ds.rows)

    complete_path = train_out / "complete.json"
    original_text = complete_path.read_text()
    try:
        bank.write_json(complete_path, {**manifest, "include_c11_proxy": True})
        _expect_failure(
            lambda: verify_codec_bank(train_out, sample_decode_per_condition=1),
            "manifest grid does not match enabled conditions",
            "verifier accepted include_c11_proxy=True without C11_proxy rows",
        )
    finally:
        complete_path.write_text(original_text)
    assert verify_codec_bank(train_out, sample_decode_per_condition=1)["status"] == "verified"
    print("PASS train mode excludes C11_proxy by default, passes verify_codecs and V15TrainDataset coverage")


def test_families_subset(scratch: Path) -> None:
    priority = bank.conditions(families=("C04", "C07", "C08", "C10"))
    assert len(priority) == 40 and {c.codec_family for c in priority} == {"C04", "C07", "C08", "C10"}
    _expect_failure(lambda: bank.conditions(families=()), "Invalid codec family selection", "accepted empty families")
    _expect_failure(lambda: bank.conditions(families=("C99",)), "Invalid codec family selection", "accepted unknown family")

    sub = scratch / "train_families_fixture"
    sub.mkdir()
    fixture, _ = _mini_dataset(sub)
    out = scratch / "train_families_c04_c08"
    manifest = bank.build_codec_bank(
        out, mode="train", data_root=fixture, families=("C04", "C08"), n_views=5, scratch=scratch,
    )
    assert manifest["families"] == ["C04", "C08"]
    assert manifest["include_c11_proxy"] is False
    assert verify_codec_bank(out, sample_decode_per_condition=1)["status"] == "verified"

    table = pd.read_parquet(out / "train_codec_shards.parquet")
    assert set(table["codec_family"]) == {"C04", "C08"} and len(table) == 20

    complete_path = out / "complete.json"
    original_text = complete_path.read_text()
    try:
        bank.write_json(complete_path, {**manifest, "families": ["C04"]})
        _expect_failure(
            lambda: verify_codec_bank(out, sample_decode_per_condition=1),
            "manifest grid does not match enabled conditions",
            "verifier accepted tampered families list",
        )
    finally:
        complete_path.write_text(original_text)
    assert verify_codec_bank(out, sample_decode_per_condition=1)["status"] == "verified"
    print("PASS --families subset filters codec bank cleanly and fails closed on families tampering")


def test_align_narrowband_tail_rounding(runner: bank.CodecRunner) -> None:
    target = 221331
    for gap in (1, 3, 8):
        padded = bank._align(np.full(target - gap, 0.25, dtype=np.float32), target)
        assert padded.shape == (target,) and np.all(padded[-gap:] == 0.0) and np.all(padded[:-gap] == 0.25)
    try:
        bank._align(np.full(target - 9, 0.25, dtype=np.float32), target)
    except RuntimeError as error:
        assert "Unexpected decoded length" in str(error), error
    else:
        raise AssertionError("accepted 9-sample truncation")
    t = np.arange(target, dtype=np.float32) / bank.SR
    syn = 0.2 * np.sin(2.0 * np.pi * 220.0 * t).astype(np.float32)
    (decoded, _meta), = runner.roundtrip_batch([("syn_221331", syn)], bank.Condition("C08", 2))
    assert_render(syn, decoded)
    assert len(decoded) == target
    print("PASS _align pads <=0.5 ms narrowband rounding (C08 221331 frames) and rejects >=9 sample truncation")


def main() -> None:
    sys.stdout.reconfigure(line_buffering=True)
    torch.set_num_threads(4)
    bank.TMP_ROOT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=bank.TMP_ROOT, prefix="v15-codec-smoke-") as temp:
        scratch = Path(temp)
        wave = bank.read_source_flac(bank.DATA_ROOT / bank.AUDIO_DIRS["train"] / f"{UTT_ID}.flac")
        runner = bank.CodecRunner(scratch=scratch, allow_amrnb_q3_proxy=True)
        test_run_signal_retry(scratch)
        test_official_codecs(wave, runner)
        test_parity(wave)
        test_held(wave, scratch)
        test_bad_input(wave, scratch)
        test_bank(scratch)
        test_dev_split(scratch)
        test_parallel_dsp_determinism(scratch)
        test_train_excludes_c11_proxy(scratch)
        test_families_subset(scratch)
        test_align_narrowband_tail_rounding(runner)
    print("PASS V15 codec smoke")


if __name__ == "__main__":
    main()
