"""Corpus indexers: each returns master-schema rows with `split` left blank (splits
are assigned later, from group_id, in splits.py). Protocol .tsv/.txt files are
SPACE-separated, not tab-separated.

V4 invariant, enforced by assert_generator_ids() in splits.py: every spoof row
leaves these functions with a non-empty generator_id, and every bona fide row
with "".
"""

import hashlib
import os
from pathlib import Path
from typing import Optional

import pandas as pd

from config import (
    DATA_ROOT, CHATTERBOX_ROOT, MASTER_COLUMNS, HELPER_COLUMNS,
    UNLABELED, CLONE, TTS, CODEC, VC, map_attack,
    ASV5_SYSTEMS, CHATTERBOX_SPEAKER_NAMESPACES, CHATTERBOX_TYPES,
)


def log(msg: str = "") -> None:
    print(msg, flush=True)


def sha256_file(path: str, chunk: int = 1 << 20) -> str:
    """Full SHA-256 of raw file bytes. Used only to CONFIRM candidate matches."""
    h = hashlib.sha256()
    try:
        with open(path, "rb") as fh:
            while True:
                block = fh.read(chunk)
                if not block:
                    break
                h.update(block)
    except OSError:
        return ""
    return h.hexdigest()


def quick_fingerprint(path: str, edge: int = 65536) -> str:
    """Fast content fingerprint: file size + first and last `edge` bytes. A full
    SHA-256 over every train/dev/test file would read ~200 GB across ~1.6M files;
    two 64 KB reads per file is ~100x cheaper and cannot MISS a duplicate -- it can
    only produce false positives, each confirmed with a real SHA-256 downstream."""
    try:
        size = os.path.getsize(path)
        h = hashlib.sha256(str(size).encode())
        with open(path, "rb") as fh:
            h.update(fh.read(edge))
            if size > 2 * edge:
                fh.seek(-edge, os.SEEK_END)
                h.update(fh.read(edge))
    except OSError:
        return ""
    return h.hexdigest()


def namespaced(corpus: str, value: str) -> str:
    """Namespace an ID so corpora with colliding ID schemes stay distinct."""
    return f"{corpus}:{value}"


def empty_master() -> pd.DataFrame:
    return pd.DataFrame(columns=MASTER_COLUMNS)


def make_rows(records: list) -> pd.DataFrame:
    """Build a master-schema frame, filling absent fields with NULL (never faked)."""
    if not records:
        return empty_master()
    df = pd.DataFrame(records)
    for col in MASTER_COLUMNS + HELPER_COLUMNS:
        if col not in df.columns:
            df[col] = ""
    return df[MASTER_COLUMNS + HELPER_COLUMNS]


def index_asvspoof5(partition: str) -> pd.DataFrame:
    """ASVspoof5 train/dev/eval track_1 protocol -> master rows.

    10 space-separated columns: speaker, utt_id, gender, codec_id, codec_quality,
    pre-codec source id (eval only), acoustic condition, attack_id, label, unused.

    Column 7 (AC1/AC2/AC3) is `-` for 100% of bonafide rows -- a perfect label
    giveaway, recorded as generation_condition for auditing but never a feature.
    Column 6 is NOT spoof->source lineage: it points at the pre-codec version of
    the SAME utterance (verified across 509,172 eval rows); stored as
    original_utterance_id and used only to group codec variants of one recording.
    """
    root = DATA_ROOT / "ASVspoof_5"
    spec = {
        "train": ("ASVspoof5.train.tsv", root / "train" / "flac_T"),
        "dev": ("ASVspoof5.dev.track_1.tsv", root / "dev" / "flac_D"),
        "eval": ("ASVspoof5.eval.track_1.tsv", root / "eval" / "flac_E_eval"),
    }
    proto_name, audio_dir = spec[partition]
    proto = root / "protocols" / proto_name

    if not proto.exists() or not audio_dir.exists():
        log(f"    [warn] ASVspoof5 {partition}: missing {proto} or {audio_dir}; skipping.")
        return empty_master()

    records = []
    with open(proto) as fh:
        for line in fh:
            p = line.split()
            if len(p) < 9:
                continue
            speaker, utt, _gender, codec, _q, src, ac, attack, verdict = p[:9]
            path = audio_dir / f"{utt}.flac"
            if not path.exists():
                continue

            is_spoof = verdict == "spoof"
            attack_id = attack if is_spoof else ""
            family = map_attack("asvspoof5", attack_id) if is_spoof else UNLABELED
            spk = namespaced("asvspoof5", speaker)
            generator_id = namespaced("asvspoof5", attack_id or "unknown") if is_spoof else ""

            records.append({
                "path": str(path),
                "label": 1 if is_spoof else 0,
                "attack_type": family,
                "source_dataset": "asvspoof5",
                "speaker_id": spk,
                "generator_id": generator_id,
                "attack_id": attack_id,
                "codec_id": codec if codec != "-" else "",
                "language": "en",
                "split": "",
                # No verified spoof->source mapping exists in ASVspoof; speaker is
                # the strongest available grouping key.
                "group_id": spk,
                "lineage_id": "",
                "sample_rate": 16000,
                "content_id": "",
                "original_utterance_id": src if src != "-" else "",
                "generation_model": ASV5_SYSTEMS.get(attack_id, "") if attack_id else "",
                "generation_condition": ac if ac != "-" else "",
                "is_derived": bool(src != "-"),
                "asv5_partition": partition,
            })

    df = make_rows(records)
    log(f"    ASVspoof5 {partition}: {len(df):,} rows")
    return df


def index_asvspoof2019(partition: str) -> pd.DataFrame:
    """ASVspoof2019 LA CM protocol -> master rows. 5 space-separated columns:
    speaker, utt_id, -(unused), attack_id, label.

    `eval` is indexed for completeness but NEVER used -- all 67 of its speakers
    also appear in ASVspoof2021 DF (verified), so training on it would
    contaminate that external benchmark.
    """
    root = DATA_ROOT / "ASVspoof_2019_LA"
    spec = {
        "train": ("ASVspoof2019.LA.cm.train.trn.txt", "ASVspoof2019_LA_train"),
        "dev": ("ASVspoof2019.LA.cm.dev.trl.txt", "ASVspoof2019_LA_dev"),
        "eval": ("ASVspoof2019.LA.cm.eval.trl.txt", "ASVspoof2019_LA_eval"),
    }
    proto_name, audio_sub = spec[partition]
    proto = root / "ASVspoof2019_LA_cm_protocols" / proto_name
    audio_dir = root / audio_sub / "flac"

    if not proto.exists() or not audio_dir.exists():
        log(f"    [warn] ASVspoof2019 {partition}: missing protocol or audio; skipping.")
        return empty_master()

    records = []
    with open(proto) as fh:
        for line in fh:
            p = line.split()
            if len(p) != 5:
                continue
            speaker, utt, _unused, attack, verdict = p
            path = audio_dir / f"{utt}.flac"
            if not path.exists():
                continue

            is_spoof = verdict == "spoof"
            attack_id = attack if is_spoof else ""
            family = map_attack("asvspoof2019", attack_id) if is_spoof else UNLABELED
            spk = namespaced("asvspoof2019", speaker)
            generator_id = namespaced("asvspoof2019", attack_id or "unknown") if is_spoof else ""

            records.append({
                "path": str(path),
                "label": 1 if is_spoof else 0,
                "attack_type": family,
                "source_dataset": "asvspoof2019",
                "speaker_id": spk,
                "generator_id": generator_id,
                "attack_id": attack_id,
                "codec_id": "",
                "language": "en",
                "split": "",
                "group_id": spk,
                "lineage_id": "",
                "sample_rate": 16000,
                "content_id": "",
                "original_utterance_id": "",
                "generation_model": "",
                "generation_condition": "",
                "is_derived": False,
                "asv19_partition": partition,
            })

    df = make_rows(records)
    log(f"    ASVspoof2019 {partition}: {len(df):,} rows")
    return df


def index_librispeech() -> pd.DataFrame:
    """LibriSpeech train-clean-100 -- bona fide only, no spoof derived from it."""
    root = DATA_ROOT / "LibriSpeech"
    if not root.exists():
        log("    [warn] LibriSpeech missing; skipping.")
        return empty_master()

    files = list(root.rglob("*.flac"))
    records = []
    for f in files:
        # {speaker}-{chapter}-{utterance}.flac, robust to the doubled
        # LibriSpeech/LibriSpeech/... nesting some downloaders create.
        speaker = f.stem.split("-")[0]
        records.append({
            "path": str(f),
            "label": 0,
            "attack_type": UNLABELED,
            "source_dataset": "librispeech",
            "speaker_id": namespaced("librispeech", speaker),
            "generator_id": "",          # bona fide: no domain for the GRL
            "attack_id": "",
            "codec_id": "",
            "language": "en",
            "split": "",
            "group_id": namespaced("librispeech", speaker),
            "lineage_id": "",
            "sample_rate": 16000,
            "content_id": "",
            "original_utterance_id": f.stem,
            "generation_model": "",
            "generation_condition": "",
            "is_derived": False,
        })

    df = make_rows(records)
    log(f"    LibriSpeech: {len(df):,} rows ({df['speaker_id'].nunique()} speakers)")
    return df


def index_wavefake() -> pd.DataFrame:
    """WaveFake -- 100% spoof, GAN-vocoder resynthesis of LJSpeech/JSUT. Left
    UNLABELED for L_attack on purpose: vocoder resynthesis is neither TTS nor
    neural-audio-codec. It still contributes to the binary real/fake task, and --
    because the GRL keys on generator_id rather than attack_type -- each vocoder is
    still a full first-class domain for the domain-adversarial head."""
    root = DATA_ROOT / "WaveFake" / "extracted" / "generated_audio"
    if not root.exists():
        log("    [warn] WaveFake missing; skipping.")
        return empty_master()

    records = []
    for sub in sorted(p for p in root.iterdir() if p.is_dir()):
        vocoder = sub.name
        corpus = "jsut" if vocoder.startswith("jsut") else "ljspeech"
        for f in sub.rglob("*.wav"):
            records.append({
                "path": str(f),
                "label": 1,
                "attack_type": UNLABELED,
                "source_dataset": "wavefake",
                "speaker_id": namespaced("wavefake", corpus),
                "generator_id": namespaced("wavefake", vocoder),
                "attack_id": vocoder,
                "codec_id": "",
                "language": "ja" if corpus == "jsut" else "en",
                "split": "",
                "group_id": namespaced("wavefake", corpus),
                "lineage_id": "",
                "sample_rate": 22050,
                "content_id": "",
                "original_utterance_id": f.stem,
                "generation_model": vocoder,
                "generation_condition": "",
                "is_derived": True,
            })

    df = make_rows(records)
    log(f"    WaveFake: {len(df):,} rows ({df['generator_id'].nunique()} vocoders)")
    return df


def _find_codecfake_audio_root() -> Optional[Path]:
    """Locate the extracted CodecFake+ audio, whatever the tarball nesting is."""
    base = DATA_ROOT / "CodecFakePlus"
    if not base.exists():
        return None
    for candidate in base.rglob("*"):
        if candidate.is_dir() and any(candidate.glob("*.wav")):
            return base
    return None


def index_codecfake_cors() -> pd.DataFrame:
    """CodecFake+ CoRS -- the ONLY corpus here with true source-utterance lineage.

    CoRS_labels.txt is 3 space-separated columns: speaker, clip_filename, label.
    Lineage is real and load-bearing: p225_001 (bonafide) and its 31 codec
    resyntheses (p225_001_<codec>.wav) all derive from one recording and MUST
    share a split. The codec identity exists only inside the filename; speaker
    `s5` breaks a naive `^p\\d+_` regex, so the codec is recovered by stripping
    the `<speaker>_<utt>_` prefix instead.
    """
    base = DATA_ROOT / "CodecFakePlus"
    labels = base / "CoRS_labels.txt"
    if not labels.exists():
        log("    [warn] CoRS_labels.txt missing; skipping CoRS.")
        return empty_master()

    audio_root = _find_codecfake_audio_root()
    if audio_root is None:
        log("    [warn] CodecFake+ audio not extracted yet -- CoRS rows will be "
            "dropped by the file-existence check. Run extract_codecfake_plus.sh.")

    by_name = {}
    if audio_root is not None:
        for f in audio_root.rglob("*.wav"):
            by_name.setdefault(f.name, f)

    records = []
    missing = 0
    unnamed_codec = 0
    with open(labels) as fh:
        for line in fh:
            p = line.split()
            if len(p) != 3:
                continue
            speaker, clip, label_str = p
            is_spoof = label_str.strip().lower() == "spoof"

            path = by_name.get(clip)
            if path is None:
                missing += 1
                continue

            stem = clip[:-4] if clip.endswith(".wav") else clip
            parts = stem.split("_")
            utt = parts[1] if len(parts) > 1 else ""
            lineage_core = f"{speaker}_{utt}"
            codec = stem[len(lineage_core) + 1:] if stem.startswith(lineage_core + "_") else ""

            # GRL invariant: a spoof row whose codec suffix failed to parse still
            # needs a domain label, so it gets an explicit "unknown-codec" bucket
            # rather than the empty string the assertion would reject.
            if is_spoof:
                generator_id = namespaced("cors", codec) if codec else namespaced("cors", "unknown-codec")
                if not codec:
                    unnamed_codec += 1
            else:
                generator_id = ""

            records.append({
                "path": str(path),
                "label": 1 if is_spoof else 0,
                "attack_type": CODEC if is_spoof else UNLABELED,
                "source_dataset": "codecfake_cors",
                "speaker_id": namespaced("cors", speaker),
                "generator_id": generator_id,
                "attack_id": codec,
                "codec_id": codec,
                "language": "en",
                "split": "",
                # True lineage: bonafide original + its 31 codec derivatives.
                "group_id": namespaced("cors", lineage_core),
                "lineage_id": namespaced("cors", lineage_core),
                "sample_rate": 0,
                "content_id": namespaced("cors", lineage_core),
                "original_utterance_id": f"{speaker}_{utt}",
                "generation_model": codec,
                "generation_condition": "",
                "is_derived": is_spoof,
            })

    if missing:
        log(f"    [note] CoRS: {missing:,} labeled clips have no extracted audio yet.")
    if unnamed_codec:
        log(f"    [note] CoRS: {unnamed_codec:,} spoof clips had an unparseable codec "
            "suffix -> generator 'cors:unknown-codec'.")
    df = make_rows(records)
    log(f"    CodecFake+ CoRS: {len(df):,} rows "
        f"({df['generator_id'].nunique()} codecs, {df['lineage_id'].nunique():,} lineages)")
    return df


def index_codecfake_cosg() -> pd.DataFrame:
    """CodecFake+ CoSG -- 6 columns: Model, ClipID, QUA, AUX, DEC, Label.

    Two traps: ClipID carries NO file extension, and the Label column mixes
    casing (`Spoof` vs `bonafide`), so a naive `== "spoof"` test silently drops
    all 931 spoof rows. CoSG has no cross-model lineage, so the group key is the
    model.
    """
    base = DATA_ROOT / "CodecFakePlus"
    labels = base / "CoSG_labels.txt"
    if not labels.exists():
        log("    [warn] CoSG_labels.txt missing; skipping CoSG.")
        return empty_master()

    audio_root = _find_codecfake_audio_root()
    by_stem = {}
    if audio_root is not None:
        for f in audio_root.rglob("*.wav"):
            by_stem.setdefault(f.stem, f)
        for f in audio_root.rglob("*.flac"):
            by_stem.setdefault(f.stem, f)

    records = []
    missing = 0
    with open(labels) as fh:
        for line in fh:
            p = line.split()
            if len(p) != 6:
                continue
            model, clip, qua, aux, dec, label_str = p
            is_spoof = label_str.strip().lower() == "spoof"

            path = by_stem.get(clip)
            if path is None:
                missing += 1
                continue

            records.append({
                "path": str(path),
                "label": 1 if is_spoof else 0,
                "attack_type": CODEC if is_spoof else UNLABELED,
                "source_dataset": "codecfake_cosg",
                "speaker_id": namespaced("cosg", model),
                # CoSG bonafide rows are the models' shared reference clips, not
                # their output, so only spoof rows carry a domain.
                "generator_id": namespaced("cosg", model) if is_spoof else "",
                "attack_id": model,
                "codec_id": qua,
                "language": "en",
                "split": "",
                "group_id": namespaced("cosg", model),
                "lineage_id": "",
                "sample_rate": 0,
                "content_id": "",
                "original_utterance_id": clip,
                "generation_model": model,
                "generation_condition": f"QUA={qua};AUX={aux};DEC={dec}",
                "is_derived": is_spoof,
            })

    if missing:
        log(f"    [note] CoSG: {missing:,} labeled clips have no extracted audio yet.")
    df = make_rows(records)
    log(f"    CodecFake+ CoSG: {len(df):,} rows ({df['generation_model'].nunique()} models)")
    return df


def _chatterbox_speaker(raw: str) -> str:
    """Map a chatterbox reference speaker onto this builder's namespace."""
    raw = str(raw).strip()
    if not raw:
        # The tts rows have no reference voice; they still need a group key.
        return namespaced("chatterbox", "tts-nospeaker")
    if ":" in raw:
        prefix, rest = raw.split(":", 1)
        target = CHATTERBOX_SPEAKER_NAMESPACES.get(prefix)
        if target:
            return namespaced(target, rest)
    return namespaced("chatterbox", raw)


def index_chatterbox() -> pd.DataFrame:
    """Locally generated Chatterbox clones -- genuine zero-shot voice cloning.

    Generated in four separate runs under Chatterbox/chatterbox_part_{1..4}/,
    each with its own manifests/ directory, gathered by rglob.

    Two quirks drive the code below: `path` is stored WINDOWS-RELATIVE and must
    be normalized before the existence check, and the final epoch of each run was
    interrupted with 0_real/ never materialized -- the existence check is
    deliberately strict, dropping ~12,970 truncated spoof rows and all 128,000
    phantom bona fide rows. Chatterbox contributes spoof only, which is also the
    safe outcome since its "real" clips were re-encoded copies of corpora already
    indexed here, including external-only ones.
    """
    if not CHATTERBOX_ROOT.exists():
        log("    [warn] Chatterbox root missing; skipping.")
        return empty_master()

    manifests = sorted(CHATTERBOX_ROOT.rglob("*_manifest.csv"))
    if not manifests:
        log("    [warn] no Chatterbox manifests found; skipping.")
        return empty_master()

    frames = []
    for mf in manifests:
        try:
            frames.append(pd.read_csv(mf, keep_default_na=False))
        except Exception as e:
            log(f"    [warn] could not read {mf}: {e}")
    if not frames:
        return empty_master()

    df = pd.concat(frames, ignore_index=True)

    records = []
    n_missing = 0
    for _, r in df.iterrows():
        rel = str(r["path"]).replace("\\", "/")
        path = CHATTERBOX_ROOT / rel
        if not os.path.exists(str(path)):
            n_missing += 1
            continue

        stype = str(r.get("synthetic_type", "")).strip().lower()
        is_spoof = int(r["label"]) == 1
        speaker = _chatterbox_speaker(r.get("speaker_id", ""))
        family, gen_suffix = CHATTERBOX_TYPES.get(stype, (UNLABELED, "chatterbox-nano"))

        records.append({
            "path": str(path),
            "label": int(r["label"]),
            "attack_type": family if is_spoof else UNLABELED,
            "source_dataset": "chatterbox",
            "speaker_id": speaker,
            "generator_id": namespaced("chatterbox", gen_suffix) if is_spoof else "",
            "attack_id": stype,
            "codec_id": "",
            "language": "en",
            "split": "",
            "group_id": speaker,
            "lineage_id": "",
            "duration_sec": r.get("duration_sec", ""),
            "sample_rate": 16000,
            "content_id": str(r.get("transcript_id", "")),
            "original_utterance_id": "",
            "generation_model": gen_suffix if is_spoof else "",
            "generation_condition": stype,
            "is_derived": is_spoof,
        })

    df_out = make_rows(records)
    if n_missing:
        log(f"    [note] Chatterbox: {n_missing:,} manifest rows have no audio on disk "
            "(interrupted final epochs + unmaterialized 0_real/); dropped.")
    if len(df_out):
        log(f"    Chatterbox: {len(df_out):,} rows across {len(manifests)} manifests "
            f"({df_out['generator_id'].nunique()} generators)")
    return df_out


def index_asvspoof2021df() -> pd.DataFrame:
    """ASVspoof2021 DF -- external test only. 13 space-separated columns; col4
    source (vcc2018/vcc2020/asvspoof) and col9 vocoder_type carry the attack
    semantics, col8 marks eval/progress/hidden.

    Its ASVspoof-sourced rows reuse ASVspoof2019 LA *eval* speakers and attacks
    (A07-A19), which is precisely why 2019 eval is excluded from training.
    """
    root = DATA_ROOT / "ASVspoof_2021_DF" / "extracted"
    proto = root / "keys" / "DF" / "CM" / "trial_metadata.txt"
    audio_dir = root / "ASVspoof2021_DF_eval" / "flac"
    if not proto.exists() or not audio_dir.exists():
        log("    [warn] ASVspoof2021 DF missing; skipping.")
        return empty_master()

    records = []
    with open(proto) as fh:
        for line in fh:
            p = line.split()
            if len(p) < 9:
                continue
            speaker, utt, codec, source, attack, verdict, _trim, subset, vocoder = p[:9]
            path = audio_dir / f"{utt}.flac"
            if not path.exists():
                continue

            is_spoof = verdict == "spoof"
            # VCC = Voice Conversion Challenge -> genuine VC. ASVspoof-sourced
            # rows map through the 2019 taxonomy.
            if not is_spoof:
                family = UNLABELED
            elif source in ("vcc2018", "vcc2020"):
                family = VC
            else:
                family = map_attack("asvspoof2019", attack)

            generator_id = namespaced("asvspoof2021df", (attack if attack != "-" else "") or "unknown") \
                if is_spoof else ""

            records.append({
                "path": str(path),
                "label": 1 if is_spoof else 0,
                "attack_type": family,
                "source_dataset": "asvspoof2021df",
                "speaker_id": namespaced("asvspoof2021df", speaker),
                "generator_id": generator_id,
                "attack_id": attack if attack != "-" else "",
                "codec_id": codec,
                "language": "en",
                "split": "external",
                "group_id": namespaced("asvspoof2021df", speaker),
                "lineage_id": "",
                "sample_rate": 16000,
                "content_id": "",
                "original_utterance_id": "",
                "generation_model": vocoder,
                "generation_condition": f"source={source};subset={subset}",
                "is_derived": is_spoof,
                "df21_subset": subset,
            })

    df = make_rows(records)
    log(f"    ASVspoof2021 DF: {len(df):,} rows (external only)")
    return df


def index_in_the_wild() -> pd.DataFrame:
    """In-The-Wild -- external test only. Two normalization traps: the label
    string is `bona-fide` (hyphenated, unlike every other corpus), and the audio
    is 32-bit float rather than int16.

    No per-clip generator metadata was ever published for this corpus, so its
    spoof rows get an explicit `in_the_wild:unknown` domain -- keeping the GRL
    invariant unconditional even though these rows are external-only and never
    train.
    """
    root = DATA_ROOT / "In_The_Wild" / "extracted" / "release_in_the_wild"
    meta = root / "meta.csv"
    if not meta.exists():
        log("    [warn] In-The-Wild missing; skipping.")
        return empty_master()

    df_meta = pd.read_csv(meta)
    records = []
    for _, r in df_meta.iterrows():
        path = root / str(r["file"])
        if not path.exists():
            continue
        is_spoof = str(r["label"]).strip().lower() not in ("bona-fide", "bonafide")
        speaker = str(r["speaker"])
        records.append({
            "path": str(path),
            "label": 1 if is_spoof else 0,
            "attack_type": UNLABELED,  # no per-clip generator metadata published
            "source_dataset": "in_the_wild",
            "speaker_id": namespaced("in_the_wild", speaker),
            "generator_id": namespaced("in_the_wild", "unknown") if is_spoof else "",
            "attack_id": "",
            "codec_id": "",
            "language": "en",
            "split": "external",
            "group_id": namespaced("in_the_wild", speaker),
            "lineage_id": "",
            "sample_rate": 16000,
            "content_id": "",
            "original_utterance_id": "",
            "generation_model": "",
            "generation_condition": "",
            "is_derived": is_spoof,
        })

    df = make_rows(records)
    log(f"    In-The-Wild: {len(df):,} rows (external only)")
    return df
