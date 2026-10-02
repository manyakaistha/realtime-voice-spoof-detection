"""Create a manifest for all 680,774 ASVspoof5 eval utterances.

Requires the extracted raw eval FLAC directory. Header-only duration probing
supports the same deterministic multi-window policy as the capped manifest.
This may take several minutes and requires substantial evaluation compute.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import soundfile as sf


def duration(path):
    try:
        info = sf.info(path)
        return info.frames / info.samplerate
    except Exception as exc:
        raise RuntimeError(f"Cannot probe {path}") from exc


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asv-root", type=Path,
                        default=Path("audio_deepfake_datasets/ASVspoof_5"))
    parser.add_argument("--out", type=Path,
                        default=Path("v8_dataset/manifests/eval_full_manifest.csv"))
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args(argv)
    root = args.asv_root.resolve()
    proto = pd.read_csv(root / "protocols/ASVspoof5.eval.track_1.tsv",
                        sep=r"\s+", header=None, dtype=str)
    if proto.shape[1] < 9:
        raise ValueError(f"Unexpected eval protocol shape {proto.shape}")
    df = pd.DataFrame({
        "path": (root / "eval/flac_E_eval").as_posix() + "/" + proto[1] + ".flac",
        "label": (proto[8] == "spoof").astype(int),
        "attack_id": proto[7].where(proto[8] == "spoof", ""),
        "speaker_id": proto[0],
        "codec_id": proto[3].where(proto[3] != "-", ""),
        "partition": "eval", "sample_rate": 16000,
    })
    if len(df) != 680774:
        print(f"Note: this protocol contains {len(df):,} rows rather than 680,774")
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        df["duration_sec"] = list(executor.map(duration, df["path"], chunksize=100))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"Wrote {len(df):,} utterances to {args.out}")


if __name__ == "__main__":
    main()
