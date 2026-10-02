"""Optional one-time real codec augmentation for V8's train manifest.

Run on the local or exported TRAIN manifest only. The chosen real and spoof
fractions match, so presence of a codec variant does not reveal the label.
"""
import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd


CODECS = {
    "mp3": ("libmp3lame", "mp3", 16000, "64k"),
    "opus": ("libopus", "ogg", 16000, "16k"),
    "aac": ("aac", "m4a", 16000, "32k"),
    "opus8": ("libopus", "ogg", 8000, "12k"),
}


def resolve(path, manifest):
    p = Path(str(path))
    if p.is_absolute():
        return p
    parent = manifest.resolve().parent
    for candidate in (p, parent / p, parent.parent / p):
        if candidate.exists():
            return candidate.resolve()
    raise FileNotFoundError(path)


def convert(source, destination, codec):
    encoder, ext, rate, bitrate = CODECS[codec]
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as temporary:
        encoded = Path(temporary) / f"audio.{ext}"
        base = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y"]
        subprocess.run(base + ["-i", str(source), "-ac", "1", "-ar", str(rate),
                               "-c:a", encoder, "-b:a", bitrate, str(encoded)],
                       check=True, capture_output=True, timeout=60)
        temp_out = destination.with_suffix(".partial.flac")
        try:
            subprocess.run(base + ["-i", str(encoded), "-ac", "1", "-ar", "16000",
                                   "-c:a", "flac", str(temp_out)],
                           check=True, capture_output=True, timeout=60)
            temp_out.replace(destination)
        finally:
            temp_out.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--fraction", type=float, default=0.25)
    parser.add_argument("--codecs", nargs="+", choices=sorted(CODECS),
                        default=list(CODECS))
    args = parser.parse_args(argv)
    if not 0 <= args.fraction <= 1:
        raise ValueError("fraction must be between 0 and 1")
    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg executable required for real codec variants")
    df = pd.read_csv(args.manifest, keep_default_na=False)
    if set(df["partition"].astype(str)) != {"train"}:
        raise ValueError("Only a train manifest may receive codec variants")
    if "codec_variant" not in df:
        df["codec_variant"] = ""
    rng = np.random.default_rng(1337)
    groups = [df.index[df.label == 0].to_numpy()]
    groups += [df.index[(df.label == 1) & (df.attack_id == f"A{i:02d}")].to_numpy()
               for i in range(1, 9)]
    selected = []
    for group in groups:
        selected.extend(rng.choice(group, size=round(len(group) * args.fraction),
                                   replace=False).tolist())
    rng.shuffle(selected)
    destination_dir = args.manifest.resolve().parent.parent / "codec_variants"
    n_new = 0
    for position, index in enumerate(selected):
        source = resolve(df.at[index, "path"], args.manifest)
        codec = args.codecs[position % len(args.codecs)]
        destination = destination_dir / f"{source.stem}__{codec}.flac"
        if not destination.exists():
            convert(source, destination, codec)
            n_new += 1
        df.at[index, "codec_variant"] = f"codec_variants/{destination.name}"
        if (position + 1) % 1000 == 0:
            print(f"Converted {position + 1:,}/{len(selected):,}", flush=True)
    temporary = args.manifest.with_suffix(".partial.csv")
    df.to_csv(temporary, index=False)
    temporary.replace(args.manifest)
    print(f"Wrote {len(selected):,} train-only variants ({n_new:,} new) to {destination_dir}")


if __name__ == "__main__":
    main()
