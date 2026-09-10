"""
Generates a Chatterbox-Nano voice clone of the disclosed simulated-scam demo
script in demo_scam_transcript.txt, using the same reference speaker as
generate_demo_clone.py.

The transcript explicitly discloses (both at the start and the end) that it is
a simulated cybersecurity demonstration, not a real scam call -- see that
file's content before using this output anywhere.

Run:  python3 generate_demo_scam.py
"""

import os
import sys

import numpy as np
import soundfile as sf

from generate_demo_clone import (
    REFERENCE_CLIP, pick_device, load_chatterbox_nano, run_generate,
    split_into_chunks, PAUSE_SEC,
)

TRANSCRIPT_FILE = "demo_scam_transcript.txt"
OUT_DIR = "demo_output"
OUT_CLONE = os.path.join(OUT_DIR, "demo_scam_simulation_cloned_voice.wav")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    if not os.path.exists(REFERENCE_CLIP):
        print(f"ERROR: reference clip not found: {REFERENCE_CLIP}")
        return 1

    with open(TRANSCRIPT_FILE) as f:
        transcript = f.read()

    device = pick_device()
    print(f"Device: {device}")
    model = load_chatterbox_nano(device)

    chunks = split_into_chunks(transcript, max_sentences=2)
    print(f"Transcript split into {len(chunks)} generation chunks")

    audio_parts = []
    sr = None
    for i, chunk in enumerate(chunks, 1):
        print(f"  [{i}/{len(chunks)}] generating: {chunk[:70]}...")
        audio_np, sr = run_generate(model, chunk, REFERENCE_CLIP)
        audio_parts.append(audio_np)
        if i < len(chunks):
            audio_parts.append(np.zeros(int(PAUSE_SEC * sr), dtype=np.float32))

    full_audio = np.concatenate(audio_parts).astype(np.float32)
    duration = len(full_audio) / sr
    print(f"\nGenerated clip: {duration:.1f} seconds @ {sr} Hz")

    sf.write(OUT_CLONE, full_audio, sr)
    print(f"Saved cloned demo audio -> {OUT_CLONE}")
    print("\nReminder: this clip explicitly discloses (start and end) that it is "
          "a simulated cybersecurity demonstration, not a real scam call.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
