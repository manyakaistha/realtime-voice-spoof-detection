"""
Generates a ~60 second Chatterbox-Nano voice clone for a demo, using a real
reference clip from the training corpus and the transcript in
demo_clone_transcript.txt.

Chatterbox-Nano is a sentence-scale TTS model, so the transcript is split into
sentence groups and generated as separate calls conditioned on the SAME
reference speaker, then concatenated with a short pause -- this is the same
generation pattern generate_chatterbox_dataset_minimal_dataset.py uses per-row,
just chained across multiple calls to reach 60 seconds.

Run:  python3 generate_demo_clone.py
"""

import os
import re
import sys

import numpy as np
import soundfile as sf
import torch

REFERENCE_CLIP = "minimal_export/real_audio/train_librispeech_librispeech_8312_8312-279791-0004.flac"
TRANSCRIPT_FILE = "demo_clone_transcript.txt"
OUT_DIR = "demo_output"
OUT_CLONE = os.path.join(OUT_DIR, "demo_cloned_voice.wav")
OUT_REFERENCE_COPY = os.path.join(OUT_DIR, "demo_reference_real_voice.wav")
PAUSE_SEC = 0.35


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_chatterbox_nano(device):
    from chatterbox.tts_turbo import ChatterboxTurboTTS
    import librosa

    # Mac/MPS fix: librosa returns float64, which crashes MPS kernels.
    original_prepare = ChatterboxTurboTTS.prepare_conditionals

    def patched_prepare(self, wav_fpath, exaggeration=0.5, norm_loudness=True):
        original_load, original_resample = librosa.load, librosa.resample

        def mock_load(*a, **k):
            wav, sr = original_load(*a, **k)
            return wav.astype(np.float32), sr

        def mock_resample(*a, **k):
            return original_resample(*a, **k).astype(np.float32)

        librosa.load, librosa.resample = mock_load, mock_resample
        try:
            return original_prepare(self, wav_fpath, exaggeration=exaggeration, norm_loudness=norm_loudness)
        finally:
            librosa.load, librosa.resample = original_load, original_resample

    ChatterboxTurboTTS.prepare_conditionals = patched_prepare

    model = ChatterboxTurboTTS.from_pretrained(device=device, nano=True)
    print(f"Loaded Chatterbox-Nano on {device}, native sample rate {model.sr} Hz")
    return model


def run_generate(model, text, audio_prompt_path):
    from contextlib import redirect_stdout, redirect_stderr
    with open(os.devnull, "w") as devnull:
        with redirect_stdout(devnull), redirect_stderr(devnull):
            wav = model.generate(text, audio_prompt_path=str(audio_prompt_path))
    audio_np = wav.detach().to("cpu").float().squeeze().numpy() if hasattr(wav, "detach") else np.asarray(wav).squeeze()
    return audio_np, int(model.sr)


def split_into_chunks(text, max_sentences=2):
    """Group sentences so each generation call stays at sentence-model scale."""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]
    chunks = []
    for i in range(0, len(sentences), max_sentences):
        chunks.append(" ".join(sentences[i:i + max_sentences]))
    return chunks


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

    ref_audio, ref_sr = sf.read(REFERENCE_CLIP, dtype="float32", always_2d=False)
    sf.write(OUT_REFERENCE_COPY, ref_audio, ref_sr)
    print(f"Saved reference real-voice clip -> {OUT_REFERENCE_COPY}")

    print(f"\nDone. Reference speaker: librispeech:8312 "
          f"(public-domain LibriSpeech audiobook narration).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
