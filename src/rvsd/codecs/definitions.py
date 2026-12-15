"""Codec and channel conditions used to build the augmentation and evaluation banks (data only).

Nothing here encodes audio; rendering needs ffmpeg and the neural codec packages and lives outside this
package. The tables document which conditions the detectors were trained and evaluated against.
"""
from __future__ import annotations

# ASVspoof 5 codec conditions. Each lists the codec and its five quality levels (bitrate in kbit/s).
ASVSPOOF5_CODEC_GRID: dict[str, dict] = {
    "C01": {"codec": "opus_wb", "bitrate_kbps": (6, 12, 18, 24, 30)},
    "C02": {"codec": "amr_wb", "bitrate_kbps": (6.6, 8.85, 14.25, 18.25, 23.05)},
    "C03": {"codec": "speex_wb", "bitrate_kbps": (5.75, 9.8, 16.8, 23.8, 34.2)},
    "C04": {"codec": "encodec_wb", "bitrate_kbps": (1.5, 3, 6, 12, 24)},
    "C05": {"codec": "mp3_wb", "bitrate_kbps": ("45-85", "80-120", "120-150", "170-210", "220-260")},
    "C06": {"codec": "m4a_wb", "bitrate_kbps": (16, 32, 64, 96, 128)},
    "C07": {"codec": "mp3_encodec_wb", "bitrate_kbps": None},  # cascade, see C07_MATRIX
    "C08": {"codec": "opus_nb", "bitrate_kbps": (4, 8, 12, 16, 20)},
    "C09": {"codec": "amr_nb", "bitrate_kbps": (4.75, 6.7, 8.85, 10.2, 12.2)},
    "C10": {"codec": "speex_nb", "bitrate_kbps": (3.95, 5.95, 11, 18.2, 24.6)},
}

# C07 is an MP3 -> EnCodec cascade. Rows index the MP3 quality level and columns the EnCodec quality
# level (both 1..5); the entry is the resulting C07 quality level.
_C07_ROWS = (
    (1, 2, 2, 2, 3),
    (2, 2, 2, 3, 4),
    (2, 2, 3, 4, 4),
    (2, 3, 4, 4, 4),
    (3, 4, 4, 4, 5),
)
C07_MATRIX: dict[tuple[int, int], int] = {
    (mp3_q, enc_q): level
    for mp3_q, row in enumerate(_C07_ROWS, start=1)
    for enc_q, level in enumerate(row, start=1)
}

# C11_v2: narrowband physical-channel proxy (VoIP, conferencing, Bluetooth HFP, analogue). Submode ids as
# used by the bank builder; every submode includes an 8 kHz resample round trip.
C11_V2_SUBMODES: dict[int, dict] = {
    1: {"name": "C11_voip_plc",
        "chain": "8 kHz round trip; 2-10 % of 20 ms frames replaced by repeat-with-crossfade (65 %) or "
                 "near-silence (35 %); 300-3400 Hz band-pass"},
    2: {"name": "C11_teams_nc",
        "chain": "room impulse response; MUSAN noise at 6-18 dB SNR; 8 kHz round trip; spectral-gate "
                 "noise suppression"},
    3: {"name": "C11_bt_hfp",
        "chain": "8 kHz round trip; 300-3400 Hz band-pass; quadratic and cubic Hammerstein non-linearity; 8-bit mu-law"},
    4: {"name": "C11_analog_reverb",
        "chain": "room impulse response; MUSAN noise at 8-20 dB SNR; 8 kHz round trip; 300-3400 Hz "
                 "band-pass; gain drift 0.75-1.25"},
}

# Neural codec conditions rendered for training. EnCodec bandwidths are in kbit/s.
ENCODEC_48K_BANDWIDTH_KBPS = {1: 3.0, 2: 6.0, 3: 12.0, 4: 24.0}
SNAC_24K_KBPS = 0.98
SPEECHTOKENIZER_N_Q = (4, 6, 8)  # 0.5 kbit/s per quantiser level
TRAIN_NEURAL_CODECS = ("encodec_48k", "snac_24k", "speechtokenizer")
# Held out of training so they can serve as unseen-codec evaluation conditions.
HELD_OUT_NEURAL_CODECS = ("dac", "mimi")
