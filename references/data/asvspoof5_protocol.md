# ASVspoof 5 Corpus Protocol & Attack Taxonomy

## 1. Corpus Overview & Architecture Role

The ASVspoof 5 track-1 dataset forms the exclusive empirical foundation for the V6 deepfake detector. Prior iterations (V1–V5) relied on heterogeneous or single-generator datasets (such as Chatterbox-only in V5), which failed to evaluate true out-of-distribution generalization. ASVspoof 5 is structured with disjoint canonical partitions across speakers, utterance IDs, and generation attacks.

### Raw Corpus Dimensions & On-Disk Footprint
- **Total Uncompressed Size**: ~142.5 GiB
  - **Train Partition** (`train/flac_T`): ~37.3 GiB
  - **Dev Partition** (`dev/flac_D`): ~19.6 GiB
  - **Eval Partition** (`eval/flac_E_eval`): ~85.6 GiB
- **Audio Format**: FLAC, 16 kHz native sampling rate, 16-bit linear PCM, single-channel mono.
- **Protocol Location**: `audio_deepfake_datasets/ASVspoof_5/protocols/`

---

## 2. Canonical Partition Contracts

The corpus enforces mathematical separation across three distinct operational splits. In V6, these boundaries are treated as frozen technical contracts.

| Partition | Protocol Filename | Audio Subdirectory | Attacks Present | Unique Speakers | Codec Conditions | Operational Role |
|---|---|---|---|---|---|---|
| **Train** | `ASVspoof5.train.tsv` | `train/flac_T/` | **A01–A08** (8) | 400 | None (`-`) | Model parameter fitting |
| **Dev** | `ASVspoof5.dev.track_1.tsv` | `dev/flac_D/` | **A09–A16** (8) | 785 | None (`-`) | Model selection & hyperparameter tuning (**Unseen Attacks & Speakers**) |
| **Eval** | `ASVspoof5.eval.track_1.tsv` | `eval/flac_E_eval/` | **A17–A32** (16) | 737 | **C01–C11** (11 codecs across ~75% rows) | Final benchmarking (**Unseen Attacks, Speakers & Codecs**) |

### Cross-Partition Independence Verification
Empirically validated directly against protocol files and manifest outputs:
```text
train ∩ dev   -> speaker overlap: 0 | utterance overlap: 0 | attack overlap: 0
train ∩ eval  -> speaker overlap: 0 | utterance overlap: 0 | attack overlap: 0
dev ∩ eval    -> speaker overlap: 0 | utterance overlap: 0 | attack overlap: 0
```

---

## 3. Protocol Schema Specification

Raw protocol files are tab/space-separated TSVs with 10 fixed column positions:

| Column Index | Field Name | Type | Value Range / Example | Semantic Contract & Usage |
|---|---|---|---|---|
| `0` | `speaker_id` | `str` | e.g. `spk_0012` | Speaker identifier. Used for stratified capping and cross-split disjointness gating. |
| `1` | `utt_id` | `str` | e.g. `T_0001234` | Unique utterance identifier. Determines FLAC filename (`<utt_id>.flac`). |
| `2` | `gender` | `str` | `M`, `F` | Speaker biological gender annotation. |
| `3` | `codec_id` | `str` | `-`, `C01`–`C11` | Compression algorithm applied. `-` in train/dev; C01–C11 in eval. |
| `4` | `codec_quality` | `str` | e.g. `64kbps`, `-` | Codec bitrate/parameter indicator. |
| `5` | `source_utt` | `str` | e.g. `T_0000045`, `-` | Pre-codec source utterance ID (eval partition only). |
| `6` | `acoustic_condition` | `str` | `-`, `AC1`, `AC2`, `AC3` | **CRITICAL AUDIT-ONLY FIELD**. Perfect label leak (see below). |
| `7` | `attack_id` | `str` | `A01`–`A32`, `-` | Attack generator code. Empty string/`-` for bona fide audio. |
| `8` | `label` | `str` | `bonafide`, `spoof` | Ground truth target class. Mapped to binary integers (0/1). |
| `9` | `unused` | `str` | `-` | Reserved padding column in protocol. Ignored. |

---

## 4. Critical Negative Invariant: Acoustic Condition Leakage

> [!CAUTION]
> **NEGATIVE INVARIANT**: `acoustic_condition` MUST NEVER BE FED AS AN INPUT OR EXTRACTION FEATURE TO ANY MODEL COMPONENT.
> 
> **Mathematical Proof / Root Cause**:
> In 100% of rows across all ASVspoof 5 partitions:
> - For all bona fide audio ($label = 0$): `acoustic_condition == "-"` ($p = 1.0000$).
> - For all spoof audio ($label = 1$): `acoustic_condition \in {"AC1", "AC2", "AC3"}` ($p = 1.0000$).
>
> Any model that has access to this column or metadata features derived from it will achieve 0.00% EER by memorizing whether the string is `"-"` or `"AC*"`, completely bypassing acoustic representation learning. The field is retained in CSV manifests strictly for downstream statistical stratification audits.

---

## 5. Comprehensive Attack Taxonomy & Generator Mapping

The attacks span Text-to-Speech (TTS), Zero-Shot Voice Cloning (CLONE), Voice Conversion (VC), and Adversarial Perturbations. The taxonomy below follows the official ASVspoof 5 specification (arXiv:2502.08857, Table 2).

### Attack Mapping Table

| Attack Code | Partition | Family Class | Generator System / Architecture | Architectural Family Details |
|---|---|---|---|---|
| **A01** | Train | `CLONE` | Glow-TTS | Normalizing Flow-based zero-shot cloning TTS |
| **A02** | Train | `CLONE` | Glow-TTS | Variant configuration of Glow-TTS |
| **A03** | Train | `CLONE` | Glow-TTS | Variant configuration of Glow-TTS |
| **A04** | Train | `CLONE` | Grad-TTS | Diffusion probabilistic model for TTS |
| **A05** | Train | `CLONE` | Grad-TTS | Variant configuration of Grad-TTS |
| **A06** | Train | `CLONE` | Grad-TTS | Variant configuration of Grad-TTS |
| **A07** | Train | `CLONE` | FastPitch | Fully-parallel pitch-predicting feedforward TTS |
| **A08** | Train | `CLONE` | VITS | Variational Inference with adversarial learning end-to-end |
| **A09** | Dev | `UNLABELED` | ToucanTTS | Modular TTS; zero-shot cloning unconfirmed, left unlabeled |
| **A10** | Dev | `UNLABELED` | ToucanTTS | Modular TTS variant; zero-shot cloning unconfirmed |
| **A11** | Dev | `TTS` | Tacotron2 | Autoregressive sequence-to-sequence model |
| **A12** | Dev | `TTS` | Unit-selection | Concatenative concatenator from recorded speech units |
| **A13** | Dev | `VC` | StarGAN-ZSVC | Multi-domain zero-shot voice conversion via GAN |
| **A14** | Dev | `CLONE` | YourTTS | Zero-shot multi-speaker text-to-speech |
| **A15** | Dev | `VC` | CycleGAN-based | Unpaired cycle-consistent adversarial voice conversion |
| **A16** | Dev | `VC` | Disentanglement | Feature disentanglement representation conversion |
| **A17** | Eval | `TTS` | ZMM-TTS | Neural HMM/Deep statistical parametric TTS |
| **A18** | Eval | `ADVERSARIAL`| Malafide | Optimization-based adversarial acoustic perturbation |
| **A19** | Eval | `TTS` | MaryTTS | Java-based open-source modular TTS system |
| **A20** | Eval | `ADVERSARIAL`| Malafide | Targeted adversarial noise against feature extractors |
| **A21** | Eval | `TTS` | ToucanTTS-variant | Fast pitch/energy conditioned synthesis |
| **A22** | Eval | `TTS` | ToucanTTS-variant | Parameterized accent/prosody variant |
| **A23** | Eval | `ADVERSARIAL`| Malafide | Transferable universal adversarial perturbation |
| **A24** | Eval | `VC` | RNN-CNN-PPG | Phonetic Posteriorgram-driven voice conversion |
| **A25** | Eval | `VC` | DiffVC | Diffusion-based non-parallel voice conversion |
| **A26** | Eval | `VC` | Disentanglement-var| Latent bottleneck speech representation conversion |
| **A27** | Eval | `ADVERSARIAL`| Malacopula | Copula-based distribution perturbation |
| **A28** | Eval | `CLONE` | YourTTS-pretrained | Zero-shot cloning checkpoint trained on external corpora |
| **A29** | Eval | `CLONE` | XTTS | Multi-lingual zero-shot voice cloning autoregressive model |
| **A30** | Eval | `ADVERSARIAL`| Malafide+Malacopula| Hybrid multi-stage adversarial perturbation |
| **A31** | Eval | `ADVERSARIAL`| Malacopula | High-entropy copula perturbation |
| **A32** | Eval | `ADVERSARIAL`| Malacopula | Extreme perturbation threshold setting |

---

## 6. Evaluation Codec Conditions (C01–C11)

The evaluation partition incorporates 11 real-world transmission and storage compression codecs. Because train and dev partitions feature zero codecs, models without channel/codec augmentation suffer extreme out-of-domain degradation at evaluation time.

| Codec ID | Compression Scheme / Container | Typical Bitrate / Target Bandwidth | Telephony / Transmission Relevance |
|---|---|---|---|
| **C01** | AAC-LC | 32–64 kbps | Modern streaming & VoIP mobile apps |
| **C02** | AAC-LD | 48–64 kbps | Low-delay interactive communication |
| **C03** | AMR-NB | 4.75–12.2 kbps | 2G/3G Cellular voice telephony |
| **C04** | AMR-WB (G.722.2) | 6.60–23.85 kbps | HD Voice over LTE (VoLTE) / 3G |
| **C05** | G.711 A-law | 64 kbps (log PCM) | PSTN legacy telephony (Europe / International) |
| **C06** | G.711 $\mu$-law | 64 kbps (log PCM) | PSTN legacy telephony (North America / Japan) |
| **C07** | G.722 | 64 kbps (SB-ADPCM) | Wideband VoIP / IP conferencing |
| **C08** | G.726 | 32 kbps (ADPCM) | DECT cordless telephony & trunking |
| **C09** | Opus (Narrowband) | 8–12 kbps | Modern low-bandwidth WebRTC |
| **C10** | Opus (Wideband) | 16–24 kbps | WebRTC / Discord / VoIP default |
| **C11** | MP3 (MPEG-1 Layer 3) | 64–128 kbps | General consumer audio sharing & storage |
