# Real-time voice spoofing detection: ASVspoof 5 ensembles, codec-aware calibration and sealed confirmation

This repository releases inference, calibration and evaluation code for two frozen voice spoofing
countermeasures built for 4 s windows of narrowband-to-wideband telephony audio, together with the
evaluation record of a sealed comparison between them. **V14** is a three-member ensemble of
LoRA-adapted self-supervised detectors (XLS-R-300M and WavLM-Large) fused by a BOSARIS-style ridge
calibrator; it remains the ASVspoof 5 champion in this project. **V16** shares one WavLM-Large between
two heads, swaps the XLS-R Nes2Net-X member for a second WavLM head, and calibrates with a
quality-routed mixture of experts. V16 was confirmed on three sealed panels under pre-registered
gates: it passed on external In-the-Wild audio, failed on both in-domain ASVspoof 5 panels, and raised
actDCF everywhere. We report both outcomes and treat V16 as a rejected replacement. The project also
documents several negative results (V10, V11, V15) and a post-mortem of how V14 was selected.

Training code, audio and datasets are not part of this repository. See [Model weights](#model-weights).

## Headline result: sealed confirmation, V14 vs V16

Detection cost is ASVspoof 5 Track 1: pi_spoof 0.05, C_miss 1, C_fa 10. actDCF is evaluated at the
frozen threshold 0.6418538861723947 = ln(1.9) for both systems. Lower is better everywhere.

| Panel | System | minDCF | EER (%) | actDCF |
|---|---|---|---|---|
| eval_18k (18,000 utt, 737 spk) | V14 | 0.05255 | 2.042 | 0.08908 |
| eval_18k | V16 | 0.05477 | 2.150 | 0.12390 |
| F1 (24,000 utt, 737 spk) | V14 | 0.04805 | 1.725 | 0.08436 |
| F1 | V16 | 0.04849 | 1.800 | 0.12315 |
| In-the-Wild (8,000 utt, 54 spk) | V14 | 0.27318 | 9.625 | 0.44265 |
| In-the-Wild | V16 | 0.25903 | 9.150 | 0.54637 |

| Panel | minDCF(V16) - minDCF(V14) | 95% CI | p_cand_better | Registered gate |
|---|---|---|---|---|
| eval_18k | +0.00222 | [-0.00066, +0.00467] | 0.058 | FAIL |
| F1 | +0.00044 | [-0.00122, +0.00277] | 0.205 | FAIL |
| In-the-Wild | -0.01415 | [-0.02681, -0.00365] | 0.997 | PASS |

`p_cand_better` is the fraction of 1,000 paired, speaker-clustered bootstrap draws (seed 1337, at least
950 valid, minDCF re-optimised on every draw) in which candidate minus baseline minDCF is below zero. It
is not a p-value.

Reading the table honestly: V16 is not better in-domain, its actDCF is worse on every panel (calibration
drift from the softmin_moe calibrator), and its gain on In-the-Wild rests on 54 speakers. The hard-codec
gains that motivated V16 (C04 -16.8%, C07 -22.9% minDCF) hold on eval_18k only; on F1 they are -0.9% and
-0.8%. On eval_18k, uncompressed audio, C01, C02 and C05 exceed the pre-registered 1.10x subgroup margin.
eval_18k has been inspected since V8 and is held-out-informed; F1 and In-the-Wild are the cleaner
confirmations. Details: [technical report](docs/technical_report.md).

*Footnote: sealed confirmation of V16 against V14 (one candidate score file per panel, no retuning); `results/headline.json`. The V14
baselines on F1 and In-the-Wild come from V16-side reference runs with the `shared_xlsr_trio_fp16`
deployment variant; the V14 eval_18k baseline is the archived Stage 5 score file.*

![Per-codec minDCF, V14 vs V16, on eval_18k and F1](docs/figures/fig3_per_codec_min_dcf.png)

*Per-codec minDCF on the two in-domain panels. The C04 and C07 gains on eval_18k almost vanish on F1;
`*` marks codecs where V16 exceeds 1.10x the V14 minDCF.*

## Deploy budget (single T4, FP16, matched protocol)

Same 50-clip manifest, 5 runs x 50 clips, FLAC decode excluded. p95 is the maximum of the 5 per-run p95
values. Peak memory is peak allocated, in GB (10^9 bytes). Gates: 250 ms latency, 2.0 GB.

| System | p95 (ms) | Median-of-run p95 (ms) | Mean (ms) | Peak (GB) | Gate |
|---|---|---|---|---|---|
| V14 trio | 176.65 | 167.59 | 162.37 | 2.0484 | VRAM fails |
| V16 | 172.39 | 171.23 | 162.44 | 1.4488 | pass |

The latency ordering flips with the statistic, so the speed difference is inconclusive. The memory
difference is real: the V14 trio holds two XLS-R copies and one WavLM in memory and exceeds the gate, V16
shares one WavLM. The Stage 5 figure of 201.14 ms for V14 is the sum of three per-member mean latencies
measured separately on random input; it is not a p95 and is not comparable to the rows above.

*Footnote: deploy bench reports, `results/deploy_bench.json`.*

## Architecture

```mermaid
flowchart LR
    A[audio, 16 kHz] --> W[up to 4 windows of 4 s]
    W --> B1[XLS-R-300M + LoRA, copy 1]
    W --> B3[XLS-R-300M + LoRA, copy 2]
    W --> B2[WavLM-Large + LoRA]
    B1 --> H1[SLS-AASIST]
    B3 --> H3[Nes2Net-X]
    B2 --> H2[MHFA-Disp]
    H1 & H2 & H3 --> M1[window mean, mil_alpha blend]
    M1 --> C1[BOSARIS ridge fusion]
    C1 --> T1[LLR vs 0.6418538861723947]
```
V14 (above): three members with separate backbone copies for the two XLS-R heads, linear fusion. V16 (below): one frozen WavLM-Large
with two LoRA MHFA-Disp slots plus an XLS-R SLS-AASIST soup, calibrated by quality routing.
```mermaid
flowchart LR
    A[audio] --> Q[7 quality features of first 4 s]
    A --> W[windows] --> S[shared frozen WavLM-Large: two LoRA MHFA-Disp slots]
    W --> X[XLS-R-300M + SLS-AASIST soup]
    S & X --> F[standardise + soft-min feature]
    Q --> R[router over 5 groups]
    F --> G[per-group affine calibrators]
    R --> G --> L[LLR vs 0.6418538861723947]
```

## Repository layout

```
src/rvsd/audio/        window selection, short-clip tiling, resampling
src/rvsd/models/       AttnLoraLinear, MHFA-Disp, SLS-AASIST, Nes2Net-X, shared-WavLM dual head
src/rvsd/calibration/  ridge fusion, softmin_moe, quality features
src/rvsd/codecs/       eval codec names and expected encoders (C01-C11)
src/rvsd/inference/    Ensemble loader (hash-checked bundles) and rvsd-score
src/rvsd/evaluation/   EER, minDCF, actDCF, Cllr, paired speaker bootstrap, rvsd-eval
src/rvsd/configs/      v14 and v16 ensemble definitions and frozen calibrators (packaged)
scripts/               latency bench, W&B artifact download
tests/                 metric, calibration, windowing and bundle tests
docs/                  technical report, methodology, ablations, reproducibility, figures
results/               scrubbed tables read by the docs and figures
```

The package covers inference, calibration and evaluation only. Training code is not released.

## Installation

```bash
pip install -e .            # torch, torchaudio, transformers, soundfile, numpy, scipy, pyyaml
pip install -e '.[wandb]'   # only to download weights
pip install -e '.[dev]'     # pytest, ruff
```

## Quickstart

```bash
rvsd-score --bundle bundles/v16 --system v16 sample.flac
rvsd-score --bundle bundles/v14 --system v14 --json a.flac b.flac

rvsd-eval --scores v14_scores.csv --labels labels.csv --speaker-col speaker_id \
          --compare v16_scores.csv --n-boot 1000 --seed 1337
```

Scores are LLRs with higher meaning spoof; the decision is `llr >= 0.6418538861723947`. Every checkpoint,
calibrator and lock file is verified against its SHA-256 from `src/rvsd/configs/` before use. The backbones are
resolved from the Hugging Face hub by name on first use.

## Model weights

No weights are stored in this repository. They are W&B model artifacts in a private project and are
available on request for research use (derived weights inherit the dataset terms; see `NOTICE`). Artifact
references:

- `sih-telephoney-audio-deepfake-detection/realtime-voice-deepfake-detection-models/v14-ensemble:v0`
- `sih-telephoney-audio-deepfake-detection/realtime-voice-deepfake-detection-models/v16-ensemble:v0`

```python
import wandb

api = wandb.Api()
art = api.artifact("sih-telephoney-audio-deepfake-detection/realtime-voice-deepfake-detection-models/v16-ensemble:v0")
bundle_dir = art.download(root="bundles/v16")
```

Training and evaluation runs (114 runs, V6 to V16) are archived at [https://wandb.ai/sih-telephoney-audio-deepfake-detection/realtime-voice-deepfake-detection](https://wandb.ai/sih-telephoney-audio-deepfake-detection/realtime-voice-deepfake-detection).
The project is currently private at the W&B team level; access is available on request. See
[docs/reproducibility.md](docs/reproducibility.md) for which runs were reconstructed from logs.

## Documentation

- [Technical report](docs/technical_report.md): system, data, protocol, results, limitations
- [Methodology](docs/methodology.md): metric definitions, bootstrap, gates and decision rules
- [Experiments and ablations](docs/experiments_and_ablations.md): V5 to V16, including NO_KEEP runs
- [Reproducibility](docs/reproducibility.md): environment, panel construction, frozen hashes
- Figures: `docs/figures/` (regenerate with `python docs/figures/make_figures.py`)

## Results disclaimer

The numbers describe these two systems on these panels under this cost model. They are not a statement
about production security, other languages, other codecs, or attackers that adapt to the detector.
eval_18k is held-out-informed, In-the-Wild has 54 speakers, and both systems share SSL pretraining
whose corpora are not traceable. Latency and memory were measured on one GPU class with one manifest.

## Citation

```bibtex
@misc{kaistha2026rvsd,
  author       = {Kaistha, Manya},
  title        = {Real-time voice spoofing detection: ASVspoof 5 ensembles, codec-aware calibration and sealed confirmation},
  year         = {2026},
  howpublished = {\url{https://github.com/manyakaistha/realtime-voice-spoof-detection}},
  note         = {Software and evaluation record}
}
```

## License

Code: MIT (see `LICENSE`). Third-party model and dataset terms are listed in `NOTICE` and apply to any
weights derived from them.
