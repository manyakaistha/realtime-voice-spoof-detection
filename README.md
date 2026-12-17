<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/readme_hero_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/figures/readme_hero_light.svg">
  <img alt="Real-time voice spoofing detection generative acoustic field hero banner" src="docs/figures/readme_hero_dark.svg" width="100%">
</picture>

<br/>

[![Technical Report](https://img.shields.io/badge/Technical_Report-Read_Monograph-e53b35?style=flat-square)](docs/technical_report.md)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-18181b?style=flat-square&logo=python&logoColor=f2f2f2)](#quickstart)
[![License: MIT](https://img.shields.io/badge/Code-MIT-18181b?style=flat-square)](LICENSE)
[![ASVspoof 5 Track 1](https://img.shields.io/badge/Benchmark-ASVspoof_5_Track_1-1e3799?style=flat-square)](#sealed-confirmation)
[![Weights: Restricted Access](https://img.shields.io/badge/Weights-Private_W%26B_Archive-2e2e32?style=flat-square)](#model-weights-and-experiment-archive)

[**Technical Report**](docs/technical_report.md) · [**Architecture**](#system-architecture) · [**Sealed Results**](#sealed-confirmation) · [**Deployment**](#deployment-budget) · [**Quickstart**](#quickstart) · [**Reproducibility**](docs/reproducibility.md)

</div>

<br/>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/readme_telemetry_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/figures/readme_telemetry_light.svg">
  <img alt="Sealed confirmation telemetry summary: V14 wins eval_18k and F1; V16 passes In-the-Wild and fits the 2.0 GB VRAM gate" src="docs/figures/readme_telemetry_dark.svg" width="100%">
</picture>

<br/>

> **Two frozen systems, one pre-registered protocol, two documented conclusions.**
> **V14 remains the project's ASVspoof 5 champion** on both in-domain confirmation panels (`eval_18k` and `F1`) and delivers substantially better threshold calibration everywhere. **V16** cuts resident GPU memory by **29.3%** (`2.0484 GB → 1.4488 GB`) via a shared-backbone dual-head WavLM design and passes the external **In-the-Wild** gate (`minDCF 0.27318 → 0.25903`, `p_cand_better = 0.997`), but fails both ASVspoof 5 gates and raises `actDCF` on every panel at the frozen Bayes threshold. It is published as a rejected replacement with a verified architectural and calibration tradeoff.

This repository ships the **frozen inference, calibration, and statistical evaluation package** (`rvsd`), together with the scrubbed result tables and reproducible figure pipeline behind the V1–V16 record. Training scripts, datasets, and raw audio are excluded. **Model weights live in a restricted W&B project and require access approval.**

---

## System architecture

Audio is resampled to **16 kHz** and scored across up to **four evenly spaced 4-second windows** (shorter clips are extended with seam-free cross-faded tiling, `tile_short_xfa`). Frozen self-supervised front ends run in **FP16** with `AttnLoraLinear` adapters across all attention and FFN projections—fixing the Hugging Face SDPA gradient-bypass bug where standard PEFT LoRA layers receive zero gradient in WavLM—followed by **FP32** detector heads and **FP64** score calibration.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/readme_architecture_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/figures/readme_architecture_light.svg">
  <img alt="Animated dual-track architecture diagram comparing V14 BOSARIS ridge fusion against V16 shared-WavLM dual-slot inference and quality-routed softmin_moe calibration" src="docs/figures/readme_architecture_dark.svg" width="100%">
</picture>

| Dimension | V14 · Independent-Encoder Ensemble | V16 · Shared-WavLM Routed Ensemble |
| :--- | :--- | :--- |
| **SSL Backbones** | Two independent XLS-R-300M + WavLM-Large | One XLS-R-300M + **Shared WavLM-Large** (dual LoRA slots) |
| **Readout Heads** | SLS-AASIST, MHFA-Disp, Fixed Nes2Net-X | SLS-AASIST weight soup + two MHFA-Disp heads |
| **MIL Blending (`α`)** | `0.15` (AASIST, Nes2Net-X), `0.0` (WavLM) | `0.15` (AASIST soup), `0.0` (both WavLM slots) |
| **Calibration & Fusion** | Non-negative BOSARIS ridge (`λ = 5e-4`, scale `1.1995`) | 7-feature quality-routed `softmin_moe` (`β = 1.5`, 5 channel experts) |
| **Decision Rule** | `LLR >= ln(1.9) = 0.6418538861723947` | Identical frozen Bayes threshold (`ln 1.9`) |
| **Peak VRAM (T4 FP16)** | `2.0484 GB` (exceeds `2.0 GB` gate) | **`1.4488 GB`** (`−29.3%`, passes `2.0 GB` gate) |
| **Sealed Verdict** | **Reference system (ASVspoof 5)** | `CONFIRM_PASS_ITW_FAIL_18K_F1` (rejected replacement) |

For exact layer formulations, `AttnLoraLinear` mechanics, router weight matrices, and codec-bank provenance, see the **[Technical Report](docs/technical_report.md#3-system-architecture-and-mathematical-formulation)**.

---

## Sealed confirmation

Both systems, their calibrators, and the evaluation decision gates were frozen before scoring. Each sealed panel produced **one candidate score file** matched by SHA-256 with zero post-hoc retuning. All metrics follow **ASVspoof 5 Track 1** (`π_spoof = 0.05`, `C_miss = 1`, `C_fa = 10`, normaliser `0.5`); **lower is better** across all three columns.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/readme_confirmation_dark.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/figures/readme_confirmation_light.png">
  <img alt="Three-panel comparison of V14 and V16 minDCF on eval_18k, F1, and In-the-Wild" src="docs/figures/readme_confirmation_dark.png" width="100%">
</picture>

| Panel | Clips / Speakers | minDCF (`V14 → V16`) | EER (`V14 → V16`) | actDCF (`V14 → V16`) | `Cllr_min` (`V14 → V16`) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **eval_18k** *(held-out-informed)* | 18,000 / 737 | **0.05255** → 0.05477 | **2.042%** → 2.150% | **0.08908** → 0.12390 | **0.08162** → 0.08266 |
| **F1** *(sealed ASVspoof 5)* | 24,000 / 737 | **0.04805** → 0.04849 | **1.725%** → 1.800% | **0.08436** → 0.12315 | **0.07484** → 0.07699 |
| **In-the-Wild** *(sealed external)* | 8,000 / 54 | 0.27318 → **0.25903** | 9.625% → **9.150%** | **0.44265** → 0.54637 | 0.33836 → **0.32521** |

<sub>Source: [`results/headline.json`](results/headline.json). The V14 `eval_18k` row replays the archived Stage 5 score file exactly; V14 `F1` and `In-the-Wild` rows use matched V14 reference runs (`shared_xlsr_trio_fp16`). `F2_reserve` remains untouched.</sub>

### Paired bootstrap uncertainty & calibration drift

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/readme_uncertainty_dark.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/figures/readme_uncertainty_light.png">
  <img alt="Left: paired speaker-clustered 95% bootstrap intervals for V16 minus V14 minDCF. Right: minDCF to actDCF calibration loss dumbbells across all three panels." src="docs/figures/readme_uncertainty_dark.png" width="100%">
</picture>

| Panel | Δ minDCF (`V16 − V14`) | 95% Paired Speaker CI | `p_cand_better` | Relative Δ | Registered Gate |
| :--- | ---: | :--- | ---: | ---: | :--- |
| **eval_18k** | `+0.00222` | `[−0.00066, +0.00467]` | `0.058` | `+4.22%` | **FAIL** *(CI, EER, 4 codecs)* |
| **F1** | `+0.00044` | `[−0.00122, +0.00277]` | `0.205` | `+0.91%` | **FAIL** *(CI, EER, TTS, VC, C01)* |
| **In-the-Wild** | `−0.01415` | `[−0.02681, −0.00365]` | `0.997` | `−5.18%` | **PASS** *(54 speakers)* |

- Intervals use **1,000 paired speaker-clustered bootstrap draws** (`seed = 1337`), re-optimising each system's minDCF threshold per resample (1,000/1,000 valid draws on all panels).
- **`p_cand_better` is the empirical fraction of draws with `Δ < 0`; it is not a p-value** and does not model shared SSL pretraining correlation.
- Although V16 matches V14 in discrimination (`Cllr_min`) in-domain and beats it on In-the-Wild, `softmin_moe` introduces severe **calibration drift** at the frozen threshold `ln(1.9)`, inflating spoof acceptance across every panel (`8.43% → 12.20%` on `eval_18k`, `7.82% → 11.89%` on `F1`, `39.33% → 51.55%` on `In-the-Wild`).

### Per-codec subgroup transfer

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/readme_codecs_dark.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/figures/readme_codecs_light.png">
  <img alt="Heatmap of relative minDCF changes across Raw audio and codecs C01 through C11 on eval_18k and F1" src="docs/figures/readme_codecs_dark.png" width="100%">
</picture>

The hard neural-codec improvements that motivated V16 on `eval_18k` (**C04 `−16.8%`**, **C07 `−22.9%`**) **shrink to noise on F1** (`−0.9%` and `−0.8%`). Meanwhile, `Raw`, `C01`, `C02`, and `C05` breach the registered `1.10×` subgroup regression margin on `eval_18k`, and `C01` breaches it on both panels. Full per-codec `minDCF` and `actDCF` tables appear in [Section 6.3 of the Technical Report](docs/technical_report.md#63-per-codec-discrimination-and-calibration-loss).

---

## Deployment budget

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/readme_deployment_dark.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/figures/readme_deployment_light.png">
  <img alt="Matched single NVIDIA T4 FP16 latency and peak allocated VRAM comparison between V14 and V16" src="docs/figures/readme_deployment_dark.png" width="100%">
</picture>

| Single NVIDIA T4 · FP16 (`5 × 50` clips, identical manifest) | V14 Trio (`default_trio_fp16`) | V16 (`shared_wavlm_trio_fp16`) | Shared-XLS-R *(bench only)* |
| :--- | ---: | ---: | ---: |
| **Max per-run p95 latency** | `176.65 ms` | `172.39 ms` | `179.63 ms` |
| **Median of per-run p95 values** | `167.59 ms` | `171.23 ms` | `168.70 ms` |
| **Mean latency** | `162.37 ms` | `162.44 ms` | `159.42 ms` |
| **Peak allocated GPU memory** *(decimal GB)* | `2.0484 GB` | **`1.4488 GB`** | `1.4485 GB` |
| **Release gate (`≤ 250 ms` p95 & `≤ 2.0 GB`)** | Fails VRAM | **Pass** | Pass *(not shipped)* |

- Both systems clear the `250 ms` latency budget comfortably, but **latency ordering reverses between max-p95 and median-p95**, so the speed difference is **inconclusive**.
- Timings cover decoded PCM to calibrated LLR (including V16's live 7-feature quality routing); **FLAC decoding (`101.54 ms` p95 separately) is excluded**. Source: [`results/deploy_bench.json`](results/deploy_bench.json).

### Runtime optimization & memory footprint

Beyond the frozen T4 baseline above, `rvsd` implements exact, FP32-parity (`atol <= 1e-5`) runtime and memory optimizations in [`src/rvsd/`](src/rvsd):

- **LoRA weight folding (`AttnLoraLinear.merge()` / `merge_lora()`):** In eval mode, folds `(lora_B @ lora_A) * scaling` into `base_layer.weight` in FP32 (`optimize=True`, default), eliminating 144 low-rank forward branches and dynamic `.weight` recomputation per backbone while auto-unmerging on `.train(True)` or `load_state_dict`.
- **Generalized backbone sharing (`SharedBackboneDualHead`):** `Ensemble.from_bundle(..., share_backbones=True)` pairs any remaining same-backbone members (such as V14's two `XLS-R-300M` detectors) onto one SHA-256-verified frozen base, matching the `shared_xlsr_trio_fp16` footprint (`1.4485 GB` T4 FP16 peak VRAM, **−29.3%** vs. `2.0484 GB`).
- **Unmasked head fast paths & fused reductions:** `MHFADispBackend`, `SLSAASISTBackend`, and `FixedNes2NetXBackend` skip `masked_fill`, mask pooling, and `key_padding_mask` whenever all frames are valid (the common 4 s `tile_short_xfa` path), while `MHFADispBackend` replaces strided `std()` with mean-centered squared dispersion and `bmm`/`einsum` pooling.
- **Device-dispatched `PerLayerNormStack`:** Uses single-pass vectorized `F.layer_norm` + cached affine tensors on CUDA / `torch.compile`, and cache-resident per-layer normalization on CPU/MPS.
- **Audio & pipeline throughput:** `@lru_cache` resamplers (`_get_resampler`), precomputed spectral constants in [`quality_features.py`](src/rvsd/calibration/quality_features.py) with prefix-only `host_pcm`, single-step `tile_short_xfa` tiling, and cross-file window packing + `ThreadPoolExecutor` audio prefetch in `Ensemble.score_files(batch_size=16, num_workers=...)`.

| Component Micro-Benchmark *(Apple M4 `arm64`, PyTorch `2.6.0` / `2.14.0`, alternating A/B)* | Baseline → Optimized | Verified Speedup | Max Parity Diff |
| :--- | ---: | ---: | ---: |
| `AttnLoraLinear` 24-layer (`fwd + .weight`, MPS) | `29.84 → 14.26 ms` | **2.09×** | `1.3e-7` |
| `AttnLoraLinear` 24-layer (`fwd + .weight`, CPU) | `43.49 → 28.80 ms` | **1.51×** | `2.3e-7` |
| `AttnLoraLinear` 144-module 6-proj stack (CPU) | `881.17 → 347.82 ms` | **2.53×** | `≤ 1e-5` |
| `MHFADispBackend` (`[4, 25, 199, 1024]`; dispersion std `71.70 → 6.47 ms`, **11.08×**) | `98.48 → 16.57 ms` | **5.94×** | `≤ 1e-5` |
| `SLSAASISTBackend` (`[4, 25, 199, 1024]`, unmasked fast path) | `12.06 → 8.58 ms` | **1.41×–1.42×** | `≤ 1e-5` |
| `FixedNes2NetXBackend` (`[4, 25, 199, 1024]`, unmasked fast path + `einsum`) | `26.20 → 22.00 ms` | **1.19×** | `≤ 1e-5` |
| `PerLayerNormStack` (25 layers, CPU device-dispatch vs. naive stack) | `6.74 → 4.98 ms` | **1.35×** | `≤ 1e-6` |
| `Ensemble.score_files` (16 × 48 kHz FLACs, `batch_size=16, num_workers=4` vs `1, 0`) | `108.64 → 48.56 ms` | **2.24×** | `≤ 1e-6` |
| `ModelEMA.update` (300 LoRA/head tensors, MPS `_foreach_*`, training pipeline) | `49.10 → 12.56 ms` | **3.91×** | — |

<sub>The T4 table above reports the frozen T4 FP16 deployment benchmarks (`results/deploy_bench.json`); the component table reports alternating A/B micro-benchmarks measured on Apple M4 (CPU/MPS). All <strong>95 offline tests</strong> (`PYTHONPATH=src pytest -q`, including 23 parity tests in [`tests/test_optimizations.py`](tests/test_optimizations.py)) pass with FP32 parity `≤ 1e-5` and exact frozen `state_dict` key preservation.</sub>

---

## Quickstart

### 1. Install the inference & evaluation package

```bash
git clone https://github.com/manyakaistha/realtime-voice-spoof-detection.git
cd realtime-voice-spoof-detection
pip install -e '.[wandb]'
```

Requires **Python 3.11+**, PyTorch, torchaudio, and transformers. Pretrained Hugging Face backbones (`facebook/wav2vec2-xls-r-300m`, `microsoft/wavlm-large`) download automatically on first use.

### 2. Download a frozen model bundle

Once granted access to the private W&B model project, authenticate and pull a verified bundle:

```bash
wandb login
python scripts/download_wandb_artifact.py \
  --entity sih-telephoney-audio-deepfake-detection \
  --project realtime-voice-deepfake-detection-models \
  --artifact v14-ensemble:v0 \
  --out bundles/v14
```

Use `--artifact v16-ensemble:v0 --out bundles/v16` for the V16 candidate bundle.

### 3. Score audio & run paired statistical evaluation

```bash
# Score one or more audio files (SHA-256 verified against packaged YAML digests before load)
rvsd-score --bundle bundles/v14 --system v14 sample.flac
rvsd-score --bundle bundles/v14 --system v14 --json a.flac b.flac

# Paired speaker-clustered bootstrap comparison on score CSVs (FP64, NumPy-only)
rvsd-eval --scores v14_scores.csv --labels labels.csv --speaker-col speaker_id \
  --compare v16_scores.csv --n-boot 1000 --seed 1337
```

Or invoke the Python inference API directly with LoRA weight merging (`optimize=True`), generalized same-backbone sharing (`share_backbones=True`), and batched, prefetched file scoring:

```python
from rvsd.inference import Ensemble

ens = Ensemble.from_bundle(
    "bundles/v14",
    "v14",
    optimize=True,          # enables CUDA TF32/cuDNN + folds LoRA deltas via merge_lora()
    share_backbones=True,   # shares one frozen XLS-R-300M base across AASIST & Nes2Net-X
)
scores = ens.score_files(paths, batch_size=16, num_workers=4)
```

Outputs are calibrated **log-likelihood ratios (LLRs)** where higher means more likely spoof; the frozen operating decision is `llr >= 0.6418538861723947` (`ln 1.9`). Every checkpoint, calibrator, and lock file is checked against its SHA-256 digest before inference runs.

---

## Experimental record (V1–V16)

The project spans **16 research iterations**, documented in full—including negative results (`V10`, `V11`, `V15`), early watermark and speaker-overlap confounds (`V5`), the `AttnLoraLinear` gradient-bypass discovery (`V8 → V9 → V14`), and the **V14 selection post-mortem** showing that the development proxy ranked the three ensemble members in exact reverse of their held-out order (`Spearman ρ = −1.0`, `n = 3`).

<details>
<summary><strong>Expand longitudinal progression across evaluation panels (V6–V16)</strong></summary>

<br/>

![Six-panel experimental progression from V6 to V16; each subplot uses one panel and metric and is not comparable across panels](docs/figures/fig4_evolution.png)

<sub>Source: [`results/evolution.csv`](results/evolution.csv). Hollow markers indicate `NO_KEEP` candidates. Versions evaluated under different protocols are plotted on separate axes and must not be read as a single curve. See [`docs/experiments_and_ablations.md`](docs/experiments_and_ablations.md) for the full per-version ledger.</sub>

</details>

---

## Model weights and experiment archive

Model weights are excluded from Git and hosted in the private W&B model project [`realtime-voice-deepfake-detection-models`](https://wandb.ai/sih-telephoney-audio-deepfake-detection/realtime-voice-deepfake-detection-models) (available on request for research use; derived weights inherit upstream dataset terms—see [`NOTICE`](NOTICE)).

| Bundle | Exact W&B Artifact Reference | Resident Footprint |
| :--- | :--- | :--- |
| **V14 (Champion)** | `sih-telephoney-audio-deepfake-detection/realtime-voice-deepfake-detection-models/v14-ensemble:v0` | `2.0484 GB` (T4 FP16) |
| **V16 (Cross-domain study)** | `sih-telephoney-audio-deepfake-detection/realtime-voice-deepfake-detection-models/v16-ensemble:v0` | `1.4488 GB` (T4 FP16) |

The private [W&B experiment archive](https://wandb.ai/sih-telephoney-audio-deepfake-detection/realtime-voice-deepfake-detection?nw=pe6aa4v13yf) records **114 runs** from V6 through V16 (89 replayed from offline logs, 25 reconstructed from saved histories and ledgers; 4,054 history rows), organized into four saved workspace views: [Overview](https://wandb.ai/sih-telephoney-audio-deepfake-detection/realtime-voice-deepfake-detection?nw=pe6aa4v13yf), [Sealed Confirmation & Calibration](https://wandb.ai/sih-telephoney-audio-deepfake-detection/realtime-voice-deepfake-detection?nw=uumnvuyn6ro), [SSL Training Curves (V14–V16)](https://wandb.ai/sih-telephoney-audio-deepfake-detection/realtime-voice-deepfake-detection?nw=23q3v4og5p6), and [Legacy V9–V12 Per-Attack EER](https://wandb.ai/sih-telephoney-audio-deepfake-detection/realtime-voice-deepfake-detection?nw=93jartf1haw).

<details>
<summary><strong>Regenerate all graphics, figures, and unit tests locally</strong></summary>

```bash
# Run package tests (metrics, windowing, calibration, models, quality features, optimization parity, bundle checks)
pip install -e '.[dev]'
PYTHONPATH=src pytest -q

# Regenerate animated SVGs, README charts, and all 8 technical report figures from results/
pip install matplotlib numpy
python docs/figures/make_animated_graphics.py
python docs/figures/make_readme_figures.py
python docs/figures/make_figures.py
```

All figure scripts read exclusively from `results/` and packaged calibrator configs; they never re-run model inference.

</details>

---

## Repository map

| Path | Description |
| :--- | :--- |
| [`docs/technical_report.md`](docs/technical_report.md) | **Full research monograph**: mathematical formulations, calibrator anatomy, sealed results, post-mortem, and threats to validity |
| [`docs/methodology.md`](docs/methodology.md) | ASVspoof 5 Track 1 cost model, paired speaker bootstrap, subgroup bounds, and registered decision rules |
| [`docs/experiments_and_ablations.md`](docs/experiments_and_ablations.md) | Complete V1–V16 developmental history, negative results, and V14 selection post-mortem |
| [`docs/reproducibility.md`](docs/reproducibility.md) | Environment pins, full SHA-256 manifest table, panel construction rules, and W&B archive notes |
| [`src/rvsd/`](src/rvsd) | Modular package: audio windowing, `AttnLoraLinear`, `SharedBackboneDualHead` / `SharedWavLMDualHead`, detector heads, calibrators, CLI |
| [`results/`](results) | Scrubbed JSON/CSV measurement tables backing every table and figure |
| [`tests/`](tests) | **95 offline unit & parity tests** (`PYTHONPATH=src pytest -q`, including 23 optimization parity tests in [`tests/test_optimizations.py`](tests/test_optimizations.py); 7 bundle tests run when `RVSD_BUNDLE_DIR` is set) |

---

## Scope and limitations

- `eval_18k` has been inspected since V8 and is **held-out-informed**; `F1` and `In-the-Wild` provide cleaner confirmations, and `F2_reserve` remains untouched.
- `In-the-Wild` contains 54 speakers and mostly uncoded audio; both ensembles share SSL backbones whose pretraining corpora are not traceable.
- Deployment measurements cover a single GPU class (NVIDIA T4, FP16), one 50-clip manifest, and separate benchmark sessions; they do not establish performance on unseen languages, unmodeled codecs, or adaptive attacks.
- Read [Section 10 (Threats to Validity & Limitations)](docs/technical_report.md#10-threats-to-validity-limitations-and-open-hypotheses) before extrapolating these results outside the registered study.

## Citation

```bibtex
@misc{kaistha2026rvsd,
  author       = {Kaistha, Manya},
  title        = {Codec-Aware SSL Ensembles for Real-Time Voice Spoofing Detection: A Sealed Comparison of Two Frozen Systems on ASVspoof 5},
  year         = {2026},
  howpublished = {\url{https://github.com/manyakaistha/realtime-voice-spoof-detection}},
  note         = {Software, technical monograph, and sealed evaluation record}
}
```

## License

Code is released under the **MIT License** ([`LICENSE`](LICENSE)). Third-party pretrained backbones, neural codecs, and corpus terms are documented in [`NOTICE`](NOTICE) and govern any derived model weights.
