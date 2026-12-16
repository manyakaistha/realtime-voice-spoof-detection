<div align="center">

# Real-time voice spoofing detection

**ASVspoof 5 ensembles · Codec-aware calibration · Sealed confirmation**

Inference, calibration, and evaluation for two frozen speech countermeasures,
with the experimental record behind their selection.

[Technical report](docs/technical_report.md) · [Quickstart](#quickstart) · [Results](#sealed-confirmation) · [Reproducibility](docs/reproducibility.md)

![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-257de0?style=flat-square)
[![License: MIT](https://img.shields.io/badge/Code-MIT-257de0?style=flat-square)](LICENSE)
[![Weights: restricted access](https://img.shields.io/badge/Weights-restricted_access-52647b?style=flat-square)](#model-weights-and-experiment-archive)

</div>

Two systems, two conclusions. **V14 remains the project's ASVspoof 5 champion.** V16 improves
cross-domain minDCF and reduces memory use, but fails both in-domain confirmation gates and raises
cost at the frozen operating threshold. It is a rejected replacement with a documented tradeoff.

![Three-panel comparison of V14 and V16 minDCF. V14 wins on eval_18k and F1; V16 wins on In-the-Wild. Each panel uses its own vertical scale.](docs/figures/readme_confirmation.png)

| | V14 · frozen champion | V16 · cross-domain study |
| :--- | :--- | :--- |
| Backbones | Two XLS-R-300M copies + WavLM-Large | XLS-R-300M + shared WavLM-Large |
| Readout | SLS-AASIST, MHFA-Disp, Nes2Net-X | SLS-AASIST soup + dual MHFA-Disp heads |
| Calibration | BOSARIS-style ridge fusion | Quality-routed `softmin_moe` |
| Confirmation | Reference system | Passes In-the-Wild; fails eval_18k and F1 |

The release contains inference, calibration, and evaluation code. Training code, datasets, and audio
are excluded. **Weights require access to the private W&B model project.**

## Quickstart

### Install

```bash
git clone https://github.com/manyakaistha/realtime-voice-spoof-detection.git
cd realtime-voice-spoof-detection
pip install -e '.[wandb]'
```

Python 3.11 or later is required. Installation includes PyTorch, torchaudio, and transformers.
The pretrained backbones download from Hugging Face on first use.

### Download a frozen bundle

After you receive model-project access, authenticate with `wandb login` and download a bundle:

```bash
wandb login
python scripts/download_wandb_artifact.py \
  --entity sih-telephoney-audio-deepfake-detection \
  --project realtime-voice-deepfake-detection-models \
  --artifact v14-ensemble:v0 --out bundles/v14
```

For V16, use `--artifact v16-ensemble:v0 --out bundles/v16`.
See [model access and artifact references](#model-weights-and-experiment-archive) for the restrictions.

### Score audio and compare systems

```bash
rvsd-score --bundle bundles/v14 --system v14 sample.flac
rvsd-score --bundle bundles/v14 --system v14 --json a.flac b.flac

# Requires score CSVs and matching labels; see the reproducibility guide.
rvsd-eval --scores v14_scores.csv --labels labels.csv --speaker-col speaker_id \
  --compare v16_scores.csv --n-boot 1000 --seed 1337
```

Scores are log-likelihood ratios. Higher means more likely spoof. The frozen decision is
`llr >= 0.6418538861723947`, or `ln(1.9)`. The loader checks every checkpoint, calibrator, and lock
file against the SHA-256 digests in the packaged configuration.

See the [reproducibility guide](docs/reproducibility.md) for the environment, score formats, and bundle checks.

## Sealed confirmation

Each system was frozen before confirmation, with one candidate score file per panel and no retuning.
The cost model is ASVspoof 5 Track 1, with `pi_spoof = 0.05`, `C_miss = 1`, and `C_fa = 10`.
Lower values are better for all three metrics.

| Panel | Clips / speakers | minDCF, V14 → V16 | EER, V14 → V16 | actDCF, V14 → V16 |
| :--- | ---: | ---: | ---: | ---: |
| eval_18k | 18,000 / 737 | **0.05255** → 0.05477 | **2.042%** → 2.150% | **0.08908** → 0.12390 |
| F1 | 24,000 / 737 | **0.04805** → 0.04849 | **1.725%** → 1.800% | **0.08436** → 0.12315 |
| In-the-Wild | 8,000 / 54 | 0.27318 → **0.25903** | 9.625% → **9.150%** | **0.44265** → 0.54637 |

Source: [sealed results](results/headline.json), plotted with
[`make_readme_figures.py`](docs/figures/make_readme_figures.py). These are archived evaluations, not new runs.
The V14 eval_18k baseline is the archived Stage 5 score file. F1 and In-the-Wild use V14 reference
runs with the `shared_xlsr_trio_fp16` deployment variant.

### Uncertainty and calibration

![Left: paired 95% bootstrap intervals for the V16-minus-V14 minDCF difference, with only In-the-Wild below zero. Right: V16 has higher actDCF on all three panels.](docs/figures/readme_uncertainty.png)

| Panel | Δ minDCF, V16 − V14 | 95% interval | `p_cand_better` | Registered gate |
| :--- | ---: | :--- | ---: | :--- |
| eval_18k | +0.00222 | [−0.00066, +0.00467] | 0.058 | Fail |
| F1 | +0.00044 | [−0.00122, +0.00277] | 0.205 | Fail |
| In-the-Wild | −0.01415 | [−0.02681, −0.00365] | 0.997 | Pass |

The intervals use 1,000 paired, speaker-clustered bootstrap draws, seed 1337, with minDCF
re-optimised on every draw. All 1,000 draws are valid on each panel.
`p_cand_better` is the fraction of draws with a negative difference. **It is not a p-value.**
The registered gates include criteria beyond the minDCF interval. See the
[methodology](docs/methodology.md) for their definitions.

The cross-domain minDCF gain does not fix calibration. V16 raises actDCF on every panel at the
frozen threshold. The In-the-Wild finding also rests on only 54 speakers.

### Codec behavior

![Heatmap of relative minDCF changes across raw audio and C01–C11. Blue indicates improvement and red indicates regression. C04 and C07 improve on eval_18k but change little on F1.](docs/figures/readme_codecs.png)

V16's hard-codec gains on eval_18k do not repeat at the same size on F1. Its C04 and C07 changes are
−16.8% and −22.9% on eval_18k, versus −0.9% and −0.8% on F1. These are subgroup point estimates,
without codec-level confidence intervals. On eval_18k, raw audio, C01, C02, and C05 exceed the
registered 1.10× regression margin.

Source: [per-codec measurements](results/per_codec_min_dcf.csv). The report includes the
[absolute per-codec minDCF comparison](docs/technical_report.md#63-per-codec-mindcf).

## Deployment budget

![Matched T4 benchmark. Both systems fit the 250 ms latency gate. V14 uses 2.0484 GB and exceeds the 2 GB memory gate; V16 uses 1.4488 GB.](docs/figures/readme_deployment.png)

| Single T4 · FP16 | V14 trio | V16 |
| :--- | ---: | ---: |
| Maximum per-run p95 | 176.65 ms | 172.39 ms |
| Median of per-run p95 values | 167.59 ms | 171.23 ms |
| Mean latency | 162.37 ms | 162.44 ms |
| Peak allocated memory | 2.0484 GB | 1.4488 GB |
| 250 ms / 2.0 GB gate | Memory fails | Pass |

The archived matched benchmark uses the same 50-clip manifest for five runs per system, with FLAC
decode excluded. Memory uses decimal GB. The latency ordering changes with the statistic, so the
speed difference is **inconclusive**. These timings exclude part of the audio input path.

Source: [deployment measurements and manifest digest](results/deploy_bench.json), plotted with
[`make_readme_figures.py`](docs/figures/make_readme_figures.py). The older V14 figure of 201.14 ms is
a sum of separately measured per-member means on random input. It is not a p95 or a matched comparison.
[`bench_latency.py`](scripts/bench_latency.py) provides a local single-window smoke benchmark;
it does not reproduce the archived five-run manifest protocol.

## How the systems work

Audio is resampled to 16 kHz and scored across up to four 4-second windows. LoRA-adapted
self-supervised backbones feed complementary detector heads. A frozen calibrator produces the final LLR.

```mermaid
flowchart TB
    A[Audio · 16 kHz] --> W[Up to four 4-second windows]
    subgraph V14 [V14 · frozen champion]
        B[XLS-R + SLS-AASIST]
        C[WavLM + MHFA-Disp]
        D[XLS-R + Nes2Net-X]
        E[Window aggregation + ridge fusion]
        B & C & D --> E
    end
    subgraph V16 [V16 · locked candidate]
        F[XLS-R + SLS-AASIST soup]
        G[Shared WavLM + two MHFA-Disp heads]
        H[Quality-routed softmin_moe]
        F & G --> H
    end
    W --> B & C & D & F & G
    A --> Q[Quality features of first 4 seconds]
    Q --> H
    E & H --> L[Calibrated LLR · frozen threshold ln 1.9]
```

The [technical report](docs/technical_report.md) covers `AttnLoraLinear`, window aggregation,
backbone sharing, codec-bank provenance, and the calibration design.

## Experimental record

The report follows V5 through V16, including the rejected V10, V11, and V15 candidates, the V5
speaker-overlap and watermark findings, and the V14 selection post-mortem.

<details>
<summary>View the experimental progression across evaluation panels</summary>

![Six separate plots of experimental progression. Each plot uses one metric on one panel; hollow markers indicate rejected candidates. The plots are not comparable with one another.](docs/figures/fig4_evolution.png)

Source: [evolution table](results/evolution.csv), generated with
[`make_figures.py`](docs/figures/make_figures.py). Each subplot uses its own panel and metric.
Versions measured under different protocols must not be read as a single improvement curve.
See [experiments and ablations](docs/experiments_and_ablations.md) for individual decisions.

</details>

## Model weights and experiment archive

Weights are excluded from Git. Frozen bundles are stored in the private
[W&B model project](https://wandb.ai/sih-telephoney-audio-deepfake-detection/realtime-voice-deepfake-detection-models)
and are available on request for research use. Access is required before the quickstart can download them.
Derived weights inherit dataset terms. See [NOTICE](NOTICE).

| Bundle | Exact W&B artifact reference |
| :--- | :--- |
| V14 | `sih-telephoney-audio-deepfake-detection/realtime-voice-deepfake-detection-models/v14-ensemble:v0` |
| V16 | `sih-telephoney-audio-deepfake-detection/realtime-voice-deepfake-detection-models/v16-ensemble:v0` |

The [W&B experiment archive](https://wandb.ai/sih-telephoney-audio-deepfake-detection/realtime-voice-deepfake-detection)
contains 114 runs covering V6 through V16. Team policy currently keeps the runs private too.
See [reproducibility](docs/reproducibility.md) for replayed runs and runs reconstructed from logs.

## Explore the repository

| Resource | Contents |
| :--- | :--- |
| [Technical report](docs/technical_report.md) | Architectures, data, sealed results, and limitations |
| [Methodology](docs/methodology.md) | Metrics, bootstrap, gates, and operating points |
| [Experiments and ablations](docs/experiments_and_ablations.md) | Selection history and negative results |
| [Reproducibility](docs/reproducibility.md) | Environment, frozen hashes, and evaluation inputs |
| [Source package](src/rvsd) | Audio, models, codecs, calibration, inference, and evaluation |
| [Tests](tests) | Metrics, windowing, calibration, and bundle checks |
| [Result tables](results) | Scrubbed measurements used by the figures |

To regenerate the README charts:

```bash
pip install matplotlib numpy
python docs/figures/make_readme_figures.py
```

To regenerate the report figures, run `python docs/figures/make_figures.py`.
Both scripts plot archived measurements. They do not rerun model evaluation.
To run the package tests, install `pip install -e '.[dev]'` and run `pytest`.

## Scope and limitations

The results apply to these systems, panels, and cost model. eval_18k has been inspected since V8
and is held-out-informed. F1 and In-the-Wild provide cleaner confirmations. The F2 reserve remains
untouched. Both systems share SSL pretraining whose corpora are not traceable.

The deployment measurements cover one GPU class and one manifest. They do not establish behavior
on other languages, unseen codecs, or adaptive attackers. See the
[full limitations](docs/technical_report.md#9-limitations) before using these results outside the study.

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
