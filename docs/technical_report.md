<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/report_banner_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="figures/report_banner_light.svg">
  <img alt="Technical Report: Codec-Aware SSL Ensembles for Real-Time Voice Spoofing Detection on ASVspoof 5" src="figures/report_banner_light.svg" width="100%">
</picture>

<br/>

# Codec-Aware SSL Ensembles for Real-Time Voice Spoofing Detection: A Sealed Comparison of Two Frozen Systems on ASVspoof 5

**Author:** Manya Kaistha  
**Year:** 2026  
**Document Status:** Software release monograph and sealed confirmation archive (not peer reviewed)  
**Primary Benchmark:** ASVspoof 5 Track 1 ($\pi_{\text{spoof}} = 0.05$, $C_{\text{miss}} = 1$, $C_{\text{fa}} = 10$, $\tau = \ln(1.9) \approx 0.6419$)  
**Recorded Pipeline Decision:** `CONFIRM_PASS_ITW_FAIL_18K_F1` — **V14 remains the ASVspoof 5 reference system**

---

## Contents

1. [Abstract](#abstract)
2. [Introduction & Problem Formulation](#1-introduction-and-problem-formulation)
3. [Related Work & Benchmark Context](#2-related-work-and-benchmark-context)
4. [System Architecture & Mathematical Formulation](#3-system-architecture-and-mathematical-formulation)
5. [Data Provenance, Codec Banks & Channel Simulation](#4-data-provenance-codec-banks-and-channel-simulation)
6. [Pre-Registered Evaluation Protocol & Statistical Methodology](#5-pre-registered-evaluation-protocol-and-statistical-methodology)
7. [Sealed Confirmation Results & Multi-Axis Error Decomposition](#6-sealed-confirmation-results-and-multi-axis-error-decomposition)
8. [Longitudinal Progression (V1–V16) & The V14 Selection Post-Mortem](#7-longitudinal-progression-v1-to-v16-and-the-v14-selection-post-mortem)
9. [Deployment Engineering & Matched T4 Benchmark](#8-deployment-engineering-and-matched-t4-benchmark)
10. [Architectural Synthesis: What Works, How It Works, and What Did Not](#9-architectural-synthesis-what-works-how-it-works-and-what-did-not)
11. [Threats to Validity, Limitations & Open Hypotheses](#10-threats-to-validity-limitations-and-open-hypotheses)
12. [Reproducibility & Cryptographic Integrity](#11-reproducibility-and-cryptographic-integrity)
13. [References](#references)

---

## Abstract

Real-time voice spoofing countermeasures deployed on telephony paths must remain discriminative across unseen speech generators, resilient to wideband, narrowband, and neural audio codecs, calibrated at a single frozen operating threshold, and bounded in latency and GPU memory. We document two frozen self-supervised learning (SSL) countermeasure ensembles—**V14** and **V16**—and report a pre-registered, sealed comparison across 50,000 evaluation utterances spanning two ASVspoof 5 panels (`eval_18k` and `F1`) and an external **In-the-Wild** manifest, while preserving a fourth reserve slice (`F2_reserve`) untouched.

**V14** fuses three LoRA-adapted SSL detectors—two independent `XLS-R-300M` models (`SLS-AASIST` and `FixedNes2NetX`) and one `WavLM-Large` model (`MHFA-Disp`)—through a non-negative BOSARIS-style ridge calibrator ($\lambda = 5 \times 10^{-4}$). **V16** shares a single frozen `WavLM-Large` base across two independently adapted LoRA slots and `MHFA-Disp` heads (`SharedWavLMDualHead`), pairs them with a weight-space soup of `XLS-R-300M` `SLS-AASIST` checkpoints, and replaces global affine fusion with a label-free, quality-routed mixture of five channel-group experts augmented by a soft-minimum consensus feature (`softmin_moe`, $\beta = 1.5$).

Under pre-registered confirmation gates, **V14 remains the ASVspoof 5 champion**: on `eval_18k` (18,000 utterances, 737 speakers) V14 achieves `minDCF = 0.05255` and `EER = 2.042%` versus V16's `0.05477` and `2.150%` ($\Delta = +0.00222$, 95% paired speaker-clustered bootstrap CI $[-0.00066, +0.00467]$, `FAIL`); on the sealed `F1` slice (24,000 utterances, 737 speakers) V14 achieves `minDCF = 0.04805` and `EER = 1.725%` versus V16's `0.04849` and `1.800%` ($\Delta = +0.00044$, 95% CI $[-0.00122, +0.00277]$, `FAIL`). On external **In-the-Wild** audio (8,000 utterances, 54 speakers), V16 passes its registered gate, lowering `minDCF` from `0.27318` to `0.25903` ($\Delta = -0.01415$, 95% CI $[-0.02681, -0.00365]$, $p_{\text{cand\_better}} = 0.997$, `PASS`) and `EER` from `9.625%` to `9.150%`. However, V16 substantially degrades frozen-threshold calibration (`actDCF`) on **all three panels** (`0.08908 → 0.12390` on `eval_18k`, `0.08436 → 0.12315` on `F1`, `0.44265 → 0.54637` on `In-the-Wild`) despite near-equivalent or superior $C_{\text{llr}}^{\min}$. Under a matched single-NVIDIA-T4 FP16 benchmark (5 runs × 50 clips, FLAC decode excluded), V16 cuts peak allocated VRAM by 29.3% (`2.0484 GB → 1.4488 GB`), passing the `2.0 GB` release gate that V14 fails, while latency ordering (`172.39 ms` vs `176.65 ms` max per-run p95; `171.23 ms` vs `167.59 ms` median-of-run p95) is inconclusive. We additionally present the complete V1–V16 experimental record, negative results (`V10`, `V11`, `V15`), and a candid post-mortem of how V14 was selected under an inverted development proxy ($\rho_S = -1.0$).

---

## 1. Introduction and Problem Formulation

Voice spoofing countermeasures placed on live telephony or conferencing paths operate under four simultaneous constraints that are rarely satisfied together in academic benchmarks:

1. **Channel and neural-codec distortion.** Real speech passes through lossy DSP codecs (Opus, AMR-WB/NB, Speex, MP3, AAC), tandem pipelines, acoustic reverb, and increasingly neural audio codecs (e.g., EnCodec) whose reconstruction artifacts resemble neural vocoder footprints. ASVspoof 5 [1] formalizes this with 11 evaluation transmission conditions (`C01`–`C11`), including standalone neural coding (`C04`) and MP3-to-EnCodec tandem coding (`C07`).
2. **Operating-point calibration stability.** Ranking metrics such as `EER` and `minDCF` implicitly grant an oracle threshold tuned on the test set. A deployed detector must commit offline to a **single frozen Bayes decision threshold** $\tau$ derived from the application cost model, making actual detection cost (`actDCF`) and log-likelihood-ratio calibration ($C_{\text{llr}} - C_{\text{llr}}^{\min}$) first-class operational quantities.
3. **Strict single-GPU serving budgets.** We target **4.0-second windows** with a **p95 inference latency below 250 ms** and **resident peak GPU memory below 2.0 GB** (decimal, $10^9$ bytes) on a single NVIDIA Tesla T4 in FP16.
4. **Anti-overfitting confirmation discipline.** Repeated inspection of a fixed validation subset silently transforms held-out testing into hyperparameter tuning. Credible release decisions require pre-registered gates, frozen checkpoints, and disjoint confirmation slices.

The project evolved across sixteen numbered milestones (**V1–V16**). Early versions (`V1`–`V5`) were exploratory probes without comparable held-out benchmarks; `V6`–`V9` established the ASVspoof 5 protocol and identified a critical LoRA attention gradient-bypass bug; `V10`–`V13` tested alternative heads and linear blends; **V14** produced the deployed champion; and **V15–V16** attempted to surpass V14 under strict pre-registered gates and verified codec banks.

### Scope of Contributions

Our contributions are intentionally modest, auditable, and strictly bounded by the sealed evidence:

- **Frozen reference implementation (`rvsd`).** A self-contained, hash-verified inference, calibration, and NumPy-only FP64 evaluation package covering `AttnLoraLinear` (with eval-time `merge_lora()`), `SharedBackboneDualHead` / `SharedWavLMDualHead`, three complementary SSL detector heads, BOSARIS ridge fusion, and `softmin_moe` quality-routed calibration.
- **Pre-registered sealed confirmation.** A one-score-file-per-panel comparison of V14 and V16 across `eval_18k`, `F1`, and `In-the-Wild` with paired speaker-clustered bootstrap inference and explicit preservation of `F2_reserve`.
- **Calibrator and codec error anatomy.** Quantitative decomposition of why V16 improves cross-domain discrimination while failing in-domain confirmation and suffering systematic `actDCF` drift across every codec condition.
- **Matched deployment engineering & honest negative record.** Controlled 5×50 T4 FP16 benchmarking proving `SharedWavLMDualHead`'s VRAM reduction, alongside an unvarnished account of rejected iterations (`V10`, `V11`, `V15`) and the V14 selection post-mortem.

---

## 2. Related Work and Benchmark Context

**ASVspoof 5.** ASVspoof 5 [1] scales spoofing and deepfake detection to crowdsourced speech, 32 spoofing/adversarial attack systems (`A01`–`A08` train, `A09`–`A16` dev, `A17`–`A32` eval), and 11 codec/transmission conditions (`C01`–`C11`), adopting Track 1 normalized `minDCF` ($\pi_{\text{spoof}} = 0.05$, $C_{\text{miss}} = 1$, $C_{\text{fa}} = 10$) alongside `actDCF`, `EER`, and $C_{\text{llr}}$.

**Self-supervised front ends and parameter-efficient adaptation.** Large pretrained speech encoders—specifically multilingual `XLS-R-300M` [6] and noise-robust English `WavLM-Large` [7]—have become dominant front ends for speech anti-spoofing due to rich phonetic and acoustic representations across intermediate transformer layers. Low-Rank Adaptation (LoRA) [8] enables adapting all attention and feed-forward projections without duplicating full 300M-parameter checkpoints per detector.

**Anti-spoofing back ends.** Three architectural paradigms inform our ensemble members:
- **AASIST & SLS:** AASIST [2] constructs a heterogeneous spectro-temporal graph attention network with a learnable master readout node; Sensitive Layer Selection (SLS) [3] dynamically gates all SSL transformer layers before classification.
- **MHFA:** Multi-Head Factorized Attention [4] decouples layer mixtures for attention keys and values across factorized heads for parameter-efficient speaker and spoof pooling.
- **Nes2Net:** Nested Res2Net architectures [5] apply multi-scale hierarchical temporal convolutions over SSL sequences with attentive statistics pooling.

**Calibration and score fusion.** Following the BOSARIS framework [9], calibrated log-likelihood ratios (LLRs) are learned via prior-weighted logistic regression minimizing expected Bayes risk, evaluated by $C_{\text{llr}}$ and its pool-adjacent-violators (PAV) isotonic lower bound $C_{\text{llr}}^{\min}$.

**Neural codecs and cross-domain corpora.** Modern speech compression relies on residual vector quantization codecs including EnCodec [10], SNAC [11], SpeechTokenizer [12], Descript Audio Codec (DAC) [13], and Mimi [14]. Cross-domain evaluation and external augmentation leverage In-the-Wild [15], MLAAD [16], and diffusion/flow-matching spoofs from DFADD [17].

---

## 3. System Architecture and Mathematical Formulation

All architectural specifications below are verified directly against the released implementation in [`src/rvsd/`](../src/rvsd).

### 3.1 Signal Front End and Cross-Faded Windowed Readout

The fundamental scoring unit is a **4.0-second window** ($T_s = 64{,}000$ samples at $f_s = 16\text{ kHz}$). Given a decoded mono waveform $x$ of length $N$ at native sampling rate $f_{\text{nat}}$:

1. **Multi-window slicing (`windowing.py`).** Let $N_{\text{req}} = \text{round}(64{,}000 \cdot f_{\text{nat}} / 16{,}000)$. If $N \le N_{\text{req}}$, a single window starts at $0$. Otherwise, $W = \min(4, \lceil N / N_{\text{req}} \rceil)$ evenly spaced start offsets are placed via linear spacing across $[0, N - N_{\text{req}}]$. Each native-rate segment is sliced first and then resampled to $16\text{ kHz}$ to avoid resampling overhead on unused frames.
2. **Short-clip cross-faded tiling (`tile_short_xfa`).** Utterances shorter than $64{,}000$ samples are extended rather than zero-padded so SSL convolutional stems do not observe abrupt silence steps. Let $L_{\text{fade}} = \min(160, \lfloor n / 4 \rfloor)$ samples (up to $10\text{ ms}$ at $16\text{ kHz}$). Adjacent repeats are blended across a linear ramp $t_k = k / (L_{\text{fade}} - 1)$:
   $$y_{\text{seam}}[k] = (1 - t_k)\,y_{\text{prev}}[n - L_{\text{fade}} + k] + t_k\,x[k], \quad k \in \{0, \dots, L_{\text{fade}} - 1\},$$
   iterated until length reaches $64{,}000$ samples.
3. **FP32 waveform normalization.** Every window is normalized strictly in FP32 (autocast disabled) over valid samples:
   $$\tilde{x} = \frac{x - \mu_x}{\sqrt{\sigma_x^2 + 10^{-7}}}.$$
4. **Window aggregation & MIL readout blending.** For each detector $m$ and window $w \in \{1, \dots, W\}$, the head emits an utterance-level logit $\ell_{m,w}$ and a frame-level multiple-instance learning (MIL) logit $\ell^{\text{MIL}}_{m,w}$ aggregated over frame scores $\{u_t\}_{t=1}^T$ via masked log-mean-exp at temperature $\tau_{\text{MIL}} = 0.5$:
   $$\ell^{\text{MIL}}_{m,w} = \tau_{\text{MIL}} \left( \log \sum_{t=1}^{T} \exp\!\left(\frac{u_t}{\tau_{\text{MIL}}}\right) - \log T \right).$$
   Window logits are mean-aggregated across $w$ and blended with fixed member coefficient $\alpha_m$:
   $$s_m = (1 - \alpha_m)\,\bar{\ell}_m + \alpha_m\,\bar{\ell}^{\text{MIL}}_m,$$
   where $\alpha_m = 0.0$ for all `WavLM-Large` `MHFA-Disp` members and $\alpha_m = 0.15$ for all `XLS-R-300M` (`SLS-AASIST` and `Nes2Net-X`) members.

### 3.2 SSL Backbones, `AttnLoraLinear`, and Stable-LayerNorm Pinning

Both systems freeze the underlying pretrained weights of `facebook/wav2vec2-xls-r-300m` ($L = 24$, $D = 1024$) and `microsoft/wavlm-large` ($L = 24$, $D = 1024$) and load them with PyTorch Scaled Dot-Product Attention (`sdpa`).

**The Hugging Face WavLM SDPA LoRA bypass bug.** Inside `transformers`' `WavLMAttention`, the query and value projection weights `q_proj.weight` and `v_proj.weight` are passed directly into `F.multi_head_attention_forward`, completely bypassing the `.forward()` method of a standard PEFT `LoraLinear` module. Consequently, standard attention LoRA adapters attached to WavLM receive **identically zero gradient** and are inert during both training and inference. This defect silently rendered V8's attention adapters inactive; V9 worked around it by adapting FFN projections only. From V14 onward, `AttnLoraLinear` ([`src/rvsd/models/lora.py`](../src/rvsd/models/lora.py)) replaces each target `nn.Linear` and exposes a dynamic `.weight` property:

$$W_{\text{eff}} = W_0 + \frac{\alpha}{r}\, B A, \qquad r = 16,\ \alpha = 32.0,\ \text{scaling} = 2.0,\ p_{\text{drop}} = 0.05.$$

Because both `.forward(x)` and direct `.weight` reads observe $W_{\text{eff}}$, gradients flow cleanly through SDPA attention paths. `inject_all_layer_lora` wraps all six projections (`q_proj`, `k_proj`, `v_proj`, `out_proj`, `intermediate_dense`, `output_dense`) across every encoder layer ($24 \times 6 = 144$ adapted linear projections per backbone). Training runs enforced a pre-step assertion verifying non-zero gradients on every trainable LoRA parameter.

**Hidden-state scale pinning & `PerLayerNormStack`.** Newer `transformers` releases changed `out.hidden_states[-1]` on stable-LayerNorm encoders from post-LayerNorm to pre-LayerNorm activations, altering the final hidden-state magnitude by roughly **200×**. `collect_hidden_states` ([`src/rvsd/models/backbones.py`](../src/rvsd/models/backbones.py)) explicitly pins the last entry to `out.last_hidden_state`, forming $L + 1 = 25$ states passed through `PerLayerNormStack`—an independent FP32 `LayerNorm(D)` per layer—to prevent cross-layer RMS collapse prior to pooling.

### 3.3 Complementary Detector Back Ends

All three detector heads execute strictly in **FP32** (`torch.autocast("cuda", enabled=False)`) over the normalized hidden-state tensor $\mathbf{S} \in \mathbb{R}^{B \times (L+1) \times T \times D}$:

| Head (`src/rvsd/models/`) | Layer Fusion | Core Temporal/Spectral Operator | Readout & Dim | Norm / MIL |
| :--- | :--- | :--- | :--- | :--- |
| **`SLSAASISTBackend`** (`sls_aasist.py`) | Utterance-level sigmoid-gated MLP (`D → D/4 → 1`, L1-normalized across layers) | 2-stage 2D residual CNN (`1 → 32 → 64`) → adaptive `(16, 32)` pool → 2-layer heterogeneous multi-head attention (`S↔S`, `T↔T`, `S↔T`, `Master←[S,T]`, `dim=64`) | 5-way concat (`master`, `S_mean`, `S_max`, `T_mean`, `T_max` = `320 → 256 → 128 → 1`) | GroupNorm + LayerNorm; Frame-MIL (`proj_dim=128`, $\tau=0.5$) |
| **`MHFADispBackend`** (`mhfa.py`) | Decoupled softmax key & value mixtures ($w_k, w_v \in \Delta^{L}$) + cross-layer dispersion ($\sigma_\ell, \Delta_{\text{edge}}$) | $H = 32$ factorized heads ($C = 128, d_h = 4$), time-softmax attention over head keys; parallel dispersion branch (`2D → 128`) with attentive stats | Concat (`MHFA mean/std` + `Disp mean/std` = `512 → 256 → 1`) | LayerNorm; Frame-MIL over `[v_flat, disp_feat]` (`256 → 64 → 1`, $\tau=0.5$) |
| **`FixedNes2NetXBackend`** (`nes2net.py`) | Softmax layer mixture ($w \in \Delta^{L}$) | `1×1` pre-mix (`D → 256`) → 2× nested 8-scale Res2Net blocks (`width = 32`, depthwise-separable `k=3` with dilations `(1,2,4,1,2,4,8)` + `SEBlock1D`) | Mask-aware attentive stats (`mean ∥ std` = `512 → 256 → 1`) | **GroupNorm only** (`_assert_no_batchnorm`); Frame-MIL (`Conv1d 256 → 1`, $\tau=0.5$) |

Key architectural details of each head:

- **`MHFADispBackend` dispersion branch.** Alongside factorized key/value pooling, `MHFA-Disp` computes the per-frame cross-layer standard deviation $\sigma_\ell(t) = \text{std}_{\ell}(\mathbf{S}_{:,\ell,t,:})$ and an upper-minus-lower depth residual $\Delta_{\text{edge}}(t) = \bar{\mathbf{S}}_{\text{top}}(t) - \bar{\mathbf{S}}_{\text{low}}(t)$, capturing acoustic-to-phonetic inconsistency across transformer depth.
- **`FixedNes2NetXBackend` structural fixes.** Unlike the failed V11 prototype (whose checkpoint omitted BatchNorm buffers), the V14 release preserves scale 0 untouched, applies channel pre-mixing prior to splitting into $8$ scales of width $32$, enforces zero BatchNorm layers in code via `_assert_no_batchnorm()`, and masks invalid padding frames after every residual block.

### 3.4 Memory-Shared Dual-Slot Inference (`SharedWavLMDualHead`)

Loading three full 300M-parameter SSL encoders concurrently causes V14 (`default_trio_fp16`) to peak at `2.0484 GB` allocated VRAM on a T4, breaching the `2.0 GB` release gate. In V16, two ensemble members (`v16-w3-wavlmlarge-pcl2w3-ft` and `v14-w2-wavlmlarge-mhfa`) share an identical frozen `microsoft/wavlm-large` base.

`SharedBackboneDualHead` ([`src/rvsd/models/shared_wavlm.py`](../src/rvsd/models/shared_wavlm.py)) generalizes dual-slot weight sharing across any identical frozen SSL backbone (such as `XLS-R-300M` when `Ensemble.from_bundle(..., share_backbones=True)` is enabled), and its `SharedWavLMDualHead` subclass enforces V16's `WavLM-Large` invariants at initialization by hashing every non-LoRA tensor's name, dtype, shape, and raw bytes (`frozen_backbone_sha256` = `f53c728eb0e2717a213e8c301d4f7e8c9683a060aa12bd057c0c9915e81ae7f5`), then replacing every `AttnLoraLinear` with a `DualSlotAttnLoraLinear` holding one shared `base_layer` and a `ModuleDict` of two independent LoRA adapters (`slot_0`, `slot_1`), paired with separate `PerLayerNormStack` and `MHFADispBackend` modules (with optional `cache_merged=True` weight caching per slot). Under a thread lock (`_forward_lock`), the shared backbone executes once per slot with the active selector switched. Because each forward path is mathematically identical to an independent detector up to floating-point kernel reordering, the matched FP16 deployment bench verified a worst-case absolute score discrepancy of **`0.00793`** across all runs. The third V16 member (`v16-w5-soup-aasist-v14-w4ep2-a30`) is a WiSE-FT-style weight-space soup of `XLS-R-300M` `SLS-AASIST` checkpoints.

### 3.5 Score Calibration and Fusion: BOSARIS Ridge (V14) vs. `softmin_moe` (V16)

#### V14: Two-Stage Non-Negative BOSARIS Ridge (`ridge.py`)

Given raw blended member scores $\mathbf{x} \in \mathbb{R}^{3}$, standardized via development statistics $z_j = (x_j - \mu_j)/\sigma_j$, V14 fits prior-weighted logistic regression at effective prior $\tilde{\pi} = 0.05$ (prior log-odds $\eta_0 = \ln(\tilde{\pi}/(1-\tilde{\pi}))$) with non-negative member constraints $w_j \ge 0$ and L2 regularization $\lambda = 5 \times 10^{-4}$:

$$\min_{b \in \mathbb{R},\, \mathbf{w} \ge \mathbf{0}} \sum_{i=1}^{N} \omega_i \Big[\log\!\big(1 + e^{p_i}\big) - y_i p_i\Big] + \frac{\lambda}{2}\|\mathbf{w}\|_2^2, \qquad p_i = \mathbf{z}_i^\top \mathbf{w} + b + \eta_0,$$

where $\omega_i = \tilde{\pi}/N_1$ for spoof ($y_i = 1$) and $(1 - \tilde{\pi})/N_0$ for bona fide ($y_i = 0$). A second 1-D recalibration step ($\lambda_{\text{recal}} = 10^{-6}$, fitted slope factor $1.199536$) removes shrinkage bias and folds algebraically back into a single affine map $\hat{s}_{\text{V14}}(\mathbf{x}) = \mathbf{z}^\top \mathbf{w}_{\text{eff}} + b_{\text{eff}}$:

| V14 Member | $\mu_j$ | $\sigma_j$ | Folded Weight $w_{\text{eff},j}$ | Folded Bias $b_{\text{eff}}$ |
| :--- | ---: | ---: | ---: | ---: |
| `v14-w2-wavlmlarge-mhfa` | `-0.8444` | `6.7297` | `3.1138` | `5.8906` |
| `v14-w2-xlsr-aasist` | `-0.1999` | `6.6143` | `3.5055` | *(shared)* |
| `v14-w3-xlsr-nes2net-hard` | `-0.4319` | `3.7445` | `1.1889` | *(shared)* |

#### V16: Quality-Routed Soft-Min Mixture of Experts (`softmin_moe.py`)

To address condition-dependent score variance observed in V14's post-mortem (especially C04/C07 neural-codec spread), V16 augments standardized member scores $\mathbf{z} \in \mathbb{R}^3$ with a smooth soft-minimum consensus coordinate ($\beta = 1.5$):

$$\phi(\mathbf{x}) = \left[\, z_1,\ z_2,\ z_3,\ -\frac{1}{\beta}\log\sum_{j=1}^{3} e^{-\beta z_j} \,\right]^\top \in \mathbb{R}^{4}.$$

Simultaneously, `extract_quality_features` (`v15-quality-1`, [`quality_features.py`](../src/rvsd/calibration/quality_features.py)) extracts **seven label-free acoustic features** $\mathbf{q} \in \mathbb{R}^7$ from the **first 4.0 s of decoded 16 kHz PCM prior to any tiling** (512-point Hann FFT, 256-sample hop; 320-sample RMS frames): `spectral_rolloff_85_hz`, `low_band_ratio_0_1k` ($\le 1\text{ kHz}$), `mid_band_ratio_1_4k` ($1\text{–}4\text{ kHz}$), `high_band_ratio_4_8k` ($4\text{–}8\text{ kHz}$), `clipping_frac` ($|x| \ge 0.99$), `voicing_active_frac` (frames exceeding $\max(10^{-4}, 0.1 \cdot \text{median}(\text{RMS}_{>0}))$), and `zero_crossing_rate`.

A multinomial logistic router maps standardized $\tilde{\mathbf{q}}$ to posterior channel-group probabilities $\mathbf{p}(\mathbf{q}) \in \Delta^4$ over five groups $\mathcal{G} = \{\text{clean}, \text{compound}, \text{dsp\_nb}, \text{dsp\_wb}, \text{neural}\}$, and mixes five group-specific non-negative affine experts (shrunk toward the global expert with `moe_shrinkage = 0.012`, $\lambda = 0.001$):

$$\hat{s}_{\text{V16}}(\mathbf{x}, \mathbf{q}) = \begin{cases} \displaystyle \sum_{g \in \mathcal{G}} p_g(\mathbf{q})\Big(\phi(\mathbf{x})^\top \mathbf{w}_g + b_g\Big), & \text{if supported}(\mathbf{q}), \\[8pt] \phi(\mathbf{x})^\top \mathbf{w}_{\text{global}} + b_{\text{global}}, & \text{otherwise (length } < 0.5\text{ s, RMS} \le 10^{-6}\text{, or non-finite)}. \end{cases}$$

**Monotonicity guarantee.** Because every weight in $\mathbf{w}_g$ and $\mathbf{w}_{\text{global}}$ is strictly non-negative and the soft-minimum Jacobian satisfies $\partial \phi_4 / \partial z_j = e^{-\beta z_j} / \sum_k e^{-\beta z_k} > 0$, we have $\partial \hat{s}_{\text{V16}} / \partial x_j > 0$ everywhere: the calibrator is provably monotone increasing in every detector score and cannot invert member ranking.

| Expert Group $g$ | `w3-pcl2w3-ft` | `v14-mhfa` | `w5-soup-aasist` | `softmin` ($\beta=1.5$) | Group Bias $b_g$ |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **`global` (fallback)** | `1.1852` | `0.9256` | `1.1953` | `0.9993` | `2.3242` |
| **`clean`** | `1.1943` | `1.0397` | `1.4614` | `0.9392` | `2.5254` |
| **`dsp_wb`** | `1.2249` | `1.0182` | `1.4471` | `0.9054` | `2.5759` |
| **`dsp_nb`** | `1.2918` | `1.0476` | `1.4021` | `0.9498` | `2.5548` |
| **`compound`** | `1.2450` | `1.0609` | `1.2749` | `1.1438` | `2.2173` |
| **`neural`** | **`1.3247`** | **`0.7216`** | **`0.6980`** | **`1.2182`** | **`1.8675`** |

*Table 1. Exact frozen expert parameters from [`stage6_v16_calibrator_frozen.json`](../src/rvsd/configs/calibrators/stage6_v16_calibrator_frozen.json). Inner nested-CV grid over `moe_lam ∈ {0.012, 0.02, 0.03} × β ∈ {1.5, 2.0}` selected `(0.012, 1.5)` (`inner_min_dcf = 0.11345`, `inner_act_dcf = 0.14407`).*

![Calibrator weight anatomy and multinomial quality-router coefficients](figures/fig6_calibrator_anatomy.png)

*Figure 6. Left: V16 `softmin_moe` expert weights and biases across all five channel groups compared against V14's ridge reference. Notice the `neural` expert sharply down-weights both V14-era members (`0.72`, `0.70`), elevates the `softmin` consensus feature (`1.22`), and lowers its intercept (`1.87`). Right: Standardized 7×5 multinomial router coefficient matrix—bandwidth separation is driven overwhelmingly by `high_band_ratio_4_8k` (`−14.93` for narrowband DSP vs `+7.48` for clean) and `voicing_active_frac` (`+2.36` for compound channels). Source: packaged frozen calibrators.*

---

## 4. Data Provenance, Codec Banks, and Channel Simulation

### 4.1 ASVspoof 5 Partitions

- **Training:** ASVspoof 5 Track 1 training partition (`A01`–`A08`, $\approx 182\text{k}$ utterances for V14).
- **Development:** ASVspoof 5 development partition (`A09`–`A16`, 785 speakers). In V15/V16, speakers were partitioned disjointly into checkpoint selection (196 speakers) and calibration/gate evaluation (589 speakers; 585 active on the 9,008-utterance dev calibration panel), fixing V14's reuse of development data across both stages.
- **Evaluation:** ASVspoof 5 evaluation partition (`A17`–`A32`, `C01`–`C11`, 680,774 total utterances, 737 bona fide speakers). No audio is redistributed in this repository.

### 4.2 Codec Simulation Gaps in V14 vs. Verified Codec Banks in V15/V16

A post-mortem forensic audit of V14's training caches revealed severe channel-simulation defects:
- Because the Kaggle FFmpeg binary lacked an AMR-NB encoder, the nominal `amr_nb` channel **silently fell back to AAC at 32 kbps**.
- Six of eleven evaluation conditions (`C01`, `C02`, `C03`, `C06`, `C09`, `C11`) were never simulated under their own specifications.
- Standalone EnCodec training covered only 3, 6, and 12 kbps (omitting 1.5 and 24 kbps endpoints), while a modulo coupling bug locked the MP3→EnCodec tandem (`C07`) exclusively to **1.5 kbps**.

V15 and V16 therefore built **fail-closed verified codec banks** recording `actual_encoder`, `tool_version`, `observed_kbps`, and `is_proxy` per row, enforcing class symmetry between bona fide and spoof audio:

| Eval Condition | Channel Family | Required Encoder(s) (`codecs/definitions.py`) | Provenance / Proxy Note |
| :--- | :--- | :--- | :--- |
| **C01** / **C08** | `opus_wb` / `opus_nb` | `libopus` | Exact encoder verified |
| **C02** | `amr_wb` | `libvo_amrwbenc` | Exact encoder verified |
| **C03** / **C10** | `speex_wb` / `speex_nb` | `libspeex`, `speexenc` | Exact encoder verified |
| **C04** | `encodec_wb` | `encodec` (24 kHz mono, SHA `d7cc33...`) | Organisers' wrapper settings unknown (proxy) |
| **C05** | `mp3_wb` | `libmp3lame` | Exact encoder verified |
| **C06** | `m4a_wb` | `aac` | Exact encoder verified |
| **C07** | `mp3_encodec_wb` | `libmp3lame` → `encodec` | Explicit MP3 × EnCodec grid (proxy) |
| **C09** | `amr_nb` | `libopencore_amrnb` | Quality 3 rate uses neighbouring AMR-NB mode |
| **C11** | Device / BT / PSTN | Proxy only (`C11_v2` in V16) | 4 synthetic sub-modes (`16,000` rows, see below) |
| **DAC**, **Mimi** | Held-out neural codecs | `dac`, `MimiModel` (`rev 89091b...`) | **Strictly banned from training** (dev diagnostics only) |

### 4.3 V16 Auxiliary Training Banks and Contamination Controls

Every V16 auxiliary bank passed automated verification (`status = verified`, **0 sealed-panel overlaps**, **0 banned codecs**, and $\ge 128$ decoded audio spot-checks per bank; [`results/codec_banks.json`](../results/codec_banks.json)):

| Verified Bank | Rows | Composition / Sub-modes | Exclusion Rules Enforced |
| :--- | ---: | :--- | :--- |
| `v15/codec_bank_train_full_c01_c10` | 37,594 | Class-symmetric C01–C10 training bank | `dac`, `mimi` banned; `C11_proxy` excluded |
| `v16-train-bank-c11v2` | 16,000 | `C11_voip_plc`, `C11_teams_nc`, `C11_bt_hfp`, `C11_analog_reverb` | Synthetic physical-channel proxies |
| `v16-train-bank-neural-codecs` | 8,000 | EnCodec-48k (`3, 6, 12, 24 kbps`; 2,800), SNAC-24k (2,800), SpeechTokenizer (`nq ∈ {4,6,8}`; 2,400) | `dac`, `mimi` strictly held out |
| `v16-ext-mlaad-en-vc` | 17,755 | MLAAD English voice-conversion utterances | `xtts`, `yourtts`, `sesame_csm` banned |
| `v16-ext-dfadd-train` | 23,200 | DFADD 7 generators (12,000 bona fide, 11,200 spoof) | Zero sealed-ID overlap |

---

## 5. Pre-Registered Evaluation Protocol and Statistical Methodology

### 5.1 Evaluation Panels and Provenance Hygiene

| Panel | Utterances (Bona Fide / Spoof) | Speakers | Provenance & Independence Status |
| :--- | ---: | ---: | :--- |
| **dev_cal_9008** | 9,008 | 585 | Speaker-disjoint calibration & dev gate panel (A09–A16) |
| **eval_18k** | 18,000 (6,000 / 12,000) | 737 | Capped ASVspoof 5 eval subset (A17–A32); **held-out-informed** (inspected since V8) |
| **F1** | 24,000 (8,000 / 16,000) | 737 | Fresh ASVspoof 5 eval slice (seed-disjoint from `eval_18k`); frozen for V15, first scored in V16 confirmation |
| **In-the-Wild** | 8,000 (4,000 / 4,000) | 54 | External frozen manifest (mostly uncoded); first scored in V16 confirmation |
| **F2_reserve** | *Sealed* | *Sealed* | Pre-registered manifest SHA-256 `55b541...`; **untouched** (zero jobs in ledger/quota log; self-attested) |

### 5.2 Formal Metrics and Frozen Bayes Operating Point

All metrics are computed in **FP64** using NumPy-only implementations (`src/rvsd/evaluation/metrics.py`) verified against reference scikit-learn ROC and isotonic regression outputs. Convention: score $s \in \mathbb{R}$ is an LLR where higher means more likely spoof ($y = 1$).

- **ASVspoof 5 Track 1 Normalized DCF.** Let $P_{\text{rej}}(t) = \Pr(s \ge t \mid y = 0)$ be the bona fide rejection rate and $P_{\text{acc}}(t) = \Pr(s < t \mid y = 1)$ be the spoof acceptance rate. With $\pi_{\text{spoof}} = 0.05$, $C_{\text{miss}} = 1$, $C_{\text{fa}} = 10$, and trivial-system normaliser $Z = \min(C_{\text{miss}}(1 - \pi_{\text{spoof}}),\, C_{\text{fa}}\pi_{\text{spoof}}) = 0.5$:
  $$\text{DCF}(t) = \frac{C_{\text{miss}}(1 - \pi_{\text{spoof}})\, P_{\text{rej}}(t) + C_{\text{fa}}\pi_{\text{spoof}}\, P_{\text{acc}}(t)}{0.5} = 1.9\,P_{\text{rej}}(t) + 1.0\,P_{\text{acc}}(t).$$
- **$\text{minDCF}$ and $\text{actDCF}$.** $\text{minDCF} = \min_{t \in \mathbb{R}} \text{DCF}(t)$ measures threshold-invariant ranking quality. $\text{actDCF} = \text{DCF}(\tau)$ evaluates actual cost at the **frozen Bayes LLR threshold**:
  $$\tau = \ln\!\left(\frac{(1 - \pi_{\text{spoof}})\,C_{\text{miss}}}{\pi_{\text{spoof}}\,C_{\text{fa}}}\right) = \ln(1.9) = 0.6418538861723947.$$
  The difference $\Delta_{\text{cal}} = \text{actDCF} - \text{minDCF} \ge 0$ isolates operating-point calibration loss.
- **Equal Error Rate ($\text{EER}$).** Linearly interpolated crossing where $P_{\text{rej}}(t) = P_{\text{acc}}(t)$.
- **Log-Likelihood-Ratio Cost ($C_{\text{llr}}$ and $C_{\text{llr}}^{\min}$).** Proper scoring rule measuring LLR calibration across all operating points:
  $$C_{\text{llr}} = \frac{1}{2}\left[\frac{1}{N_0}\sum_{i: y_i = 0} \log_2\!\big(1 + e^{+s_i}\big) + \frac{1}{N_1}\sum_{i: y_i = 1} \log_2\!\big(1 + e^{-s_i}\big)\right].$$
  $C_{\text{llr}}^{\min}$ applies optimal monotone recalibration via Pool-Adjacent-Violators (PAV) isotonic regression; $C_{\text{llr}} - C_{\text{llr}}^{\min}$ measures global calibration loss independent of any single threshold.

### 5.3 Paired Speaker-Clustered Bootstrap & Pre-Registered Decision Rule

Because utterances from the same speaker are statistically correlated and both systems score identical recordings, uncertainty is estimated via **paired speaker-clustered bootstrap** (`src/rvsd/evaluation/bootstrap.py`):

1. Resample $|S|$ speakers with replacement ($|S| = 737$ on `eval_18k`/`F1`; $|S| = 54$ on `In-the-Wild`) for $B = 1{,}000$ draws using `numpy.random.default_rng(1337)`. Retain every utterance belonging to each sampled speaker.
2. Apply the identical index set to V14 and V16 scores, skipping any single-class draw (requiring $\ge 950$ valid draws; **1,000/1,000 were valid on every panel**).
3. Re-optimize each system's `minDCF` threshold independently on draw $b$ and record $\delta_b = \text{minDCF}_{\text{V16}}^{(b)} - \text{minDCF}_{\text{V14}}^{(b)}$.
4. Report the two-sided 95% percentile interval $[\hat{q}_{2.5}, \hat{q}_{97.5}]$ and $p_{\text{cand\_better}} = \frac{1}{B}\sum_{b=1}^{B} \mathbb{I}(\delta_b < 0)$.

> **Methodological caveat:** $p_{\text{cand\_better}}$ is a descriptive empirical bootstrap frequency—**not a frequentist null-hypothesis p-value**—and does not model correlation induced by shared pretrained SSL backbones.

**Pre-registered four-part gate.** A candidate passes a panel if and only if: (1) $\hat{q}_{97.5} < 0$ (entire 95% CI strictly favors candidate); (2) pooled EER does not regress; (3) on `eval_18k` and `F1`, every attack family and codec condition satisfies $\text{minDCF}_{\text{cand}} / \text{minDCF}_{\text{base}} \le 1.10$ at the point estimate; and (4) Stage 5 baseline score replay matches exactly. Simultaneous subgroup bounds are reported as diagnostics without overriding the gate and remain inconclusive on `eval_18k` and `F1`.

**Sealed-run integrity & attempt accounting.** Each sealed panel produced exactly one candidate score file whose SHA-256 equals the comparator input (`420aab...`, `28a155...`, `4c69ae...`), with zero I/O errors and zero non-finite scores. Two Kaggle kernel launches (`eval_18k` candidate and V14 `F1` reference) were pushed and relaunched as second attempts; quota logs confirm the first attempts consumed zero GPU time and wrote no score files, though the stop reason was unrecorded. We therefore claim **one score file per panel**, not single-attempt execution of every kernel.

---

## 6. Sealed Confirmation Results and Multi-Axis Error Decomposition

### 6.1 Headline Confirmation and Paired Uncertainty

The comparator recorded **`CONFIRM_PASS_ITW_FAIL_18K_F1`**: V16 passes external `In-the-Wild` confirmation and fails both ASVspoof 5 panels. **V14 remains the ASVspoof 5 champion.**

| Panel | System | minDCF | EER (%) | actDCF | Cal. Loss (`act − min`) | $C_{\text{llr}}$ | $C_{\text{llr}}^{\min}$ | Spoof Acc. @ $\ln(1.9)$ |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **eval_18k** | **V14** | **0.05255** | **2.042** | **0.08908** | **0.03653** | **0.14176** | **0.08162** | **8.43%** |
| **eval_18k** | V16 | 0.05477 | 2.150 | 0.12390 | 0.06913 | 0.19877 | 0.08266 | 12.20% |
| **F1** | **V14** | **0.04805** | **1.725** | **0.08436** | **0.03631** | **0.13552** | **0.07484** | **7.82%** |
| **F1** | V16 | 0.04849 | 1.800 | 0.12315 | 0.07466 | 0.19444 | 0.07699 | 11.89% |
| **In-the-Wild** | V14 | 0.27318 | 9.625 | **0.44265** | **0.16947** | **0.57956** | 0.33836 | **39.33%** |
| **In-the-Wild** | **V16** | **0.25903** | **9.150** | 0.54637 | 0.28734 | 0.64826 | **0.32521** | 51.55% |

*Table 2. Complete sealed confirmation metrics ([`results/headline.json`](../results/headline.json)). V14 `eval_18k` replays the archived Stage 5 score file exactly; V14 `F1` and `In-the-Wild` use V16-side matched reference runs (`shared_xlsr_trio_fp16`).*

| Panel | $\Delta\,\text{minDCF}$ (`V16 − V14`) | 95% Paired Speaker CI | $p_{\text{cand\_better}}$ | Relative $\Delta$ | Failed Criteria | Verdict |
| :--- | ---: | :--- | ---: | ---: | :--- | :--- |
| **eval_18k** | `+0.00222` | `[-0.00066, +0.00467]` | `0.058` | `+4.22%` | Primary CI, EER, Raw/C01/C02/C05 > 1.10× | **FAIL** |
| **F1** | `+0.00044` | `[-0.00122, +0.00277]` | `0.205` | `+0.91%` | Primary CI, EER, TTS/VC/C01 > 1.10× | **FAIL** |
| **In-the-Wild** | **`-0.01415`** | **`[-0.02681, -0.00365]`** | **`0.997`** | **`-5.18%`** | None (subgroups N/A) | **PASS** |

*Table 3. Paired speaker-clustered bootstrap inference ($B = 1{,}000$, seed `1337`, 1,000/1,000 valid draws per panel).*

![Paired speaker-clustered bootstrap deltas per panel](figures/fig1_bootstrap_delta.png)

*Figure 1. Paired speaker-clustered bootstrap $\Delta\,\text{minDCF}$ (`V16 − V14`) and 95% intervals. Only `In-the-Wild` lies strictly below zero, though its 54-speaker sample produces a wide interval (`[-0.02681, -0.00365]`).*

### 6.2 Operating-Point Calibration Drift and Structural Diagnosis

Comparing threshold-invariant discrimination against frozen-threshold performance reveals a striking divergence:

![Calibration loss comparison between minDCF and actDCF](figures/fig2_calibration_min_vs_act_dcf.png)

*Figure 2. `minDCF` (re-optimised threshold, filled) versus `actDCF` (frozen threshold $\ln(1.9)$, hollow) across all three confirmation panels, annotated with exact calibration loss $\Delta_{\text{cal}} = \text{actDCF} - \text{minDCF}$.*

1. **Ranking is preserved or improved; calibration fails systematically.** On `eval_18k` and `F1`, V16's $C_{\text{llr}}^{\min}$ tracks V14 closely (`0.08266` vs `0.08162`; `0.07699` vs `0.07484`), and on `In-the-Wild` V16 improves $C_{\text{llr}}^{\min}$ (`0.32521` vs `0.33836`). Yet V16's raw $C_{\text{llr}}$ worsens by `+0.057` to `+0.069` bits everywhere, and its `actDCF` penalty nearly **doubles** in-domain (`+0.0365 → +0.0691` on `eval_18k`; `+0.0363 → +0.0747` on `F1`) and rises from `+0.1695` to `+0.2873` on `In-the-Wild`.
2. **Directional failure mode at $\tau = \ln(1.9)$.** At the frozen threshold, V16 admits substantially more spoof utterances as bona fide on every panel (`8.43% → 12.20%` on `eval_18k`, `7.82% → 11.89%` on `F1`, `39.33% → 51.55%` on `In-the-Wild`). Under Track 1 costs ($C_{\text{fa}} = 10$), spoof false accepts directly dominate `actDCF`.
3. **Structural signature in the frozen calibrator artifacts.** Inspection of the packaged calibrator configs exposes two sharp parameter contrasts: (a) V14's BOSARIS ridge was fitted with calibration prior `llr_prior = 0.05` and carries a larger affine scale ($\sum w_j = 7.81$, $b = 5.891$, `clean_dev_min_dcf_threshold = -1.962`), whereas V16's `softmin_moe` artifact records `llr_prior = 0.6552` (reflecting the empirical development spoof fraction) with a substantially compressed LLR scale ($\sum w_j \approx 4.31$, $b_{\text{global}} = 2.324$, `b_neural = 1.867`, `clean_dev_min_dcf_threshold = -1.039`); and (b) when the quality router misclassifies or down-shifts the `neural` expert intercept (`1.867` vs `2.525`), scores shift further below $\tau = +0.6419$. While no post-hoc ablation isolated the relative share of prior shift vs. router shift, the net effect is unmistakable: `softmin_moe` overfits development-panel LLR calibration and fails to transport to the frozen Bayes operating point.

### 6.3 Per-Codec Discrimination and Calibration Loss

| Condition | Family | `eval_18k` V14 minDCF | `eval_18k` V16 minDCF | `eval_18k` $\Delta$ (%) | `eval_18k` actDCF (`V14 → V16`) | `F1` V14 minDCF | `F1` V16 minDCF | `F1` $\Delta$ (%) | `F1` actDCF (`V14 → V16`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Raw** | Uncompressed | 0.00863 | 0.00997 | `+15.6*` | `0.05552 → 0.09724` | 0.01682 | 0.01749 | `+4.0` | `0.06144 → 0.10419` |
| **C01** | `opus_wb` | 0.02722 | 0.03289 | `+20.9*` | `0.08323 → 0.12010` | 0.02589 | 0.02926 | `+13.0*` | `0.09106 → 0.12697` |
| **C02** | `amr_wb` | 0.01261 | 0.01529 | `+21.3*` | `0.09962 → 0.12232` | 0.02248 | 0.02024 | `-10.0` | `0.07319 → 0.10023` |
| **C03** | `speex_wb` | 0.05131 | 0.04551 | `-11.3` | `0.11283 → 0.15083` | 0.03830 | 0.03944 | `+3.0` | `0.12171 → 0.16228` |
| **C04** | `encodec_wb` | 0.14419 | 0.11999 | **`-16.8`** | `0.17228 → 0.18319` | 0.12473 | 0.12363 | **`-0.9`** | `0.14693 → 0.16693` |
| **C05** | `mp3_wb` | 0.01045 | 0.01285 | `+23.0*` | `0.05282 → 0.09124` | 0.01152 | 0.00922 | `-20.0` | `0.06452 → 0.09908` |
| **C06** | `m4a_wb` | 0.02456 | 0.02661 | `+8.4` | `0.07367 → 0.11187` | 0.01590 | 0.01413 | `-11.1` | `0.06537 → 0.10071` |
| **C07** | `mp3_encodec` | 0.10961 | 0.08446 | **`-22.9`** | `0.11530 → 0.12314` | 0.13425 | 0.13313 | **`-0.8`** | `0.13651 → 0.16916` |
| **C08** | `opus_nb` | 0.06027 | 0.05700 | `-5.4` | `0.09821 → 0.13903` | 0.07475 | 0.07363 | `-1.5` | `0.13692 → 0.18535` |
| **C09** | `amr_nb` | 0.06505 | 0.06072 | `-6.7` | `0.10773 → 0.14160` | 0.05518 | 0.05518 | `0.0` | `0.09461 → 0.14639` |
| **C10** | `speex_nb` | 0.07408 | 0.07609 | `+2.7` | `0.09126 → 0.14425` | 0.08259 | 0.08769 | `+6.2` | `0.11376 → 0.14702` |
| **C11** | Device / BT | 0.02177 | 0.02297 | `+5.6` | `0.09190 → 0.13059` | 0.01267 | 0.01382 | `+9.1` | `0.05991 → 0.09908` |

*Table 4. Complete per-codec `minDCF` and `actDCF` breakdown ([`results/per_codec_min_dcf.csv`](../results/per_codec_min_dcf.csv)). Asterisk (`*`) indicates breach of the registered `1.10×` regression margin at the point estimate. Subgroup cells carry no codec-level CIs.*

![Per-codec minDCF comparison across eval_18k and F1](figures/fig3_per_codec_min_dcf.png)

*Figure 3. Absolute `minDCF` across all 12 codec conditions on `eval_18k` (top) and `F1` (bottom). Neural coding (`C04`) and tandem MP3→EnCodec (`C07`) remain the dominant error modes for both systems.*

![Per-codec calibration loss decomposition](figures/fig7_codec_act_vs_min_dcf.png)

*Figure 7. Per-codec calibration-loss decomposition (`minDCF` filled vs `actDCF` hollow) across `eval_18k` and `F1`. Crucially, V16 worsens `actDCF` on **24 out of 24** panel×codec cells—even on `C04` and `C07` where `minDCF` improved—confirming that `softmin_moe` calibration drift is global rather than confined to a single channel group.*

Two empirical findings stand out from Table 4 and Figures 3 & 7:

- **Non-replication of hard-codec gains across same-distribution slices.** V16's flagship improvements on `eval_18k`—`C04` (`−16.8%`) and `C07` (`−22.9%`)—shrink to **`−0.9%` and `−0.8%`** on the fresh `F1` slice. Only three codecs (`C04`, `C07`, `C08`) improve in sign on both panels, all by less than `2%` on `F1`. Meanwhile, `C01` (`opus_wb`) breaches the `1.10×` margin on both panels (`+20.9%`, `+13.0%`).
- **Universal `actDCF` degradation.** Across every single codec condition on both `eval_18k` and `F1` (24/24 cells), V16's `actDCF` is higher than V14's—including clean uncompressed audio (`0.05552 → 0.09724` on `eval_18k`; `0.06144 → 0.10419` on `F1`).

### 6.4 Attack-Family Generalisation and Sign Reversals

| Attack Family | `eval_18k` Spoof Clips | `eval_18k` V14 minDCF | `eval_18k` V16 minDCF | Ratio `V16/V14` (`eval_18k`) | Ratio `V16/V14` (`F1`) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **ADVERSARIAL** | 5,250 | 0.04387 | 0.04420 | `1.0074×` | `1.0013×` |
| **CLONE** | 1,500 | 0.14415 | 0.15080 | `1.0461×` | `1.0346×` |
| **TTS** | 3,000 | 0.01460 | 0.01378 | **`0.9441×`** | **`1.1740×*`** |
| **VC** | 2,250 | 0.01737 | 0.01821 | `1.0480×` | **`1.1356×*`** |

*Table 5. Attack-family `minDCF` and V16/V14 ratios ([`results/per_family_min_dcf.csv`](../results/per_family_min_dcf.csv)). F1 comparator outputs record ratios only; asterisk (`*`) marks breaches of the `1.10×` margin.*

`CLONE` remains the hardest attack family for both systems (`minDCF ≈ 0.144–0.151`, nearly 10× higher than `TTS` or `VC`). Notably, `TTS` **reverses sign** between the two ASVspoof 5 slices—improving on `eval_18k` (`0.9441×`) while regressing sharply on `F1` (`1.1740×`) alongside `VC` (`1.1356×`)—reinforcing why `eval_18k` alone cannot serve as a release gate.

### 6.5 Single-Member Contributions and Ensemble Redundancy

| Member / System | Backbone | Dev-Proxy Rank | `eval_18k` minDCF | `eval_18k` EER (%) | V14 Ridge Weight |
| :--- | :--- | :---: | ---: | ---: | ---: |
| `v14-w2-xlsr-aasist` (`SLS-AASIST`) | `XLS-R-300M` | #1 *(best dev)* | 0.07573 | 2.683 | `3.5055` |
| `v14-w2-wavlmlarge-mhfa` (`MHFA-Disp`) | `WavLM-Large` | #2 | 0.06612 | 2.592 | `3.1138` |
| `v14-w3-xlsr-nes2net-hard` (`Nes2Net-X`) | `XLS-R-300M` | #3 *(worst dev)* | **0.05258** | 2.175 | `1.1889` |
| **V14 Ensemble** (BOSARIS ridge) | All three | — | **0.05255** | **2.042** | — |

*Table 6. Single-member vs. ensemble `eval_18k` performance ([`results/frozen_artifacts.json`](../results/frozen_artifacts.json)).*

![Attack-family ratios and V14 single-member comparison](figures/fig8_attack_families_and_members.png)

*Figure 8. Left: Per-attack-family `V16/V14` minDCF ratios showing the TTS sign flip and F1 gate failures (`TTS`, `VC`). Right: V14 members evaluated individually on `eval_18k` versus the fused ensemble—highlighting the exact rank reversal against V14's development proxy and the near-equivalence of `Nes2Net-X` alone (`0.05258`) to the three-member ensemble (`0.05255`) on `minDCF`.*

Because no paired bootstrap interval was computed between V14 and standalone `Nes2Net-X`, we do not claim that three-member fusion improves `minDCF` over `Nes2Net-X`; fusion's observable benefit on `eval_18k` lies primarily in `EER` (`2.175% → 2.042%`).

---

## 7. Longitudinal Progression (V1 to V16) and the V14 Selection Post-Mortem

![Longitudinal progression across evaluation panels from V6 to V16](figures/fig4_evolution.png)

*Figure 4. Best sourced metric per version across six distinct panel×metric facets ([`results/evolution.csv`](../results/evolution.csv)). Hollow markers indicate `NO_KEEP` candidates. Facets use different panels and formulas and are never comparable across panels.*

The complete per-version ledger resides in [`experiments_and_ablations.md`](experiments_and_ablations.md). Six inflection points shaped the final architecture and protocol:

1. **V1–V5 (Exploratory confounds).** A forensic audit of V3 demonstrated that speaker-consistency vectors fail against identity-preserving voice conversion, auxiliary attack-classification heads shortcut on generator identity while degrading VC EER, and max-pooling destroys phase cues. V5—a single-generator overfit probe using Chatterbox-Turbo—had two unmeasured confounds: Chatterbox-Turbo applies an unconditional **PerTh watermark** and V5 split train/dev by utterance with shared speakers. These confounds motivated moving cleanly to ASVspoof 5 in V6.
2. **V6–V9 (Protocol & inert attention LoRA).** V6 established the ASVspoof 5 protocol (`dev EER 3.97%`) and identified a label-leaking metadata column (`acoustic_condition`, actually speaker-adaptation tag). V8 exposed the Hugging Face WavLM SDPA gradient-bypass bug (`eval_18k EER 11.12%`); V9 moved LoRA to FFN projections (`eval_18k minDCF 0.17998`, `EER 7.275%`), and V14 solved the root cause generally via `AttnLoraLinear`. (Because multiple recipes changed simultaneously, the isolated gain from `AttnLoraLinear` alone was never ablated.)
3. **V10, V11, V12, V13 (Negative heads & linear blend).** V10 (layer-aware attentive pooling, selection score `0.22989`) and V11 (early BatchNorm-flawed Nes2Net on V9 recipe, `0.10983`) were rejected on dev. V12 (`0.17035` minDCF) and V9 blended cleanly in V13 (`0.11928` minDCF, `4.258%` EER), which V14 subsequently beat by `−0.06673` minDCF (95% CI `[-0.07629, -0.05665]`).
4. **The V14 Selection Post-Mortem.** Although V14 achieved `0.05255` minDCF on `eval_18k`, an internal audit revealed that V14 succeeded *despite* a flawed selection process:
   - **Inverted selection proxy:** V14's dev proxy ranked its three finalists in exact reverse of their held-out `eval_18k` order (**Spearman $\rho_S = -1.0$, $n = 3$**; Table 6).
   - **High member collinearity & narrow diversity:** Only two distinct SSL backbones were fused (`XLS-R-300M` twice, `WavLM-Large` once), and without ridge regularization ($\lambda = 5\times 10^{-4}$), collinearity pushed `Nes2Net-X` onto the zero-weight bound.
   - **Condition-dependent calibration loss:** On dev OOF scores, oracle per-condition affine recalibration lowered `actDCF` from `0.078` to `0.042`, while on `eval_18k`, neural codecs `C04` and `C07` inflated bona fide score standard deviation by **4.9× and 4.4×** relative to uncoded audio.
   - **Channel simulation gaps & dev reuse:** `amr_nb` silently encoded as AAC, six codecs went unsimulated, and checkpoint selection reused the calibration dev speakers.
5. **V15 (Codec-matched replacement — `NO_KEEP`).** Built the fail-closed codec bank and speaker-disjoint dev split, and retrained `XLS-R Nes2Net-X`. Standalone, the new member improved 12k codec-bank dev `minDCF` from `0.13998` to `0.13142`, but inside locked fusion received **weight 0.0** (`0.12000` vs `0.11994` pooled OOF minDCF; `NO_KEEP_INCONCLUSIVE`) because 41 of its 54 spoof corrections (76%) were already caught by the WavLM + AASIST pair. V15 never touched a sealed panel.
6. **V16 (Waves 1–5 + `cal-moe`).** Five consecutive training waves ended `NO_KEEP` at calibration (bona fide tail blow-up in Wave 1; subgroup failures on `C04`/`A15` across nine Wave 5 soups). Fitting `softmin_moe` on Wave 5 members cleared all **7 development gates and 27 subgroup cells** on `dev_cal_9008` (`minDCF 0.11554` vs V14's `0.11867`, 95% CI `[-0.00770, -0.00036]`), triggering the immutable candidate lock—yet still failed sealed ASVspoof 5 confirmation.

---

## 8. Deployment Engineering and Matched T4 Benchmark

To compare operational cost apples-to-apples, both shipped ensembles and two unshipped benchmark variants were timed on a **single NVIDIA Tesla T4 in FP16** across **5 runs × 50 real audio clips** using an identical manifest (`SHA-256 = 3b7118a39515c8c12acfafdeb9dd8ddb60a81dca23f273e9c8a2b3577988961b`, decoded PCM in → calibrated LLR out, FLAC decode excluded).

![Latency versus peak allocated GPU memory on single NVIDIA T4](figures/fig5_latency_vs_vram.png)

*Figure 5. Matched T4 FP16 deployment benchmark ([`results/deploy_bench.json`](../results/deploy_bench.json)). Horizontal bars span median-of-run p95 to maximum per-run p95; dashed lines mark the `250 ms` latency and `2.0 GB` VRAM release gates.*

| Deployment Variant | Status | Max Run p95 (ms) | Median Run p95 (ms) | Mean (ms) | Peak Allocated (GB) | Peak Allocated (GiB) | Release Gate |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **V14 trio** (`default_trio_fp16`) | Frozen champion | 176.65 | **167.59** | **162.37** | 2.0484 | 1.9077 | **Fails VRAM (>2.0 GB)** |
| **V16** (`shared_wavlm_trio_fp16`) | Locked candidate | **172.39** | 171.23 | 162.44 | **1.4488** | **1.3493** | **Passes** |
| Shared-XLS-R trio (`shared_xlsr_trio_fp16`) | Bench variant only | 179.63 | 168.70 | 159.42 | 1.4485 | 1.3490 | Passes *(not shipped)* |
| WavLM + AASIST duo (`duo_fp16`) | Bench variant only | 114.01 | 111.56 | 107.52 | 1.4001 | 1.3040 | Passes *(not shipped)* |

*Table 7. Single-T4 FP16 matched benchmark summary (`results/deploy_bench.json`). V16 peak reserved memory is `1.5162 GB`.*

**Why the latency comparison is inconclusive.** Inspecting the five individual per-run p95 values (`V14 trio`: `[176.65, 165.91, 167.59, 165.09, 167.86] ms` vs `V16`: `[166.62, 171.92, 171.23, 170.33, 172.39] ms`) shows that V14's maximum p95 reflects a single session outlier (`176.65 ms`), whereas V14 is faster on median-of-run p95 (`167.59` vs `171.23 ms`) and virtually tied on mean (`162.37` vs `162.44 ms`), while V16's timed region also includes live 7-feature quality extraction and routing. Because the two benches ran in separate Kaggle sessions and the ranking depends on the summary statistic, **we classify the latency difference as inconclusive**. Both systems comfortably clear the `250 ms` gate.

**Excluded I/O overhead & reconciliation with earlier V14 numbers.** Standalone FLAC decoding measured `101.54 ms` at p95 and is excluded from Table 7; end-to-end wall latency from compressed audio on disk must budget codec decoding separately. Earlier V14 Stage 5 documentation cited `201.14 ms` and `1.4983 GiB`: those figures summed per-member mean latencies (`66.07 + 73.13 + 61.94 ms`, per-member p95 sum `207.92 ms`) measured one model at a time on synthetic random-noise input, and reported the single-member peak (`1.6088 GB`) rather than concurrent trio residency (`2.0484 GB`). They are not comparable to Table 7.

### 8.1 Inference and Training Runtime Engineering

Profiling the frozen V14/V16 runtime and the historical V14 training jobs identified five inference bottlenecks and five training-loop bottlenecks:

**Inference overhead sources and `rvsd` mitigations:**
1. **Unmerged `AttnLoraLinear` projections (144 modules/backbone) & dynamic `.weight` recomputation.** Keeping low-rank `lora_B(lora_A(x))` branches separate and recomputing $W_0 + \frac{\alpha}{r}BA$ on every SDPA `.weight` read adds substantial dispatch and memory traffic across 24 encoder layers × 6 projections. `AttnLoraLinear.merge()` (invoked by `merge_lora()` when `Ensemble.from_bundle(..., optimize=True)`) folds the delta into `base_layer.weight` in FP32 at load time, collapsing inference to a single `nn.Linear` call and auto-unmerging transparently on `.train(True)` or `_load_from_state_dict()`.
2. **Duplicate SSL backbone residency.** Holding two separate `XLS-R-300M` backbones pushes V14 to `2.0484 GB` on T4 FP16. `Ensemble.from_bundle(..., share_backbones=True)` pairs remaining same-backbone members under `SharedBackboneDualHead` (`src/rvsd/models/shared_wavlm.py`), matching the `shared_xlsr_trio_fp16` T4 FP16 footprint (`1.4485 GB`, **−29.3%**).
3. **Strided dispersion & redundant full-window masking in detector heads.** Under `tile_short_xfa` (4 s evaluation windows), `frame_mask` is uniformly `True`. `MHFADispBackend`, `SLSAASISTBackend`, and `FixedNes2NetXBackend` now detect `frame_mask is None` or `bool(m.all())` and enter unmasked fast paths—skipping `masked_fill`, mask pooling, and `key_padding_mask` in `_HeterogeneousAttention`. `MHFADispBackend` additionally replaces strided `std()` over `[B, L, T, D]` with mean-centered squared dispersion `(s - s.mean(dim=1, keepdim=True)).square().mean(dim=1).sqrt()`, fuses layer mixtures via `torch.einsum("l,bltd->btd", ...)`, and uses `torch.bmm` for single-head pooling.
4. **Cross-layer normalization dispatch (`PerLayerNormStack`).** On CUDA or under `torch.compile`, `PerLayerNormStack` executes a single-pass vectorized `F.layer_norm` + `torch.addcmul` with cached stacked `(weight, bias)` affine tensors (invalidated on `.train(True)`, `._apply`, and `_load_from_state_dict`); on CPU/MPS it dispatches to a cache-resident per-layer loop so `[B, T, D]` slices stay in L2/L3 cache.
5. **Serial audio I/O & per-window resampling (`101.54 ms` p95 FLAC decode).** `rvsd/audio/io.py` caches `torchaudio.transforms.Resample` kernels via `@lru_cache(maxsize=64)`, `tile_short_xfa` replaces its `while` concatenation loop with single-step periodic tiling, `windows_from_samples` stacks native multi-window slices into one batched resample call, `quality_features.py` precomputes Hann/FFT band constants and restricts `host_pcm` resampling to the first `4.0 s` prefix, and `Ensemble.score_files(paths, batch_size=16, num_workers=...)` packs windows across files while prefetching CPU decode/resampling on a `ThreadPoolExecutor` overlapped with pinned `non_blocking` CUDA transfers and TF32/cuDNN autotuning (`configure_torch_backends`).

**Training pipeline overhead & mitigations (historical Kaggle T4 logs):**
Post-hoc timing decomposition of the V14 Kaggle T4 training runs showed that **36%** of wall-clock time went to post-best epochs after validation had peaked and **27%** went to running full development evaluations after every epoch, compounded by 300+ per-step GPU→CPU syncs inside `ModelEMA.update`, per-micro-batch `.item()` loss synchronization, and DataLoader worker respawns between epochs. These bottlenecks are addressed in the training pipeline via early stopping (`--patience`), `merge_lora()` / `torch.inference_mode()` during dev evaluation, `persistent_workers=True`, on-device loss accumulation, fused `AdamW`, and device-resident FP32 EMA shadows updated with `torch._foreach_*` ops.

| Component Micro-Benchmark *(Apple M4 `arm64`, PyTorch `2.6.0` / `2.14.0`, alternating A/B)* | Baseline → Optimized | Speedup | Scope / Notes |
| :--- | ---: | ---: | :--- |
| `AttnLoraLinear` 24-layer (`fwd + .weight`, MPS) | `29.84 → 14.26 ms` | **2.09×** | `max_diff = 1.3e-7` |
| `AttnLoraLinear` 24-layer (`fwd + .weight`, CPU) | `43.49 → 28.80 ms` | **1.51×** | `max_diff = 2.3e-7` |
| `AttnLoraLinear` 144-module 6-proj stack (CPU) | `881.17 → 347.82 ms` | **2.53×** | Full 24 × 6 encoder LoRA stack |
| `MHFADispBackend` (`[4, 25, 199, 1024]`) | `98.48 → 16.57 ms` | **5.94×** | Dispersion std `71.70 → 6.47 ms` (**11.08×**), `einsum`, `bmm` |
| `SLSAASISTBackend` (`[4, 25, 199, 1024]`) | `12.06 → 8.58 ms` | **1.41×–1.42×** | Unmasked fast path (no `masked_fill` / `key_padding_mask`) |
| `FixedNes2NetXBackend` (`[4, 25, 199, 1024]`) | `26.20 → 22.00 ms` | **1.19×** | Unmasked fast path + `einsum` layer fusion |
| `PerLayerNormStack` (25 layers, CPU) | `6.74 → 4.98 ms` | **1.35×** | Device-dispatched vs. naive vectorized stacking |
| `Ensemble.score_files` (16 × 48 kHz FLACs) | `108.64 → 48.56 ms` | **2.24×** | `batch_size=16, num_workers=4` vs. `1, 0` |
| `ModelEMA.update` (300 tensors, MPS) | `49.10 → 12.56 ms` | **3.91×** | Device-resident FP32 shadows + `torch._foreach_*` |

*Table 7b. Verified component optimization micro-benchmarks measured on Apple M4 (`arm64`, PyTorch `2.6.0` / `2.14.0`, alternating A/B runs). Table 7 reports the frozen T4 FP16 deployment benchmarks (`results/deploy_bench.json`). All **95 offline tests** (`PYTHONPATH=src pytest -q`, including 23 parity tests in [`tests/test_optimizations.py`](../tests/test_optimizations.py)) pass with FP32 numerical parity `<= 1e-5`, exact frozen `state_dict` key preservation, and full SHA-256 verification.*

### 8.2 Single-Model Serving and Distillation Trade-Off

Comparing Table 6 and Table 7 clarifies when serving a single detector or distilling the trio is justified:

- **Single-model baseline (`XLS-R-300M + FixedNes2NetX`).** In the V14 Stage 5 per-member benchmark (`results/deploy_bench.json`), `XLS-R-300M + Nes2Net-X` executes in **`61.94 ms` mean / `64.34 ms` p95** at **`1.50 GiB` (`1.6088 GB`)** peak VRAM on T4 FP16, while achieving **`0.05258` minDCF** on `eval_18k` (nearly identical to the 3-member V14 ensemble's `0.05255`, though higher EER: `2.175%` vs. `2.042%`).
- **Role of distillation.** Offline single-SSL teacher-logit distillation (compressing the 3-member ensemble's calibrated LLR into one `XLS-R-300M` student) is warranted only when operational constraints strictly require **`< 70 ms` p95** latency or single-checkpoint deployment. By contrast, distilling into a **non-SSL student** is unsuitable under unseen spoofing attacks and neural codecs (`C04`, `C07`), where pretrained multilingual/noise-robust SSL representations supply the cross-condition generalization that small spectral front ends lack.
- **Why the shared-backbone trio remains the preferred default.** Under the `250 ms` p95 and `2.0 GB` T4 FP16 release gates, `shared_xlsr_trio_fp16` (`Ensemble.from_bundle(..., share_backbones=True)`) already clears both budgets (**`1.4485 GB`** peak VRAM, `168.70 ms` median p95 / `179.63 ms` max p95 in the frozen bench) while preserving the frozen V14 ensemble's `EER` (`2.042%`), BOSARIS calibration stability, and zero retraining or distillation accuracy risk.

---

## 9. Architectural Synthesis: What Works, How It Works, and What Did Not

Sections 3 through 8 detail the mathematics, data pipelines, sealed metrics, and deployment profiles separately. This section synthesizes those findings directly: **which components of the architecture actually work, how they work mechanistically, and which design bets failed or proved redundant.**

| Architectural Mechanism | How It Works | Evidence Status | Empirical Basis |
| :--- | :--- | :--- | :--- |
| **`XLS-R-300M` + `FixedNes2NetX`** | Softmax layer fusion → `1×1` channel pre-mix → 2× 8-scale dilated depthwise-separable Res2Net blocks (`GroupNorm` only, scale 0 preserved) + mask-aware attentive stats + Frame-MIL | **Works (primary in-domain driver)** | Single member achieves `0.05258` minDCF on `eval_18k` (vs. `0.05255` 3-model ensemble) and `0.04978` on `F1` |
| **`SharedBackboneDualHead` / `SharedWavLMDualHead`** | Holds one frozen SSL base (`SHA-256` verified) with two independently switched LoRA slots, per-layer LayerNorms, and heads | **Works (systems / VRAM win)** | Cuts peak T4 FP16 VRAM by **29.3%** (`2.0484 → 1.4488 GB` V16; `1.4485 GB` shared XLS-R), passing the `2.0 GB` gate with `≤ 0.00793` worst-case FP16 score parity |
| **Non-negative BOSARIS Ridge (`V14`)** | Two-stage prior-weighted logistic regression ($\tilde{\pi}=0.05$, $\lambda=5\times 10^{-4}$, $w_j \ge 0$) folded into one global affine map | **Works (calibration stability)** | Prevents collinearity from zeroing `Nes2Net-X` and holds far lower `actDCF` on every panel (`0.08908`, `0.08436`, `0.44265`) |
| **Cross-backbone diversity (`XLS-R` + `WavLM`) + external data** | Pairs multilingual `XLS-R-300M` with English noise-robust `WavLM-Large`; V16 adds verified `MLAAD`/`DFADD` and codec banks | **Works (EER & OOD ranking)** | Lowers V14 `eval_18k` EER (`2.175% → 2.042%`); V16 lowers external `In-the-Wild` `minDCF` by **−5.18%** (`0.27318 → 0.25903`, `PASS`) |
| **`AttnLoraLinear` + `PerLayerNormStack` + `last_hidden_state` pinning** | Exposes $W_0 + \frac{\alpha}{r}BA$ via `.weight` so SDPA attention receives gradients; pins layer $L$ against ~200× scale shift; normalizes each SSL layer in FP32 | **Verified bug fix; gain unisolated** | Eliminated silent zero-gradient LoRA in V8 and cross-version activation drift; isolated metric delta was not ablated alone |
| **Seam-free windowing (`tile_short_xfa`) + FP32 heads / FP64 eval** | Up to 4 evenly spaced 4 s native-rate slices; `10 ms` linear cross-fade for `< 4 s` clips; FP32 normalization and head pooling | **Works (numerical hygiene)** | Eliminates hard-click padding artifacts and FP16 pooling overflow; exact ROC/PAV reproducibility across unit tests |
| **Quality-routed `softmin_moe` (`V16`)** | 7 acoustic quality features route a 5-class softmax mixture over 5 monotone channel experts + `softmin(β=1.5)` | **Failed at operating point** | Preserves ranking (`Cllr_min`) and clears all 7 dev gates, but degrades `actDCF` on **24/24** panel×codec cells and doubles in-domain calibration loss |
| **Replacing `XLS-R Nes2Net-X` with a 2nd `WavLM-Large` head** | Swaps multilingual `XLS-R Nes2Net-X` for a second English `WavLM-Large MHFA-Disp` slot inside V16 | **Regressed in-domain** | Coincides with failing both `eval_18k` and `F1`, plus `TTS` (`1.1740×`) and `VC` (`1.1356×`) subgroup breaches on `F1` |
| **3-member ensembling for `minDCF` alone** | Fuses three correlated SSL detectors (`ρ > 0.90`) across two distinct backbones | **Redundant for `minDCF`** | V14 ensemble (`0.05255`) matches standalone `Nes2Net-X` (`0.05258`); V15's improved `Nes2Net-X` received weight `0.0` in fusion (76% overlap) |

*Table 8. Evidence-graded synthesis of architectural components across V14 and V16.*

### 9.1 What Works in Practice (and How)

1. **Multi-scale, GroupNorm-only temporal modeling over multilingual SSL states (`FixedNes2NetXBackend` + `XLS-R-300M`).** Spoofing artifacts operate across multiple timescales—sub-phonemic phase discontinuities (10–30 ms), formant/pitch transitions (50–150 ms), and prosodic/codec frame-boundary regularity (200–500 ms). `FixedNes2NetXBackend` captures all of these simultaneously by projecting a learned softmax mixture of all 25 normalized `XLS-R-300M` layers into 256 channels, splitting them into 8 hierarchical scales with exponentially increasing dilations `(1, 2, 4, 1, 2, 4, 8)`, and replacing BatchNorm completely with `GroupNorm` + masked attentive statistics pooling. Removing BatchNorm (which broke V11) prevents batch-composition statistics from leaking across mixed codec/clean mini-batches. Empirically, this single member carries nearly all of V14's in-domain discrimination (`0.05258` minDCF on `eval_18k`, `0.04978` on `F1`).
2. **Making all-layer SSL adaptation numerically real (`AttnLoraLinear` + `PerLayerNormStack` + `last_hidden_state` pinning).** Pretrained speech encoders concentrate acoustic/vocoder artifacts in lower-to-middle transformer layers and phonetic/speaker semantics in upper layers, with raw layer norms varying by orders of magnitude. Three low-level engineering choices make multi-layer adaptation function as intended: (i) `AttnLoraLinear` overrides `.weight` so PyTorch SDPA attention paths (`WavLMAttention`) actually compute and backpropagate through LoRA deltas rather than silently skipping them; (ii) `collect_hidden_states` pins the final layer to `last_hidden_state` to prevent ~200× scale shifts across `transformers` versions; and (iii) `PerLayerNormStack` normalizes every transformer layer independently in FP32 before pooling so no single high-variance layer drowns out subtle spoof cues.
3. **Simple regularized global fusion for threshold stability (`BOSARIS ridge`).** Because SSL detectors trained on the same corpus produce highly correlated logits, unregularized non-negative logistic regression collapses weight onto whichever member looks cleanest on development data (zeroing out `Nes2Net-X`). Adding a small L2 penalty ($\lambda = 5\times 10^{-4}$) with target prior $\tilde{\pi} = 0.05$ and folding the 1-D recalibration slope (`1.1995`) into a single affine map preserves both diversity and LLR scale—keeping `actDCF` tightly bounded across `eval_18k`, `F1`, and `In-the-Wild`.
4. **Shared-backbone dual-slot inference (`SharedWavLMDualHead`) as a deployment primitive.** Running multiple 300M-parameter SSL encoders concurrently exhausts a 2.0 GB single-T4 VRAM budget. Sharing one cryptographically verified frozen base weight tensor across two switched LoRA adapter slots cuts resident GPU memory by **0.60 GB (−29.3%)** while preserving numerical equivalence to two independent detectors (`max |Δ| = 0.00793` in FP16). Importantly, the `shared_xlsr_trio_fp16` benchmark variant (`1.4485 GB`, `168.70 ms` median p95) confirms this exact same memory-sharing pattern works equally well when sharing `XLS-R-300M` across `SLS-AASIST` and `Nes2Net-X` in V14—decoupling the VRAM win from V16's model changes.
5. **Cross-backbone complementarity and external synthesis exposure for OOD generalization.** While `XLS-R-300M` dominates coded ASVspoof 5 detection, pairing it with noise-robust `WavLM-Large` lowers `eval_18k` EER (`2.175% → 2.042%`), and V16's combination of codec-tuned `WavLM-Large` + verified external corpora (`MLAAD`, `DFADD`) produces a statistically clear `−5.18%` `minDCF` reduction on uncoded external `In-the-Wild` speech (`0.27318 → 0.25903`, $p_{\text{cand\_better}} = 0.997$).

### 9.2 What Did Not Work (and Why)

1. **Label-free quality routing (`softmin_moe`) at a frozen Bayes operating point.** In principle, routing scores through channel-specific affine experts should shrink the condition-dependent calibration gap seen in V14. In practice, fitting five group experts and a 7-feature softmax router on development data passed all 7 dev gates yet **worsened `actDCF` on all 24 panel×codec cells** and inflated spoof acceptance at $\tau = \ln(1.9)$ everywhere (`8.43% → 12.20%` on `eval_18k`, `7.82% → 11.89%` on `F1`, `39.33% → 51.55%` on `In-the-Wild`). Because `Cllr_min` barely changed (or improved on `In-the-Wild`), the failure is purely **scale and intercept transport**: the calibrator's compressed weight norm, empirical dev prior (`llr_prior = 0.655` vs. V14's `0.05`), and lowered `neural` expert intercept (`1.867` vs. `2.525`) shifted outputs below the frozen Bayes threshold.
2. **Dropping `XLS-R Nes2Net-X` for a second `WavLM-Large` head.** Replacing the strongest in-domain member (`F1 minDCF 0.04978`) with a second English-pretrained `WavLM-Large MHFA-Disp` member (`F1 minDCF 0.07340`) reduced backbone diversity for multilingual/coded ASVspoof 5 evaluation and coincided with `TTS` (`1.1740×`) and `VC` (`1.1356×`) subgroup failures on `F1`.
3. **Over-relying on ensembling correlated SSL checkpoints.** Ensembling three models across only two backbones did not measurably beat standalone `Nes2Net-X` on `eval_18k` `minDCF` (`0.05255` vs. `0.05258`). Similarly, in V15, retraining `Nes2Net-X` on a verified codec bank improved standalone dev `minDCF` (`0.13998 → 0.13142`) yet earned zero fusion weight because 76% of its recovered spoof clips were already detected by the remaining ensemble members.
4. **Assuming inspected-subset codec gains replicate.** V16's `−16.8%` (`C04`) and `−22.9%` (`C07`) reductions on the repeatedly inspected `eval_18k` panel shrank to `−0.9%` and `−0.8%` on the fresh `F1` panel, demonstrating that subgroup point improvements on an exposed subset are unreliable proxies for generalization.

### 9.3 Design Takeaways for Future Countermeasures

Synthesizing Sections 6–9 yields four concrete engineering guidelines supported by the sealed record:

- **Combine the verified winners from both systems.** The strongest architecture implied by our measurements is **not** V14 or V16 as shipped, but V14's member set (`XLS-R SLS-AASIST` + `XLS-R Nes2Net-X` + `WavLM-Large MHFA-Disp`) paired with **`shared_xlsr_trio_fp16`** backbone sharing (`1.4485 GB` VRAM, clearing the `2.0 GB` gate) and **global BOSARIS ridge calibration** (preserving `actDCF`).
- **Gate calibrators on frozen-threshold `actDCF` and $C_{\text{llr}}$, never `minDCF` alone.** Any condition-aware calibrator must prove out-of-fold `actDCF` improvement at the exact deployment threshold $\tau$ across *every* codec group before freezing.
- **Measure marginal value inside the ensemble, not standalone.** A stronger single member (as in V15) adds zero operational value if its corrections overlap with existing ensemble members.
- **Keep confirmation slices strictly disjoint and sealed.** Without `F1` and `In-the-Wild`, `eval_18k` alone would have overstated V16's `C04`/`C07` and `TTS` behavior while hiding both the `F1` sign flips and the cross-domain tradeoff.

---

## 10. Threats to Validity, Limitations, and Open Hypotheses

We categorize the study's methodological boundaries across four validity dimensions:

### Internal Validity
- **Held-out exposure of `eval_18k`.** Because `eval_18k` was inspected from V8 through the V14 post-mortem, it is *held-out-informed*. Only `F1` and `In-the-Wild` provide uncontaminated confirmation, and `F1` still shares speakers and attack generators with `eval_18k`.
- **V14 baseline execution variant on `F1` and `In-the-Wild`.** Because the archived Stage 5 artifact covered `eval_18k` only, V14 reference scores on `F1` and `In-the-Wild` were produced by `shared_xlsr_trio_fp16` (exact FP32 parity and FP16 within bench tolerance, but not the original Stage 5 binary).
- **Unisolated causal mechanisms.** Replacing `XLS-R-300M Nes2Net-X` with a second English-only `WavLM-Large` head is a plausible hypothesis for V16's in-domain regression (standalone, the second WavLM head scored `F1 minDCF 0.07340` versus `0.04978` for `Nes2Net-X-hard`), as is V16's calibration prior mismatch for `actDCF` drift. Neither hypothesis was isolated by a controlled single-factor ablation and must be read as diagnostic, not causal proof.

### Construct Validity
- **Codec proxies.** Organisers' exact EnCodec wrapper parameters, AMR-NB quality 3 rate, and physical device paths (`C11`) are approximated rather than replicated verbatim.
- **Unmeasured `AttnLoraLinear` ablation.** Multiple recipe changes moved simultaneously between V8, V9, and V14; the standalone contribution of the SDPA LoRA fix was never isolated.

### Statistical & Calibration Validity
- **Small external speaker sample.** `In-the-Wild` contains only **54 speakers**, yielding wide cluster-bootstrap intervals (`[-0.02681, -0.00365]`) on predominantly uncoded audio.
- **Unmodeled pretraining correlation.** Both ensembles share frozen `XLS-R-300M` and `WavLM-Large` pretraining whose upstream speaker/corpus inventories are untraceable; paired bootstrap intervals do not account for shared-pretraining covariance or threshold coupling.

### External & Deployment Validity
- **Hardware and scope limits.** Deployment metrics characterize a single NVIDIA T4 in FP16 on one 50-clip manifest excluding FLAC decode. Results do not establish behavior on unseen languages, unmodeled neural codecs (`DAC`, `Mimi` were evaluated only in dev diagnostics), or white-box adaptive attackers.
- **Training code omitted.** This release provides frozen inference, calibration, and evaluation code only.

---

## 11. Reproducibility and Cryptographic Integrity

Every inference run of `rvsd-score` verifies all checkpoint, calibrator, shared-base, and lock digests against the SHA-256 values pinned in `src/rvsd/configs/v14_ensemble.yaml` and `src/rvsd/configs/v16_ensemble.yaml` prior to weight loading (`--no-verify` must not be used for reproduction). Complete hashes, environment pins, and panel reconstruction procedures appear in [`reproducibility.md`](reproducibility.md).

- **Frozen Model Bundles (Private W&B Project, research access on request):**
  - V14: `sih-telephoney-audio-deepfake-detection/realtime-voice-deepfake-detection-models/v14-ensemble:v0`
  - V16: `sih-telephoney-audio-deepfake-detection/realtime-voice-deepfake-detection-models/v16-ensemble:v0`
- **Experiment Archive:** 114 runs spanning V6–V16 (89 replayed from offline logs, 25 reconstructed from saved histories/ledgers; 4,054 history rows) at [wandb.ai/sih-telephoney-audio-deepfake-detection/realtime-voice-deepfake-detection](https://wandb.ai/sih-telephoney-audio-deepfake-detection/realtime-voice-deepfake-detection?nw=pe6aa4v13yf) (curated views: [Overview](https://wandb.ai/sih-telephoney-audio-deepfake-detection/realtime-voice-deepfake-detection?nw=pe6aa4v13yf), [Sealed Confirmation & Calibration](https://wandb.ai/sih-telephoney-audio-deepfake-detection/realtime-voice-deepfake-detection?nw=uumnvuyn6ro), [SSL Training Curves](https://wandb.ai/sih-telephoney-audio-deepfake-detection/realtime-voice-deepfake-detection?nw=23q3v4og5p6), [Legacy V9–V12](https://wandb.ai/sih-telephoney-audio-deepfake-detection/realtime-voice-deepfake-detection?nw=93jartf1haw)).
- **Deterministic Tables & Figures:** Every table and figure in this monograph (Figures 1–8) is generated purely from scrubbed JSON/CSV tables in [`results/`](../results) and packaged calibrator configs via `python docs/figures/make_figures.py` and `python docs/figures/make_animated_graphics.py`.

---

## References

1. X. Wang, H. Delgado, H. Tak, J.-w. Jung, H.-j. Shim, M. Todisco, I. Kukanov, X. Liu, M. Sahidullah, T. Kinnunen, N. Evans, K. A. Lee, and J. Yamagishi, *"ASVspoof 5: Crowdsourced speech data, deepfakes, and adversarial attacks at scale,"* ASVspoof 2024 Workshop / arXiv:2408.08739 & arXiv:2502.08857, 2024–2025.
2. J.-w. Jung, H.-S. Heo, H. Tak, H.-j. Shim, J. S. Chung, B.-J. Lee, H.-J. Yu, and N. Evans, *"AASIST: Audio anti-spoofing using integrated spectro-temporal graph attention networks,"* Proc. IEEE ICASSP, pp. 6367–6371, 2022.
3. Q. Zhang, S. Wen, and T. Hu, *"Audio deepfake detection with self-supervised XLS-R and SLS classifier,"* Proc. ACM Multimedia, 2024.
4. J. Peng, O. Plchot, T. Stafylakis, L. Mošner, L. Burget, and J. Černocký, *"An attention-based backend allowing efficient fine-tuning of transformer models for speaker verification (MHFA),"* Proc. IEEE SLT, 2022.
5. T. Liu, D. A. Reynolds, H. Li, and K. A. Lee, *"Nes2Net: A lightweight nested architecture for foundation model driven speech anti-spoofing,"* IEEE/ACM TASLP / arXiv:2504.05657, 2025.
6. A. Babu, C. Wang, A. Tjandra, K. Lakhotia, Q. Xu, N. Goyal, K. Singh, P. von Platen, Y. Saraf, J. Pino, A. Baevski, A. Conneau, and M. Auli, *"XLS-R: Self-supervised cross-lingual speech representation learning at scale,"* Proc. Interspeech, pp. 2278–2282, 2022.
7. S. Chen, C. Wang, Z. Chen, Y. Wu, S. Liu, Z. Chen, J. Li, N. Kanda, T. Yoshioka, X. Xiao, J. Wu, L. Zhou, S. Ren, Y. Qian, Y. Qian, J. Wu, M. Zeng, X. Yu, and F. Wei, *"WavLM: Large-scale self-supervised pre-training for full stack speech processing,"* IEEE JSTSP, vol. 16, no. 6, pp. 1505–1518, 2022.
8. E. J. Hu, Y. Shen, P. Wallis, Z. Allen-Zhu, Y. Li, S. Wang, L. Wang, and W. Chen, *"LoRA: Low-rank adaptation of large language models,"* Proc. ICLR, 2022.
9. N. Brümmer and E. de Villiers, *"The BOSARIS toolkit: Theory, algorithms and code for surviving the new DCF,"* NIST SRE Analysis Workshop / arXiv:1304.2865, 2013.
10. A. Défossez, J. Copet, G. Synnaeve, and Y. Adi, *"High fidelity neural audio compression (EnCodec),"* TMLR / arXiv:2210.13438, 2022.
11. H. Siuzdak, *"SNAC: Multi-scale neural audio codec,"* Audio Imagination Workshop at NeurIPS, 2024.
12. X. Zhang, D. Zhang, S. Li, Y. Zhou, and X. Qiu, *"SpeechTokenizer: Unified speech tokenizer for speech large language models,"* Proc. ICLR, 2024.
13. R. Kumar, P. Seetharaman, A. Luebs, I. Kumar, and K. Kumar, *"High-fidelity audio compression with improved RVQGAN (DAC),"* Proc. NeurIPS, 2023.
14. A. Défossez, L. Mazaré, M. Orsini, A. Lakhotia, P. Pérez, H. Jégou, E. Grave, and N. Zeghidour, *"Moshi: A speech-text foundation model for real-time dialogue (Mimi codec),"* Kyutai / arXiv:2410.00037, 2024.
15. N. M. Müller, P. Czempin, F. Dieckmann, A. Froghyar, and K. Böttinger, *"Does audio deepfake detection generalize? (In-the-Wild),"* Proc. Interspeech, pp. 2783–2787, 2022.
16. N. M. Müller, P. Kawa, W. H. Choong, E. Casanova, E. Gölge, T. Müller, P. Syga, P. Sperl, and K. Böttinger, *"MLAAD: The multi-language audio anti-spoofing dataset,"* Proc. IJCNN, 2024.
17. J. Du, I.-M. Lin, I.-H. Chiu, W. Chen, H.-Y. Lee, and Y. Tsao, *"DFADD: The diffusion and flow-matching based audio deepfake dataset,"* Proc. IEEE SLT / arXiv:2409.08731, 2024.
