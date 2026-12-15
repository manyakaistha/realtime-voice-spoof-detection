# Codec-aware SSL ensembles for real-time voice spoofing detection: a sealed comparison of two frozen systems on ASVspoof 5

Manya Kaistha, 2026. Software and evaluation record; not peer reviewed.

## Abstract

We describe two frozen spoofing countermeasures for 4 s windows of telephony-band audio and a
pre-registered, sealed comparison between them. V14 fuses three LoRA-adapted self-supervised detectors
(XLS-R-300M with SLS-AASIST and Nes2Net-X heads, WavLM-Large with an MHFA-Disp head) with a
BOSARIS-style ridge calibrator. V16 shares one frozen WavLM-Large between two MHFA-Disp heads, keeps an
XLS-R SLS-AASIST member, and replaces linear fusion with a quality-routed mixture of experts. On the
ASVspoof 5 evaluation panels V14 remains better: minDCF 0.05255 against 0.05477 on eval_18k and 0.04805
against 0.04849 on F1, with V16 failing both registered gates. On external In-the-Wild audio V16 passes,
reducing minDCF from 0.27318 to 0.25903 (paired speaker-clustered bootstrap delta 95% CI [-0.02681,
-0.00365], 54 speakers). V16 also raises actDCF on every panel, which we attribute to calibration drift
of the routed calibrator. Under a matched deployment benchmark on a single T4, V16 lowers peak GPU memory
from 2.0484 GB to 1.4488 GB, bringing the system under the 2.0 GB gate; the latency difference is
inconclusive. We also report the negative results (V10, V11, V15) and a post-mortem of how V14 was
selected, because the process failures matter as much as the final numbers.

## 1. Introduction

A voice spoofing countermeasure placed on a telephony path sees audio that has been through a codec,
often more than one, before it reaches the detector. ASVspoof 5 [1] reflects this by applying a family
of codec conditions (C01 to C11) to its evaluation data. A usable detector also has to answer within a
fixed budget on modest hardware. We target 4 s windows, a p95 latency below 250 ms and under 2.0 GB of
GPU memory on a single T4 in FP16, and we require a calibrated log-likelihood-ratio output with one
frozen decision threshold, so that an operating point chosen offline survives deployment.

The project went through sixteen versions. Early versions (V1 to V5) were exploratory and have no
comparable metric. V6 to V9 established a protocol and a corrected adapter, V10 to V13 explored heads and
fusion, V14 produced the champion, and V15 and V16 attempted to improve it under pre-registered gates.
This report concentrates on V14 and V16 because they are the only systems with a sealed, matched
comparison. Section 7 summarises the rest.

Contributions are modest and specific: a release of the frozen inference, calibration and evaluation
code; a sealed comparison with one score file per panel and a pre-registered decision rule; a matched
deployment benchmark; and an account of what did not work.

## 2. Related work

ASVspoof 5 [1] provides crowdsourced speech, a large attack set and codec conditions for spoofing and
deepfake detection. AASIST [2] is a graph-attention back end over spectro-temporal features; SLS [3]
fuses all layers of an XLS-R front end for spoof detection and is the basis of our SLS-AASIST member.
MHFA [4] is a factorised attention back end that allows efficient fine-tuning of transformer encoders,
and Nes2Net [5] is a nested Res2Net back end for foundation-model-driven anti-spoofing. XLS-R [6] and
WavLM [7] are the two self-supervised front ends we use. Low-rank adaptation [8] provides the trainable
parameters. Score calibration and fusion follow the BOSARIS toolkit [9]: logistic regression fusion with
a prior-weighted objective. Neural audio codecs used to build channel conditions are EnCodec [10], SNAC
[11], SpeechTokenizer [12], DAC [13] and Mimi [14]. External corpora are In-the-Wild [15], MLAAD [16] and
DFADD [17].

## 3. System description

### 3.1 Backbones and LoRA

Both systems use frozen pretrained encoders, XLS-R-300M (`facebook/wav2vec2-xls-r-300m`) and WavLM-Large
(`microsoft/wavlm-large`), loaded with the SDPA attention implementation, and train only low-rank
adapters and the heads.

The Hugging Face WavLM attention path passes `q_proj.weight` and `v_proj.weight` directly to
`F.multi_head_attention_forward`, which bypasses the `forward()` of a standard PEFT LoRA linear layer. An
attention adapter attached in the usual way therefore receives no gradient and has no effect. This
affected the V8 attention adapters and was first recorded during V9, which worked around it by adapting
only the feed-forward projections. From V14 on, `AttnLoraLinear` (`src/rvsd/models/lora.py`) replaces the
`nn.Linear` and exposes `.weight` as a property returning the base weight plus the scaled low-rank
product, so both call paths reach the adapted projection. `inject_all_layer_lora` wraps the query, key,
value and output projections and both feed-forward linears in every encoder layer. A gradient check
(a forward and backward pass asserting a non-zero gradient on every trainable LoRA tensor) guarded the
training code. How much of the V8 to V9/V14 improvement is attributable to this fix alone was not
isolated: many changes moved together.

### 3.2 Heads

- **SLS-AASIST** (`sls_aasist.py`): sensitive-layer fusion over the encoder layers followed by a compact
  AASIST-style head.
- **MHFA-Disp** (`mhfa.py`): multi-head factorised attention over per-layer-normalised states, with a
  cross-layer dispersion feature and a frame-level multiple-instance (MIL) logit; computed in FP32.
- **Nes2Net-X** (`nes2net.py`): nested Res2Net-X with mask-aware attentive statistics and a frame-level
  MIL logit. The released version fixes defects of the first attempt (V11): scale 0 is never dropped,
  channel mixing precedes the scale split, all normalisations are GroupNorm, and the path is FP32.

### 3.3 Windowed readout

Files longer than 4 s contribute up to four evenly spaced 4 s windows, cut at the native rate and then
resampled to 16 kHz. Files shorter than 4 s are extended to 4 s by cross-faded tiling so that the repeat
seam carries no hard click. For every window a member produces a clip logit and a MIL logit; both are
averaged over windows and blended as `(1 - mil_alpha) * logit + mil_alpha * mil_logit`. `mil_alpha` is
0.0 for the WavLM MHFA-Disp members and 0.15 for the XLS-R SLS-AASIST and Nes2Net-X members. Waveforms are
normalised to zero mean and unit variance in FP32.

### 3.4 V14 calibration

The three member scores are fused by a prior-weighted logistic regression with non-negative weights and
an L2 penalty (ridge lambda 0.0005), followed by an unpenalised slope and bias recalibration (scale
1.199536) folded back into the weights, so the deployed form is one affine map of the standardised
member scores. The fitted weights are 3.1138 for WavLM-Large MHFA-Disp, 3.5055 for XLS-R SLS-AASIST and
1.1889 for XLS-R Nes2Net-X. The decision threshold is fixed at 0.6418538861723947 (Section 5.2).

### 3.5 V16 calibration: softmin_moe

Member scores are standardised and a soft-min over members (beta 1.5) is appended as an extra feature.
One affine calibrator per channel group (clean, dsp_nb, dsp_wb, neural, compound; ridge lambda 0.001) maps
these features to an LLR. A multinomial logistic router over seven label-free signal-quality features
gives group probabilities (moe shrinkage 0.012), and the output LLR is the
probability-weighted mixture of the group outputs. The features, computed from the first 4 s of the
decoded 16 kHz audio before any tiling, are `spectral_rolloff_85_hz`, `low_band_ratio_0_1k`,
`mid_band_ratio_1_4k`, `high_band_ratio_4_8k`, `clipping_frac`, `voicing_active_frac` and
`zero_crossing_rate`. Inputs that the router cannot support (too short, silent or with non-finite
features) fall back to the global affine map. Every map is monotone increasing in each member score, so
the fusion cannot invert a member's ranking. The calibrator was fitted with nested speaker-disjoint
cross-validation and reuses the V14 threshold.

### 3.6 Shared-WavLM dual head

V16 holds one frozen WavLM-Large and two named LoRA slots, each with its own per-layer LayerNorms and
MHFA-Disp head (`SharedWavLMDualHead`). The backbone runs once per slot with the active slot switched, so
outputs match two independent detectors up to floating-point reordering; the deploy bench's fused-path
parity check reports a maximum absolute FP16 difference of 0.00793 (worst case over runs). The XLS-R member is a
weight-space soup of SLS-AASIST checkpoints (WiSE-FT style interpolation); the exact recipe is recorded
in the run records, not here.

## 4. Data and augmentation

### 4.1 ASVspoof 5

Training uses the ASVspoof 5 training partition (A01 to A08, about 182k utterances for V14). The
development partition (A09 to A16, 785 speakers) is split speaker-disjointly into checkpoint-selection and
calibration parts. The evaluation partition covers A17 to A32 with codec conditions C01 to C11 and
contains 737 bona fide speakers. No audio is redistributed here.

### 4.2 Codec banks and provenance

V14 trained with FFmpeg and EnCodec channel caches and a GPU augmentation stack (room impulse responses,
MUSAN noise, band-limiting and FIR filtering). The post-mortem (Section 7) found that this simulated the
evaluation codecs poorly: the `amr_nb` channel was in fact AAC at 32 kbps because FFmpeg lacked the
encoder, and C01, C02, C03, C06, C09 and C11 were never simulated. V15 and V16 therefore built codec banks in
which the encoder identity is checked fail-closed in code and recorded per row (`actual_encoder`,
`tool_version`, `observed_kbps`, `is_proxy`), with bona fide and spoof rows treated symmetrically.

| Condition | Encoder required |
|---|---|
| C01 opus_wb, C08 opus_nb | libopus |
| C02 amr_wb | libvo_amrwbenc |
| C03 speex_wb, C10 speex_nb | libspeex |
| C04 encodec_wb | EnCodec |
| C05 mp3_wb | libmp3lame |
| C06 m4a_wb | aac |
| C07 mp3_encodec_wb | libmp3lame, then EnCodec |
| C09 amr_nb | libopencore_amrnb |
| C11 | proxy only (not reproducible exactly) |

The organisers' exact EnCodec settings are not known, so the EnCodec-based conditions are proxies. AMR-NB
quality 3 specifies a rate that is not an AMR-NB mode; a neighbouring mode was used as the proxy. C11
(device, Bluetooth and cable paths) cannot be reproduced exactly: V15 used a band-limited, noisy proxy
that was excluded from training, and V16 built C11_v2 with four synthetic sub-modes (VoIP packet-loss
concealment, Teams-style noise cancellation, Bluetooth hands-free, analogue reverb; 16,000 rows).

V16 added neural-codec conditions (8,000 rows): EnCodec-48k at 3, 6, 12 and 24 kbps (2,800 rows),
SNAC-24k (2,800) and SpeechTokenizer with 4, 6 and 8 quantisers (2,400). DAC and Mimi are held out of
training in both V15 and V16 and used only for development diagnostics. External synthetic data in V16
comes from MLAAD English voice-conversion material (17,755 rows; XTTS, YourTTS and Sesame generators
excluded) and DFADD (23,200 rows from 7 generators: 12,000 bona fide, 11,200 spoof). Every bank report has
status `verified`, zero overlap with sealed identifiers and zero banned codecs
(`results/codec_banks.json`). The V15 full training bank has 37,594 rows and its development bank 12k.

## 5. Evaluation protocol

### 5.1 Panels

| Panel | Content | Role |
|---|---|---|
| dev calibration panel | 9,008 utterances, 585 speakers | calibration and gate checks during development |
| eval_18k | 18,000 of 680,774 evaluation utterances, 737 speakers | in-domain; held-out-informed |
| F1 | 24,000 ASVspoof 5 evaluation utterances, 737 speakers | in-domain; frozen for V15, first scored in V16 confirmation |
| In-the-Wild | 8,000 utterances, 4,000 per class, 54 speakers | external; manifest frozen before scoring |
| F2_reserve | not scored | reserve |

eval_18k is a capped subset that has been inspected since V8 and was used in the V14 post-mortem. It is
held-out-informed, not a fresh test. F1 and In-the-Wild are the cleaner confirmations. The manifest hash of
`F2_reserve` was registered in advance; the project's job ledger and quota log contain no job that touched
it, and the pipeline flag recording this is self-attested. The audio manifest itself was not available to
re-hash, so "untouched" means never scored by any recorded job.

### 5.2 Metrics and operating point

minDCF, actDCF, EER and Cllr follow ASVspoof 5 Track 1 with pi_spoof 0.05, C_miss 1 and C_fa 10 (full
definitions in [methodology](methodology.md)). The Bayes threshold for these costs is
ln((1 - pi_spoof) * C_miss / (pi_spoof * C_fa)) = ln(1.9) = 0.6418538861723947, used by both systems.

### 5.3 Pre-registration and one candidate score file per panel

The V15 pre-registration fixed the gates, the panels, the bootstrap settings and the F2_reserve hash
before any candidate was scored on a sealed panel. For V16 each sealed panel has one candidate
score file, whose SHA-256 matches the comparator input; nothing was retuned after confirmation. Two
kernel launches (`eval_18k` candidate and the V14 F1 reference) were pushed and relaunched as
second attempts. The quota accounting shows the first attempts consumed no GPU time and produced no
scores; why they stopped is not recorded. We therefore claim one score file per panel, not that every kernel
ran exactly once.

### 5.4 Paired speaker-clustered bootstrap

For each panel, speakers are resampled with replacement (all utterances of a drawn speaker are kept) and
the same index set is applied to both systems. minDCF is recomputed with its threshold re-optimised on each
resample for each system, and delta = minDCF(V16) - minDCF(V14) is recorded. There are 1,000 draws with
seed 1337, a draw is skipped when a resample contains one class only, and at least 950 draws must remain
(all 1,000 were valid on every panel). The interval is the two-sided 95% percentile interval.
`p_cand_better` is the fraction of valid draws with delta below zero. It is not a p-value and does not
model the correlation introduced by shared SSL pretraining.

### 5.5 Registered gate

A candidate passes a panel only if the upper 95% bound of delta is below zero, pooled EER is no worse,
every attack family and codec condition stays within 1.10 times the baseline minDCF at the point
estimate (eval_18k and F1), and the Stage 5 replay of the V14 baseline matches. Simultaneous subgroup
bounds are reported but never change the verdict; on eval_18k and F1 they are inconclusive.

## 6. Results

### 6.1 Sealed confirmation

The decision recorded by the pipeline is `CONFIRM_PASS_ITW_FAIL_18K_F1`: V16 passes In-the-Wild and
fails eval_18k and F1. V14 stays the ASVspoof 5 champion.

| Panel | System | minDCF | EER (%) | actDCF | Cllr | Cllr_min |
|---|---|---|---|---|---|---|
| eval_18k | V14 | 0.05255 | 2.042 | 0.08908 | 0.14176 | 0.08162 |
| eval_18k | V16 | 0.05477 | 2.150 | 0.12390 | 0.19877 | 0.08266 |
| F1 | V14 | 0.04805 | 1.725 | 0.08436 | 0.13552 | 0.07484 |
| F1 | V16 | 0.04849 | 1.800 | 0.12315 | 0.19444 | 0.07699 |
| In-the-Wild | V14 | 0.27318 | 9.625 | 0.44265 | 0.57956 | 0.33836 |
| In-the-Wild | V16 | 0.25903 | 9.150 | 0.54637 | 0.64826 | 0.32521 |

*Panels: eval_18k, F1, In-the-Wild as in Section 5.1. Source: sealed confirmation comparator outputs
(`results/headline.json`). The V14 eval_18k row is the archived Stage 5 score file replayed exactly; the
V14 F1 and In-the-Wild rows come from V16-side reference runs using the `shared_xlsr_trio_fp16`
deployment variant, not from the original Stage 5 artefact.*

| Panel | Delta minDCF | 95% CI | p_cand_better | Relative change (%) | Verdict |
|---|---|---|---|---|---|
| eval_18k | +0.00222 | [-0.00066, +0.00467] | 0.058 | +4.22 | FAIL |
| F1 | +0.00044 | [-0.00122, +0.00277] | 0.205 | +0.91 | FAIL |
| In-the-Wild | -0.01415 | [-0.02681, -0.00365] | 0.997 | -5.18 | PASS |

*Delta is V16 minus V14; 1,000 paired speaker-clustered draws, seed 1337. Source: `results/headline.json`.*

![Bootstrap deltas](figures/fig1_bootstrap_delta.png)

*Figure 1. Paired speaker-clustered bootstrap delta of minDCF per panel (point estimate and 95% interval;
values below zero favour V16). Only In-the-Wild excludes zero. Data: `results/headline.json`.*

The In-the-Wild gain is statistically clear within its 54 speakers: V16 had lower minDCF in 99.7% of the
1,000 draws. It is a single external panel with mostly uncoded audio, both systems share SSL pretraining
whose corpora cannot be traced, and the interval is wide. EER on In-the-Wild falls from 9.625% to 9.150%.

On eval_18k the V16 failure reasons are: the upper bound of the paired minDCF interval is above zero,
pooled EER is higher (2.150% against 2.042%), and uncompressed audio, C01, C02 and C05 exceed the 1.10x
subgroup margin. On F1 the reasons are the interval, pooled EER, and the attack families TTS and VC plus
codec C01.

### 6.2 Calibration

![Calibration](figures/fig2_calibration_min_vs_act_dcf.png)

*Figure 2. minDCF (re-optimised threshold, filled) and actDCF (frozen threshold, hollow) per panel and
system. The gap between the two markers is the calibration loss. Data: `results/headline.json`.*

V16 has higher actDCF than V14 on all three panels (0.12390 against 0.08908 on eval_18k, 0.12315 against
0.08436 on F1, 0.54637 against 0.44265 on In-the-Wild), while its Cllr_min is nearly equal to V14's on
eval_18k (0.08266 and 0.08162) and F1 (0.07699 and 0.07484) and lower on In-the-Wild (0.32521 against
0.33836). Cllr_min is the cost after optimal monotone recalibration, so
this pattern says the V16 ranking is comparable to V14 while its LLR scale at the frozen threshold is not.
We attribute the actDCF gap to softmin_moe calibration drift. The share of spoof utterances accepted at
the frozen threshold is higher for V16 on every panel (12.20% against 8.43% on eval_18k, 11.89% against
7.82% on F1, 51.55% against 39.33% on In-the-Wild).

### 6.3 Per-codec minDCF

| Codec | eval_18k V14 | eval_18k V16 | Change (%) | F1 V14 | F1 V16 | Change (%) |
|---|---|---|---|---|---|---|
| uncompressed | 0.00863 | 0.00997 | +15.6* | 0.01682 | 0.01749 | +4.0 |
| C01 | 0.02722 | 0.03289 | +20.9* | 0.02589 | 0.02926 | +13.0* |
| C02 | 0.01261 | 0.01529 | +21.3* | 0.02248 | 0.02024 | -10.0 |
| C03 | 0.05131 | 0.04551 | -11.3 | 0.03830 | 0.03944 | +3.0 |
| C04 | 0.14419 | 0.11999 | -16.8 | 0.12473 | 0.12363 | -0.9 |
| C05 | 0.01045 | 0.01285 | +23.0* | 0.01152 | 0.00922 | -20.0 |
| C06 | 0.02456 | 0.02661 | +8.4 | 0.01590 | 0.01413 | -11.1 |
| C07 | 0.10961 | 0.08446 | -22.9 | 0.13425 | 0.13313 | -0.8 |
| C08 | 0.06027 | 0.05700 | -5.4 | 0.07475 | 0.07363 | -1.5 |
| C09 | 0.06505 | 0.06072 | -6.7 | 0.05518 | 0.05518 | 0.0 |
| C10 | 0.07408 | 0.07609 | +2.7 | 0.08259 | 0.08769 | +6.2 |
| C11 | 0.02177 | 0.02297 | +5.6 | 0.01267 | 0.01382 | +9.1 |

*Asterisk: V16 minDCF exceeds 1.10 times V14 at the point estimate. Change is relative to V14. Panels:
eval_18k and F1; source: sealed confirmation comparator outputs (`results/per_codec_min_dcf.csv`).*

![Per-codec minDCF](figures/fig3_per_codec_min_dcf.png)

*Figure 3. minDCF per codec condition for V14 and V16 on eval_18k (top) and F1 (bottom). Data:
`results/per_codec_min_dcf.csv`.*

The hard-codec improvements that motivated V16 are real on eval_18k (C04 -16.8%, C07 -22.9%) but do not
replicate on F1, where the same conditions move by -0.9% and -0.8%. Only C04, C07 and C08 improve on
both panels, and on F1 by less than 2%. On eval_18k, the uncompressed condition, C01, C02 and C05 are
worse by 15.6% to 23.0%. We did not test whether the eval_18k codec gains are specific to that subset's speakers and
attacks. C04 and C07 are also the conditions with the highest minDCF for both systems on both panels.

### 6.4 Attack families

| Family | eval_18k V14 | eval_18k V16 | Ratio V16/V14 (eval_18k) | Ratio V16/V14 (F1) |
|---|---|---|---|---|
| ADVERSARIAL | 0.04387 | 0.04420 | 1.0074 | 1.0013 |
| CLONE | 0.14415 | 0.15080 | 1.0461 | 1.0346 |
| TTS | 0.01460 | 0.01378 | 0.9441 | 1.1740 |
| VC | 0.01737 | 0.01821 | 1.0480 | 1.1356 |

*Panels: eval_18k and F1; source: `results/per_family_min_dcf.csv`. The F1 comparator output records ratios
only.*

The TTS result flips sign between panels (better on eval_18k, 1.1740 times worse on F1), which is another
reason to read the in-domain panels as "no reliable improvement" rather than as a mixed win.

### 6.5 Members alone

| Member | Backbone | eval_18k minDCF | eval_18k EER (%) |
|---|---|---|---|
| SLS-AASIST | XLS-R-300M | 0.07573 | 2.683 |
| MHFA-Disp | WavLM-Large | 0.06612 | 2.592 |
| Nes2Net-X (hard recipe) | XLS-R-300M | 0.05258 | 2.175 |
| V14 ensemble | all three | 0.05255 | 2.042 |

*Panel: eval_18k; source: V14 Stage 5 frozen evaluation report (`results/frozen_artifacts.json`).*

The V14 ensemble (0.05255) is indistinguishable in minDCF from its best single member, Nes2Net-X
(0.05258); fusion helps mainly EER. We did not compute a paired interval for this comparison and do not
claim that fusion improved minDCF.

### 6.6 Deployment

See Section 8.

## 7. Ablations and progression V5 to V16

![Evolution across versions](figures/fig4_evolution.png)

*Figure 4. Best sourced metric per version, one facet per metric and panel. Points in different facets
are not comparable and are not connected. Hollow markers are NO_KEEP versions. V5 has no generalisation
metric. Data: `results/evolution.csv`.*

The per-version narrative, tables and the V14 post-mortem are in
[experiments and ablations](experiments_and_ablations.md). The points that shape the conclusions:

- The first comparable number is V6 (dev EER 3.97%). V5 was a single-generator overfit probe whose
  synthetic data came from Chatterbox-Turbo, which applies a PerTh watermark unconditionally, and whose
  train and dev splits shared speakers by design. Neither effect was measured. They are known confounds
  that motivated the move to ASVspoof 5.
- V8 to V9 corrected the inert attention LoRA by moving it to the feed-forward layers; V14 fixed it for
  attention through `AttnLoraLinear`.
- V10 (layer-aware attentive pooling) and V11 (Nes2Net-style back end on the V9 recipe) were rejected
  on development data. V15 (a codec-matched bank for the dominant member) improved that member alone on
  the 12k development panel but was redundant inside the fusion and was not scored on any sealed panel.
- V14 was selected with a development proxy that ranked its members in the reverse of their held-out
  order (Spearman correlation -1.0 over three members). It worked, but not by design.
- V16 went through five training and calibration waves, each of which ended `NO_KEEP` at calibration.
  A `softmin_moe` calibrator built on the Wave 5 members then passed all seven development gates, and
  that candidate failed on the two sealed ASVspoof 5 panels.

## 8. Deployment

![Latency versus VRAM](figures/fig5_latency_vs_vram.png)

*Figure 5. p95 latency per 4 s clip versus peak allocated GPU memory for the systems benchmarked under the
matched protocol, with the 250 ms and 2.0 GB gates. Horizontal bars span the median-of-run p95 and the
maximum p95. Data: `results/deploy_bench.json`.*

| System | p95 (ms) | Median-of-run p95 (ms) | Mean (ms) | Peak (GB) | Peak (GiB) | Gate |
|---|---|---|---|---|---|---|
| V14 trio | 176.65 | 167.59 | 162.37 | 2.0484 | 1.9077 | fails VRAM |
| V16 | 172.39 | 171.23 | 162.44 | 1.4488 | 1.3493 | passes |
| Shared-XLS-R trio (bench variant) | 179.63 | 168.70 | 159.42 | 1.4485 | 1.3490 | passes |
| WavLM + AASIST duo (bench variant) | 114.01 | 111.56 | 107.52 | 1.4001 | 1.3040 | passes |

*Single NVIDIA T4, FP16, the same 50-clip manifest (identical SHA-256), 5 runs of 50 clips, FLAC decode
excluded. p95 is the maximum over the five per-run p95 values; memory is peak allocated, in GB (10^9
bytes). Sources: deploy bench reports (`results/deploy_bench.json`). The two bench variants were not
shipped.*

The V14 and V16 benches ran in separate sessions. The speed ordering depends on the statistic: V16 is
faster on maximum p95 (172.39 against 176.65 ms), while V14 is faster on median-of-run p95 (167.59 against
171.23 ms) and on the mean (162.37 against 162.44 ms).
We call the latency difference inconclusive; both are well under 250 ms. V16's timed region includes live
quality-feature extraction and routing. FLAC decode took 101.54 ms at p95 separately and is not in these
numbers. The VRAM difference is clear: the V14 trio peaks at 2.0484 GB and fails the 2.0 GB gate, V16
peaks at 1.4488 GB (peak reserved 1.5162 GB).

Earlier V14 figures should be read with this in mind. The Stage 5 report gave 201.14 ms as the V14
latency; that is the sum of three per-member mean latencies (66.07, 73.13 and 61.94 ms), each measured
separately on random-noise input, and is not a p95 (the sum of per-member p95 values is 207.92 ms). The
Stage 5 report gave 1.4983 GiB as peak memory; that is 1.6088 GB in decimal units and is the maximum over
members run one at a time, not the resident footprint of the trio.

## 9. Limitations

- eval_18k is held-out-informed. The V16 failure there is a statement about a subset the project has
  looked at since V8; F1 and In-the-Wild are cleaner but F1 shares generators with eval_18k.
- In-the-Wild has 54 speakers and is mostly uncoded; it says little about codec behaviour. Both systems
  share SSL pretraining whose corpora are not traceable, so full independence is not claimed.
- The bootstrap does not model the correlation from shared pretraining and the common threshold.
- The V14 baselines on F1 and In-the-Wild were rerun by V16-side reference jobs with the
  `shared_xlsr_trio_fp16` variant; FP32 parity was exact and FP16 within tolerance in the V15 bench, but
  the numbers are not the original Stage 5 artefact.
- Codec proxies. EnCodec-based, AMR-NB and C11 conditions are approximations of the organisers' pipeline.
- The cause of the V16 in-domain regression is not established. A plausible hypothesis is the removal of
  the XLS-R Nes2Net-X member and the English-only WavLM-Large pretraining. No controlled ablation
  isolated it, so this is a hypothesis, not a finding.
- Latency and memory come from one GPU class, one manifest and separate sessions.
- The released code covers inference, calibration and evaluation. Training code is not included.

## 10. Reproducibility

Frozen calibrator and lock hashes, the environment, how sealed panels were constructed from public
corpora, and the W&B run archive are in [reproducibility](reproducibility.md). Tables and figures are
regenerated from `results/` by `docs/figures/make_figures.py`.

The frozen bundles are W&B model artifacts in a private project, available on request for research use:
`sih-telephoney-audio-deepfake-detection/realtime-voice-deepfake-detection-models/v14-ensemble:v0` and
`sih-telephoney-audio-deepfake-detection/realtime-voice-deepfake-detection-models/v16-ensemble:v0`. Each
artifact's metadata records the SHA-256 of every file, the sealed metrics and the deploy benchmark, and
`rvsd-score --bundle <download dir> --system v14|v16` verifies the digests before loading. The run archive
(114 runs from V6 to V16, 25 of them reconstructed from logs) is at
[wandb.ai/sih-telephoney-audio-deepfake-detection/realtime-voice-deepfake-detection](https://wandb.ai/sih-telephoney-audio-deepfake-detection/realtime-voice-deepfake-detection).

## References

Cited by name and title; venues and years are in the cited works.

1. ASVspoof 5: crowdsourced speech data, deepfakes, and adversarial attacks at scale.
2. AASIST: audio anti-spoofing using integrated spectro-temporal graph attention networks.
3. SLS: audio deepfake detection with self-supervised XLS-R and SLS classifier.
4. MHFA: an attention-based backend allowing efficient fine-tuning of transformer models for speaker verification.
5. Nes2Net: a lightweight nested architecture for foundation model driven speech anti-spoofing.
6. XLS-R: self-supervised cross-lingual speech representation learning at scale.
7. WavLM: large-scale self-supervised pre-training for full stack speech processing.
8. LoRA: low-rank adaptation of large language models.
9. The BOSARIS toolkit (binary classifier score processing and fusion).
10. EnCodec: high fidelity neural audio compression.
11. SNAC: multi-scale neural audio codec.
12. SpeechTokenizer: unified speech tokenizer for speech large language models.
13. DAC: high-fidelity audio compression with improved RVQGAN.
14. Mimi: the streaming neural codec of the Moshi speech-text foundation model.
15. In-the-Wild: Does audio deepfake detection generalize?
16. MLAAD: the multi-language audio anti-spoofing dataset.
17. DFADD: the diffusion and flow-matching based audio deepfake dataset.
