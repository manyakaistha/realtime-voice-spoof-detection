# Experiments and ablations, V1 to V16

This is the per-version record. Metrics are not comparable across rows unless the panel and metric match;
the table gives both. "Selection score" for V9 to V13 is half the clean-view score plus half the worst
channel-view score on the ASVspoof 5 development partition (clean, MP3, Opus 8 kbps and Speex 8 kbps
views), lower is better; V14 used a different development proxy, so the two are never plotted on one axis. Decisions come
from the project's experiment ledger where one exists; V10 and V11 predate the ledger and their decisions
come from the version READMEs.

## Summary table

| Version | Change | Metric (panel) | Value | Decision |
|---|---|---|---|---|
| V1 | Flat spectrogram-feature trainer | none recorded | | superseded |
| V2 | Mel and MFCC features, concatenation fusion | none recorded | | superseded |
| V3 | Raw + Mel + speaker-consistency vector, attack-classifier head | audit findings, no metric table | | superseded |
| V4 | Modular rewrite, speaker-disjoint capping, SHA-256 dedup, WavLM-base | none recorded | | superseded |
| V5 | Single-generator overfit probe (Chatterbox clones) | no generalisation metric | | superseded |
| V6 | First ASVspoof 5 protocol, adversarial head, FFmpeg codecs | pooled EER (dev A09-A16) | 3.97 | superseded |
| V7 | minDCF-aware selection, real MP3/Opus/AAC/Speex | pooled EER (dev A09-A16) | 3.57 | superseded |
| V8 | Two-branch compact model, WavLM-Base+ with attention LoRA | EER (eval_18k) | 11.12 | superseded |
| V9 | LoRA moved to FFN, codec dev views | EER (eval_18k) | 7.275 | KEEP (complementary) |
| V10 | Layer-aware attentive pooling | selection score (dev) | 0.22989 | NO_KEEP |
| V11 | Nes2Net-style back end on the V9 recipe | selection score (dev) | 0.10983 | NO_KEEP |
| V12 | Cross-layer evidence, soft-pooling MIL | EER (eval_18k) | 6.228 | KEEP (member) |
| V13 | Calibrated V9 + V12 blend | EER (eval_18k) | 4.258 | superseded |
| V14 | Three-member SSL ensemble, ridge fusion | EER (eval_18k) | 2.042 | KEEP (champion) |
| V15 | Codec-matched bank for the dominant member | minDCF (dev 12k, member alone) | 0.13142 | NO_KEEP |
| V16 | Shared WavLM, softmin_moe calibration | minDCF (eval_18k) | 0.05477 | NO_KEEP as replacement |

*Panel and metric are stated per row. EER in percent. Sources: `results/evolution.csv` and the version
READMEs. eval_18k is held-out-informed from V8 onward.*

Minimum-DCF on eval_18k for the versions that have it:

| Version | minDCF | EER (%) |
|---|---|---|
| V9 | 0.17998 | 7.275 |
| V12 | 0.17035 | 6.228 |
| V13 | 0.11928 | 4.258 |
| V14 | 0.05255 | 2.042 |
| V16 | 0.05477 | 2.150 |

*Panel: eval_18k; source: V13 evaluation summary, V14 Stage 5 report and V16 sealed confirmation
(`results/evolution.csv`).*

## V1 to V4: exploration

No metrics are on disk for V1, V2 and V4. V1 was a flat spectrogram trainer; V2 added Mel and MFCC
features. V3 added raw and Mel branches, a speaker-consistency vector, a gated fusion and an
attack-classifier auxiliary head. A forensic audit of V3 produced three findings that shaped everything
after it: speaker-consistency cues do not help against modern voice conversion, because conversion
preserves the target identity; the attack-classifier head reached very high accuracy within a few epochs
while voice-conversion validation EER got worse, a shortcut on generator identity; and a max-pool stem
destroyed phase information. These numbers come from the project's reference notes and were not
re-measured.

## V5: Chatterbox specialist

V5 asked whether the WavLM (LoRA) plus log-Mel plus SincConv plus cross-attention plus AASIST stack can
learn a single generator at all. It was a deliberate overfit probe and has no generalisation number.

Two properties of its data are known confounds, and we did not measure either effect:

- The synthetic clones were generated with Chatterbox-Turbo, whose generation path applies a PerTh
  watermark unconditionally. The installed package revision equals the vendored revision, and the V5
  generation scripts never mention the watermark. V5 data were therefore not watermark-controlled; whether
  the detector learned the watermark was never tested.
- Train and dev were split by utterance and share speakers by design. The overlap percentage was printed at
  build time and not saved.

These confounds, together with the lack of any held-out protocol, motivated the move to ASVspoof 5 in V6.

## V6 to V9: protocol, selection, adapter fix

- **V6**: trained on A01 to A08, selected on pooled development EER over A09 to A16 (785 speakers), with
  FFmpeg codec augmentation. Best development EER 3.97% at epoch 5. The attack-adversary loss stayed near
  chance, so the claim that the adversarial head produced attack-invariant features is unproven. An
  `acoustic_condition` metadata column turned out to be a label giveaway (a dash for all bona fide, a tag
  for all spoof) and was later identified as the speaker-adaptation tag.
- **V7**: selection that mixed pooled development minDCF with worst-attack minDCF, and real MP3, Opus,
  AAC and Speex augmentation. Best development EER 3.57% and minDCF 0.07840 at epoch 4; epoch 5
  collapsed to 12.29% EER. Not uniformly better than V6 on individual attacks.
- **V8**: frozen WavLM-Base+ with LoRA on attention in the last four layers, pooled statistics from five
  layers plus a 257-bin STFT CNN. Development EER 4.95%; EER 11.12% on the 18,000-file subset of the
  evaluation set, which has been inspected since. The attention LoRA was inert (see below).
- **V9**: LoRA moved to the feed-forward projections of the last four layers so that the adapters run,
  plus fixed codec development views and a precomputed codec cache. Selection score 0.07786 at epoch 6,
  clean EER 3.00%. On eval_18k: minDCF 0.17998, EER 7.275%. Kept as a complementary member for V13.

**The attention-LoRA bug.** WavLM attention passes the q and v projection weights directly to the
functional attention kernel, bypassing the PEFT layer's `forward()`. Attention adapters in V8 therefore
received no gradient. V9 worked around it by adapting FFN modules only; V14 fixed it generally with
`AttnLoraLinear`. How much of the later gains comes from the fix alone is not isolated.

## V10 and V11: NO_KEEP

- **V10** (layer-aware attentive pooling, LoRA on FFN layers 4 to 11): best selection score 0.22989 at epoch
  2, clean EER 13.12%. Several knobs changed at once (crop, LoRA coverage, layer set), so the cause of the
  failure is unidentified. Rejected for generalisation. Never scored on the held-out subset.
- **V11** (V9 with only the SSL head replaced by nested Res2Net plus attentive statistics, to isolate the
  back-end effect): the first run's checkpoint lacked BatchNorm buffers; the corrected rerun reached clean
  EER 7.22% and selection score 0.10983 against 3.00% and 0.07786 for V9, after one epoch. Not accepted.
  Nes2Net-X later became a V14 member and worked there, so the V11 failure was specific to its
  backbone and recipe and is not a verdict on the head.

## V12 and V13

- **V12**: layers 2, 4, 6, 9 and 12 with a learned mixture, layer-disagreement and low-to-high residual
  features, and a log-mean-exp soft evidence pool; the spectral branch was removed in the final run. The
  long DDP run reached selection score 0.06107 at epoch 5 with clean EER 4.04%; later epochs collapsed
  and one recovered, so training was unstable. eval_18k: minDCF 0.17035, EER 6.228%. Kept as an
  ensemble member.
- **V13**: a fixed 0.75 V12 plus 0.25 V9 normalised blend, weight chosen on development data only, with a
  paired-fold audit in which the blend beat both endpoints in every fold. Development selection score
  0.04212; eval_18k minDCF 0.11928, EER 4.258%. V14 minus V13 minDCF on eval_18k is -0.06673 with a 95% CI
  of [-0.07629, -0.05665] over 1,000 draws.

## V14: three-member ensemble (champion)

Members and single-member eval_18k results:

| Member | Backbone | Head | Weight | minDCF | EER (%) |
|---|---|---|---|---|---|
| v14-w2-xlsr-aasist | XLS-R-300M | SLS-AASIST | 3.5055 | 0.07573 | 2.683 |
| v14-w2-wavlmlarge-mhfa | WavLM-Large | MHFA-Disp | 3.1138 | 0.06612 | 2.592 |
| v14-w3-xlsr-nes2net-hard | XLS-R-300M | Nes2Net-X | 1.1889 | 0.05258 | 2.175 |

*Panel: eval_18k; fusion weights from the frozen BOSARIS-style ridge calibrator. Source: V14 Stage 5
report (`results/frozen_artifacts.json`).*

Training used the full ASVspoof 5 training partition, FFmpeg and EnCodec channel caches built on Kaggle,
GPU augmentation and a hardened recipe with room impulse responses, MUSAN noise and band-limiting.
Wave 1 candidates (A, B, C, D) were discarded as pre-fix or pre-hardening runs; their logs are lost.
Waves 2 and 3 trained eight models, and only three were scored on held-out data. Sealed eval_18k: EER
2.042%, minDCF 0.05255, actDCF 0.08908, Cllr 0.14176.

### Post-mortem

The post-mortem and a council review of the audit found that V14 was selected blind:

- **Selection proxy inverted.** The development proxy ranked the three members in the reverse of their
  held-out order (Spearman correlation -1.0 over n = 3).
- **No paired evidence for the ensemble.** The ensemble minDCF 0.05255 equals the best single member
  (Nes2Net-X, 0.05258) to within noise, and no paired interval was computed.
- **Only two distinct backbones** across the three members.
- **Calibration loses to oracle recalibration.** actDCF falls from 0.078 to 0.042 under oracle
  per-condition recalibration, and C04 and C07 widen the bona fide score standard deviation by factors of 4.9 and 4.4
  relative to uncoded audio.
- **Channel simulation gaps.** The `amr_nb` channel was AAC at 32 kbps because FFmpeg lacked the encoder;
  C01, C02, C03, C06, C09 and C11 were never simulated; EnCodec was trained at 3, 6 and 12 kbps only and tandem
  coding only at 1.5 kbps.
- **Silent fallbacks** in two places, and checkpoint selection and calibration reusing the same
  development data.

V14 was kept (`keep_stage5_final`) and remains the champion after V15 and V16 failed to beat it on
ASVspoof 5.

## V15: codec-matched bank for the dominant member (NO_KEEP)

Goal: close the channel gaps above. Gates, the development split (196 checkpoint speakers, 589
calibration speakers), the F1 slice and the In-the-Wild manifest were pre-registered. The codec banks
check encoder identity (Section 4.2 of the [technical report](technical_report.md)); DAC and Mimi are
held out; C11 is a proxy excluded from training.

| Step | Outcome |
|---|---|
| Deploy bench, shared-XLS-R trio | pass: p95 179.63 ms, 1.4485 GB |
| Pilot | `NO_GO_PRECISION`: macro delta -0.01054, CI [-0.02485, +0.00297]; after fixes `GO`: -0.02603, CI [-0.03801, -0.00941] |
| Step 4, Nes2Net-X full run | 12k development minDCF 0.13998 to 0.13142 (member alone) |
| Step 5, calibration | `NO_KEEP_INCONCLUSIVE`: the locked fusion gave the V15 member weight 0.0; pooled out-of-fold minDCF 0.12000 against 0.11994 for V14 |

*Panel: development panels (12k codec bank; pooled out-of-fold). Source: V15 progress notes and ledger. In `rvsd`, the `shared_xlsr_trio_fp16` pattern is generalized via `SharedBackboneDualHead` (`Ensemble.from_bundle(..., share_backbones=True)`).*

41 of the member's 54 spoof corrections (76%) were already caught by the WavLM plus AASIST pair, which is
why the gain was redundant inside the fusion. V15 never touched a sealed panel. The reusable outputs are the verified codec-bank
tooling and the strict pre-registered comparator, which V16 reused.

## V16: shared-WavLM trio with routed calibration

Architecture and data are in the [technical report](technical_report.md). The waves:

| Wave | What was tried | Ledger decision |
|---|---|---|
| 1 | XLS-R SLS-AASIST, XLS-R Nes2Net-X, HuBERT-Large Nes2Net-X, WavLM-Large MHFA-Disp | `NO_KEEP_REPLAN_RECIPE` (bona fide score tail blow-up) |
| 2 | non-SSL CQT model, WavLM-Base MHFA-Disp | trained; no calibration decision recorded |
| PCL | PCL-recipe retrains of the four Wave 1 members (PCL is the recipe's internal name) | `NO_KEEP_REPLAN_W3` |
| 3 | WavLM-Large, XLS-R SLS-AASIST and XLS-R Nes2Net-X, with fine-tuned variants | `NO_KEEP_REPLAN_W4` |
| 4 | fine-tunes of WavLM-Large and XLS-R SLS-AASIST on the V15 banks | `NO_KEEP_HAND_BACK_AFTER_W4_CAL` |
| 5 | balanced-DFADD WavLM-Large run; nine soups scored on the 12k development panel | `NO_KEEP_HAND_BACK_AFTER_W5_CAL`: the best CI-passing portfolios failed C04 and A15 subgroup cells |
| cal-moe | `softmin_moe` calibration on the Wave 5 members | passed all 7 development gates and all 27 subgroup cells |

*Source: V16 experiment ledger; wave names follow the ledger. Wave 2 trained a non-SSL CQT model and a
WavLM-Base MHFA model and has no calibration decision of its own.*

On the development calibration panel (9,008 utterances, 585 speakers) the locked candidate scored minDCF
0.11554 against 0.11867 for V14, delta CI [-0.00770, -0.00036] over 1,000 of 1,000 valid draws. The
candidate and its deploy bench were then frozen in an immutable lock before the sealed confirmation.

**Sealed confirmation.** See [technical report, Section 6](technical_report.md). In short: In-the-Wild
passed (minDCF 0.27318 to 0.25903), eval_18k and F1 failed, actDCF rose on all three panels. Ledger decision:
`CONFIRM_PASS_ITW_FAIL_18K_F1`. V14 remains the champion.

**Why V16 regressed in-domain.** The XLS-R Nes2Net-X member was replaced by a second WavLM head, and XLS-R
and WavLM-Large differ in pretraining data. Standalone, the second WavLM head scored F1 minDCF 0.07340
against 0.04978 for the Nes2Net-X-hard member. A plausible hypothesis is that dropping XLS-R and
Nes2Net-X, together with the English-only WavLM-Large pretraining, caused the in-domain loss. No
controlled ablation isolated it, so causal attribution is not supported by the evidence we have.

**Attempt accounting.** Two sealed-panel kernels were pushed and relaunched as second attempts. Quota
accounting shows that the first attempts used no GPU time and produced no scores; why they stopped was not
recorded. Each panel has one candidate score file, with a SHA-256 equal to the comparator input.

## Cross-cutting lessons

1. A development proxy that is never validated against held-out data can be inversely correlated with it
   (V14).
2. An in-domain subset that has been inspected since V8 cannot serve as a confirmation panel; F1 and an
   external panel are needed, and the gates should be fixed before they are scored.
3. Calibration should be checked at the deployment threshold, not only through minDCF: the V16 routed
   calibrator preserved ranking and lost actDCF on every panel.
4. A gain that appears on one capped subset (C04 and C07 on eval_18k) can vanish on a second subset of the
   same protocol (F1).
5. Several early differences between versions come from bugs (inert LoRA, `amr_nb` as AAC, a label
   giveaway column), not from the ideas the versions were meant to test.
