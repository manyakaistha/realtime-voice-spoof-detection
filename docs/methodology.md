# Methodology

Definitions, procedures and decision rules used in the comparison of V14 and V16. Scores are
log-likelihood ratios (LLRs); higher means more likely spoof; label 1 is spoof. The implementations are
`src/rvsd/evaluation/metrics.py` and `src/rvsd/evaluation/bootstrap.py`, computed in FP64.

## 1. Cost model

ASVspoof 5 Track 1 detection cost with

| Parameter | Value |
|---|---|
| pi_spoof (prior of spoof) | 0.05 |
| C_miss (bona fide rejected) | 1 |
| C_fa (spoof accepted) | 10 |
| normaliser | 0.5 |

For a threshold t, let `P_rej(t)` be the fraction of bona fide utterances scored at or above t (rejected)
and `P_acc(t)` the fraction of spoof utterances scored below t (accepted). The normalised detection cost is

```
DCF(t) = [ C_miss * (1 - pi_spoof) * P_rej(t)  +  C_fa * pi_spoof * P_acc(t) ] / 0.5
```

The code normalises by `min(C_miss * (1 - pi_spoof), C_fa * pi_spoof)`, which is `C_fa * pi_spoof` = 0.5
for these parameters: the cost of the better of the two trivial systems (accept everything, reject
everything).

**minDCF** is the minimum of DCF(t) over all thresholds, with the threshold re-optimised on the panel being
scored (and on every bootstrap draw). It measures ranking quality and is insensitive to the scale of the
scores.

**actDCF** is DCF at the frozen threshold, with no re-optimisation. It measures ranking quality and
calibration together: a system with a good ranking and a mis-scaled LLR has a low minDCF and a high
actDCF. The gap between the two is the calibration loss.

**Frozen threshold.** The Bayes decision threshold for this cost model is

```
ln( (1 - pi_spoof) * C_miss / (pi_spoof * C_fa) ) = ln(1.9) = 0.6418538861723947
```

Both systems use this value. The `llr_prior` field in the calibrator files (0.05 for V14, 0.655 for V16)
is a calibration parameter and is unrelated to pi_spoof.

**EER** is the operating point where the bona fide rejection rate equals the spoof acceptance rate,
reported in percent with three decimals where the source supports it.

**Cllr** is the log-likelihood-ratio cost,

```
Cllr = 0.5 * [ mean over bona fide of log2(1 + exp(+s)) + mean over spoof of log2(1 + exp(-s)) ]
```

for a score s that is an LLR with higher meaning spoof, with bona fide trials penalised for large positive
s. **Cllr_min** is Cllr after optimal monotone recalibration of the scores by pool-adjacent-violators
(isotonic) regression. Cllr minus Cllr_min is the calibration loss in the Cllr sense.

## 2. Paired speaker-clustered bootstrap

Purpose: a confidence interval for delta = minDCF(candidate) - minDCF(baseline) that respects the fact
that utterances of one speaker are not independent, and that both systems score the same utterances.

1. Let S be the set of speaker identifiers on the panel (737 for eval_18k and F1, 54 for In-the-Wild).
2. For draw b = 1 ... 1000, sample |S| speakers with replacement using
   `numpy.random.default_rng(1337)`. Keep every utterance of every drawn speaker.
3. Apply the same index set to the baseline scores and the candidate scores.
4. If the resampled labels contain a single class, skip the draw. At least 950 draws must remain valid; all
   1,000 were valid on all three panels.
5. Compute minDCF for each system on the resample, re-optimising its threshold, and record
   `delta_b = minDCF_cand - minDCF_base`.
6. Report the point estimate on the full panel, the two-sided 95% percentile interval
   `percentile(delta, [2.5, 97.5])`, and `p_cand_better`.

**`p_cand_better`** is the fraction of valid draws in which `delta_b < 0`, that is, in which the candidate
had strictly lower minDCF than the baseline on the same resample. It is a descriptive bootstrap
frequency. It is not a null-hypothesis p-value and should not be written as one. An in-code name from an
earlier stage, `p_b_better`, and the label "P(B better)" printed by `rvsd-eval --compare`, denote the
same quantity.

The bootstrap does not model correlation between the systems that comes from shared SSL pretraining or from
the shared threshold. With 54 speakers on In-the-Wild the interval is wide.

## 3. Subgroup bounds

For eval_18k and F1 the comparator also evaluates every attack family and codec condition. The point
estimate of the ratio `minDCF(candidate) / minDCF(baseline)` is compared with a margin of 1.10. Simultaneous
upper bounds use joint draws across all cells and are reported, but they never change the verdict; on
eval_18k and F1 the simultaneous statistical non-inferiority statement is INCONCLUSIVE.

## 4. Registered decision rule

A candidate passes a panel only if all of the following hold.

1. Primary: the upper 95% bound of the paired minDCF delta is below zero.
2. Pooled EER of the candidate is not higher than that of the baseline.
3. On eval_18k and F1, every attack family and codec condition has a point-estimate ratio of at most 1.10.
4. The replay of the Stage 5 baseline matches the archived scores.

The overall decision is recorded per panel. For V16 the pipeline decision was
`CONFIRM_PASS_ITW_FAIL_18K_F1`.

| Panel | Primary | EER no worse | Subgroups within 1.10 | Verdict |
|---|---|---|---|---|
| eval_18k | fail | fail | fail (uncompressed, C01, C02, C05) | FAIL |
| F1 | fail | fail | fail (TTS, VC, C01) | FAIL |
| In-the-Wild | pass | pass | not evaluated | PASS |

*Source: sealed confirmation comparator outputs; `results/headline.json`.*

## 5. Latency and memory

The matched deployment benchmark times, for each of 5 runs, 50 real clips through the full system
(decoded PCM in, calibrated LLR out) on one T4 in FP16. FLAC decoding is outside the timed
region. For each run the p95 of the per-clip times is computed; the reported p95 is the maximum over the
5 runs, the "median-of-run p95" is the median of the 5 per-run p95 values, and the mean is the mean of
the per-run means. Memory is peak allocated GPU memory, reported in
decimal GB (10^9 bytes); peak reserved memory is higher and is stated separately where it matters. The V14
and V16 benches used an identical manifest (same SHA-256) and the same timed region, in separate
sessions. Release gates are 250 ms p95 and 2.0 GB.

The older V14 Stage 5 benchmark timed each member separately on 4 s of random noise and summed the
per-member mean latencies. It is not comparable and is cited only with that caveat. In the released
package, the `shared_xlsr_trio_fp16` memory-sharing pattern is exposed via
`Ensemble.from_bundle(..., share_backbones=True)` (`SharedBackboneDualHead`), alongside LoRA weight
merging (`optimize=True`) and batched/prefetched `Ensemble.score_files(batch_size=16, num_workers=...)`.

## 6. Panel provenance and baselines

- eval_18k: capped subset of the ASVspoof 5 evaluation partition (18,000 of 680,774 utterances). Held-out
  informed: inspected since V8.
- F1: frozen ASVspoof 5 evaluation slice, 24,000 utterances, first scored in the V16 confirmation.
- In-the-Wild: frozen external manifest, 8,000 utterances, first scored in the V16 confirmation.
- V14 on eval_18k is the archived Stage 5 score file (Stage 5 was the project's frozen-evaluation stage
  for V14), replayed exactly. V14 on F1 and In-the-Wild comes from
  V16-side reference runs with the `shared_xlsr_trio_fp16` deployment variant.
- Candidate scores: one score file per panel.

## 7. Conventions in this repository

- minDCF and actDCF: 5 decimals. EER: percent, 3 decimals where supported. Latency: ms, 2 decimals.
  Memory: decimal GB, 4 decimals.
- Relative changes are candidate relative to baseline, one decimal for codec conditions.
- Version names V1 to V16 are project milestones, not semantic versions.
