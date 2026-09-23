# V7 ASVspoof 5 detector candidate

V7 is a **training candidate, not a verified improvement**. It has not yet been
trained and compared with the V6 checkpoint on the same held-out evaluation set.
The V6 W&B run `cl0xepzs` is private from this environment (the API returns
"run not found"), and no V6 checkpoint or score file is available locally.

## Architecture

The V6 WavLM-base-plus LoRA, log-Mel, SincConv, bidirectional attention, and
graph backend remain the starting point. V7 changes these points:

1. **Real spectral nodes.** V6 passed its 200-frame Mel sequence twice into the
   graph, labeling one copy "spectral." V7 gives the spectral side 80 Mel-band
   nodes, each summarized over time. The temporal side still has 200 nodes.
2. **No attack-ID gradient reversal by default.** All eight training attacks are
   cloning TTS systems. Making their identities indistinguishable has no proven
   connection to preserving the cues needed for unseen VC or adversarial attacks.
   The adversarial head remains in the source for a controlled ablation.
3. **Feature regularization.** The WavLM projection includes dropout of 0.1.
4. **Real codec augmentation when possible.** V7 can use the FFmpeg executable
   when torchaudio's FFmpeg extension fails. It samples MP3, Opus, AAC, and 8 kHz
   Opus. These do not reproduce AMR, Speex, or Encodec conditions.
5. **Robust checkpoint selection.** The score is half pooled dev minDCF and half
   the worst dev attack minDCF. EER is also logged.
6. **Correct codec diagnostics.** Eval codec EER compares bona fide and spoof
   clips *within* each codec. V6 compared each codec's spoofs against all real
   clips, including other codecs.
7. **Fail on unreadable audio.** V6 silently replaced decode failures with zeros
   and kept the original label, contaminating training and evaluation.

## Run

From the repository root, with the V6 audio export present:

```bash
python src/v7/train.py
python src/v7/evaluate.py best_detector_v7.pth \
  v6_kaggle_export/manifests/eval_manifest.csv v7_eval_scores.csv
```

For Kaggle, generate self-contained train and eval scripts and upload the existing
`v6_kaggle_export` dataset. The trainer discovers a single mounted manifest
directory or reads `V7_MANIFEST_DIR`.

```bash
python src/v7/export_standalone.py
# Run kaggle/v7/model_trainer-v7.py in a Kaggle GPU notebook.
# Then run kaggle/v7/evaluate_v7.py with the saved checkpoint.
```

The same capped manifests must be used for V6 and V7 comparisons. Select on
dev only; score eval once per frozen candidate. Report pooled EER, normalized
minDCF, fixed dev-threshold error rates, each attack, each codec, and attack ×
codec intersections with adequate sample counts. This local eval subset is
18,000 utterances, rather than the full official evaluation corpus; its numbers
must not be presented as official challenge results.

If the V6 checkpoint is available, export both utterance score files and run a
paired comparison with confidence intervals:

```bash
python src/v6/evaluate.py best_detector_v6.pth \
  v6_kaggle_export/manifests/eval_manifest.csv v6_eval_scores.csv
python src/v7/compare_scores.py v6_eval_scores.csv v7_eval_scores.csv
```

## Audit findings and research

| Finding | Evidence | V7 response / next experiment |
|---|---|---|
| Train attack coverage is narrow | `config.py` labels A01-A08 as cloning TTS; dev includes VC and eval includes VC plus adversarial attacks | Test open-condition VC training data in a separate experiment, with speaker/source disjointness and a fresh selection split. No architecture change alone supplies missing attack families. |
| V6's "spectral" graph nodes are temporal | `src/v6/model.py`: `mel_enriched` has shape `[B,200,64]` and is used as both temporal input and spectral input | V7 uses `[B,80,64]` Mel-band nodes. Ablate this one change against the same seed and budget. |
| Attack confusion is an assumption | `DA_LAMBDA=0.2`; no evidence that low attack-ID accuracy preserves spoof/real separability | V7 defaults off. Compare on/off at equal training budget. |
| Channel simulation misses eval codecs | V6 samples MP3/Ogg; official C01-C11 include Opus, AMR, Speex, Encodec, MP3 and AAC, including 8 kHz variants | V7 extends real codecs. Add AMR/Speex/Encodec only with verified implementations and codec-stratified ablation. |
| V6 codec EER is confounded | `per_key_eer` uses *all* bona fide clips for each spoof codec | V7 uses matched bona fide and spoof for codec EER. |
| V6 optimizes/report-selects EER only | Official Track 1 primary metric is minDCF | V7 reports normalized minDCF; selection remains a preregistered robustness criterion. |
| Training duration differs by class | Exported train real mean 14.90 s, spoof mean 11.58 s; dev/eval both ~7 s | Test duration-matched source sampling and multiple 4 s windows. This is a possible shortcut, not an established V6 failure cause. |

The [official ASVspoof 5 repository](https://github.com/asvspoof-challenge/asvspoof5)
specifies minDCF as Track 1's primary metric. The
[evaluation plan](https://www.asvspoof.org/file/ASVspoof5___Evaluation_Plan_Phase2.pdf)
sets `C_miss=1`, `C_fa=10`, and spoof prior `0.05`. The
[dataset paper](https://arxiv.org/abs/2502.08857) documents the unseen attack
families and codec conditions. Published work on
[augmentation and feature masking](https://arxiv.org/abs/2501.05545) reports
improved generalization, but its results do not prove that this V7 implementation
will outperform V6. The [challenge results paper](https://arxiv.org/abs/2601.03944)
highlights adversarial attacks and neural codecs as persistent failures.
