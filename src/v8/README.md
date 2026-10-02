# V8 general voice-clone detector: ASVspoof5 training stage

V8 is a **trainable candidate**, not a measured improvement yet. V6 and V7
checkpoints and held-out scores are unavailable here. Keep the eval partition
frozen until model selection is finished, then report its scores without further
tuning. The goal is detection of clips from **unseen synthesis and voice-cloning
systems**. ASVspoof5 is the sole labelled training corpus for this stage; these
scripts do not train on IndicVoices or any other audio dataset. WavLM Base Plus
does arrive with general speech pretraining, as it did in V6/V7.

## What the V6/V7 logs show

| Run | Saved epoch | Dev EER | Key observation |
| --- | ---: | ---: | --- |
| V6 | 5 | 3.97% | Attack adversary stays near `ln(8)=2.079` loss while classification nearly memorizes train. |
| V7 | 4 | 3.57% | Better pooled dev EER, minDCF 0.0784, but A12/A13 remain 6.63%/9.20% EER. |
| V7 epoch 5 | — | 12.29% | Train loss falls to 0.0167 while A12 EER jumps to 35.07%. |

V7 is **not uniformly better**: at their saved epochs, V6's A12 EER was
1.33%, versus V7's 6.63%. V7's A15 was better (5.95% versus 6.82%). Neither
log establishes performance on A17–A32 or the evaluation codecs. V7's
`DA 0.0000` is expected because domain adversarial training was disabled;
`alpha` continued to print despite having no effect. V6's near-chance attack
loss does not establish useful attack invariance. V7's train time grew from
roughly 448 to 1,707 seconds per epoch; per-sample FFmpeg is a likely major
contributor. Near-zero probability thresholds also indicate saturated scores.

## Architecture and data policy

V8 uses two independently supervised branches:

1. Frozen WavLM Base Plus with LoRA in the last four transformer layers. A
   learned mixture of five intermediate/deep layers feeds mean and
   standard-deviation pooling, with latent feature masking during training.
2. A small residual CNN over a 257-bin linear-frequency log magnitude STFT,
   with modest time/frequency masking during training.

The branch logit margins are averaged during fitting. Auxiliary BCE losses make
both branches learn the task. At each dev check, one of five preset fusion
weights (0, 0.25, 0.5, 0.75, 1) is selected; that weight is saved for inference.
There is no SincConv, bidirectional cross-attention, graph stack, or attack adversary.
This reduces capacity and separates semantic and spectral evidence. It is a
testable hypothesis, not a guarantee of better EER.

The recommended train manifest contains **18,797 bona fide + 8,000 spoof per
attack** (A01–A08): **82,797 files**. This increases the spoof pool from V6/V7's
2,500 per attack while retaining all real clips. Each epoch draws 32,000 spoof
(4,000 per attack) without replacement and 32,000 bona fide, traversing each
pool in shuffled cycles. Every selected spoof file is seen by epoch 2. A
38,000-file pilot can still run from the V6 export, but it cannot measure the
benefit of expanding the train pool. The local V8 train audio is estimated at
17.6 GB, with the retained capped dev/eval adding about 3.7 GB. Optional codec
variants add several more GB.

The 8,000-per-attack budget is a practical starting point, not an empirically
optimal count. It covers about 39% of each available spoof pool, and its
two-epoch coverage matches the observed V6/V7 best epochs (4–5) better than a
full 20,445-per-attack pool would with the same 4,000-per-attack epoch quota.
For a controlled data-size experiment, build separate 2,500-, 8,000-, and
20,000-per-attack manifests, train each with the same seed and dev selection,
then freeze one recipe before examining eval. The full-pool option also needs
either a larger epoch quota or more epochs to expose most clips to the model.

Larger amounts of A01–A08 alone cannot supply the absent VC and adversarial
attack families. With the current ASVspoof5-only fitting policy, treat poor
performance on those unseen families as a measured limitation. The planned
future IndicVoices cloning corpus can expand generator and language diversity,
but it is outside V8's current training recipe. Do not move A09–A32 into
training to make today's held-out numbers look better.

Base Plus is retained because the objective is practical generalization and a
cleaner comparison with V6/V7, which used the same pretrained backbone.
Changing `V8_WAVLM_MODEL` defines a separate experiment.

## Prepare locally

From the repository root, with the original corpus and the retained V8 export
present. `prepare.py` reads the capped dev/eval manifests from
`v8_kaggle_export/manifests` when available; the old V6 export is no longer
needed:

```bash
python3 src/v8/prepare.py
python3 src/v8/train.py
python3 src/v8/evaluate.py --checkpoint best_detector_v8.pth \
  --manifest v8_dataset/manifests/eval_manifest.csv
python3 src/v8/predict.py /path/to/new_audio.wav \
  --checkpoint best_detector_v8.pth
```

`prepare.py` writes local manifests with absolute audio paths. It verifies
partition markers, attack sets, speaker and file disjointness, classes, and file
existence. Training reads the new train pool and the same 10,000-file dev subset
as V6/V7. The 18,000-file eval subset stays out of training and checkpoint
selection. `evaluate.py` outputs raw spoof scores, the equivalent real-score
direction, pooled EER, normalized minDCF as a diagnostic, accuracy at the
balanced dev threshold, and attack/family/codec breakdowns. All metrics are
computed after averaging raw margins over up to four deterministic windows per
utterance.

`predict.py` accepts an arbitrary audio file, converts it to 16 kHz mono,
samples up to six windows across its full duration, and returns a raw spoof
score and real/fake decision. The score is **not a probability**. Its default
threshold comes from ASVspoof5 dev; a different microphone, language, or
deployment population needs its own threshold check before relying on the
decision. The script does not require an ASVspoof5 manifest.

For a labelled external test set, provide a CSV with `path` and `label`
(`0`=real, `1`=fake), and optionally `attack_id`, `codec_id`, and
`duration_sec`. Then run:

```bash
python3 src/v8/evaluate.py --external --manifest external_test.csv \
  --out-prefix external_result
```

Keep this test set out of
training and model selection. This interface is ready for future generated
voice-clone evaluations; it does not add those clips to V8 training.

Do **not** treat the capped 18,000-file eval result as the full-set
result: the complete eval protocol has **680,774** utterances. To create a local
manifest for the complete partition, run:

```bash
python3 src/v8/full_eval_manifest.py
python3 src/v8/evaluate.py --manifest v8_dataset/manifests/eval_full_manifest.csv \
  --out-prefix v8_full_eval
```

Full eval requires the extracted raw eval audio and substantial GPU time. Freeze
the model and all choices before scoring it. The dev protocol has 140,950 rows;
the retained 10,000-file dev subset is intentionally the same one used by V6/V7
for a direct development comparison.

## Kaggle export

Build the export locally; hardlinks avoid extra local audio copies when source
and export are on the same filesystem:

```bash
python3 src/v8/prepare.py --export-dir v8_kaggle_export
python3 src/v8/export_standalone.py
```

Attach the private Kaggle dataset
`<ACCOUNT_SLUG>/asvspoof5-v8-voice-deepfake-export` to a GPU notebook, enable
Internet for the first WavLM download, and run the single generated file
`kaggle/v8/run_v8_all.py` as a Python script:

```bash
python /kaggle/working/run_v8_all.py
```

The script checks the mounted dataset, installs missing Python dependencies,
trains and selects on dev, evaluates the frozen best checkpoint on the retained
held-out eval subset once, and writes the checkpoint, score CSV, metrics JSON,
and run summary under `/kaggle/working/v8_outputs`. Add `WANDB_API_KEY` as a
Kaggle Secret and grant notebook access for W&B logging; training also works
without it. Download the output files before the Kaggle session expires.
`--train-only` and `--eval-only` are available if these phases need separate
notebook runs. The separate trainer, evaluator, and predictor files remain
available, but are not required for the default training workflow.

Optional one-time codec augmentation, **after** creating the Kaggle export:

```bash
python3 src/v8/make_codec_variants.py \
  v8_kaggle_export/manifests/train_manifest.csv --fraction 0.25
```

This makes real MP3, Opus, AAC, and 8 kHz Opus encode/decode variants as FLAC.
It changes only the training manifest, with equal selected fractions for bona
fide and each spoof attack. It never runs FFmpeg in the training DataLoader.
The non-variant path still uses a single mild, fast waveform perturbation or a
clean crop. These codecs do **not** reproduce every ASVspoof5 channel,
especially neural codecs, AMR, and Speex; use the per-codec eval report to see
the remaining gaps. For an ablation, keep one export without codec variants
and compare on the same dev protocol before freezing the chosen recipe.

## Selection and acceptance

V8 selects the fusion weight and checkpoint on `0.6 × pooled dev EER +
0.4 × mean EER of the three hardest unseen attacks`, with patience 2. This
does not assume the competition's spoof prior or cost setting. It uses raw
logit margins and saves a dev-selected balanced threshold for the final
fixed-threshold report. The two branch EERs are logged separately; if fusion
underperforms both, inspect the branches before changing the recipe.

Call V8 an improvement only if its **held-out eval** pooled and worst-attack
EER improve against V6/V7 evaluated on the **same** eval manifest. Inspect
clone attacks A28/A29, TTS, VC, false negatives, and matched-codec results.
MinDCF remains useful supplementary information. With no V6/V7
checkpoints or eval score files here, that claim cannot yet be tested. A dev
EER below 3.57% alone is insufficient. ASVspoof5 held-out success also cannot
by itself prove performance on future Indic-language voices or new cloning
systems absent from this corpus; those require their own speaker- and
generator-disjoint evaluation before deployment.

## Research basis

- [ASVspoof5 dataset design](https://arxiv.org/abs/2502.08857): generator and channel diversity.
- [ASVspoof5 evaluation analysis](https://arxiv.org/abs/2601.03944): adversarial and channel generalization remain difficult.
- [Masked spectrogram and feature study](https://arxiv.org/abs/2501.05545): masking and augmentation can help unseen attacks/codecs.
- [WavLM layer interpretation study](https://www.eurecom.org/en/publication/8712): compact intermediate/deep layer mixtures contain complementary spoof cues.
- [Fine-tuning scaling study](https://proceedings.mlr.press/v306/li26u.html): more model capacity and training data do not automatically produce robustness.
- [Codec augmentation study](https://www.isca-archive.org/asvspoof_2024/duroselle24_asvspoof.html): codec mismatch persists despite augmentation.
- [WavLM Base Plus model card](https://huggingface.co/microsoft/wavlm-base-plus): backbone pretraining provenance.
