# V9: corrected adaptation and channel validation

V9 is an unmeasured candidate. V8 finished with 4.95% dev EER and 11.12% EER
on the inspected 18,000-file eval subset. V9 preserves ASVspoof5 as the only
labelled fitting corpus and reuses the existing V8 Kaggle dataset. No new
corpus export or upload is required.

## One-file Kaggle run

Attach `<ACCOUNT_SLUG>/asvspoof5-v8-voice-deepfake-export`, enable GPU and Internet,
and put `kaggle/v9/run_v9_all.py` in `/kaggle/working`. Optionally add Kaggle
Secret `wb-df` and grant notebook access. Set `USE_FUSION = True`
near the top of the file for fusion, or `USE_FUSION = False` for SSL-only.
This setting also applies when pasting the file into a notebook cell. Run:

```python
!python /kaggle/working/run_v9_all.py
```

The default is 16 maximum epochs, patience 3, with the existing 82,797-file
train pool and 64,000 balanced draws per epoch. These budgets are experiment
settings, not a guarantee of convergence within one Kaggle session.

Before training, the script builds full-utterance codec variants for 25% of
each real/attack group (approximately 20,699 files), assigning MP3, AAC,
8 kHz Opus, and 8 kHz Speex evenly within each group. Both labels have the same
policy. A selected codec variant is used with 50% probability; clean and mild
waveform-augmented training crops remain available. No FFmpeg is invoked by a
training worker. Codec preparation prints progress and reuses completed files
after interruption. It needs extra working storage and can take substantial
CPU time before GPU training starts. FFmpeg must expose libmp3lame, aac,
libopus, and libspeex; missing encoders cause an explicit early error.

Dev includes the unchanged 10,000-file clean subset and three fixed codec views
(MP3, 8 kHz Opus, 8 kHz Speex) of the same stratified 400 dev utterances:
200 real and 25 per unseen dev attack. These views are correlated validation
conditions, not 1,200 new independent utterances. No eval audio is used by the
cache builder, optimizer, fusion search, threshold selection, or stopping rule.

Checkpoint and common fusion weight selection minimize half the clean robust
EER plus half the worst channel robust EER. Each robust EER is 0.6 pooled EER +
0.4 mean EER of the three hardest attacks. A balanced threshold gives equal
weight to each dev condition and class. An additional genuine-false-alarm
threshold is estimated conservatively from each condition's real-score 99th
percentile. The small channel-dev sample cannot certify a 1% operational false
alarm rate; independent target-domain calibration is still needed.

To prepare the cache on a local Mac, use a Speex-capable FFmpeg such as
Homebrew's `ffmpeg-full`:

```bash
V9_FFMPEG=/opt/homebrew/opt/ffmpeg-full/bin/ffmpeg \
  python src/v9/channel_cache.py \
  --train v8_kaggle_export/manifests/train_manifest.csv \
  --dev v8_kaggle_export/manifests/dev_manifest.csv \
  --out v9_channels --workers 6
```

Upload `v9_channels/<fingerprint>/` as a private Kaggle dataset. Set
`PREPARED_CHANNEL_CACHE = "/kaggle/input/v9-prepared-codec-cache"` near the top
of `run_v9_all.py`; the runner validates the recipe, rewrites paths for the new
mount, and skips FFmpeg. The cache can be moved without changing its manifests.
The command-line option remains available as an override.

## Model corrections

The SSL input is normalized per crop to zero mean/unit variance in float32,
matching WavLM's feature extractor. The spectral branch still receives the
original waveform. Hidden-state indices [6, 9, 10, 11, 12] include outputs from
all four adapted transformer layers, including the final layer.

V8's attention q_proj/v_proj LoRA modules were bypassed by WavLM's functional
attention implementation, which accesses their underlying weights directly.
V9 places LoRA on intermediate_dense/output_dense in the last four feed-forward
blocks. These modules are actually called. Tests verify gradients reach the
final adapted layer, and training checks adapter connectivity on its first
batch each epoch. WavLM remains in eval mode to disable pretrained dropout,
while adapters and heads receive gradients.

This retains the compact SSL/spectral architecture. To measure whether the
spectral branch helps, set `USE_FUSION = False` in the file and run an
independently trained SSL-only ablation:

```python
!python /kaggle/working/run_v9_all.py
```

It reuses the same cache and writes to a separate output folder. This is a
separate model trained with SSL supervision, not a weight of 1 applied to the
jointly trained fusion checkpoint. Choose the recipe on clean/channel dev.
Increasing backbone size or the source train pool should be separate subsequent
experiments after these changes have been measured.

## Artifacts and resume

Outputs are in `/kaggle/working/v9_outputs/fusion` or `.../ssl`:

- `best_detector_v9.pth`: trainable weights, variant, dev report, fusion weight,
  and operating thresholds. Inference also needs WavLM Base Plus base weights.
- `last_training_state.pth`: optimizer, scheduler, scaler, epoch, RNG states,
  validation identity, history, and best checkpoint for continuation.
- `training_history.json`: every epoch's clean/channel dev reports.

Keep the channel cache and checkpoint artifacts when the session ends. Restore
the cache at the same working path for resume; the stored manifests contain
absolute paths. Resume replays an interrupted epoch from its last saved epoch
boundary. It requires the same variant, manifests, and planned epoch count:

```python
!python /kaggle/working/run_v9_all.py --epochs 16 \
  --resume /kaggle/working/v9_outputs/fusion/last_training_state.pth
```

Default execution does not score the V8 eval subset again. For a diagnostic
comparison after freezing all choices:

```python
!python /kaggle/working/run_v9_all.py --eval-only \
  --checkpoint /kaggle/working/v9_outputs/fusion/best_detector_v9.pth
```

It writes `v9_eval_scores.csv`, `v9_eval_bonafide_scores.txt`, metrics JSON, and
run summary. Existing metrics in the output folder block duplicate evaluation.
Since the V8 eval results have been inspected, this is a diagnostic rather than
a fresh test. Reserve an untouched test for a generalization claim.

For individual audio inference:

```bash
python kaggle/v9/predict_v9.py audio.wav --checkpoint best_detector_v9.pth
# Optional conservative dev-derived operating point:
python kaggle/v9/predict_v9.py audio.wav --checkpoint best_detector_v9.pth \
  --operating-point real_fpr_1pct
```

V8 checkpoints are incompatible with V9 preprocessing and adapter targets.
Train V9 from the pretrained WavLM base rather than loading V8 detector weights.

## Verification

`python tests/v9_smoke.py` uses a tiny randomly initialized WavLM and synthetic
audio: normalization, silence handling, finite forward/backward, both variants,
final adapter gradients, trainable-state loading, real MP3/AAC/Opus round trips,
cache reuse, and epoch-boundary interruption/resume. Homebrew FFmpeg here lacks libspeex, so local Speex conversion
is not verified; the runner explicitly checks encoder support before a real run.
No ASVspoof model training or Kaggle submission is performed by these checks.

Source: [Transformers 4.57.1 WavLM implementation](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/models/wavlm/modeling_wavlm.py).
