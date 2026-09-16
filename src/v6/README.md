# V6 — ASVspoof5 attack-generalization detector

V6 exists to answer the question V5 deliberately could not: **does this architecture
detect synthesis it has never seen before?**

V5 was built to overfit one generator (Chatterbox), and its dev split shared speakers
with train by design — so its headline numbers measured memorization. V6 trains and
evaluates on **ASVspoof5 only**, using that corpus's canonical partitions, and every
dev and eval number is an unseen-attack, unseen-speaker measurement.

## The protocol

| split | partition | attacks | speakers | codecs | role |
|---|---|---|---|---|---|
| train | `train` | A01–A08 (8) | 400 | none | fit |
| dev | `dev` | A09–A16 (8) | 785 | none | model selection — **unseen** |
| eval | `eval` | A17–A32 (16) | 737 | C01–C11 (11) | final test — **unseen** |

Measured directly from the protocol files, all three pairs:

```
speaker overlap: 0     utterance-id overlap: 0     attack overlap: 0
```

The leakage control is the corpus design, not something this code had to construct —
but `build_dataset.py` re-derives all of it from the **capped** frames that actually
ship and refuses to emit manifests on any violation. The audit is a gate, not a report.

## What changed from V5, and why

| | V5 | V6 |
|---|---|---|
| Corpus | Chatterbox + 4 others | ASVspoof5 only |
| Dev set | shares speakers with train | different partition, unseen attacks + speakers |
| Domain-adversarial head | **off** (`DA_LAMBDA = 0`) | **on** (`DA_LAMBDA = 0.2`) |
| Spoof sampling | preserved a 65/25/10 generator mix | uniform over A01–A08 |
| Selection metric | pooled dev EER (overfit check) | pooled dev EER (generalization) |
| Channel augmentation | none | codec / band-limit / μ-law |

The backbone is unchanged — WavLM (frozen + LoRA) ‖ log-Mel ‖ SincConv-raw →
bidirectional cross-attention → AASIST heterogeneous graph → 160-d embedding. It works;
the changes are all about what the embedding is pushed to encode.

**The domain-adversarial head is the central change.** A gradient-reversal layer feeds
the embedding to a discriminator that tries to name which of A01–A08 produced a clip;
reversing that gradient pushes the embedding to make them *indistinguishable*. An
embedding that cannot tell the eight training generators apart has been forced onto
what they share — synthesis artifacts — rather than the per-generator fingerprints that
A09–A32 will not have. V5 wanted precisely the opposite, which is why it ran with this
switched off.

Watch `da/attack_acc` during training: it should **fall toward chance (1/8 = 12.5%)**.
If it stays high, the embedding is still carrying generator identity and dev EER will
lag behind train loss.

**Codec augmentation** covers a real gap: train and dev carry no codec at all, while
eval applies eleven to ~75% of its rows. Without it the model would meet compression
for the first time at test, and any drop there would be unreadable — codec mismatch and
failure-to-generalize would be indistinguishable. Real encode/decode round-trips are
used when FFmpeg is available (typical on Kaggle); otherwise DSP approximations
(μ-law companding, band-limiting) stand in. The active mode is printed at startup and
recorded in the checkpoint — these are approximations of C01–C11, not reproductions.

## Files

```
config.py               all constants: paths, partition spec, attack taxonomy, budgets
model.py                architecture + GRL domain-adversarial head + losses
dataset.py              manifest dataset, attack-uniform sampler, channel/codec augment
metrics.py              EER, per-attack / per-family / per-codec breakdowns
build_dataset.py        protocol parsing -> capping -> leakage audit -> Kaggle export
train.py                training loop, selection on pooled dev EER
evaluate.py             final scoring on the held-out eval partition
benchmark_inference.py  device-agnostic latency benchmark
```

## Running

All commands run **from the project root** (paths in `config.py` are relative to it).

```bash
python3 src/v6/build_dataset.py      # parse, cap, audit, export  -> v6_kaggle_export/
python3 src/v6/train.py              # trains, checkpoints on dev EER
python3 src/v6/evaluate.py           # scores the held-out eval partition
```

Upload `v6_kaggle_export/` to Kaggle and point `TRAIN_MANIFEST` / `VAL_MANIFEST` /
`EVAL_MANIFEST` at `/kaggle/input/<slug>/manifests/`.

## Budgets

The full corpus is ~142 GB (train 37.3 / dev 19.6 / eval 85.6), so each partition is
capped: real rows by speaker round-robin, spoof rows evenly across that partition's
attacks. Defaults produce roughly **66k files / ~11 GB**. `build_dataset.py` prints the
projected size, so the budget constants in `config.py` can be retuned in one pass.

## Things that will bite you

- **`acoustic_condition` is a perfect label giveaway.** It is `-` for 100% of bona fide
  rows and `AC1/AC2/AC3` for 100% of spoof rows, in every partition (measured). It rides
  in the manifest for auditing only. It, `attack_id` and `codec_id` are reporting keys —
  never model inputs.
- **Score eval once.** The threshold comes from dev. Picking a threshold on eval quietly
  converts the held-out set into a tuning set and the generalization claim with it.
- **Eval is harder than dev on two axes at once** — unseen attacks *and* unseen codecs.
  Expect a gap; the per-codec breakdown in `evaluate.py` is there to tell you which axis
  is responsible.
- **A09/A10 have no family label.** ToucanTTS is cloning-capable but not confirmed
  zero-shot, so it is left unlabeled rather than guessed. It still counts in pooled and
  per-attack EER; it is only absent from the per-family rollup.
