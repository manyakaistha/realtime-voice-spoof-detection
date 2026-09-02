# 1. Executive diagnosis

## Is the model actually learning?

**Yes. V3 is absolutely learning a highly discriminative training representation.**

The problem is that the evidence strongly suggests it is **not learning the representation you ultimately want**: generator-independent, speaker-independent acoustic evidence of synthesis.

The clearest signs are:

* Training loss falls from **1.077 at epoch 1 to 0.0817 at epoch 9**.
* Training CE becomes roughly **10⁻³–10⁻⁴** extremely early.
* Attack-type accuracy rises from **74.86% → 98.99% by epoch 5** and stays around 97–99%.
* Yet VC EER oscillates badly: **25.10 → 16.30 → 19.30 → 10.40 → 12.20 → 18.50 → 20.30 → 11.03 → 17.30%**.
* The overall gate remains close to neutral rather than becoming a meaningful expert selector.
* Clone detection reaches essentially perfect development performance while VC remains poor.

Those are not the dynamics of a detector that is simply “still learning.” They are much more consistent with a model that has found **easy, highly reusable training shortcuts** while the difficult, generator-independent spoof representation remains weak.

The most important distinction is:

> **V3 is learning “what kind of generated audio is this?” much more successfully than “is this audio synthetic?”**

That conclusion is an inference from the joint behaviour of the attack classifier, binary detector, gate and per-family EERs—not something I can prove from the logs alone.

---

## Is it learning the intended thing?

**Probably not, at least not reliably.**

I would rank the major causes approximately as follows:

| Hypothesis                                                 | Confidence |
| ---------------------------------------------------------- | ---------: |
| Generator/attack-domain fingerprint learning               |    **85%** |
| Objective/loss misalignment, especially attack loss        |    **80%** |
| Checkpoint/evaluation mismatch                             |    **80%** |
| Gate does not actually specialize                          |    **75%** |
| Clone branch finds a shortcut that does not transfer to VC |    **75%** |
| Missing hard-negative / generator diversity                |    **70%** |
| No robustness augmentation                                 |    **70%** |
| Speaker-consistency assumption is weak for modern VC       |    **70%** |
| Dataset leakage                                            |    **60%** |
| Raw branch destroys useful fine temporal information       |    **60%** |
| Insufficient temporal context                              |    **55%** |
| WavLM/LoRA adaptation is suboptimal                        |    **55%** |
| OCSoftmax is hurting generalization                        |    **55%** |
| Curriculum causes over-specialization                      |    **55%** |
| Augmentation insufficiency specifically explains VC        |    **70%** |

These are **hypotheses, not measured probabilities**. Dataset leakage in particular cannot be confirmed because the actual manifest-builder files are not among the supplied files.

---

## Why is VC still weak?

The central explanation I arrive at is:

> **The V3 architecture creates several easy routes to recognize the training domains, but none of those routes is a particularly strong universal representation of VC artifacts.**

The biggest example is the clone specialist.

The ECAPA branch deliberately asks whether speaker behaviour is consistent across four 1-second chunks. The implementation itself acknowledges that modern VC can preserve speaker identity well. 

That means the branch is structurally suspicious for VC:

**modern VC goal:** preserve target-speaker identity
**V3 clue:** inconsistent speaker identity
**therefore:** the clue can be absent precisely on the attacks you most need to detect.

The result is exactly what the logs show: **CLONE-DEV ≈ 0% EER while VC-DEV stays around 10–25%.**

---

# 2. Evidence from the logs

The logs are actually unusually diagnostic.

### Training/generalization divergence

| Epoch | Train loss |  Val loss | Macro EER |      TTS |    Clone |        VC | Codec | Attack acc |
| ----: | ---------: | --------: | --------: | -------: | -------: | --------: | ----: | ---------: |
|     1 |      1.077 |     1.411 |     14.29 |    13.87 |     0.30 |     24.67 | 18.33 |      74.86 |
|     2 |      0.371 |     1.176 |     12.20 |    10.20 |     4.87 |     16.60 | 17.13 |      91.74 |
|     3 |      0.228 |     1.412 |     12.72 |    11.40 |     2.10 |     20.50 | 16.87 |      97.00 |
|     4 |      0.171 |     1.119 |  **8.20** | **4.50** |     1.04 | **10.54** | 16.70 |      98.30 |
|     5 |      0.133 |     1.408 |      8.98 |     6.60 | **0.00** |     11.77 | 17.57 |  **98.99** |
|     6 |      0.118 |     1.515 |     10.87 |     7.94 | **0.00** |     18.03 | 17.50 |      96.82 |
|     7 |      0.100 |     1.615 |     11.67 |     8.90 |     0.41 |     18.87 | 18.50 |      98.63 |
|     8 |      0.086 |     1.353 |  **7.37** | **4.10** | **0.00** |     10.40 | 14.97 |      98.67 |
|     9 |  **0.082** | **1.638** |     10.29 |     7.60 |     0.28 |     17.30 |     — |          — |

The supplied logs stop at **epoch 9**, so I am not making claims about epochs 10–16.

The numerical pattern matters more than the individual numbers.

### The train loss improves 92%

Epoch 1 → 9:

**1.0771 → 0.0817 = ~92.4% reduction**

Yet validation loss at epoch 9 is about **20× the training CE scale** and remains highly unstable.

That is not sufficient by itself to prove overfitting, but combined with the family behaviour it is strong evidence that optimization is progressively exploiting features that do not transfer.

### Attack classification saturates much earlier than detection

By epoch 4:

**Attack accuracy = 98.30%**

but:

**VC EER = 10.54%**

By epoch 5:

**Attack accuracy = 98.99%**

while:

**VC EER = 11.77%**

And by epoch 7:

**Attack accuracy = 98.63%**

while:

**VC EER = 18.87%**

This is probably the single strongest log-based argument against the current auxiliary attack objective.

The model can almost perfectly distinguish **TTS vs CLONE vs VC vs CODEC**, yet this does not translate into deciding **fake vs real on VC**.

That is exactly the pattern you would expect if attack identity contains strong generator/domain fingerprints that are easier to learn than invariant spoof cues.

Recent work independently demonstrates that pretrained SSL embeddings contain surprisingly strong generator information: TADA reports that generator grouping using pretrained SSL embeddings can achieve **0.93 F1 across five deepfake datasets**. ([arXiv][1])

So your concern that the attack head might encourage precisely this shortcut is not hypothetical.

---

## The clone/VC asymmetry is enormous

At epoch 8:

* CLONE = **0.00%**
* VC = **10.40%**
* A13 = **10.04%**
* A15 = **11.51%**

The two VC systems fail similarly.

That is important.

It does **not** look like:

> “A13 is weird and the model just hasn't seen A13 enough.”

Instead it looks more like:

> “The representation lacks a robust VC cue that survives across multiple VC systems.”

That is much more serious.

---

# 3. Evidence from the code

## A. WavLM + LoRA

The code freezes WavLM and then adds LoRA only to `q_proj` and `v_proj` in layers 6–11, with rank 8 and alpha 16; a separate learned 13-element softmax mixes all hidden states before 768→128 compression. 

This is reasonable engineering, but I don't think it is the strongest design for this task.

### Problem 1: a single global layer mixture

You are doing:

$$
h=\sum_{l=0}^{12} \operatorname{softmax}(w)_l h_l
$$

followed by one compressor.

That forces all downstream decisions to share one global layer weighting.

Recent work specifically argues that this kind of feature fusion can cause **feature collapse / under-utilization of layer-specific information**, and reports improved cross-dataset performance with layer-wise decision fusion. ([ISCA Archive][2])

This is especially relevant because WavLM layers are not interchangeable. Different depths encode different mixtures of acoustic, speaker and linguistic information.

### Problem 2: late-only LoRA may be too conservative

Only q/v projections in six later layers are adapted.

That isn't inherently wrong. WavLM is demonstrably useful for deepfake detection: ASVspoof5 systems using WavLM have achieved strong results, and one study found WavLM/wav2vec2 representations among the strongest pretrained choices. ([ISCA Archive][3])

But V3 is asking those late adapters to learn extremely subtle anti-spoofing cues while most of the representation remains anchored to the generic pretrained solution.

I'd therefore test:

**r=16, α=32, q/v in layers 5–12**

rather than r=8 layers 6–11.

But I would **not** make this the first change. The loss/data problems are more important.

---

# 4. LFCC branch: useful, but overly constrained

Your LFCC branch uses:

* 60 filters
* 20 LFCC coefficients
* 300–4000 Hz
* static + delta + delta-delta
* 20 ms-ish temporal alignment
* stride-2 convolution downsampling

The biggest problem isn't LFCC itself.

It is this assumption:

> **300–4000 Hz contains the important synthesis artifacts and the other branch will handle everything else.**

That is too strong for modern VC.

VC/TTS artefacts can involve:

* high-frequency spectral structure,
* excitation/harmonic inconsistencies,
* phase behaviour,
* transient behaviour,
* codec interactions,
* temporal instability.

The literature has increasingly moved toward multi-view systems rather than assuming one handcrafted frequency band is sufficient. Whispeak, for example, combined LFCC, RawGAT-ST and SSL-based systems and used extensive augmentation. ([ISCA Archive][4])

So I would not completely throw away spectral information.

I would replace the constrained LFCC branch with:

**80-bin log-Mel, 20–25 ms window, 10 ms hop, 0–8 kHz**

and add frequency masking.

You can still retain LFCC later as an ablation.

---

# 5. Raw waveform branch: this is weaker than the name suggests

This is one of the places where the comments are more impressive than the actual inductive bias.

The raw pipeline is:

**64,000 → 32,000 → 8,000 → 4,000 → 2,000 → 1,000 → 500 → 200**

with:

* 25-sample first kernel
* immediate max-pooling by 4
* three residual blocks
* further pooling
* final interpolation from 500 to 200. 

The major issue is:

> **Interpolation from 500 → 200 cannot restore information already discarded between 64,000 and 500 samples.**

The model isn't literally “seeing the waveform at 200 frames.” It is seeing a heavily compressed representation whose local detail has already been discarded.

This is particularly questionable because the stated purpose of the branch is to preserve phase/excitation/harmonic artefacts.

The original RawNet family used much more deliberate raw-waveform front ends, and later work improved RawNet2 through attention-based channel masking and global/local aggregation, explicitly motivated by unseen-attack generalization. ([ISCA Archive][5])

### Verdict

**Category 3 — architecture/design flaw**, not implementation bug.

I would replace the current branch with a stronger learnable raw front-end—ideally a Sinc/learnable-bandpass stem followed by multi-scale residual blocks—and delay substantial temporal compression.

---

# 6. Prosody/F0 branch

The implementation is mathematically coherent, but the representation is extremely weak:

$$
[\log F_0,\log E,\mathrm{voicing}]
$$

with 40 ms frames and 20 ms hop. 

The implementation correctly guards against numerical problems and computes normalized autocorrelation.

But there are conceptual limitations.

### It is not really a “prosody model”

Three frame-level values don't capture:

* F0 contour shape,
* rhythm,
* syllable timing,
* energy dynamics,
* speaking-rate statistics,
* phonation changes,
* harmonic structure,
* pitch irregularity.

And modern TTS/VC systems explicitly attempt to reproduce many of these characteristics.

Recent work shows that anti-spoofing systems can struggle substantially with expressive synthetic speech, reinforcing that simple prosodic cues are not a universal solution. ([ISCA Archive][6])

### Recommendation

Do not make handcrafted F0 a central branch.

Use it as an optional auxiliary feature, not as a claimed VC-specialist representation.

---

# 7. ECAPA consistency branch: the most conceptually questionable component

This is where I think V3's original hypothesis is weakest.

ECAPA itself is implemented carefully:

* frozen parameters,
* explicit eval mode,
* FP32 inference,
* four 1-second chunks,
* no gradient. 

So **this is not mainly an implementation bug**.

The problem is the signal itself.

The model computes speaker similarities across four chunks and uses their statistics. 

There is also a small implementation mismatch:

```text
4 adjacent similarities
+
4 summary statistics
=
8 values
```

but the code does:

```python
torch.cat([adjacent, stats], dim=-1)[:, :7]
```

so the eighth value—the maximum pairwise similarity—is silently discarded. 

That's a **Category 1 implementation/specification bug**, although I don't believe it explains the VC failure.

### The deeper issue

VC is specifically designed to manipulate speech while retaining a target speaker identity.

So the hypothesis

> “VC will have low speaker consistency”

is not a universally valid physical property.

Your own code comments effectively acknowledge this: it says genuine voices can vary and strong VC can preserve identity. 

That means the network is being handed a feature that can easily be:

* speaker/style dependent,
* content dependent,
* recording dependent,

rather than spoof dependent.

This also connects with recent research explicitly identifying **speaker identity leakage** as a source of poor cross-dataset deepfake generalization. ([arXiv][7])

### My recommendation

**Remove ECAPA-consistency from the primary V4 detector.**

Keep it as an ablation.

Do not throw away ECAPA entirely—you may eventually use speaker information in a carefully disentangled framework—but don't make “within-utterance speaker consistency” a primary VC detector.

---

# 8. The gate is not actually specializing

Your gate is:

$$
g=\sigma(\mathrm{MLP}([a,c]))
$$

and

$$
z=g a+(1-g)c
$$

where \(a\) is the AASIST embedding and \(c\) is the clone embedding. 

There is **no explicit objective saying**:

> “Use AASIST for TTS and clone branch for VC.”

The gate is merely *allowed* to discover that.

That is an identifiability problem.

Many combinations of \(a\), \(c\), and \(g\) can produce the same final embedding.

And the logs confirm that the expected specialization never really materializes.

At epoch 8:

* TTS gate ≈ **0.497**
* Clone ≈ **0.457**
* VC ≈ **0.446**
* Codec ≈ **0.485**
* Real ≈ **0.579**

Those are not expert-selection values.

They are mostly “roughly half-and-half.”

This does **not** prove the gate is completely useless, because you're logging the mean of a 160-dimensional gate. Some dimensions could specialize while the mean remains ~0.5.

But the current logging cannot establish that.

### What I would do

Do not redesign the gate first.

**Remove it in V4 baseline and concatenate the branch representations.**

Then test the gate only after you have evidence that the two experts actually contain complementary information.

---

# 9. Loss-function forensics

The code exactly implements:

$$
L=L_{CE}+0.5L_{OC}+0.2L_{clone}+0.1L_{attack}
$$



This is where I see a major optimization-design issue.

At epoch 8/9, representative batches look like:

* CE ≈ 0.0003–0.001
* OC ≈ 0.064
* clone ≈ 0.01–0.1
* attack ≈ 0.001–0.01

Therefore the weighted loss is approximately dominated by:

$$
0.5(0.064)\approx0.032
$$

while CE contributes around \(10^{-3}\).

So in the late training regime, **OC is doing most of the scalar loss work**.

That doesn't necessarily mean it has the largest gradient, but it is an enormous warning sign.

You currently do not log gradient contribution, so we don't know the gradient answer.

---

## OCSoftmax is also unusually restrictive

The code forces:

* real cosine ≥ 0.9 relative to a single center
* fake cosine ≤ 0.2

with α=20. 

That means the final embedding is being encouraged toward a strong hyperspherical geometry centered around “real.”

For a detector whose job is to discover **many heterogeneous forms of synthetic artefact**, this is not obviously desirable.

It can create:

> real = compact cluster
> spoof = everything outside that cluster

rather than:

> learn diverse, generator-invariant evidence distinguishing authentic and synthetic speech.

The empirical evidence for keeping OC is also weak:

* epoch 4 CE-EER = 9.83%, OC-EER = 9.62%
* epoch 8 CE-EER = 9.65%, OC-EER = 10.03%
* epoch 9 CE-EER = 14.66%, OC-EER = 14.23%

So OC doesn't clearly outperform CE.

### V4 decision

**Remove OCSoftmax in the primary run.**

Then add it back only if a controlled ablation proves it improves held-out-generator VC.

---

# 10. Attack-type auxiliary loss is probably counterproductive

This is the component I would remove first after establishing a reproducible baseline.

Why?

The attack head gets its input from the **final fused embedding**:

```text
attack_head(final_embedding)
```

so attack classification directly backpropagates into both the general and clone branches through the gate. 

You are explicitly rewarding:

$$
z \rightarrow \{\text{TTS, CLONE, VC, CODEC}\}
$$

while your real objective is:

$$
z \rightarrow \{\text{REAL, FAKE}\}
$$

with the additional requirement that FAKE generalizes to unknown generators.

These objectives are not guaranteed to agree.

In fact, the logs strongly suggest they don't.

The model reaches ~99% attack classification while VC remains weak.

That makes the attack head a very plausible shortcut accelerator.

Recent work provides a useful conceptual counterpoint. Reality Defender's SLIM approach uses self-supervised contrastive learning of style–linguistic relationships rather than explicitly teaching the representation to classify attack categories, and reported cross-dataset results including ASV2019 and In-the-Wild. ([arXiv][8])

**I would therefore remove the attack classifier from the primary V4.**

A generator-adversarial objective can be tested later.

---

# 11. Dataset and sampling: potentially the largest unknown

Here I have to be strict.

You supplied the trainer, but **not `build_v3_dataset.py` or the actual manifests**.

Therefore I cannot truthfully claim:

* the exact number of speakers,
* exact generator counts,
* transcript overlap,
* source-utterance overlap,
* cross-split generator overlap,
* codec overlap,
* speaker overlap.

The trainer tells us those dimensions matter, but not what the actual dataset contains.

The code uses epoch-specific manifests and relies on the builder having already interleaved family/generator ordering; the loader deliberately sets `shuffle=False`. 

This makes the missing dataset-builder audit especially important.

### What must be verified before V4

At minimum produce a table keyed by:

```text
speaker_id
source_utterance_id
transcript_id
generator_id
attack_id
family
codec
recording/source dataset
split
```

Then enforce:

$$
\text{speaker}_{train}\cap\text{speaker}_{dev}=\varnothing
$$

$$
\text{source}_{train}\cap\text{source}_{dev}=\varnothing
$$

and, for the strongest test:

$$
\text{generator}_{train}\cap\text{generator}_{test}=\varnothing
$$

ASVspoof5 itself was designed around substantially more speakers and a diverse mixture of attacks, and recent challenge work repeatedly reports substantial degradation under distribution shift. ([arXiv][9])

---

# 12. There is also a data-quality bug

Unreadable audio is converted into **an all-zero waveform** while retaining its label. 

That is dangerous.

A corrupt fake example therefore becomes:

```text
label = fake
audio = exact silence
```

and a corrupt real example could become:

```text
label = real
audio = exact silence
```

You have then injected a dataset-dependent artifact that has nothing to do with synthesis.

### Fix

Do not return zeros.

Quarantine the failed path and either:

1. skip/resample it, or
2. fail the epoch loudly if the failure rate exceeds a tiny tolerance.

I'd set:

**hard failure if >0.1% of examples are unreadable.**

---

# 13. Crop policy and temporal context

V3 uses 4-second inputs. The training loader takes random 4-second crops; evaluation uses center crops or tiled windows. The aggregation correctly prevents long recordings from becoming multiple statistically independent utterances.  

The aggregation idea is good.

The duration choice is more questionable.

Recent ASVspoof research increasingly uses multi-scale temporal representations, and AASIST-derived systems have explicitly investigated richer temporal information. The literature also shows that cross-domain performance remains difficult even with SSL. ([ISCA Archive][10])

For VC, a short crop can miss:

* phoneme transitions,
* consonant/vowel transitions,
* pitch trajectory,
* prosodic continuity,
* cross-frame spectral inconsistencies.

### V4

Use:

**6-second training crops**

rather than immediately jumping to 8–10 seconds.

Then evaluate with multiple 6-second windows.

Later run an explicit:

**4s vs 6s vs 8s ablation.**

---

# 14. Validation/checkpointing is misaligned with the actual objective

This is a major problem.

The trainer defines:

```text
unseen_vc_test.csv
```

and explicitly says it represents:

> unseen speakers + unseen generator + unseen utterances. 

But the training loop loads:

* `dev_manifest`
* `vc_dev_manifest`
* `clone_dev_manifest`

and not `unseen_vc_test` for checkpoint selection. 

Checkpoint selection is:

$$
\text{macro-EER}
=
\frac{
EER_{TTS}+EER_{CLONE}+EER_{VC}+EER_{CODEC}
}{4}
$$



That is better than selecting on overall EER, but it still isn't aligned with the actual hard problem.

Epoch 8 demonstrates why:

$$
(4.10,\;0.00,\;10.40,\;14.97)
$$

gives:

$$
\text{macro}=7.37\%
$$

but the **VC number is still 10.40%**.

The model is being rewarded for solving easy families exceptionally well.

---

# 15. Root-cause tree

## Root cause A — likely primary

**VC generalization remains weak**

→ the final embedding learns highly separable attack domains

→ attack-type objective directly supervises the shared representation

→ generator/domain signatures are easier to learn than invariant spoof features

→ V3 optimizes **attack discrimination** alongside spoof discrimination

→ the representation is not forced to discard generator-specific nuisance information.

Recent work showing strong generator attribution directly from pretrained SSL embeddings makes this mechanism particularly plausible. ([arXiv][1])

---

## Root cause B

**CLONE ≈ 0% EER but VC ≈ 10–20%**

→ clone specialist is genuinely learning something useful

→ useful signal is not necessarily a universal clone/VC cue

→ ECAPA consistency mostly measures speaker-embedding stability

→ modern VC attempts to preserve target speaker identity

→ the branch can learn an easier source/pipeline/style cue than actual VC artefacts.

---

## Root cause C

**Raw branch does not materially rescue VC**

→ raw waveform is aggressively compressed

→ 64k samples become 500 learned timesteps before interpolation

→ high-resolution temporal/phase evidence is repeatedly discarded

→ the branch's claimed advantage is weakened.

---

## Root cause D

**Validation improves, deteriorates, improves again**

→ checkpoint selection is based on a small fixed capped subset

→ family distributions are intentionally reweighted

→ the same subset is used repeatedly for model selection

→ selection has finite-sample noise and selection-induced overfit

→ macro-EER can improve without robust VC improvement.

The code itself documents that the normal dev pass is capped and fixed across epochs. 

---

# 16. Research findings

## 1. WavLM is worth keeping

This is one of the strongest parts of V3.

ASVspoof5 research found WavLM highly competitive, with one WavLM system reporting **3.42% EER** after WavLM back-end exploration, noise/reverberation augmentation, codec augmentation, and score fusion. ([ISCA Archive][3])

Another team benchmarked ten pretrained representations and found wav2vec2/WavLM among the strongest, then improved performance through fine-tuning, extra deepfake data and augmentation. ([ISCA Archive][11])

**Conclusion:** keep WavLM; change how you adapt and exploit it.

---

## 2. Robust systems use multiple views—but usually with stronger separation

Whispeak used:

* LFCC-LCNN
* RawGAT-ST
* Wav2Vec-RawGAT-ST
* Wav2Vec-Conformer

and extensive augmentation, reaching 4.16% EER in the ASVspoof5 open condition. ([ISCA Archive][4])

This supports your multi-view intuition.

But it does **not** support your exact gated-fusion formulation.

---

## 3. Data augmentation is not optional for this problem

Whispeak used roughly a dozen augmentation types. ([ISCA Archive][4])

Stourbe et al. specifically used:

* noise,
* reverberation,
* codec augmentation

with WavLM. ([ISCA Archive][3])

Rimon et al. reported strong ASVspoof5 results with audio- and feature-level augmentation, including compression augmentation, and reported robust unseen-attack performance. ([arXiv][12])

Your trainer applies none of these robustness mechanisms.

That is a meaningful V3 weakness.

---

## 4. Generator-invariance matters more than attack taxonomy

TADA demonstrates that SSL embeddings can retain enough generator information to perform high-quality source attribution. ([arXiv][1])

“Beyond Identity” explicitly frames **identity leakage** as a deepfake-detection generalization problem and proposes artifact-focused representations and dynamic frequency/time manipulations to improve cross-dataset robustness. ([arXiv][7])

That aligns almost perfectly with the failure mode I see in V3.

---

## 5. Contrastive learning is particularly interesting

Reality Defender's SLIM framework learns style–linguistics dependencies using self-supervised contrastive learning and achieved:

* ASVspoof5 EER = 5.5%
* ASV2019 EER = 7.4%
* In-the-Wild EER = 10.8%

in the reported setup. ([arXiv][8])

The important point isn't the exact score comparison with V3.

It is the **training philosophy**:

> learn useful structure from authentic speech before asking the model to discriminate fake speech.

That is much closer to the invariant-representation problem you actually have than explicitly maximizing attack-type accuracy.

---

## 6. Layer-wise SSL utilization is worth changing

The 2025 layer-wise XLS-R paper reports that naive feature fusion can suffer from feature collapse and finds that layer-wise decision fusion provides better cross-dataset behaviour. ([ISCA Archive][2])

So I would stop treating WavLM's 13 layers as one homogeneous tensor.

---

# 17. SOTA comparison

| Dimension         | V3                               | Strong recent approaches                                              | Assessment              |
| ----------------- | -------------------------------- | --------------------------------------------------------------------- | ----------------------- |
| SSL               | WavLM + late LoRA                | WavLM/wav2vec + stronger fine-tuning/fusion                           | **Good foundation**     |
| SSL layer usage   | One global 13-layer weighted sum | Layer-wise/selected-layer decisions                                   | **Needs improvement**   |
| Raw waveform      | Custom aggressively pooled CNN   | RawNet2/RawGAT-style multi-scale modelling                            | **Weak**                |
| Spectral          | 300–4000 Hz LFCC                 | LFCC + broader spectral/SSL views                                     | **Too constrained**     |
| Phase             | Indirect                         | Some systems explore richer complex/temporal views                    | **Missing**             |
| Speaker           | ECAPA chunk consistency          | Speaker information usually carefully disentangled                    | **Questionable for VC** |
| Context           | 4 sec                            | Multi-scale / longer temporal modelling                               | **Probably too short**  |
| Attack objective  | Explicit 4-way family classifier | Not universally used; invariant/objective-based methods attractive    | **High-risk**           |
| Domain invariance | None                             | Augmentation, cross-domain training, adversarial/disentangled methods | **Major gap**           |
| Augmentation      | Essentially none                 | Noise/RIR/codec/feature augmentation widely used                      | **Major gap**           |
| Hard negatives    | None                             | Increasingly important under distribution shift                       | **Gap**                 |
| Fusion            | Learned sigmoid gate             | Late fusion / score fusion / ensembles common                         | **Unproven design**     |
| Evaluation        | Family-capped fixed dev          | Cross-generator/cross-dataset evaluation                              | **Misaligned**          |
| Calibration       | EER + thresholds                 | DCF/Cllr/calibration commonly reported                                | **Incomplete**          |

The overarching lesson from the recent literature is not:

> “make the network more complicated.”

It is:

> **make the representation and experiment harder to shortcut.**

---

# 18. Recommended V4 architecture

This is the **one configuration I would actually train next**.

## V4 architecture

### Main representation

**WavLM-base-plus**

* 16 kHz mono
* 6-second input
* layers **5–12**
* LoRA:

  * q_proj
  * v_proj
  * r = **16**
  * alpha = **32**
  * dropout = **0.05**

Instead of a single global hidden-state average:

**layer-wise projection → temporal pooling → per-layer spoof score → learned scalar fusion**

This directly follows the recent finding that layer-wise decision fusion can improve cross-dataset fake-audio detection. ([ISCA Archive][2])

---

## Spectral branch

Replace LFCC with:

**80-bin log-Mel**

* FFT = 512
* window = 400 samples
* hop = 160
* fmin = 20 Hz
* fmax = 8 kHz

Use a small CNN/Conformer backend.

No artificial 4-kHz cutoff.

---

## Raw branch

Replace current raw CNN with:

**learnable bandpass/Sinc-style stem**

followed by:

* 64 channels
* multi-scale kernels: 3 / 7 / 15
* 4–6 residual blocks
* SE/channel attention
* gradual downsampling
* retain approximately **50–100 Hz temporal resolution**
* attentive temporal pooling

The reason is not that SincConv magically solves VC.

It is that your present raw branch discards too much information too early, while stronger RawNet-derived approaches explicitly target unseen-attack robustness. ([ISCA Archive][5])

---

## Remove from primary V4

Remove:

* ECAPA consistency branch
* clone specialist
* sigmoid gate
* clone auxiliary loss
* attack classifier
* OCSoftmax

This dramatically simplifies the experiment.

That is deliberate.

I don't want V4 to become:

> “V3 plus another 8 things.”

I want V4 to answer:

> **Does a simpler, artifact-focused detector generalize better once the shortcut incentives are removed?**

---

## Main fusion

Concatenate:

```text
WavLM representation
+
spectral representation
+
raw representation
```

Then:

```text
LayerNorm
Linear
GELU
Transformer encoder × 2
Attentive statistics pooling
Binary classifier
```

No gate initially.

---

# 19. Recommended V4 loss

Start with exactly:

$$
\boxed{
L = L_{BCE}+0.10L_{view}
}
$$

where:

### Main

$$
L_{BCE}=CE(\hat y,y)
$$

### View consistency

Take two different augmented 6-second views from the same utterance:

$$
L_{view}=1-\cos(z_1,z_2)
$$

This teaches:

> the representation should remain stable under nuisance transformations.

That is directly useful for generator/channel robustness.

### No OC initially.

### No attack classifier initially.

### No clone auxiliary loss initially.

Only after the baseline is established should those become ablations.

---

# 20. Recommended V4 dataset

## Binary balance

For each training epoch:

**50% bona fide
50% spoof**

Among spoof:

**25% TTS
25% CLONE
25% VC
25% other/codec**

This gives each family a deliberate opportunity to teach the model rather than letting the largest source dataset dominate.

---

## Sampling hierarchy

Do not sample:

```text
random fake → random utterance
```

Use:

```text
family
  ↓
generator
  ↓
speaker
  ↓
source utterance
  ↓
crop
```

and select each level approximately uniformly.

That is critical for generator robustness.

---

## Batch of 32

Use:

```text
16 real

4 TTS
4 CLONE
4 VC
4 CODEC/other
```

Within each fake family, select generators uniformly.

---

## Splits

### Train

Seen speakers + seen generators.

### Development

Disjoint speakers + **held-out generators**.

### Unseen VC test

Disjoint:

* speaker
* source utterance
* generator

### Final external test

Never used for checkpoint selection.

The trainer already declares an A16-based unseen-generator set, so V4 should actually integrate this distinction into model development rather than merely documenting it. 

---

# 21. Augmentation plan

Recent ASVspoof work strongly supports augmentation for robustness, particularly noise/reverb/codec augmentation. ([ISCA Archive][3])

Start modestly.

For each training crop:

### Waveform augmentation

* additive noise: **p=0.30**, SNR 10–25 dB
* RIR/reverb: **p=0.20**
* gain: **p=0.20**, ±6 dB
* codec simulation: **p=0.20**

Do not stack every transform on every sample.

### Feature augmentation

* frequency masking: **1–2 masks**
* width: **4–12 Mel bins**
* time masking: **1 mask**, 0.1–0.3 seconds

Do not use aggressive pitch shifting initially; it changes exactly the prosodic properties you are trying to reason about.

---

# 22. Training schedule

## Hardware-conscious configuration

For a T4-type environment:

**batch size = 16**

**gradient accumulation = 2**

effective batch = **32**

### Optimizer

AdamW.

### Parameter groups

| Parameters                       |       LR |
| -------------------------------- | -------: |
| WavLM LoRA                       | **1e-5** |
| WavLM layer weighting/projection | **3e-5** |
| raw/spectral backends            | **5e-5** |
| fusion/classifier                | **1e-4** |

The current single 1e-4 LR is functional but not ideal when radically different parameter groups have very different adaptation requirements. Your current optimizer indeed places essentially every trainable model parameter at 1e-4. 

### Weight decay

**1e-4**

with no decay on:

* bias
* norm parameters.

### Warmup

**5% of total steps**

### Scheduler

Cosine decay to:

**1e-6**

### Gradient clipping

**1.0**

Keep this.

### AMP

FP16 on T4.

---

# 23. Curriculum

I would **remove the current 16-epoch curriculum for V4**.

Use:

### Epochs 1–3

Uniform family/generator-balanced sampling.

### Epochs 4–8

Same sampling + hard negatives begin.

### Epochs 9–12

Same sampling + 20% hard negatives.

### Epochs 13–16

Maintain hard-negative sampling; reduce LR.

So this isn't really a curriculum in the V3 sense.

It is:

> **balanced exposure first → difficulty-aware sampling later.**

This avoids allowing easy TTS/clone examples to define the representation before VC gets sufficient exposure.

---

# 24. Hard-negative mining

Start after epoch 3.

Every subsequent epoch:

**80% normal balanced samples
20% hard negatives**

Hard negative definition:

* fake samples the model scored as real,
* real samples scored highly fake.

But do **not** let the hard-negative queue violate generator/speaker balance.

Otherwise the mining system can itself become a shortcut.

---

# 25. Evaluation redesign

Keep EER.

But report:

### Primary

**held-out-generator VC EER**

### Secondary

* worst-family EER
* macro-EER
* TTS EER
* Clone EER
* Codec EER
* per-generator EER
* AUC
* minDCF
* Cllr
* calibration/ECE

ASVspoof5 evaluation explicitly emphasizes metrics beyond EER, including detection cost and calibration-related analysis. ([arXiv][13])

---

## Checkpoint selection

I would use:

> **lowest held-out-generator VC EER, subject to TTS EER not degrading by >1.5 percentage points from the best TTS checkpoint.**

If held-out VC-dev is unavailable:

> minimize **worst-family EER**.

Do **not** use the real A16 unseen test to repeatedly choose checkpoints.

It remains locked.

---

# 26. Ablation matrix

Do these sequentially.

| Order | Experiment                  | Hypothesis                                 | Primary metric |
| ----: | --------------------------- | ------------------------------------------ | -------------- |
|    A0 | Exact V3 reproduction       | establish baseline                         | VC EER         |
|    A1 | V3 − attack loss            | attack classifier causes shortcut learning | held-out VC    |
|    A2 | V3 − OC                     | OC hurts representation geometry           | held-out VC    |
|    A3 | CE-only                     | auxiliary objectives are the problem       | held-out VC    |
|    A4 | Remove gate; concatenate    | gate is unnecessary                        | held-out VC    |
|    A5 | AASIST only                 | determine actual general-spoof strength    | VC             |
|    A6 | Clone branch only           | quantify clone shortcut                    | VC             |
|    A7 | WavLM only                  | measure SSL baseline                       | VC             |
|    A8 | WavLM + raw                 | test raw information contribution          | VC             |
|    A9 | New raw branch              | current raw front-end is too lossy         | VC             |
|   A10 | Generator-balanced sampling | sampling bias is limiting generalization   | unseen VC      |
|   A11 | Strong augmentation         | robustness is missing                      | unseen VC      |
|   A12 | 6 sec vs 4 sec              | temporal context matters                   | unseen VC      |
|   A13 | View consistency            | invariant representations help             | unseen VC      |
|   A14 | Generator-adversarial loss  | explicitly suppress generator identity     | unseen VC      |

That sequence lets you determine **why V3 failed** rather than burying the failure under another architecture.

---

# 27. Instrumentation to add before V4

This is extremely important.

Your current logging tells us *what* happened but not *which objective caused it*.

## Loss gradients

Every 200 training steps, log:

```text
grad/ce_total
grad/oc_total
grad/clone_total
grad/attack_total
```

Then by branch:

```text
grad/wavlm
grad/raw
grad/spectral
grad/fusion
grad/classifier
```

The most important matrix is:

| Loss   | WavLM | Raw | Spectral | Fusion | Classifier |
| ------ | ----: | --: | -------: | -----: | ---------: |
| CE     |       |     |          |        |            |
| OC     |       |     |          |        |            |
| Clone  |       |     |          |        |            |
| Attack |       |     |          |        |            |

That answers:

> **Which loss is actually teaching which branch?**

---

## Representation diagnostics

Log:

```text
norm/final
norm/wavlm
norm/raw
norm/spectral

cos(real-real)
cos(real-fake)
cos(fake-fake)
```

And per family.

---

## Generator leakage probes

Freeze the detector embedding.

Train tiny probes to predict:

```text
speaker
generator
family
codec
dataset
```

If generator ID is nearly perfectly recoverable while spoof detection on unseen generators is poor, you have direct evidence of shortcut learning.

This would be particularly valuable given the generator-attribution behaviour observed in SSL embeddings in TADA. ([arXiv][1])

---

# 28. Gate instrumentation for V3 debugging

Before throwing the gate away, measure:

```text
gate_mean
gate_std
gate_p10
gate_p50
gate_p90
```

per:

* real
* TTS
* clone
* VC
* codec.

Also log all 160 dimensions as a heatmap.

Then run evaluation under:

```text
forced gate = 1
forced gate = 0
learned gate
```

If learned fusion does not consistently beat both forced experts, the gate isn't adding useful information.

---

# 29. What is a bug vs design flaw?

| Finding                                                  | Category                                 |
| -------------------------------------------------------- | ---------------------------------------- |
| Consistency vector computes 8 values and truncates to 7  | **Implementation bug**                   |
| Unreadable audio becomes labelled zero waveform          | **Implementation/data-quality bug**      |
| Attack labels directly supervise final representation    | **Architecture/objective flaw**          |
| OC dominates late loss numerically                       | **Optimization problem**                 |
| One global SSL layer mixture                             | **Architecture flaw**                    |
| Raw branch aggressively downsamples                      | **Architecture flaw**                    |
| ECAPA consistency used as VC-specialist clue             | **Fundamental design limitation**        |
| No augmentation                                          | **Training design flaw**                 |
| No hard-negative mining                                  | **Training/data design limitation**      |
| Fixed capped repeated validation                         | **Evaluation flaw**                      |
| Checkpoint selected on macro-EER rather than held-out VC | **Evaluation/objective mismatch**        |
| Possible speaker/source/generator leakage                | **Dataset risk — unconfirmed**           |
| 4-second input                                           | **Potential architecture/task mismatch** |

That distinction matters because some issues require rewriting code, while others require changing the experiment itself.

---

# 30. What I would *not* do

Do **not**:

* train V3 for 30–50 epochs;
* increase batch size just because training is stable;
* increase the attack-loss weight;
* add even more attack categories;
* make the clone branch larger;
* add five additional handcrafted features;
* simply increase WavLM LoRA rank;
* tune the test threshold;
* choose the checkpoint on A16;
* throw 10 new augmentations into V3;
* combine a new gate + contrastive loss + adversarial training + new raw architecture simultaneously.

Those actions could easily make the training loss look better while leaving the actual problem untouched.

---

# 31. Stop/go criteria

## Genuine improvement

**GO** only if held-out-generator VC EER improves by at least **20% relative** over the V3 baseline while:

* TTS EER increases by ≤1.5 pp
* worst-family EER improves
* per-generator VC EER improves consistently.

---

## VC improvement

Don't accept a lower average VC EER if:

```text
A13: 5%
A15: 20%
A16: 35%
```

is happening.

Require improvement across generators.

---

## Overfitting

Flag it when:

```text
train CE < 0.01
```

while held-out VC EER worsens for **two consecutive checkpoints** even though train loss continues to fall.

---

## Gate useful

For a gate-based experiment, require:

1. learned gate beats both forced experts,
2. family distributions of gate values actually separate,
3. improvement survives held-out generators.

Otherwise remove it.

---

## Attack head harmful

The attack objective is considered harmful if removing it gives approximately:

**≥15% relative improvement in held-out VC EER**

without a substantial TTS degradation.

---

# 32. The most important experiment I would run before V4

There is actually one very high-value experiment hidden inside this whole analysis:

### Train V3 architecture with:

$$
\boxed{L = CE}
$$

and nothing else.

Keep:

* same data,
* same crops,
* same WavLM,
* same AASIST,
* same clone branch,
* same gate,
* same optimizer.

Then compare against current V3.

Why?

Because this isolates the question:

> **Are the architectural branches actually useful, or are the auxiliary objectives creating the observed behaviour?**

If CE-only dramatically improves unseen VC, the loss design was the dominant failure.

If it doesn't, move to the architecture/data experiments.

---

# 33. My primary V4 configuration

If I personally owned this experiment, this is exactly what I would train next:

### Input

**16 kHz / mono / 6 seconds**

### Backbone

**WavLM-base-plus**

* LoRA q/v
* layers 5–12
* r=16
* α=32
* dropout=0.05

### SSL processing

Layer-wise projections and **layer-wise decision fusion**, not one global 13-layer feature sum. ([ISCA Archive][2])

### Spectral

80-bin log-Mel, 0–8 kHz.

### Raw

Sinc/learnable-bandpass + multi-scale residual raw encoder with significantly less aggressive early pooling.

### Fusion

Concatenate:

```text
WavLM + log-Mel + raw
```

then:

```text
LN
→ Linear
→ GELU
→ Transformer ×2
→ attentive statistics pooling
→ binary classifier
```

### Remove

```text
ECAPA consistency
clone specialist
gate
attack classifier
OCSoftmax
```

for the first V4.

### Loss

$$
\boxed{L=CE+0.10L_{view}}
$$

### Sampling

```text
50% real
50% fake

fake:
25% TTS
25% CLONE
25% VC
25% CODEC/other
```

with **uniform generator selection** inside each family.

### Data split

Strictly:

```text
speaker-disjoint
source-utterance-disjoint
generator-disjoint at held-out VC evaluation
```

### Augmentation

Moderate:

```text
noise p=.30
RIR p=.20
gain p=.20
codec p=.20
frequency masking
time masking
```

### Optimizer

AdamW

```text
LoRA:       1e-5
SSL head:  3e-5
branches:  5e-5
classifier:1e-4
```

weight decay 1e-4.

### Schedule

* 5% warmup
* cosine decay
* minimum LR 1e-6
* gradient clipping 1.0
* FP16
* batch 16
* accumulation 2
* 16 epochs maximum
* early stopping after 3 non-improving held-out-VC evaluations.

### Sampling progression

Epochs 1–3:

**balanced sampling**

Epochs 4–8:

**balanced + 20% hard negatives**

Epochs 9–16:

**balanced + 20% hard negatives + lower LR**

### Checkpoint

Primary:

$$
\boxed{\text{held-out-generator VC EER}}
$$

subject to TTS degradation ≤1.5 pp.

Final external test remains locked.

---

# 34. Bottom line

The most important conclusion is **not** “V3 is overfitting.”

That is too shallow.

My diagnosis is:

> **V3 has successfully learned the training distributions, but its optimization and architecture give it multiple easier ways to learn domain/generator identity than generator-independent spoof evidence.**

The evidence is particularly strong because:

**CE → almost zero**
**attack accuracy → almost perfect**
**clone EER → almost zero**
**gate → remains ~0.5**
**VC EER → remains unstable and much worse**

That combination is extremely telling.

The architecture is also asking the clone specialist to rely heavily on a signal that modern VC is specifically designed not to destroy.

And the current raw branch is not sufficiently strong to compensate for that weakness.

Recent anti-spoofing research points toward the opposite philosophy: strong SSL representations, carefully designed multi-view/late fusion, augmentation, cross-generator evaluation, artifact-focused learning and contrastive/invariant objectives rather than simply learning increasingly accurate attack-family labels. ([ISCA Archive][3])

So I would **not train V3 longer**.

I would first run the **CE-only ablation**, then train the simplified **WavLM + log-Mel + stronger raw-artifact V4** with generator-balanced sampling and held-out-generator checkpoint selection.

That is the experiment most likely to tell you whether the fundamental problem is the objective, the representation, or the data—and it gives V4 a much better chance of improving the thing you actually care about: **unseen VC/cloning generalization rather than spectacular training metrics**.

[1]: https://arxiv.org/abs/2506.05802?utm_source=chatgpt.com "TADA: Training-free Attribution and Out-of-Domain Detection of Audio Deepfakes"
[2]: https://www.isca-archive.org/interspeech_2025/xiao25d_interspeech.html?utm_source=chatgpt.com "ISCA Archive - Layer-Wise Decision Fusion for Fake Audio Detection Using XLS-R"
[3]: https://www.isca-archive.org/asvspoof_2024/stourbe24_asvspoof.html?utm_source=chatgpt.com "ISCA Archive - Exploring WavLM back-ends for speech spoofing and deepfake detection"
[4]: https://www.isca-archive.org/asvspoof_2024/falez24_asvspoof.html?utm_source=chatgpt.com "ISCA Archive - Whispeak speech deepfake detection systems for the ASVspoof5 Challenge"
[5]: https://www.isca-archive.org/interspeech_2023/li23h_interspeech.html?utm_source=chatgpt.com "ISCA Archive - Advanced RawNet2 with Attention-based Channel Masking for Synthetic Speech Detection"
[6]: https://www.isca-archive.org/interspeech_2025/mahapatra25_interspeech.html?utm_source=chatgpt.com "ISCA Archive - Can Emotion Fool Anti-spoofing?"
[7]: https://arxiv.org/abs/2505.06766?utm_source=chatgpt.com "Beyond Identity: A Generalizable Approach for Deepfake Audio Detection"
[8]: https://arxiv.org/abs/2410.07379?utm_source=chatgpt.com "Learn from Real: Reality Defender's Submission to ASVspoof5 Challenge"
[9]: https://arxiv.org/abs/2502.08857?utm_source=chatgpt.com "ASVspoof 5: Design, Collection and Validation of Resources for Spoofing, Deepfake, and Adversarial Attack Detection Using Crowdsourced Speech"
[10]: https://www.isca-archive.org/asvspoof_2024/kulkarni24_asvspoof.html?utm_source=chatgpt.com "ISCA Archive - Exploring generalization to unseen audio data for spoofing: insights from SSL models"
[11]: https://www.isca-archive.org/asvspoof_2024/combei24_asvspoof.html?utm_source=chatgpt.com "ISCA Archive - WavLM model ensemble for audio deepfake detection"
[12]: https://arxiv.org/abs/2501.05545?utm_source=chatgpt.com "Unmasking Deepfakes: Leveraging Augmentations and Features Variability for Deepfake Speech Detection"
[13]: https://arxiv.org/abs/2601.03944?utm_source=chatgpt.com "ASVspoof 5: Evaluation of Spoofing, Deepfake, and Adversarial Attack Detection Using Crowdsourced Speech"
