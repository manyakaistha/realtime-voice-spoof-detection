# Pipeline Domain Reference Index

This directory documents the audio standardization contracts, multi-stream front-end feature extractors, stochastic augmentations, and balanced sampling algorithms.

## Navigation & Document Routing

| Document | Key Topics Covered | Target Readers / Usage |
|---|---|---|
| [audio_contract.md](file://<REPO_ROOT>/references/pipeline/audio_contract.md) | 16 kHz audio specification, 4.0s (64,000 samples) window, loop tiling with 10 ms linear crossfade (no zero-padding), RMS silence gating (< 0.002). | Anyone implementing audio ingestion, transforms, or live stream handlers. |
| [frontends_and_features.md](file://<REPO_ROOT>/references/pipeline/frontends_and_features.md) | LogMelFrontEnd (80 bins, forced FP32 AMP fix), WavLMFrontEnd (WavLM-base-plus, LoRA r=8 on layers 6-11, 13-layer weighted sum), RawWaveformEncoder (SincNet stem + 3 strided conv blocks). | Model developers and engineers tuning front-end representations. |
| [augmentations_and_codecs.md](file://<REPO_ROOT>/references/pipeline/augmentations_and_codecs.md) | Bridging train-eval codec mismatch (C01–C11), FFmpeg dynamic probing, real MP3/OGG roundtrip, μ-law telephony companding, band-limiting, SpecAugment. | Engineers working on model robustness, training stability, and telephony domain adaptation. |
| [balanced_sampling.md](file://<REPO_ROOT>/references/pipeline/balanced_sampling.md) | `build_sampler` algorithm, 50% real / 50% spoof allocation, uniform distribution across 8 training generators (6.25% each), interaction with GRL. | Developers auditing class balance or modifying batch schedules. |

## Quick Rule Summary
1. **Never zero-pad short audio**: Use `_tile_to_length()` with a 10 ms crossfaded seam to eliminate digital silence shortcuts.
2. **Always force float32 on LogMel**: Prevent $-\infty$ underflows under mixed precision autocast.
3. **Keep 200 frames aligned**: All three front-ends must project to exactly $T = 200$ temporal frames ($20\text{ ms}$ hop).
4. **Silence gate streaming audio**: Buffers with $\text{RMS} < 0.002$ must return `"state": "insufficient"` without calling the model.
