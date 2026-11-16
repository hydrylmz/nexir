# Audio Effects Processors

## Status

Compressor, true-peak limiter, stereo delay, noise reduction, and stereo reverb are implemented and registered. The cross-effect gate is verified.

## Sequence

### A. Noise Reduction

- Rebuild the WOLA estimator from the committed skeleton.
- Resolve the subwindow timing definition before implementation: 100 ms at 48 kHz and 256-frame hops is 18.75 hops, not 75.
- Keep FFT plans, scratch, overlap, history, and gain buffers allocated during preparation only.
- Verify exact 768-frame latency, reset, finite output, partition independence, stereo-linked gain, and attenuation behavior.
- Register `NoiseReduction` in `AudioEffectChain`.

### B. Stereo Reverb

- Implement fixed-capacity Freeverb-style comb and allpass state.
- Add damping, width, mix, reset, finite-output, tail, and partition tests.
- Register `Reverb` in `AudioEffectChain`.

### C. Cross-effect gate

- Prepare a representative chain containing all five production effects.
- Verify summed latency, bounded tail, disabled-slot latency, config updates, and zero processing allocations.

Status: complete.

## Files

- `src/audio/effects/noise_reduction.rs`
- `src/audio/effects/reverb.rs`
- `src/audio/effects/chain.rs`
- `src/audio/effects/mod.rs`

## Verification

```text
cargo test -p nexir --lib audio::effects::noise_reduction
cargo test -p nexir --lib audio::effects::reverb
cargo test -p nexir --lib audio::effects::chain
cargo test -p nexir --lib audio::effects
```
