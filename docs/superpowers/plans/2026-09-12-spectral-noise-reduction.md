# Spectral Noise Reduction Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add stereo-linked STFT noise reduction with deterministic subwindow-minimum noise estimation, smooth spectral gain, accurate dry reconstruction, and bounded real-time memory.

**Architecture:** A fixed 1,024-point/256-hop square-root-Hann WOLA pipeline shares gain estimates between channels while preserving their phases. FFT plans, scratch, overlap, histories, and all bin vectors are allocated in preparation.

**Tech Stack:** Rust 2021, shared Nexir DSP foundation, exact `rustfft = "=6.4.1"`.

**Spec:** `docs/superpowers/specs/2026-09-12-audio-effects-design.md`

## Global Constraints

- Complete the audio DSP foundation first.
- Pin exactly `rustfft = "=6.4.1"`; stage both manifest and generated lockfile.
- Use FFT 1,024, hop 256, square-root Hann, and reported latency 768 frames.
- Never plan FFTs, grow vectors, allocate, lock, log, or perform I/O inside processing.
- Apply one spectral gain to both channels and leave their phase values independent.
- Stage only named files; preserve unrelated dirty changes.
- Every commit ends with `Co-Authored-By: Claude Code <noreply@anthropic.com>`.

## File map

- `Cargo.toml` / `Cargo.lock` — exact FFT dependency.
- `src/audio/effects/noise_reduction.rs` — WOLA, estimator, spectral gate, runtime state, and tests.
- `src/audio/effects/mod.rs` — exports the processor.
- `src/audio/effects/chain.rs` — registers configuration.

---

### Task 1: Dependency and square-root-Hann WOLA core

**Files:**
- Modify: `Cargo.toml:16-35`
- Modify: `Cargo.lock`
- Create: `src/audio/effects/noise_reduction.rs`
- Modify: `src/audio/effects/mod.rs`

**Interfaces:**
- Consumes: `rustfft::Fft`, `Complex32`, common processor format.
- Produces: private `WolaStereo` with `prepare`, `push_sample`, `pop_sample`, and `reset`.

- [ ] **Step 1: Add exact dependency and failing reconstruction tests**

Add `rustfft = "=6.4.1"` to `[dependencies]` using Cargo so `Cargo.lock` is updated. Add:

```rust
#[test]
fn zero_reduction_reconstructs_after_exact_latency() {
    let mut reducer = prepared_with(NoiseReductionConfig {
        maximum_reduction_db: 0.0,
        mix_ratio: 1.0,
        ..Default::default()
    });
    let input = deterministic_noise(48_000);
    let (left, _) = render_and_flush(&mut reducer, &input, &input);
    assert_eq!(reducer.latency_frames(), 768);
    for i in 768..input.len() {
        assert!((left[i] - input[i - 768]).abs() < 1e-4, "sample {i}");
    }
}
```

Define `prepared_with(config)` by constructing `NoiseReductionProcessor`, preparing it with `ProcessSpec::internal()`, and returning it. Define `deterministic_noise(frames)` with a fixed xorshift64 seed and map its high 24 bits into `[-1.0, 1.0]`. Define `render_and_flush(processor, left, right)` to process copied planar input in 2,048-frame chunks, append `latency_frames() + tail_frames()` zero frames in legal chunks, and return both complete output channels. Add named tests `silence_stays_finite_and_silent`, `impulse_peak_is_at_frame_768`, `reset_repeats_the_same_render`, and `block_lengths_1_256_1024_2048_are_accepted`; each block test uses equal channel lengths and verifies finite output.

- [ ] **Step 2: Run and confirm WOLA is missing**

Run: `cargo test -p nexir --lib audio::effects::noise_reduction::tests::zero_reduction_reconstructs_after_exact_latency`

Expected: FAIL because the module/processor is absent.

- [ ] **Step 3: Implement fixed WOLA storage**

During preparation, create forward/inverse plans and allocate input rings, analysis/synthesis windows, two channel spectra, FFT scratch sized by `get_inplace_scratch_len`, output overlap-add rings, normalization storage, and one-hop output queues. Invoke only `process_with_scratch`; divide inverse output by 1,024. Accumulate and drain one sample at a time so arbitrary external partitions produce identical frame boundaries.

- [ ] **Step 4: Run reconstruction tests**

Run: `cargo test -p nexir --lib audio::effects::noise_reduction`

Expected: reconstruction, latency, silence, reset, and block tests PASS while estimator tests are not yet present.

- [ ] **Step 5: Commit**

```bash
git add Cargo.toml Cargo.lock src/audio/effects/noise_reduction.rs src/audio/effects/mod.rs
git commit -m "feat(audio): add fixed-latency WOLA processor

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

### Task 2: Subwindow-minimum estimator and smooth spectral gate

**Files:**
- Modify: `src/audio/effects/noise_reduction.rs`

**Interfaces:**
- Consumes: WOLA frames and `NoiseReductionConfig`.
- Produces: linked estimator, temporal/frequency gain smoothing, and complete `NoiseReductionProcessor`.

- [ ] **Step 1: Add failing estimator and attenuation tests**

```rust
#[test]
fn stationary_noise_is_reduced_after_estimator_history_fills() {
    let noise = deterministic_noise(3 * 48_000).into_iter().map(|x| x * 0.05).collect::<Vec<_>>();
    let mut reducer = prepared_default();
    let (left, _) = render_and_flush(&mut reducer, &noise, &noise);
    let input_rms = rms(&noise[96_000..]);
    let output_rms = rms(&left[96_000 + 768..]);
    assert!(20.0 * (output_rms / input_rms).log10() < -10.0);
}

#[test]
fn tone_twelve_db_above_estimate_is_retained() {
    let input = noise_plus_tone(440.0, 12.0, 3 * 48_000);
    let mut reducer = prepared_default();
    let (left, _) = render_and_flush(&mut reducer, &input, &input);
    assert!(tone_bin_loss_db(&input, &left, 440.0, 48_000.0) > -1.5);
}
```

Define `prepared_default()` as `prepared_with(NoiseReductionConfig::default())`; define `rms(samples)` as `sqrt(sum(x*x)/len)`; define `noise_plus_tone(frequency_hz, tone_above_noise_db, frames)` by adding a sine with RMS `10^(tone_above_noise_db/20)` times the deterministic-noise RMS; and define `tone_bin_loss_db(input, output, frequency_hz, sample_rate)` from equal-length sine/cosine correlations after removing the 768-frame latency. Add named tests `rotates_exactly_fifteen_100ms_subwindows`, `startup_uses_current_and_completed_minima`, `gain_never_exceeds_configured_maximum_reduction`, `six_db_knee_is_continuous`, `both_channels_receive_identical_gain`, `frequency_radius_zero_and_four_stay_in_bounds`, `zero_input_remains_finite`, `legal_partitions_match_within_1e_5`, and `reset_repeats_the_same_render`. The rotation test advances exactly 75 STFT hops per subwindow at 48 kHz and asserts history count saturates at fifteen.

- [ ] **Step 2: Run and observe missing estimator behavior**

Run: `cargo test -p nexir --lib audio::effects::noise_reduction`

Expected: FAIL in attenuation/history/tone tests.

- [ ] **Step 3: Implement estimator and gain stages with preallocated arrays**

For each bin, update linked power, 50 ms smoothing, current subwindow minimum, and fifteen-slot history. Compute the 1.5 bias times available-history minimum; derive SNR; map the 6 dB knee with cubic smoothstep; smooth gain using configured attack/release; run a symmetric moving average over a fixed temporary gain buffer; apply identical gain to channel magnitudes. Smooth mix with constant-power coefficients. `update_config` changes finite targets without reallocating or resetting estimator history.

- [ ] **Step 4: Run full noise-reduction tests**

Run: `cargo test -p nexir --lib audio::effects::noise_reduction`

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/audio/effects/noise_reduction.rs
git commit -m "feat(audio): add subwindow-minimum spectral denoiser

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

### Task 3: Register noise reduction and preserve bypass latency

**Files:**
- Modify: `src/audio/effects/chain.rs`

**Interfaces:**
- Consumes: completed noise-reduction processor.
- Produces: chain factory/update support with invariant 768-frame slot latency.

- [ ] **Step 1: Add failing chain test**

```rust
#[test]
fn disabled_noise_reduction_preserves_768_frame_latency_without_tail() {
    let mut config = AudioEffectChainConfig::default();
    let id = config.add(AudioEffectKind::NoiseReduction).unwrap();
    let mut chain = AudioEffectChain::prepare(&config, ProcessSpec::internal()).unwrap();
    chain.set_enabled(id, false).unwrap();
    assert_eq!(chain.latency_frames(), 768);
    assert_eq!(chain.tail_frames(), 0);
}
```

- [ ] **Step 2: Run and observe unsupported variant**

Run: `cargo test -p nexir --lib audio::effects::chain::tests::disabled_noise_reduction_preserves_768_frame_latency_without_tail`

Expected: FAIL with unsupported variant.

- [ ] **Step 3: Add factory and update arms**

Prepare/bypass-wrap the reducer, preserve latency in bypass, and reject wrong config types.

- [ ] **Step 4: Run reducer and chain suites**

Run: `cargo test -p nexir --lib audio::effects::noise_reduction && cargo test -p nexir --lib audio::effects::chain`

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/audio/effects/chain.rs
git commit -m "feat(audio): register spectral noise reduction

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```
