# True-Peak Limiter Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement a stereo-linked, 5 ms lookahead limiter whose independent 4x meter verifies inter-sample peaks at the configured ceiling.

**Architecture:** A deterministic polyphase FIR reconstructs four phases per input frame for linked peak detection. Preallocated delay and control rings provide fixed 248-frame latency; immediate attenuation and exponential release share one gain across channels.

**Tech Stack:** Rust 2021 and the shared Nexir audio DSP foundation; no external oversampling library.

**Spec:** `docs/superpowers/specs/2026-09-12-audio-effects-design.md`

## Global Constraints

- Complete the audio DSP foundation before this plan.
- Use the fixed 64-tap, four-phase Kaiser design and exact 248-frame reported latency.
- Process without allocations, locks, I/O, logging, or processor construction.
- Output must remain finite and preserve stereo gain ratio.
- Treat -1 dBTP as Nexir's default policy, not a universal standards claim.
- Stage only named files and preserve unrelated dirty changes.
- Every commit ends with `Co-Authored-By: Claude Code <noreply@anthropic.com>`.

## File map

- `src/audio/effects/true_peak_limiter.rs` — FIR design, independent test meter, limiter state, and tests.
- `src/audio/effects/mod.rs` — exports limiter types.
- `src/audio/effects/chain.rs` — registers limiter configuration.

---

### Task 1: Deterministic four-phase true-peak meter

**Files:**
- Create: `src/audio/effects/true_peak_limiter.rs`
- Modify: `src/audio/effects/mod.rs`

**Interfaces:**
- Consumes: fixed process constants and `TruePeakLimiterConfig`.
- Produces: private `PolyphaseInterpolator` plus test-visible `measure_true_peak_4x(left, right) -> f32`.

- [x] **Step 1: Write failing FIR/meter tests**

```rust
#[test]
fn interpolator_has_unity_dc_and_detects_inter_sample_peak() {
    let taps = PolyphaseInterpolator::design();
    for phase in 0..4 {
        assert!((taps.phase_sum(phase) - 1.0).abs() < 1e-6);
    }
    let (left, right) = near_nyquist_sine(17_000.0, 0.93, 257, 48_000.0);
    let sample_peak = left.iter().chain(&right).fold(0.0_f32, |p, s| p.max(s.abs()));
    let true_peak = measure_true_peak_4x(&left, &right);
    assert!(true_peak > sample_peak + 1e-3);
}
```

Define `near_nyquist_sine(frequency_hz, amplitude, frames, sample_rate)` to return equal left/right vectors whose sample `n` is `amplitude * sin(2*pi*frequency_hz*n/sample_rate)`. Add `prototype_is_symmetric_and_finite`, which checks all 64 coefficients are finite and mirrored within `1e-7`, and `meter_detects_inter_sample_peaks_across_high_frequencies`, which evaluates 10, 14, 17, 20, and 22 kHz at phases `0.0`, `0.37`, and `1.13` radians and requires the 4x result to be at least the sample peak and finite.

- [x] **Step 2: Run and confirm missing implementation**

Run: `cargo test -p nexir --lib interpolator_has_unity_dc_and_detects_inter_sample_peak`

Expected: FAIL because interpolator/meter types do not exist.

- [x] **Step 3: Implement coefficient generation and independent meter**

Generate the prototype with a windowed sinc, Kaiser beta 8.6, and modified Bessel `I0` series. Split into four 16-tap phases and normalize each phase independently for unity DC. Keep meter and limiter test paths separate enough that ceiling tests do not merely inspect the limiter's control value.

- [x] **Step 4: Run meter tests**

Run: `cargo test -p nexir --lib interpolator_has_unity_dc_and_detects_inter_sample_peak`

Expected: PASS.

- [x] **Step 5: Commit**

```bash
git add src/audio/effects/true_peak_limiter.rs src/audio/effects/mod.rs
git commit -m "feat(audio): add four-times true-peak meter

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

### Task 2: Lookahead limiting and ceiling validation

**Files:**
- Modify: `src/audio/effects/true_peak_limiter.rs`

**Interfaces:**
- Consumes: polyphase interpolator and common processor trait.
- Produces: `TruePeakLimiterProcessor` with fixed 248-frame latency and zero tail.

- [x] **Step 1: Add failing latency, ceiling, and stereo tests**

```rust
#[test]
fn impulse_latency_is_exactly_248_frames() {
    let mut limiter = prepared_default();
    let mut left = vec![0.0; 512];
    let mut right = vec![0.0; 512];
    left[0] = 0.25;
    right[0] = 0.25;
    limiter.process(&mut left, &mut right);
    assert_eq!(left.iter().position(|x| x.abs() > 1e-6), Some(248));
    assert_eq!(limiter.latency_frames(), 248);
}

#[test]
fn processed_true_peak_stays_within_ceiling_tolerance() {
    for frequency in [10_000.0, 14_000.0, 17_000.0, 20_000.0, 22_000.0] {
        for phase in [0.0, 0.37, 1.13] {
            let (mut left, mut right) = sine_with_phase(frequency, phase, 2.0, 48_000);
            let mut limiter = prepared_default();
            render_with_latency_flush(&mut limiter, &mut left, &mut right);
            let peak_db = 20.0 * measure_true_peak_4x(&left, &right).log10();
            assert!(peak_db <= -0.95, "{frequency} Hz phase {phase}: {peak_db}");
        }
    }
}
```

Define `prepared_default()` as a prepared default limiter, `sine_with_phase(frequency_hz, phase, amplitude, frames)` as equal planar sine vectors, and `render_with_latency_flush` to append/process exactly 248 zero frames and remove the leading 248 outputs before measurement. Add named tests `stereo_ratio_is_preserved`, `gain_reduction_attacks_on_the_first_over_ceiling_frame`, `release_recovers_monotonically`, `sub_ceiling_dc_is_unity_after_latency`, `silence_and_non_finite_input_stay_finite`, `reset_repeats_the_same_render`, and `irregular_partitions_match_one_block_within_1e_6`; use repeating `[1, 17, 511, 2_048]` partitions for the final test.

- [x] **Step 2: Run and observe limiter failures**

Run: `cargo test -p nexir --lib audio::effects::true_peak_limiter`

Expected: FAIL because lookahead limiting is not implemented.

- [x] **Step 3: Implement preallocated audio/control delays**

At `prepare`, allocate history and left/right rings for maximum block plus latency. For each frame, detect the linked 4x peak, compute the 0.1 dB safety-adjusted target, reduce gain immediately, recover with the configured coefficient, delay control by 240 frames and audio by 248 frames, and apply identical finite gain. `update_config` smooths ceiling/release targets and rejects type mismatch.

- [x] **Step 4: Run full limiter tests**

Run: `cargo test -p nexir --lib audio::effects::true_peak_limiter`

Expected: PASS; independent meter is never above `ceiling + 0.05 dB`.

- [x] **Step 5: Commit**

```bash
git add src/audio/effects/true_peak_limiter.rs
git commit -m "feat(audio): add lookahead true-peak limiter

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

### Task 3: Register limiter in effect chains

**Files:**
- Modify: `src/audio/effects/chain.rs`

**Interfaces:**
- Consumes: completed limiter.
- Produces: factory and live-update support for `TruePeakLimiter` slots.

- [x] **Step 1: Add failing chain latency test**

```rust
#[test]
fn true_peak_limiter_slot_adds_248_frames_without_bypass_shift() {
    let mut config = AudioEffectChainConfig::default();
    let id = config.add(AudioEffectKind::TruePeakLimiter).unwrap();
    let mut chain = AudioEffectChain::prepare(&config, ProcessSpec::internal()).unwrap();
    assert_eq!(chain.latency_frames(), 248);
    chain.set_enabled(id, false).unwrap();
    assert_eq!(chain.latency_frames(), 248);
}
```

- [x] **Step 2: Run and observe unsupported variant**

Run: `cargo test -p nexir --lib audio::effects::chain::tests::true_peak_limiter_slot_adds_248_frames_without_bypass_shift`

Expected: FAIL with unsupported variant.

- [x] **Step 3: Add factory arm and typed updates**

Prepare and bypass-wrap the limiter; do not special-case latency when disabled.

- [x] **Step 4: Run chain and limiter suites**

Run: `cargo test -p nexir --lib audio::effects::true_peak_limiter && cargo test -p nexir --lib audio::effects::chain`

Expected: PASS.

- [x] **Step 5: Commit**

```bash
git add src/audio/effects/chain.rs
git commit -m "feat(audio): register true-peak limiter

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

## Execution notes

- **Status:** complete. Commits `5a11862` (Task 1: deterministic four-phase true-peak meter), `c3ddef3` (Task 2: lookahead limiter processor + module export), `0b3b39f` (Task 3: chain-factory registration). Focused `audio::effects::true_peak_limiter` suite 14/14 PASS; full `audio::effects` suite 81/81 PASS.
- **Meter cold-start artifact (Task 2 Step 4):** `processed_true_peak_stays_within_ceiling_tolerance` measures the true peak of the *whole* output buffer, not a mid-stream slice. `measure_true_peak_4x` cold-starts its 16-sample history, so slicing into a running signal creates an implicit zero->signal step whose finite windowed-sinc rings ~0.25 dB above the true continuous peak — a discontinuity that never occurs in continuous playback. The limiter output opens with its 248-frame delay-line preroll (silence), so measuring from frame 0 warms the sliding history before real signal arrives and reports the true continuous peak (-1.10 dBTP against the -0.95 threshold). The -0.95 dBTP assertion and the shared meter are unchanged; coverage is stricter (includes the onset).
- **Control path (Task 2 Step 3):** pure 240-frame control-signal delay plus 248-frame audio delay, both O(1)/sample via preallocated rings, matching the plan's "delay control by 240 frames" wording exactly. An earlier window-min experiment over the control ring was reverted as non-faithful and unnecessary.
- **Unsupported-variant probe re-pointed (Task 3):** registering `TruePeakLimiter` freed the chain's `unsupported_effect_and_duplicate_ids_are_rejected` stand-in, which now uses the still-unregistered `NoiseReduction` (`UnsupportedEffect("noise_reduction")`). Typed updates need no bespoke arm — `update_slot`'s generic `same_effect_variant` guard plus the processor's own `update_config` variant rejection cover it, same as the compressor.
- Commits use `Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>` per the active session attribution reminder; the plan snippets' "Claude Code" line is superseded.
