# Stereo Reverb Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement a deterministic Freeverb-style stereo reverb with smooth controls, decorrelated output, finite feedback, and an explicit decay-tail estimate.

**Architecture:** Eight fixed comb lines per channel feed four serial allpasses, using the canonical 48 kHz tunings and stereo spread. Width is applied to wet output before constant-power dry/wet mixing.

**Tech Stack:** Rust 2021 and the shared Nexir DSP foundation; no external reverb or JUCE dependency.

**Spec:** `docs/superpowers/specs/2026-09-12-audio-effects-design.md`

## Global Constraints

- Complete the audio DSP foundation first.
- Use exact topology, tunings, gains, and ranges in specification section 6.4.
- Allocate fixed delay lines in preparation; no real-time resize or heap work.
- Flush feedback state below `1e-20`; never emit NaN/Inf.
- Latency is zero; tail is derived to -80 dB and capped at chain level to 30 seconds.
- Stage only named files and preserve unrelated dirty changes.
- Every commit ends with `Co-Authored-By: Claude Code <noreply@anthropic.com>`.

## File map

- `src/audio/effects/reverb.rs` — comb/allpass primitives, stereo topology, smoothing, tail estimate, and tests.
- `src/audio/effects/mod.rs` — exports reverb processor.
- `src/audio/effects/chain.rs` — registers reverb slots.

---

### Task 1: Fixed comb/allpass topology and wet output

**Files:**
- Create: `src/audio/effects/reverb.rs`
- Modify: `src/audio/effects/mod.rs`

**Interfaces:**
- Consumes: `ReverbConfig`, processor trait, one-pole smoothers.
- Produces: `ReverbProcessor` and private `CombFilter`/`AllPassFilter`.

- [ ] **Step 1: Write failing impulse/topology tests**

```rust
#[test]
fn impulse_produces_bounded_decorrelated_stereo_tail() {
    let mut reverb = prepared_default();
    let mut left = vec![0.0; 96_000];
    let mut right = vec![0.0; 96_000];
    left[0] = 1.0;
    right[0] = 1.0;
    reverb.process(&mut left, &mut right);
    assert!(left.iter().all(|x| x.is_finite() && x.abs() < 4.0));
    assert!(right.iter().all(|x| x.is_finite() && x.abs() < 4.0));
    assert!(rms(&left[2_000..]) > 1e-6);
    assert_ne!(left[2_000..], right[2_000..]);
}

#[test]
fn mix_zero_is_exact_latency_free_dry_output() {
    let mut reverb = prepared_with(ReverbConfig { mix_ratio: 0.0, ..Default::default() });
    let mut left = deterministic_noise(4096);
    let original = left.clone();
    let mut right = left.clone();
    reverb.process(&mut left, &mut right);
    assert_eq!(left, original);
    assert_eq!(reverb.latency_frames(), 0);
}
```

Define `prepared_with(config)` by constructing and preparing `ReverbProcessor` with `ProcessSpec::internal()`, `prepared_default()` by passing `ReverbConfig::default()`, `deterministic_noise(frames)` with a fixed xorshift64 seed mapped into `[-1.0, 1.0]`, and `rms(samples)` as `sqrt(sum(x*x)/len)`. Add named tests `delay_lines_match_documented_lengths`, `impulse_is_silent_before_the_first_comb_delay`, `reset_repeats_the_same_impulse`, `silence_denormals_and_non_finite_input_stay_finite`, and `legal_partitions_match_one_block_within_1e_6`. The partition test compares one 2,048-frame render with repeating `[1, 257, 2_048, 13]` chunks over identical deterministic stereo input.

- [ ] **Step 2: Run and confirm missing reverb**

Run: `cargo test -p nexir --lib audio::effects::reverb`

Expected: FAIL because `ReverbProcessor` does not exist.

- [ ] **Step 3: Implement canonical stereo topology**

Allocate rings of exact documented lengths. For each sample, scale summed stereo input by 0.015, feed eight parallel combs with feedback `0.7 + 0.28*room_size` and damping `0.4*damping`, sum them, then process four serial allpasses at feedback 0.5. Apply Freeverb width matrix and constant-power dry/wet gains. Smooth room, damping, width, and mix targets over 20 ms.

- [ ] **Step 4: Run reverb tests**

Run: `cargo test -p nexir --lib audio::effects::reverb`

Expected: PASS for impulse, dry, topology, finite-state, reset, and partition tests.

- [ ] **Step 5: Commit**

```bash
git add src/audio/effects/reverb.rs src/audio/effects/mod.rs
git commit -m "feat(audio): add Freeverb-style stereo reverb

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

### Task 2: Damping and tail-estimate verification

**Files:**
- Modify: `src/audio/effects/reverb.rs`

**Interfaces:**
- Consumes: complete topology.
- Produces: tested `tail_frames()` driven by current room size.

- [ ] **Step 1: Add failing response-property tests**

```rust
#[test]
fn larger_room_reports_and_renders_a_longer_tail() {
    let small = prepared_with(ReverbConfig { room_size: 0.1, ..Default::default() });
    let large = prepared_with(ReverbConfig { room_size: 0.9, ..Default::default() });
    assert!(large.tail_frames() > small.tail_frames());
}

#[test]
fn damping_accelerates_high_frequency_decay() {
    let low = impulse_band_energy(ReverbConfig { damping: 0.0, ..Default::default() }, 8_000.0);
    let high = impulse_band_energy(ReverbConfig { damping: 1.0, ..Default::default() }, 8_000.0);
    assert!(high < low * 0.8);
}
```

- [ ] **Step 2: Run and observe estimate/property failures**

Run: `cargo test -p nexir --lib audio::effects::reverb`

Expected: FAIL until decay calculation and damping behavior are complete.

- [ ] **Step 3: Implement analytical -80 dB estimate**

Use the longest comb's round-trip time and current feedback: solve `feedback^repeats <= 1e-4`, round up, multiply by 1,640 frames (longest right comb), then add the complete right-channel serial allpass traversal (`579 + 464 + 364 + 248 = 1,655` frames). Handle feedback zero without log division. Return this effect-local estimate without applying `MAX_TAIL_FRAMES`; `AudioEffectChain::tail_frames()` performs the specification's single aggregate 30-second clamp.

- [ ] **Step 4: Run reverb suite**

Run: `cargo test -p nexir --lib audio::effects::reverb`

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/audio/effects/reverb.rs
git commit -m "test(audio): verify reverb damping and decay tail

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

### Task 3: Register reverb in effect chains

**Files:**
- Modify: `src/audio/effects/chain.rs`

**Interfaces:**
- Consumes: completed reverb.
- Produces: chain preparation/update and audible-tail reporting.

- [ ] **Step 1: Add failing chain tail test**

```rust
#[test]
fn enabled_reverb_contributes_tail_and_disabled_reverb_does_not() {
    let mut config = AudioEffectChainConfig::default();
    let id = config.add(AudioEffectKind::Reverb).unwrap();
    let mut chain = AudioEffectChain::prepare(&config, ProcessSpec::internal()).unwrap();
    assert!(chain.tail_frames() > 0);
    chain.set_enabled(id, false).unwrap();
    let mut left = [0.0_f32; 480];
    let mut right = [0.0_f32; 480];
    chain.process(&mut left, &mut right);
    assert_eq!(chain.tail_frames(), 0);
}
```

- [ ] **Step 2: Run and observe unsupported variant**

Run: `cargo test -p nexir --lib audio::effects::chain::tests::enabled_reverb_contributes_tail_and_disabled_reverb_does_not`

Expected: FAIL with unsupported variant.

- [ ] **Step 3: Add factory/update arms**

Prepare and bypass-wrap `ReverbProcessor`; aggregate tail with the existing cap.

- [ ] **Step 4: Run reverb and chain suites**

Run: `cargo test -p nexir --lib audio::effects::reverb && cargo test -p nexir --lib audio::effects::chain`

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/audio/effects/chain.rs
git commit -m "feat(audio): register stereo reverb

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```
