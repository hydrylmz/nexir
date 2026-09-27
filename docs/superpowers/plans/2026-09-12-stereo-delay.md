# Stereo Delay Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement stable stereo delay/echo with fractional reads, filtered feedback, ping-pong routing, click-free time changes, and a bounded tail estimate.

**Architecture:** Fixed-capacity left/right rings support four-point Hermite interpolation. Dual active/inactive taps crossfade delay-time edits, while a separately smoothed routing matrix transitions between normal and ping-pong feedback.

**Tech Stack:** Rust 2021 and the shared Nexir audio DSP foundation.

**Spec:** `docs/superpowers/specs/2026-09-12-audio-effects-design.md`

## Global Constraints

- Complete the audio DSP foundation first.
- Allocate for 2,000 ms at 48 kHz plus four guards in preparation.
- Use four-point Hermite reads, 2,400-frame time crossfades, and 960-frame routing transitions.
- Clamp feedback to `[0, 0.9]` before processing.
- Process without allocation, resizing, locks, I/O, logging, or construction.
- Stage only named files and preserve unrelated dirty changes.
- Every commit ends with `Co-Authored-By: Claude Code <noreply@anthropic.com>`.

## File map

- `src/audio/effects/delay.rs` — ring/interpolation, feedback filters, tap/routing transitions, tail estimate, and tests.
- `src/audio/effects/mod.rs` — exports delay processor.
- `src/audio/effects/chain.rs` — registers delay slots.

---

### Task 1: Fractional stereo ring and static delay

**Files:**
- Create: `src/audio/effects/delay.rs`
- Modify: `src/audio/effects/mod.rs`

**Interfaces:**
- Consumes: `DelayConfig`, processor contract, constant-power mixing.
- Produces: private `FractionalDelayLine` and `DelayProcessor` for static delay values.

- [ ] **Step 1: Write failing integer/fractional timing tests**

```rust
#[test]
fn integer_and_half_sample_impulses_are_positioned_correctly() {
    let mut line = FractionalDelayLine::new(96_004);
    line.push(1.0);
    for _ in 0..20 { line.push(0.0); }
    assert!((line.read(10.0) - 1.0).abs() < 1e-6);
    let half = line.read(10.5);
    assert!(half > 0.4 && half < 0.7);
}

#[test]
fn default_left_and_right_echoes_use_distinct_times() {
    let (left, right) = render_impulse(DelayConfig::default(), 20_000);
    assert_eq!(first_wet_peak(&left), 12_000);
    assert_eq!(first_wet_peak(&right), 18_000);
}
```

Define `render_impulse(config, frames)` to prepare `DelayProcessor`, process a unit stereo impulse followed by zeros, and return both channels; define `render_left_impulse` similarly with only the left impulse; define `first_wet_peak(samples)` to search from index 1 for the first magnitude above `1e-6`. Add named tests `mix_zero_is_exact_dry`, `zero_feedback_produces_one_echo`, `reset_repeats_the_same_impulse`, `silence_denormals_and_non_finite_input_stay_finite`, `maximum_delay_uses_frame_96000`, and `legal_partitions_match_one_block_within_1e_6`. The partition test compares one-block processing against repeating `[1, 17, 511, 2_048]` chunks over identical input.

- [ ] **Step 2: Run and confirm missing delay**

Run: `cargo test -p nexir --lib audio::effects::delay`

Expected: FAIL because delay types do not exist.

- [ ] **Step 3: Implement fixed-capacity rings and Hermite reads**

Allocate `2_000 * 48 + 4` samples per channel. Wrap indices without modulo in the inner interpolation helper. Calculate cubic Hermite output from four neighboring samples. Process normal-mode static delay with constant-power dry/wet gains; latency returns zero.

- [ ] **Step 4: Run static delay tests**

Run: `cargo test -p nexir --lib audio::effects::delay`

Expected: static/interpolation/reset/partition tests PASS.

- [ ] **Step 5: Commit**

```bash
git add src/audio/effects/delay.rs src/audio/effects/mod.rs
git commit -m "feat(audio): add fractional stereo delay lines

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

### Task 2: Feedback damping and ping-pong transitions

**Files:**
- Modify: `src/audio/effects/delay.rs`

**Interfaces:**
- Consumes: static delay core and common smoother.
- Produces: stable filtered feedback, normal/ping-pong routing, and tail estimate.

- [ ] **Step 1: Add failing feedback/routing tests**

```rust
#[test]
fn feedback_echoes_follow_configured_decay_without_instability() {
    let config = DelayConfig { feedback: 0.9, mix_ratio: 1.0, ..Default::default() };
    let (left, _) = render_impulse(config, 12_000 * 8 + 1);
    for repeat in 1..7 {
        let expected = 0.9_f32.powi(repeat - 1);
        assert!((left[12_000 * repeat] - expected).abs() < 0.03);
    }
    assert!(left.iter().all(|x| x.is_finite() && x.abs() <= 1.01));
}

#[test]
fn ping_pong_echoes_alternate_channels() {
    let config = DelayConfig { ping_pong: true, left_delay_ms: 100.0, right_delay_ms: 100.0,
        feedback: 0.5, mix_ratio: 1.0, ..Default::default() };
    let (left, right) = render_left_impulse(config, 20_000);
    assert!(left[4_800].abs() > 0.9);
    assert!(right[9_600].abs() > 0.45);
    assert!(left[14_400].abs() > 0.2);
}
```

Define `one_pole_response(cutoff_hz, frequency_hz)` from the documented coefficient and add `feedback_low_pass_attenuates_12khz_relative_to_1khz`; add `routing_transition_finishes_after_exactly_960_frames` using the same 959+1 pattern as the time-transition test; add `feedback_zero_reports_one_longer_delay`, `feedback_point_nine_matches_minus_80db_repeat_formula`, and `chain_caps_multiple_long_tails_at_1440000_frames`. The last test belongs in `chain.rs` Task 4 so the delay processor itself remains effect-local.

- [ ] **Step 2: Run and observe failing feedback tests**

Run: `cargo test -p nexir --lib audio::effects::delay`

Expected: FAIL in feedback/routing/tail cases.

- [ ] **Step 3: Implement filtered feedback and smoothed routing**

Apply `a = exp(-2*pi*cutoff/48_000)` in each feedback path. Blend identity and cross-feed routing matrices with the 20 ms equal-power transition while keeping both paths warm. For feedback zero, report one longer-delay period. Otherwise calculate repeats with `ceil(log(1e-4)/log(feedback))` and multiply by the longer delay. Return that effect-local estimate without applying `MAX_TAIL_FRAMES`; `AudioEffectChain::tail_frames()` performs the specification's aggregate 30-second clamp.

- [ ] **Step 4: Run feedback tests**

Run: `cargo test -p nexir --lib audio::effects::delay`

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/audio/effects/delay.rs
git commit -m "feat(audio): add filtered ping-pong feedback

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

### Task 3: Click-free delay-time updates and coalescing

**Files:**
- Modify: `src/audio/effects/delay.rs`

**Interfaces:**
- Consumes: complete delay processor.
- Produces: 50 ms dual-tap transitions and latest-target coalescing in `update_config`.

- [ ] **Step 1: Add failing transition/coalescing tests**

```rust
#[test]
fn delay_time_change_crossfades_for_exactly_2400_frames() {
    let mut delay = prepared_default();
    feed_sine(&mut delay, 4096);
    delay.update_config(&AudioEffectConfig::Delay(DelayConfig {
        left_delay_ms: 500.0, right_delay_ms: 500.0, ..Default::default()
    })).unwrap();
    assert!(delay.time_transition_active());
    process_silence(&mut delay, 2_399);
    assert!(delay.time_transition_active());
    process_silence(&mut delay, 1);
    assert!(!delay.time_transition_active());
}

#[test]
fn rapid_updates_keep_only_latest_pending_time() {
    let mut delay = prepared_default();
    set_time(&mut delay, 300.0);
    set_time(&mut delay, 400.0);
    set_time(&mut delay, 700.0);
    process_silence(&mut delay, 2_400);
    assert_eq!(delay.pending_time_ms(), Some((700.0, 700.0)));
}
```

Define `prepared_default()` as a prepared default `DelayProcessor`, `feed_sine(processor, frames)` as a 440 Hz stereo render in legal chunks, `process_silence(processor, frames)` as repeated zero blocks no larger than 2,048, and `set_time(processor, milliseconds)` as a typed Delay config update setting both channels. Add `time_crossfade_reduces_adjacent_sample_jump_by_12db`, rendering the same sine once with the 2,400-frame crossfade and once through a test-only immediate-tap switch, then requiring `20*log10(crossfade_max_jump/immediate_max_jump) <= -12.0`.

- [ ] **Step 2: Run and observe transition failures**

Run: `cargo test -p nexir --lib audio::effects::delay`

Expected: FAIL until dual taps and pending update are implemented.

- [ ] **Step 3: Implement active/inactive taps**

Store two tap times per channel plus active index, transition counter, and one pending `(left,right)` target. During transition read both taps and equal-power crossfade. On completion, swap active tap and start the latest pending target on the next sample. Do not resize rings or discard feedback state.

- [ ] **Step 4: Run full delay suite**

Run: `cargo test -p nexir --lib audio::effects::delay`

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/audio/effects/delay.rs
git commit -m "feat(audio): smooth delay-time automation

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

### Task 4: Register delay in effect chains

**Files:**
- Modify: `src/audio/effects/chain.rs`

**Interfaces:**
- Consumes: completed delay.
- Produces: factory/update/tail support for delay slots.

- [ ] **Step 1: Add failing chain test**

```rust
#[test]
fn enabled_delay_contributes_tail_and_updates_without_reprepare() {
    let mut config = AudioEffectChainConfig::default();
    let id = config.add(AudioEffectKind::Delay).unwrap();
    let mut chain = AudioEffectChain::prepare(&config, ProcessSpec::internal()).unwrap();
    let before = chain.tail_frames();
    let mut next = DelayConfig::default();
    next.feedback = 0.8;
    chain.update_slot(id, &AudioEffectConfig::Delay(next)).unwrap();
    assert!(chain.tail_frames() > before);
}
```

- [ ] **Step 2: Run and observe unsupported variant**

Run: `cargo test -p nexir --lib audio::effects::chain::tests::enabled_delay_contributes_tail_and_updates_without_reprepare`

Expected: FAIL with unsupported variant.

- [ ] **Step 3: Add factory and typed updates**

Prepare and bypass-wrap delay; include its audible tail in chain calculation.

- [ ] **Step 4: Run delay and chain suites**

Run: `cargo test -p nexir --lib audio::effects::delay && cargo test -p nexir --lib audio::effects::chain`

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/audio/effects/chain.rs
git commit -m "feat(audio): register stereo delay

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```
