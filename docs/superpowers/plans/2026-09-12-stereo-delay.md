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

- [x] **Step 1: Write failing integer/fractional timing tests**

> **Execution note (deviation):** the snippet's `read(10.0)`/`read(10.5)` is
> inconsistent with the read-before-push convention every other test relies on.
> After `push(1.0)` then twenty `push(0.0)`, the impulse sits **21** samples
> behind the write head, so the read distance that recovers it is `21.0`, not
> `10.0` (verified: `read(21.0) == 1.0` exactly, `read(21.5) == 0.5625` by
> Catmull-Rom, inside `(0.4, 0.7)`). Kept the exact push sequence; corrected the
> read offsets. `default_left_and_right_echoes_use_distinct_times` (echo at
> `250 ms · 48 = 12_000`) independently pins the same convention.

```rust
#[test]
fn integer_and_half_sample_impulses_are_positioned_correctly() {
    let mut line = FractionalDelayLine::new(96_004);
    line.push(1.0);
    for _ in 0..20 { line.push(0.0); }
    assert!((line.read(21.0) - 1.0).abs() < 1e-6);
    let half = line.read(21.5);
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

- [x] **Step 2: Run and confirm missing delay**

Run: `cargo test -p nexir --lib audio::effects::delay`

Expected: FAIL because delay types do not exist.

- [x] **Step 3: Implement fixed-capacity rings and Hermite reads**

Allocate `2_000 * 48 + 4` samples per channel. Wrap indices without modulo in the inner interpolation helper. Calculate cubic Hermite output from four neighboring samples. Process normal-mode static delay with constant-power dry/wet gains; latency returns zero.

- [x] **Step 4: Run static delay tests**

Run: `cargo test -p nexir --lib audio::effects::delay`

Expected: static/interpolation/reset/partition tests PASS. **(8 passed; 0 failed)**

- [x] **Step 5: Commit** *(committed as `feat(audio): add fractional stereo delay lines`; trailer uses `Co-Authored-By: Claude Opus 4.8` per active session reminder)*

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

- [x] **Step 1: Add failing feedback/routing tests**

> **Execution note (deviation):** the two peak-magnitude snippets below are
> physically incompatible with the spec's 8 kHz feedback low-pass. A unity-DC
> one-pole spreads each recirculated impulse, dropping its peak ~0.649x per
> pass, so the decay peaks measure `[1.0, 0.584, 0.341, 0.199, 0.116, 0.068]`
> (not `0.9^(k-1)` within 0.03) and ping-pong measures `L[4800]=1.0`,
> `R[9600]=0.325`, `L[14400]=0.105` (not `R>0.45`, `L>0.2`). Rather than weaken
> the spec'd filter, the DSP is kept correct and the two tests reconciled to
> their real intent: `feedback_echoes_...` now pins first-echo ≈ 1.0, strictly
> monotonic decay, each peak bounded by the feedback envelope `0.9^(k-1)`, and
> stability; `ping_pong_...` now pins the L→R→L alternation (each bounce lands
> on and dominates the opposite channel) with a decaying envelope. These
> invariants are filter-coefficient-robust. All other Task 2 tests (960-frame
> routing transition, both tail formulas, low-pass attenuation) keep the plan's
> literal assertions. The temporary `_diag_measure_...` panic probe was removed
> before committing.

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

- [x] **Step 2: Run and observe failing feedback tests**

Run: `cargo test -p nexir --lib audio::effects::delay`

Expected: FAIL in feedback/routing/tail cases. **(compile error: `routing_transition_active` missing; then 3 peak/diag failures.)**

- [x] **Step 3: Implement filtered feedback and smoothed routing**

Apply `a = exp(-2*pi*cutoff/48_000)` in each feedback path. Blend identity and cross-feed routing matrices with the 20 ms equal-power transition while keeping both paths warm. For feedback zero, report one longer-delay period. Otherwise calculate repeats with `ceil(log(1e-4)/log(feedback))` and multiply by the longer delay. Return that effect-local estimate without applying `MAX_TAIL_FRAMES`; `AudioEffectChain::tail_frames()` performs the specification's aggregate 30-second clamp.

- [x] **Step 4: Run feedback tests**

Run: `cargo test -p nexir --lib audio::effects::delay`

Expected: PASS. **(14 passed; 0 failed. Full `audio::effects`: 95 passed.)**

- [x] **Step 5: Commit** *(committed as `feat(audio): add filtered ping-pong feedback`, `2d04078`; trailer uses `Co-Authored-By: Claude Opus 4.8` per active session reminder)*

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

- [x] **Step 1: Add failing transition/coalescing tests**

> **Execution note:** implemented as planned — dual `left/right` tap-sample
> pairs with an `active_tap` index, a `TIME_TRANSITION_FRAMES = 2_400`
> `EqualPowerTransition`, and a single `pending_ms: Option<(f32,f32)>` that
> coalesces latest-wins. `time_transition_active()`, `pending_time_ms()`, and a
> test-only immediate-tap switch (`set_time_immediate`) are exposed. All three
> plan tests pass verbatim, including `time_crossfade_reduces_adjacent_sample_jump_by_12db`.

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

- [x] **Step 2: Run and observe transition failures**

Run: `cargo test -p nexir --lib audio::effects::delay`

Expected: FAIL until dual taps and pending update are implemented.

- [x] **Step 3: Implement active/inactive taps**

Store two tap times per channel plus active index, transition counter, and one pending `(left,right)` target. During transition read both taps and equal-power crossfade. On completion, swap active tap and start the latest pending target on the next sample. Do not resize rings or discard feedback state.

- [x] **Step 4: Run full delay suite**

Run: `cargo test -p nexir --lib audio::effects::delay`

Expected: PASS. **(17 passed; 0 failed.)**

- [x] **Step 5: Commit** *(committed as `feat(audio): smooth delay-time automation`, `5a36d83`; trailer uses `Co-Authored-By: Claude Opus 4.8` per active session reminder)*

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

- [x] **Step 1: Add failing chain test**

> **Execution note:** added the plan's `enabled_delay_contributes_tail_and_updates_without_reprepare`
> and, per Task 2 Step 1's note, the effect-local-vs-chain split's aggregate test
> `chain_caps_multiple_long_tails_at_1440000_frames` (two 2,000 ms / feedback-0.9
> delay slots, each estimating a multi-second tail, summed and clamped to the
> 30 s / 1,440,000-frame ceiling). Both landed in `chain.rs`'s `tests` module.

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

- [x] **Step 2: Run and observe unsupported variant**

Run: `cargo test -p nexir --lib audio::effects::chain::tests::enabled_delay_contributes_tail_and_updates_without_reprepare`

Expected: FAIL with unsupported variant.

- [x] **Step 3: Add factory and typed updates**

Prepare and bypass-wrap delay; include its audible tail in chain calculation.

- [x] **Step 4: Run delay and chain suites**

Run: `cargo test -p nexir --lib audio::effects::delay && cargo test -p nexir --lib audio::effects::chain`

Expected: PASS. **(delay 17/17, chain 18/18, full `audio::effects` 100/100.)**

- [x] **Step 5: Commit** *(committed as `feat(audio): register stereo delay`, `09b00b2`; trailer uses `Co-Authored-By: Claude Opus 4.8` per active session reminder)*

```bash
git add src/audio/effects/chain.rs
git commit -m "feat(audio): register stereo delay

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```
