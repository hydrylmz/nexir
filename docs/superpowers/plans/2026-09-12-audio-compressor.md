# Audio Compressor Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement a stable, stereo-linked, feed-forward soft-knee compressor with peak/RMS detection and smoothed live updates.

**Architecture:** One processor keeps both detectors warm, derives one linked control signal, applies the documented transfer curve, and uses shared gain for both channels. It plugs into the common factory and remains allocation-free after preparation.

**Tech Stack:** Rust 2021 and the shared Nexir audio DSP foundation.

**Spec:** `docs/superpowers/specs/2026-09-12-audio-effects-design.md`

## Global Constraints

- Complete `2026-09-12-audio-dsp-foundation.md` first.
- Fixed stereo `f32`, 48 kHz, maximum 2,048-frame blocks.
- No allocation, lock, I/O, logging, construction, or panic inside processing.
- Sanitize non-finite samples and flush state below `1e-20`.
- Use exact ranges/defaults and transfer equations from specification section 6.1.
- Stage only files named by this plan; preserve the dirty worktree.
- Every commit ends with `Co-Authored-By: Claude Code <noreply@anthropic.com>`.

## File map

- `src/audio/effects/compressor.rs` — compressor state, transfer function, processing, and focused tests.
- `src/audio/effects/mod.rs` — exports the processor.
- `src/audio/effects/chain.rs` — maps `AudioEffectConfig::Compressor` to the processor.

---

### Task 1: Transfer curve and linked detector

**Files:**
- Create: `src/audio/effects/compressor.rs`
- Modify: `src/audio/effects/mod.rs`

**Interfaces:**
- Consumes: `CompressorConfig`, `DetectorMode`, `AudioProcessor`, `ProcessSpec`, and smoothers from the foundation.
- Produces: `CompressorProcessor::new`, `gain_reduction_db`, and `AudioProcessor` implementation.

- [x] **Step 1: Write failing mathematical and behavior tests**

```rust
#[test]
fn hard_and_soft_knees_match_expected_transfer_points() {
    assert!((output_db(-30.0, -20.0, 4.0, 0.0) - (-30.0)).abs() < 1e-5);
    assert!((output_db(0.0, -20.0, 4.0, 0.0) - (-15.0)).abs() < 1e-5);
    let below = output_db(-23.001, -20.0, 4.0, 6.0);
    let edge = output_db(-23.0, -20.0, 4.0, 6.0);
    assert!((below - edge).abs() < 0.002);
}

#[test]
fn stereo_linking_preserves_channel_ratio() {
    let mut compressor = prepared_default();
    let mut left = vec![1.0; 48_000];
    let mut right = vec![0.25; 48_000];
    compressor.process(&mut left, &mut right);
    for i in 24_000..48_000 {
        assert!((left[i] / right[i] - 4.0).abs() < 1e-4);
    }
}
```

Define `prepared_default()` in the test module by constructing `CompressorProcessor::new(CompressorConfig::default())`, calling `prepare(ProcessSpec::internal())`, and returning it. Add named tests `ratio_one_is_unity`, `settled_full_scale_matches_minus_fifteen_dbfs`, `attack_reduces_and_release_restores_gain`, `peak_reacts_faster_than_rms`, `soft_knee_is_continuous_at_both_edges`, `silence_denormals_and_non_finite_input_stay_finite`, `legal_partitions_match_one_block_within_1e_6`, and `reset_repeats_the_same_render`. The partition test renders the same 48,000-frame deterministic stereo vector once in 2,048-frame chunks and once with repeating `[1, 17, 511, 2_048]` chunks, then compares every output sample; the reset test renders, resets, rerenders the same input, and requires exact equality.

- [x] **Step 2: Run and confirm the processor is absent**

Run: `cargo test -p nexir --lib audio::effects::compressor`

Expected: FAIL because `compressor.rs`/`CompressorProcessor` do not exist.

- [x] **Step 3: Implement the transfer function and processing loop**

Implement peak input `max(abs(L), abs(R))`, RMS power integration at 10 ms, detector-mode crossfade over 960 samples, attack/release envelope coefficients, dB conversion with `1e-12` floor, exact soft-knee equation, makeup gain, one shared channel gain, and 20 ms parameter smoothers. `update_config` rejects the wrong enum variant and changes targets without resetting state. Latency and tail return zero.

- [x] **Step 4: Run focused tests**

Run: `cargo test -p nexir --lib audio::effects::compressor`

Expected: PASS for every transfer, transient, linking, finite-output, partition, and reset case.

- [x] **Step 5: Commit**

```bash
git add src/audio/effects/compressor.rs src/audio/effects/mod.rs
git commit -m "feat(audio): add linked soft-knee compressor

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

### Task 2: Register compressor in the chain factory

**Files:**
- Modify: `src/audio/effects/chain.rs`

**Interfaces:**
- Consumes: completed `CompressorProcessor`.
- Produces: chain preparation and scalar updates for compressor slots.

- [x] **Step 1: Add a failing chain integration test**

```rust
#[test]
fn compressor_slot_prepares_processes_and_updates_in_place() {
    let mut config = AudioEffectChainConfig::default();
    let id = config.add(AudioEffectKind::Compressor).unwrap();
    let mut chain = AudioEffectChain::prepare(&config, ProcessSpec::internal()).unwrap();
    let mut left = vec![1.0; 48_000];
    let mut right = left.clone();
    chain.process(&mut left, &mut right);
    assert!(left[47_999] < 0.5);
    let mut replacement = CompressorConfig::default();
    replacement.ratio = 1.0;
    chain.update_slot(id, &AudioEffectConfig::Compressor(replacement)).unwrap();
}
```

- [x] **Step 2: Run and observe unsupported variant**

Run: `cargo test -p nexir --lib audio::effects::chain::tests::compressor_slot_prepares_processes_and_updates_in_place`

Expected: FAIL with unsupported effect/factory variant.

- [x] **Step 3: Add the factory arm and typed update path**

Construct, prepare, and bypass-wrap `CompressorProcessor` for the compressor enum arm. Preserve all existing legacy behavior and wrong-type errors.

- [x] **Step 4: Run compressor and chain suites**

Run: `cargo test -p nexir --lib audio::effects::compressor && cargo test -p nexir --lib audio::effects::chain`

Expected: PASS.

- [x] **Step 5: Commit**

```bash
git add src/audio/effects/chain.rs
git commit -m "feat(audio): register compressor processor

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

## Execution notes

- **Status:** complete. Commits `1c48c6f` (Task 1: processor + module export) and `ec04b90` (Task 2: chain-factory registration). Focused `audio::effects` suite 66/66 PASS; full `nexir` lib 356/356 PASS.
- **Block-size adaptation (Task 2 Step 1):** the chain-level test drives the sustained 0 dBFS signal through repeated legal 1,024-frame blocks instead of one 48,000-frame `process` call. `AudioEffectChain::process` asserts a block length within `1..=max_block_frames` (2,048), so the single-shot form in the snippet above would panic at the chain boundary. The processor's own tests still exercise the 48,000-frame single-call form directly, where no chain assertion applies. The test also asserts the wrong-variant (`LegacySoftLimiter`) update is rejected.
