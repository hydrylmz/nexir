# Export Master Audio Chain Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Run the shared master effect chain during export in bounded blocks, remove leading DSP latency, render bounded tails, and eliminate direct soft-limiter calls.

**Architecture:** Export produces timeline-aligned master PCM blocks, processes them through `AudioEffectChain`, discards initial latency, then feeds zero input for reported tail frames. The migrated legacy slot preserves old projects without a hidden second limiter.

**Tech Stack:** Rust 2021, existing FFmpeg FFI/audio encoder/muxer, shared Nexir DSP chain.

**Spec:** `docs/superpowers/specs/2026-09-12-audio-effects-design.md`

## Global Constraints

- Complete foundation and all five effect plans before this plan.
- Use the same `AudioEffectChain` and `ProcessSpec::internal()` as preview.
- Do not allocate full-program planar accumulation buffers.
- Discard exactly `chain.latency_frames()` from output and render at most 30 seconds of tail.
- Pad only the final codec frame; maintain 48 kHz sample PTS after latency removal.
- Remove direct production calls to `soft_limit_buffer`; keep helpers for compatibility tests.
- Stage only named files and preserve unrelated dirty changes.
- Every commit ends with `Co-Authored-By: Claude Code <noreply@anthropic.com>`.

## File map

- `src/export/engine.rs` — captures chain config, streams master blocks, handles latency/tails and cancellation.
- `src/export/audio_encoder.rs` — accepts a valid-sample count for the final padded codec frame while keeping valid-output PTS.
- `src/tests/export_validation.rs` — synthetic DSP/export integration and PTS assertions.

---

### Task 1: Extract a testable block processor with latency/tail accounting

**Files:**
- Modify: `src/export/engine.rs:424-927`
- Modify: `src/tests/export_validation.rs`

**Interfaces:**
- Consumes: `AudioEffectChain`, timeline frame count, encoder frame size.
- Produces: private `MasterAudioExportProcessor` with `push_timeline_block`, `finish`, and monotonically increasing valid-frame PTS.

- [ ] **Step 1: Write failing synthetic accounting tests**

```rust
#[test]
fn export_processor_removes_leading_latency_and_keeps_tail() {
    let config = chain_with_test_delay_and_tail(13, 29);
    let input = impulse_program(100);
    let rendered = render_master_for_test(&config, &input, &[7, 31, 62]);
    assert_eq!(rendered.len(), 129);
    assert_eq!(rendered.iter().position(|x| x.abs() > 1e-6), Some(0));
}

#[test]
fn block_partition_does_not_change_export_dsp() {
    let config = representative_chain_config();
    let input = deterministic_stereo(48_000);
    let a = render_master_for_test(&config, &input, &[256]);
    let b = render_master_for_test(&config, &input, &[1024, 13, 2048, 3]);
    assert_samples_eq(&a, &b, 1e-6);
}
```

Define `chain_with_test_delay_and_tail(latency, tail)` with a test-only `AudioProcessor` that delays samples by `latency` frames and reports `tail`; define `impulse_program(frames)` as planar stereo with a unit impulse at frame zero; and define `render_master_for_test(config, input, partitions)` by feeding the repeating positive partition list through `MasterAudioExportProcessor`, calling `finish`, and collecting valid planar frames. Define `representative_chain_config()` in the exact order `NoiseReduction -> Compressor -> Delay -> Reverb -> TruePeakLimiter`, `deterministic_stereo(frames)` with a fixed xorshift64 seed, and `assert_samples_eq` as equal-length per-channel absolute comparison. Add named tests `tail_is_capped_at_1440000_frames`, `disabled_delay_and_reverb_add_no_tail`, `legacy_slot_matches_soft_limiter`, and `valid_frame_pts_start_at_zero_and_advance_by_emitted_frames`, with the PTS test asserting each recorded PTS equals the sum of preceding valid-frame counts.

- [ ] **Step 2: Run and confirm helper is absent**

Run: `cargo test -p nexir --lib export_validation::master_audio`

Expected: FAIL because export master-chain processing does not exist.

- [ ] **Step 3: Implement reusable block accounting**

Prepare the chain once. Maintain `latency_to_discard`, timeline frames accepted, tail frames remaining, encoder-sized planar output buffers, and output PTS. Process legal chunks no larger than 2,048; omit initial delayed output; feed zero blocks for latency plus tail; emit exactly timeline plus bounded-tail valid frames.

- [ ] **Step 4: Run synthetic export tests**

Run: `cargo test -p nexir --lib export_validation::master_audio`

Expected: PASS without FFmpeg media fixtures.

- [ ] **Step 5: Commit**

```bash
git add src/export/engine.rs src/tests/export_validation.rs
git commit -m "feat(export): account for audio effect latency and tails

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

### Task 2: Replace full-program accumulation with bounded timeline blocks

**Files:**
- Modify: `src/export/engine.rs:424-927`
- Modify: `src/export/audio_encoder.rs`

**Interfaces:**
- Consumes: decoded clip PCM descriptors, `AudioMixer::mix_clip_chunk`, and Task 1 processor.
- Produces: bounded-memory export audio path.

- [ ] **Step 1: Add failing bounded-memory and overlap tests**

Create a test seam that records the maximum master scratch length, then add:

```rust
#[test]
fn hour_long_timeline_never_allocates_hour_long_master_buffers() {
    let stats = render_silent_timeline_for_test(60 * 60 * 48_000, 1024);
    assert!(stats.max_master_frames <= 2048);
}

#[test]
fn clips_crossing_block_boundaries_mix_sample_accurately() {
    let rendered = render_two_overlapping_test_clips(1024);
    assert_eq!(rendered[1023], expected_sample(1023));
    assert_eq!(rendered[1024], expected_sample(1024));
}
```

- [ ] **Step 2: Run and observe current full-program allocation failure**

Run: `cargo test -p nexir --lib export_validation::master_audio`

Expected: FAIL because current code allocates `total_samples` left/right vectors.

- [ ] **Step 3: Stream timeline blocks through the chain**

Replace `accum_left/right` with decoded clip PCM descriptors or bounded spool data grouped by intersection range. For each encoder-sized timeline block: clear scratch, mix only clip ranges intersecting it, process in <=2,048-frame chunks, discard latency, and encode valid output. Preserve mute/solo, gains, pan, fades, speed, cancellation, source boundaries, and resampler drain. Include pitch in effective varispeed so export matches preview.

Delete both direct `soft_limit_buffer` calls.

- [ ] **Step 4: Run export validation and engine library tests**

Run: `cargo test -p nexir --lib export_validation && cargo test -p nexir --lib export::engine`

Expected: PASS where native FFmpeg libraries are available. If unavailable, record the linker error; do not report a pass.

- [ ] **Step 5: Commit**

```bash
git add src/export/engine.rs src/export/audio_encoder.rs
git commit -m "refactor(export): stream audio through master effect chain

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

### Task 3: Verify encoded PTS, latency, and audible tails end to end

**Files:**
- Modify: `src/tests/export_validation.rs`

**Interfaces:**
- Consumes: complete export integration and existing exported-file probing helpers.
- Produces: end-to-end evidence that encoded audio starts on time and includes deliberate tails.

- [ ] **Step 1: Add failing FFmpeg-backed validation**

```rust
#[test]
fn exported_audio_pts_start_at_zero_after_limiter_latency_is_removed() {
    let output = export_fixture_with_master_chain(limiter_only_chain());
    let packets = probe_audio_packets(&output);
    assert_eq!(packets.first().unwrap().pts, 0);
    assert!(packets.windows(2).all(|w| w[1].pts > w[0].pts));
}

#[test]
fn exported_reverb_tail_extends_beyond_timeline_without_exceeding_cap() {
    let output = export_impulse_with_chain(reverb_chain(), 48_000);
    let decoded = decode_exported_audio(&output);
    assert!(decoded.len() > 48_000);
    assert!(decoded.len() <= 48_000 + 1_440_000 + aac_padding_bound());
    assert!(rms(&decoded[48_000..]) > 1e-7);
}
```

- [ ] **Step 2: Run and observe missing assertions/behavior**

Run: `cargo test -p nexir --lib export_validation::audio_effects -- --nocapture`

Expected: FAIL before complete mux/valid-frame behavior is wired.

- [ ] **Step 3: Correct final partial-frame and progress behavior**

Change `AudioMuxEncoder::encode_pcm_chunk` to accept `valid_frames: usize` in addition to full-size padded left/right codec buffers, require `valid_frames <= frame_size`, and advance the caller's next PTS by `valid_frames` rather than by padded length. Add `ExportPhase::RenderingAudioTail`; emit it while feeding zero input, with `frames_done` held at `total_frames` so timeline progress and ETA do not count tail work. Update every existing `encode_pcm_chunk` call to pass `frame_size`, and pass the exact final valid count for the last padded frame.

- [ ] **Step 4: Run the full relevant suite**

Run: `cargo test -p nexir --lib export_validation && cargo test -p nexir --lib`

Expected: PASS except explicitly hardware-gated tests that already skip by repository policy.

- [ ] **Step 5: Commit**

```bash
git add src/tests/export_validation.rs src/export/audio_encoder.rs src/export/progress.rs
git commit -m "test(export): verify master audio latency and tails

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```
