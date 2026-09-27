# Real-Time Preview Master Audio Chain Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make one background renderer mix preview audio through the shared master chain and feed CPAL through one lock-free SPSC ring.

**Architecture:** Existing decoder workers remain source-ring producers. A dedicated preview renderer owns mixing scratch and `AudioEffectChain`; CPAL only drains one processed master ring, zero-fills, applies latency pre-roll clock rules, and never locks or runs DSP.

**Tech Stack:** Rust 2021, CPAL 0.15, existing `AudioRingBuffer`, Nexir shared audio DSP chain, egui app integration.

**Spec:** `docs/superpowers/specs/2026-09-12-audio-effects-design.md`

## Global Constraints

- Complete export integration before this plan so parity compares two production paths.
- CPAL callback must allocate zero bytes, acquire no mutex, and invoke no effect processor.
- Renderer changes chains only at block boundaries; construct/destruct replacement chains off the render thread.
- Seek/stop clears rings and resets state; natural completion renders the bounded tail.
- Hold the timeline clock during exactly `chain.latency_frames()` pre-roll frames.
- Stage only named files and preserve unrelated dirty changes.
- Every commit ends with `Co-Authored-By: Claude Code <noreply@anthropic.com>`.

## File map

- `src/audio/output_stream.rs` — one-ring CPAL callback and pre-roll clock handling.
- `src/audio/ring_buffer.rs` — only callback-oriented helpers/tests needed by one-ring consumption.
- `ui/src/audio_mixer.rs` — replaces unused scaffold with authoritative `PreviewAudioRenderer`.
- `ui/src/app.rs` — owns renderer, registers clip rings, publishes chain commands, and handles seek/stop.

---

### Task 1: Reduce CPAL to one master ring

**Files:**
- Modify: `src/audio/output_stream.rs:1-102`
- Modify: `src/audio/ring_buffer.rs:52-143`

**Interfaces:**
- Consumes: `Arc<AudioRingBuffer>`, `Arc<MasterClock>`, and `Arc<AtomicUsize>` pre-roll counter.
- Produces: `AudioOutputStream::open(master_ring: Arc<AudioRingBuffer>, clock: Arc<MasterClock>, pre_roll_frames: Arc<AtomicUsize>) -> Result<AudioOutputStream, AudioStreamError>` and `audio_callback(output: &mut [f32], master_ring: &AudioRingBuffer, clock: &MasterClock, pre_roll_frames: &AtomicUsize)`.

- [ ] **Step 1: Replace mixer-list tests with one-ring callback tests**

```rust
#[test]
fn callback_reads_one_ring_and_zero_fills_underrun() {
    let ring = AudioRingBuffer::new(16);
    ring.write(&[0.1, -0.1, 0.2, -0.2]);
    let clock = Arc::new(MasterClock::new(TEST_TB));
    let pre_roll = Arc::new(AtomicUsize::new(0));
    let mut out = [9.0; 8];
    audio_callback(&mut out, &ring, &clock, &pre_roll);
    assert_eq!(out, [0.1, -0.1, 0.2, -0.2, 0.0, 0.0, 0.0, 0.0]);
}

#[test]
fn pre_roll_consumes_audio_without_advancing_clock() {
    let ring = filled_ring(32);
    let clock = Arc::new(MasterClock::new(TEST_TB));
    let pre_roll = Arc::new(AtomicUsize::new(3));
    audio_callback(&mut [0.0; 8], &ring, &clock, &pre_roll);
    assert_eq!(pre_roll.load(Ordering::Acquire), 0);
    assert_eq!(clock.sample_position(), 1);
}
```

Define `filled_ring(frames)` to allocate capacity for `frames * 2` samples and write that many interleaved `1.0` samples. Add compile-time function-pointer assignments for the exact `AudioOutputStream::open` and `audio_callback` signatures from the Interfaces block; remove the `MixerBusList` alias and its tests entirely. These assignments fail while either old lock-bearing signature remains and avoid attempting an impossible compile-time assertion that a type does not exist.

- [ ] **Step 2: Run and observe old API failures**

Run: `cargo test -p nexir --lib audio::output_stream`

Expected: FAIL because the callback still accepts a lock-protected ring list.

- [ ] **Step 3: Implement one-ring callback**

Read directly into output, relying on ring zero-fill. Atomically subtract `min(pre_roll, output_frames)`, advance clock only for the remainder, and remove callback mixing/soft limiting. Keep CPAL error callback behavior outside real-time DSP scope.

- [ ] **Step 4: Run output and ring tests**

Run: `cargo test -p nexir --lib audio::output_stream && cargo test -p nexir --lib audio::ring_buffer`

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/audio/output_stream.rs src/audio/ring_buffer.rs
git commit -m "refactor(audio): make CPAL consume one master ring

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

### Task 2: Replace unused scaffold with `PreviewAudioRenderer`

**Files:**
- Modify: `ui/src/audio_mixer.rs:1-214`

**Interfaces:**
- Consumes: per-clip source rings, master ring, project master config, and `AudioEffectChain`.
- Produces: `PreviewAudioRendererHandle::{set_sources, seek, replace_chain, update_slot, set_enabled, stop}`.

- [ ] **Step 1: Write failing synthetic renderer tests**

```rust
#[test]
fn renderer_sums_sources_then_processes_master_chain() {
    let a = source_ring(&[0.25, 0.25], 1024);
    let b = source_ring(&[0.5, -0.25], 1024);
    let master = AudioRingBuffer::new(8192);
    let handle = PreviewAudioRenderer::spawn(master.clone(), legacy_chain()).unwrap();
    handle.set_sources(vec![a, b]);
    let output = wait_and_read(&master, 2048);
    assert_eq!(output[0], soft_limiter(0.75));
    assert_eq!(output[1], 0.0);
}

#[test]
fn renderer_and_export_chain_match_for_identical_master_pcm() {
    let input = deterministic_stereo(48_000);
    let preview = render_preview_synthetic(representative_chain(), &input, &[512]);
    let export = render_master_for_test(representative_chain(), &input, &[1024, 17, 2048]);
    assert_samples_eq(&preview, &export, 1e-6);
}
```

Define all test support in `ui/src/audio_mixer.rs` under `#[cfg(test)]`: `source_ring(stereo_frame, frames)` allocates a ring, repeats the two-sample stereo frame `frames` times, and writes it; `legacy_chain()` prepares `AudioEffectChainConfig::legacy_default_master()` with `ProcessSpec::internal()`; `wait_and_read(ring, samples)` polls `available_read()` for at most 500 ms in 1 ms intervals, then reads exactly `samples` or panics; `deterministic_stereo(frames)` returns planar left/right vectors from a fixed xorshift64 seed; `representative_chain()` returns the exact order `NoiseReduction -> Compressor -> Delay -> Reverb -> TruePeakLimiter` with defaults; `render_preview_synthetic` and `render_master_for_test` each accept planar input plus a repeating positive partition list, process all input and the chain's bounded flush, discard latency, and return planar output; `assert_samples_eq` checks equal lengths and absolute per-sample error `<= 1e-6`. Add seek/reset, replacement-at-boundary, old-chain return, scalar-update, natural-tail, and no-process-allocation tests.

- [ ] **Step 2: Run and observe absent renderer API**

Run: `cargo test -p ui audio_mixer`

Expected: FAIL because the current unused scaffold lacks the API and shared chain.

- [ ] **Step 3: Implement renderer and command transport**

Use a control channel drained between blocks. Renderer preallocates planar and interleaved blocks, reads source rings, sums finite samples, invokes the chain, and writes master output. Structural command carries a prepared replacement and one-shot return channel for the old chain; scalar commands carry slot ID/config or enabled state. Never handle commands inside `AudioProcessor::process`.

- [ ] **Step 4: Run renderer tests**

Run: `cargo test -p ui audio_mixer`

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add ui/src/audio_mixer.rs
git commit -m "feat(audio): add background preview audio renderer

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

### Task 3: Integrate renderer lifecycle into the app

**Files:**
- Modify: `ui/src/app.rs` at audio field initialization, active-decoder synchronization, seek, stop, and project replacement paths
- Modify: `src/audio/mod.rs:7-12`

**Interfaces:**
- Consumes: renderer handle and new output-stream constructor.
- Produces: production preview flow from clip rings to renderer to CPAL.

- [ ] **Step 1: Add failing lifecycle tests around extracted synchronization helpers**

```rust
#[test]
fn seek_clears_source_and_master_rings_resets_chain_and_sets_preroll() {
    let mut harness = PreviewHarness::new(chain_with_latency(248));
    harness.fill_all_rings();
    harness.seek(90_000);
    assert!(harness.all_rings_empty());
    assert!(harness.chain_was_reset());
    assert_eq!(harness.pre_roll_frames(), 248);
}
```

Define the production `PreviewHarness` beside the extracted synchronization helper with a master ring, two source rings, a recording chain wrapper, and shared pre-roll atomic. `new(latency)` prepares the wrapper with that fixed latency; `fill_all_rings()` writes nonzero stereo frames into every ring; `seek(frame)` invokes the same helper used by the app; `all_rings_empty`, `chain_was_reset`, and `pre_roll_frames` expose recorded state. Add `scalar_change_keeps_decoder_worker_ids` by snapshotting worker IDs before and after `update_slot`, and `structural_change_replaces_only_chain` by asserting worker IDs and source-ring identities are unchanged while the recording renderer observes exactly one replacement.

- [ ] **Step 2: Run and observe old bus-list lifecycle**

Run: `cargo test -p ui preview_audio`

Expected: FAIL because app fields still own `MixerBusList` and restart-oriented synchronization.

- [ ] **Step 3: Wire the authoritative path**

Replace `audio_mixer_bufs` with master ring, renderer handle, pre-roll atomic, and active decoder ring map. Register/unregister source rings when decoder workers change. Open CPAL with the master ring. On seek/stop clear rings and reset; on project load prepare a new master chain off renderer thread. Preserve existing clip decoder arguments and fix no unrelated UI behavior.

- [ ] **Step 4: Run UI and engine audio tests**

Run: `cargo test -p ui && cargo test -p nexir --lib audio`

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add ui/src/app.rs src/audio/mod.rs
git commit -m "refactor(audio): route preview through shared master chain

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```
