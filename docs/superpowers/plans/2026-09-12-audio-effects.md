# Audio Effects Program Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Deliver a production-ready project master audio chain with compressor, true-peak limiter, spectral noise reduction, stereo reverb, stereo delay, persistent editing, export/preview parity, and a measured release gate.

**Architecture:** One serialized `Project.master_audio_effects` chain is prepared into the same ordered DSP runtime for export and preview. Work is split into dependency-ordered plans so each algorithm and integration boundary has an independent TDD/review gate; this document is the execution index and the linked specification is normative.

**Tech Stack:** Rust 2021 engine, Rust 2024 egui UI, CPAL, FFmpeg, `rustfft = "=6.4.1"`, lock-free SPSC audio rings, serde JSON.

**Spec:** `docs/superpowers/specs/2026-09-12-audio-effects-design.md`

## Global Constraints

- Scope is one ordered project-level master chain; clip chains, track chains, plugins, sidechains, and automation curves are deferred.
- JUCE is design inspiration only; do not link, copy, or add JUCE.
- Internal DSP is planar stereo `f32` at 48,000 Hz with blocks no larger than 2,048 frames.
- `AudioProcessor::process` performs no allocation, resizing, blocking lock, I/O, logging, construction, destruction, or panic.
- Preview and export use the same processor implementations and match within `1e-6` for identical master PCM and legal block partitions.
- Disabled effects preserve latency; natural completion renders bounded tails; seek and manual stop reset state and cut tails.
- Preserve old project sound through removable `LegacySoftLimiter`; never expose it in the Add Effect menu.
- Structural edits prepare replacement chains off the render thread and swap only between blocks.
- Stage only files named by the active subordinate task and preserve unrelated dirty changes.
- Every commit ends with `Co-Authored-By: Claude Code <noreply@anthropic.com>`.

## Dependency graph

```text
DSP foundation
├── Compressor ───────────────┐
├── True-peak limiter ────────┤
├── Spectral noise reduction ─┼── Export master chain ──┐
├── Stereo reverb ────────────┤                         ├── Master-effects UI ── Release benchmark
└── Stereo delay ─────────────┘   Preview master chain ─┘
```

The five effect plans may run independently after foundation. Export and preview begin only after all five chain registrations pass. UI runtime publication requires preview integration. The release benchmark runs after every production path is complete.

---

### Task 1: Establish processor, chain, bypass, and persistence contracts

**Plan:** `docs/superpowers/plans/2026-09-12-audio-dsp-foundation.md`

- [ ] Complete every checkbox in the foundation plan in order.
- [ ] Confirm its focused tests pass after each task and its final project persistence suite passes.
- [ ] Confirm v0/v1 migration inserts exactly one legacy slot, v2 round-trips IDs/order/configuration, and future versions remain rejected.

### Task 2: Implement and register all five production processors

**Plans (may execute in parallel after Task 1):**

1. `docs/superpowers/plans/2026-09-12-audio-compressor.md`
2. `docs/superpowers/plans/2026-09-12-true-peak-limiter.md`
3. `docs/superpowers/plans/2026-09-12-spectral-noise-reduction.md`
4. `docs/superpowers/plans/2026-09-12-stereo-reverb.md`
5. `docs/superpowers/plans/2026-09-12-stereo-delay.md`

- [ ] Complete every checkbox in each effect plan.
- [ ] Run each effect's focused tests and chain-registration tests before merging its task.
- [ ] After all five merge, run `cargo test -p nexir --lib audio::effects` and confirm PASS.
- [ ] Confirm representative-chain preparation reports limiter plus denoiser latency and bounded reverb/delay tails.

### Task 3: Integrate the shared chain into export

**Plan:** `docs/superpowers/plans/2026-09-12-export-master-audio-chain.md`

- [ ] Complete latency removal, bounded tail rendering, and block-streaming tasks in order.
- [ ] Remove direct production calls to `soft_limit_buffer`; compatibility behavior must come only from the migrated legacy slot.
- [ ] Run the plan's synthetic tests before FFmpeg-backed validation.
- [ ] Confirm encoded sample PTS begins at zero and increases from valid post-latency output frames.

### Task 4: Integrate the shared chain into real-time preview

**Plan:** `docs/superpowers/plans/2026-09-12-realtime-preview-master-audio-chain.md`

- [ ] Complete one-ring CPAL, background renderer, and app lifecycle tasks in order.
- [ ] Confirm the CPAL callback allocates nothing, locks nothing, and invokes no DSP processor.
- [ ] Confirm seek/stop resets sources, master ring, chain state, and latency pre-roll as specified.
- [ ] Confirm synthetic preview/export DSP parity within `1e-6`.

### Task 5: Add master-chain editing and transactional history

**Plan:** `docs/superpowers/plans/2026-09-12-master-audio-effects-ui.md`

- [ ] Complete typed mutations before drawing effect cards.
- [ ] Confirm the Add Effect menu exposes exactly the five public effects and excludes `LegacySoftLimiter`.
- [ ] Confirm buttons/checkboxes create one history snapshot and a numeric drag creates exactly one snapshot.
- [ ] Confirm scalar edits publish block-boundary updates and structural edits publish prepared replacements.
- [ ] Confirm undo/redo restores project state and replaces preview state with the restored chain.

### Task 6: Run the measured release gate

**Plan:** `docs/superpowers/plans/2026-09-12-audio-dsp-release-benchmark.md`

- [ ] Complete benchmark statistics, engine cases, full preview graph, and operator documentation.
- [ ] Run the two release binaries on the target release machine and retain their generated JSON evidence.
- [ ] Confirm every measured processing allocation delta is zero.
- [ ] Confirm representative-chain P99 is strictly below 10.667 ms for 1,024-frame blocks at 48,000 Hz.
- [ ] Treat unavailable counters, skipped cases, fabricated values, or missing machine provenance as release failures.

## Final acceptance

Run: `cargo test -p nexir --lib && cargo test -p ui`

Expected: PASS except tests explicitly hardware-gated by existing repository policy; any linker or hardware skip must be reported rather than described as a pass.

Then run the exact release benchmark commands in `docs/superpowers/audio-dsp-benchmark.md`. The feature is complete only when persistence migration, all five processors, export, preview, UI/history, parity checks, zero-allocation checks, and the P99 gate all pass.
