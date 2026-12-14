# Repository Hardening Follow-up Plan

## Purpose

This plan captures the remaining engineering follow-up identified during the
repository review. It is written for an AI coding agent: each task has a narrow
scope, explicit evidence requirements, and a stopping condition.

## Current Baseline

- The working tree is clean.
- The master audio-effects implementation is complete according to
  `docs/plans/00-project-status.md`.
- Focused verification currently passes:
  - `cargo test -p nexir --lib audio::effects`
  - `cargo test -p nexir --lib audio::output_stream`
  - `cargo test -p ui`
- `cargo fmt --check` currently fails because of pre-existing formatting
  differences and trailing whitespace, especially in UI and example files.
- Physical-device playback and interactive desktop acceptance were closed by
  owner sign-off, but are not covered by a reproducible automated harness.
- The codebase-memory index is usable but stale relative to some source-file
  metadata and reports partial parsing for several WGSL files.

## Scope

### In scope

1. Establish a formatting baseline without overwriting unrelated user changes.
2. Reduce or classify UI compiler warnings, prioritising warnings that may
   become hard errors in future Rust releases.
3. Define a reproducible physical-audio and desktop-interaction acceptance
   harness, or document the exact external prerequisites if automation is not
   available.
4. Refresh and validate codebase-memory coverage after source changes.

### Out of scope

- New audio effects or changes to DSP behaviour.
- Track/clip effect chains, plugin hosting, sidechains, automation curves,
  multichannel processing, or sample-rate conversion.
- Broad refactors unrelated to the findings above.
- Claiming GPU, latency, allocation, or audible-playback results without an
  actual measurement.

## Execution Rules for the AI Agent

1. Read `AGENTS.md`, `ARCHITECTURE.md`, and this plan before editing.
2. Run `git status --short --branch` and preserve all existing user changes.
3. Use the smallest patch possible. Do not run destructive Git commands.
4. Add focused tests before changing behaviour. Formatting-only changes do not
   require new tests.
5. Run the narrowest relevant verification after each task and report skipped
   hardware-dependent checks separately.
6. Do not mark a task complete from static inspection alone when the task asks
   for runtime, device, timing, or allocation evidence.

## Tasks

### Task 1 — Formatting baseline

**Goal:** Make formatting status actionable without silently rewriting the
repository.

**Steps:**

1. Capture the current `cargo fmt --check` output and classify files into
   repository-owned changes versus unrelated/user-owned changes.
2. If approved, apply `cargo fmt` only to the explicitly selected files.
3. Otherwise, leave files untouched and record the exact remaining blockers.
4. Run `cargo fmt --check` again.

**Acceptance:** The plan records either a passing formatter check or a bounded,
file-specific list of intentionally deferred formatting blockers.

### Task 2 — UI warning cleanup

**Goal:** Remove warnings likely to become future build failures, while keeping
UI behaviour unchanged.

**Steps:**

1. Run `cargo test -p ui` and capture warnings.
2. Prioritise numeric literal inference warnings and other future-incompatibility
   warnings in `ui/src`.
3. Make explicit type annotations or equivalent minimal fixes.
4. Re-run `cargo test -p ui` and compare warning counts.

**Acceptance:** UI tests pass and no future-incompatibility warning remains in
files touched by this task.

### Task 3 — External acceptance harness

**Goal:** Make the owner-sign-off item reproducible where hardware and desktop
automation are available.

**Steps:**

1. Identify the required physical audio device, GPU/runtime, media fixture, and
   deterministic input mechanism.
2. Add a documented/manual harness entry point; add automated checks only where
   they can observe a real result.
3. Record device/stream initialization, audible-output evidence, and UI input
   outcomes separately.
4. If the environment cannot support this, document the exact limitation and
   retain owner sign-off as non-automated evidence.

**Acceptance:** The result is labelled either `measured`, `partially measured`,
or `not reproducible in this environment`; never infer audible success from
stream initialization alone.

### Task 4 — Codebase-memory refresh

**Goal:** Keep structural repository analysis aligned with the current source.

**Steps:**

1. Check project status and index generation before structural claims.
2. Re-index after source changes or plan cleanup when the MCP service supports
   it.
3. Check coverage for `src/audio`, `src/export`, `src/engine`, `src/timeline`,
   `src/project.rs`, `src/project_file.rs`, and `ui/src`.
4. Read flagged partial WGSL ranges directly before making negative or
   exhaustive claims.

**Acceptance:** The final report includes index generation, coverage caveats,
and any remaining partial/skipped paths.

## Verification Matrix

| Area | Command/evidence | Required result |
|---|---|---|
| Audio DSP | `cargo test -p nexir --lib audio::effects` | Pass; report count |
| Preview audio | `cargo test -p nexir --lib audio::output_stream` | Pass; report count |
| UI | `cargo test -p ui` | Pass; report warnings |
| Formatting | `cargo fmt --check` | Pass or bounded documented blockers |
| Workspace | `cargo test` | Pass, with hardware skips separated |
| Runtime acceptance | External device/UI harness | Measured or explicitly unavailable |
| Structural analysis | Codebase-memory status + coverage | Freshness and gaps documented |

## Definition of Done

This plan is complete when all in-scope tasks are either accepted with evidence
or explicitly deferred with an owner and reason, the working tree remains free
of accidental changes, and `docs/plans/00-project-status.md` records any change
in milestone state.

## Outcome Record — 2026-12-14

All four in-scope tasks were executed and accepted with evidence. The
project owner approved the workspace-wide format selection for Task 1.

### Task 1 — Formatting baseline: accepted

- Approval: owner selected whole-workspace formatting (all 131 affected
  files: 111 under `src/`, 14 under `ui/src/`, 6 under `examples/`) on
  2026-12-14; the working tree was clean, so no user changes were
  overwritten.
- `cargo fmt` reformatted 131 files (+8,713/-5,330 diff lines), then failed
  with rustfmt internal error `left behind trailing whitespace` at
  `ui/src/layout/timeline.rs:520` — a spaces-only blank line rustfmt could
  not remove itself. The trailing whitespace was deleted manually; no
  other file needed manual intervention.
- After the fix: `cargo fmt --check` exits 0 across the workspace.
- Focused re-verification after formatting: `audio::effects` 118/118,
  `audio::output_stream` 6/6, `ui` 16/16 — identical to the pre-format
  baseline.
- Correction to this plan's baseline: the failures were not "especially in
  UI and example files"; `src/` held 1,318 of 1,497 diff hunks. The
  user-owned-file concern was also stale: the tree was clean at execution
  time.

### Task 2 — UI warning cleanup: accepted

- `cargo test -p ui` had shown 32 `float_literal_f32_fallback` warnings
  (future-incompatible; rust-lang/rust#154024) in three files:
  `ui/src/layout/inspector.rs` (1), `ui/src/layout/timeline.rs` (16),
  `ui/src/layout/viewport.rs` (15).
- Fixed with explicit `_f32` literal suffixes applied via
  `cargo fix --bin "ui" -p ui --tests` (32/32 suggestions applied); no
  behaviour change.
- Re-verification: `cargo test -p ui` passes 16/16 with zero warnings from
  the `ui` crate; `cargo build -p ui` is likewise clean; `cargo fmt
  --check` still passes.
- Classified and deferred (not future-incompatibility, outside `ui/src`):
  three `dead_code` warnings in the `nexir` lib build used by `ui` —
  `phase_sum`/`coefficient`/`measure_true_peak_4x`
  (`src/audio/effects/true_peak_limiter.rs`) and
  `process_master_audio_effects` (`src/export/engine.rs`). All are
  test-only helpers referenced from `#[cfg(test)]` modules. Removal or
  `#[cfg(test)]` gating would alter the owner-signed-off audio/export
  areas for no build-failure risk; deferred to the project owner.

### Task 3 — External acceptance harness: accepted (partially measured)

- Added `docs/acceptance/physical-playback-harness.md` (prerequisites,
  evidence classes, fixture recipe, manual procedures, results template)
  and `acceptance_smoke.ps1` (automated Class A entry point that never
  claims audible evidence).
- Measured on 2026-12-14 (`acceptance_smoke.ps1 -Seconds 15`): 7/7
  initialization checks passed — process alive 15/15 s; adapter NVIDIA
  GeForce RTX 3050 (Vendor 0x10DE, Backend Dx12); `CPAL audio stream
  status: true`; InteropCapability probed (`transport: None`, CUDA
  delay-load not engaged); startup completed; no crash report; no audio
  failure. Audio hardware present: Realtek HD Audio, NVIDIA HD Audio, USB
  audio device.
- Discovery: `test_export.mp4` is a 48-byte MP4 stub (header boxes with an
  empty `mdat`); it is not a usable playback fixture. The harness documents
  an ffmpeg-generated tone fixture instead; `test_export.mp4` was left
  untouched.
- Not reproducible in this environment: audible output (no listener or
  loopback capture tooling in the repository) and real desktop interaction
  (no desktop automation harness). Both remain documented manual
  procedures; the 2026-12-13 owner sign-off stands as their evidence.
- Overall label: `partially measured`.

### Task 4 — Codebase-memory refresh: accepted

- Re-indexed after the 131-file format change: full mode with persistence,
  5,986 nodes / 29,824 edges, generation `2026-12-14T16:13:25Z`, recording
  complete. The daemon watcher tracks the project for auto-refresh.
- Project key change: the current tool version keys the project by
  repository path (`C-Users-bmiko-nexir`) and ignores the `--name` flag.
  The stale `nexir` index (5,876 nodes, pre-format) was deleted so exactly
  one current index remains; `AGENTS.md` was corrected (new executable
  location `C:/Users/bmiko/AppData/Local/Programs/codebase-memory-mcp/`,
  current project key, `--name` removed from the re-index command).
- Coverage for all required scopes — `src/audio`, `src/export`,
  `src/engine`, `src/timeline`, `src/project.rs`, `src/project_file.rs`,
  `ui/src` — reports `no_recorded_issue` (best-effort signal, not a
  completeness proof).
- Remaining partial paths, read directly: `ARCHITECTURE.md` (UTF-16 LE
  encoding defeats tree-sitter; the file itself is a plain module-tree
  dump), six `nvchk/` C probes (outside Cargo by design), and ten
  `src/render/shader/*.wgsl` files whose flagged ranges are legitimate
  WGSL constructs tree-sitter's grammar does not cover (`var<push_constant>`,
  `textureStore`, module-level `const`, `binding_array`, `switch`/`case`).
  The shaders are validated by Naga at application startup; today's smoke
  run compiled them successfully. No `skipped` files remain.

### Verification matrix results — 2026-12-14

| Area | Evidence | Result |
|---|---|---|
| Audio DSP | `cargo test -p nexir --lib audio::effects` | 118 passed, 0 failed |
| Preview audio | `cargo test -p nexir --lib audio::output_stream` | 6 passed, 0 failed |
| UI | `cargo test -p ui` | 16 passed, 0 failed; zero `ui`-crate warnings after Task 2 |
| Formatting | `cargo fmt --check` | Pass (exit 0) after Task 1 |
| Workspace | `cargo test` (nexir package: lib 418, `audio_dsp_bench` 3, `bench` 4, doctests 0) plus `cargo test -p ui` 16/16 | All pass; hardware skip separated below |
| Runtime acceptance | `acceptance_smoke.ps1 -Seconds 15` | `measured` for initialization (7/7 checks); audible output and desktop interaction `not reproducible in this environment` |
| Structural analysis | index generation `2026-12-14T16:13:25Z`, full mode, 5,986 nodes / 29,824 edges | All seven required scopes `no_recorded_issue`; partials documented above |

Hardware skip, reported separately from the passes: the NVENC export tests
pass through their printed-skip contract with **0/5 cases ran** — CUDA
interop is unavailable on this machine (`transport=None`), so the
zero-copy GPU export path was NOT exercised (verified 2026-12-14 with
`-- --nocapture`). The CPU/software export paths were exercised and
passed. This matches the InteropCapability probe in the smoke run and the
historical checkpoints.


