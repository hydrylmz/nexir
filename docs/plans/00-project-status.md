# Nexir Project Status

## Baseline

- Workspace: `nexir` library plus `ui` desktop application.
- Active branch at reset: `feat/audio-dsp-effects`.
- Product work is retained in Git history; old agent worktrees and stale plans were removed.
- The active implementation theme is the project-level master audio-effects chain.

## Complete

- Audio configuration, processor lifecycle, smoothing, bypass, and legacy compatibility.
- Project persistence and master-chain migration.
- Compressor and chain registration.
- True-peak meter, lookahead limiter, and chain registration.
- Stereo delay, feedback, ping-pong routing, time transitions, and registration.
- Cross-effect gate covering the five production effects, timing, tails, updates, and processing allocations.
- Shared master-effects chain integrated into export, including bounded streaming, latency/tail handling, encoder feed, and FFmpeg-backed equivalence validation.

## Incomplete

- Integrate the shared chain into real-time preview (in progress: background
  renderer, callback-only drain, latency pre-roll, reset, and off-thread chain
  replacement are implemented; bounded tail/parity validation is covered at
  the processor boundary; full UI/audio-device validation remains).
- Add master-effects UI and transactional undo/redo.
- Add the release benchmark and capture evidence.

## Deferred

- Track or clip effect chains.
- Plugin hosting, sidechains, automation curves, multichannel processing, and sample-rate conversion.

## Working Rules

1. Treat this directory as the only active plan source.
2. Keep each implementation step small, testable, and committed separately.
3. Do not claim performance, allocation, GPU, or real-time properties without measurements.
4. Update this file when a milestone changes state.

## Verification Entry Point

Start with `cargo test -p nexir --lib audio::effects`, then run the relevant plan-specific tests. GPU, CUDA, FFmpeg, UI, and release checks must be reported separately when unavailable.
