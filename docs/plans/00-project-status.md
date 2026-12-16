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
- Shared master-effects chain integrated into real-time preview at the implementation boundary, including callback-only draining, latency pre-roll, reset handling, chain replacement, bounded tail flush, and parity validation.
- Master-effects UI and transactional undo/redo, including inspector controls, validation, runtime replacement, history snapshots, and focused UI verification.
- Deterministic release benchmark and local evidence capture, including allocation checks, percentile gate, provenance, checksums, and JSON output.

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

## Checkpoint — 2026-12-13 (theme closeout)

- Removed the untracked local automation scratch files (`opencode.jsonc`,
  `otonom_calis.ps1`); they were never part of the repository.
- Final verification on the closing tree: workspace `cargo test` passed
  (nexir lib 418, `audio_dsp_bench` 3, `bench` 4, doctests 0) and
  `cargo test -p ui` passed 16/16. NVENC, AMF, and QSV paths report the
  locally unavailable hardware/runtime capabilities as before.
- The physical-device playback and interactive desktop acceptance item was
  closed by project-owner direction on 2026-12-13. The last captured machine
  evidence for it remains device/stream initialization (NVIDIA adapter
  selected, CPAL output stream status true); no automated audible-playback
  or desktop-interaction proof was captured, so this closure is an owner
  sign-off, not a measured result.
- With that sign-off, every roadmap item is complete or explicitly deferred
  and the master audio-effects theme is finished.

## Checkpoint — 2026-12-14 (repository hardening follow-up)

- Executed `docs/plans/07-repository-hardening-followup.md` end to end with
  owner approval for the formatting scope; all four tasks accepted with
  evidence (see that plan's outcome record).
- Formatting baseline established: `cargo fmt` applied to all 131 affected
  files (111 `src/`, 14 `ui/src/`, 6 `examples/`) with one manual fix for a
  rustfmt internal error at `ui/src/layout/timeline.rs:520`;
  `cargo fmt --check` now passes across the workspace. Test baselines were
  unchanged by the format (`audio::effects` 118/118,
  `audio::output_stream` 6/6, `ui` 16/16).
- UI warning cleanup: all 32 `float_literal_f32_fallback`
  future-incompatibility warnings fixed with explicit `_f32` suffixes in
  `ui/src/layout/inspector.rs`, `timeline.rs`, and `viewport.rs`; the `ui`
  crate now compiles its test and normal targets with zero warnings. Three
  `dead_code` warnings in the `nexir` lib (test-only helpers) were
  classified and deferred to the owner — they are not
  future-incompatibility warnings.
- Physical-playback acceptance harness added:
  `docs/acceptance/physical-playback-harness.md` plus
  `acceptance_smoke.ps1`. Current label: `partially measured` —
  initialization measured 7/7 (RTX 3050/Dx12 adapter, CPAL stream open, no
  crash); audible output and desktop interaction remain documented manual
  procedures (`not reproducible in this environment` as automation). The
  2026-12-13 owner sign-off stands as their evidence. Discovery:
  `test_export.mp4` is a 48-byte MP4 stub with an empty `mdat` and is not a
  usable playback fixture; the harness documents an ffmpeg-generated tone
  fixture instead.
- Codebase-memory re-indexed after the format change (full mode with
  persistence, generation 2026-12-14T16:13:25Z, 5,986 nodes / 29,824
  edges). The current tool version keys the project by repository path
  (`C-Users-bmiko-nexir`), so the stale `nexir` index was deleted and
  `AGENTS.md` was corrected for the new executable location and project
  key. All seven required scopes report no recorded issue; the ten
  partially parsed WGSL shaders and `ARCHITECTURE.md` (UTF-16) were read
  directly and are indexer grammar/encoding limitations, not source
  defects.
- Full verification on the closing tree: workspace `cargo test` passed
  (nexir lib 418, `audio_dsp_bench` 3, `bench` 4, doctests 0) and
  `cargo test -p ui` passed 16/16. Hardware skip separated from the
  passes: the NVENC export tests pass via their printed-skip contract with
  0/5 cases ran because CUDA interop is unavailable (`transport=None`), so
  the zero-copy GPU export path was not exercised.

## Checkpoint — 2026-12-16 (CUDA driver loaded as nvcuda.dll)

- Reproduced the reported defect before changing code. `where.exe cuda.dll`
  found no `cuda.dll` on this machine and none was beside `target/debug/ui.exe`,
  while `C:\Windows\System32\nvcuda.dll` was present. `dumpbin /dependents`
  showed the binary delay-loading `cuda.dll`, and a live run logged
  `InteropCapability::probe rejected: cuda.dll not found (CUDA Toolkit not
  installed)` followed by `transport: None`. CUDA decode and zero-copy NVENC
  export were therefore dead on a machine that has an RTX 3050, and the release
  ZIP ships no `cuda.dll`, so every end user was in that state.
- `build/cuda.def` (`LIBRARY`), `.cargo/config.toml` (`/DELAYLOAD`) and the
  `LoadLibraryA` probe in `src/interop/capability.rs` now name `nvcuda.dll`, the
  DLL the consumer driver installs; the matching comments in `build.rs`,
  `README.md`, `AGENTS.md`, four `examples/` probes, `nvchk/nvml_probe.c` and
  `src/profiling/ffi/nvml.rs` were corrected with them. The README no longer
  tells developers to keep a renamed copy of the driver DLL in `target/debug/`.
- Rebuilt after `cargo clean` (25,912 files, 15.1 GiB) so the stale hand-made
  `C:/ffmpeg/lib/cuda.lib` — `dumpbin /headers` confirms it still declares
  `DLL name : cuda.dll` — could not be linked in place of the generated
  `cudaimp.lib`, which was used with no `cargo::warning` from `build.rs`.
- Measured after the change, with no `cuda.dll` anywhere on the machine:
  `dumpbin /dependents` lists `nvcuda.dll` and `nvEncodeAPI64.dll` under
  "Image has the following delay load dependencies" and no `cuda.dll`; a live
  run logs `InteropCapability { transport: D3D12Win32Handle,
  cuda_device_ordinal: 0, driver_version: "13.3" }` and `[interop] GPU decode
  targets enabled`; and `NEXIR_REQUIRE_NVENC=1 cargo test` passed (nexir lib
  418, `audio_dsp_bench` 3, `bench` 4, doctests 0, 0 failed) with the NVENC
  cases running instead of skipping — "resolution matrix: 5/5 case(s) ran",
  "EOS flush: 4/4 length(s) ran", and a case logging "[export] Using zero-copy
  GPU NVENC backend!". The 2026-12-14 note about 0/5 cases no longer applies.
- Not run: first start on a machine with no NVIDIA driver or GPU. The branch it
  depends on — the probe returning `None` when the DLL cannot be loaded — is the
  same path this machine took before the fix, but no non-NVIDIA machine was
  exercised. `cargo test -p ui` was not run in this checkpoint.

## Checkpoint — 2026-12-16 (repository cleanup)

- `docs/plans/00-project-status.md` went from 758 to 133 lines. The 40
  `2026-11-17` autonomous checkpoints — repeatedly recording the same
  "no selectable task, re-verified" state — and the `## Incomplete` section,
  which already read "None", were removed. Baseline, Complete, Deferred,
  Working Rules, Verification Entry Point and the 2026-12-13, 2026-12-14 and
  2026-12-16 checkpoints were kept verbatim. `AGENTS.md` gained the rule that
  prevents the removed pattern: if there is no selectable task, report it and
  stop, and do not commit.
- Removed from version control (history keeps them recoverable): `imports.txt`
  (40 KB of pasted `dumpbin` output, referenced by nothing), `test_export.mp4`
  (the 48-byte stub the acceptance harness already forbade using), and
  `.VSCodeCounter/` (nine editor-extension report files). The two `examples/`
  that name `test_export.mp4` use it as an output path, so nothing reads a
  committed copy.
- `.gitignore` no longer lists `Cargo.lock`: the file is committed, and the
  release procedure in `README.md` requires committing lockfile changes with
  the version bump. Added `imports.txt`, `.VSCodeCounter/`, and
  `/test_export.mp4` so regenerated scratch output cannot be committed again.
- `docs/acceptance/physical-playback-harness.md` prerequisite 3 no longer
  describes the deleted stub as "the repository's"; it now states that no
  playback fixture is committed and that a `test_export.mp4` in the working
  tree is `examples/` export output, not an input clip. The historical
  mentions in this file's 2026-12-14 checkpoint and in
  `docs/plans/07-repository-hardening-followup.md` were left as records.
- No Cargo command was run in this checkpoint: it changes documentation,
  `.gitignore`, and tracked scratch artifacts only.

## Checkpoint — 2026-12-16 (v0.1.3 release preparation)

- Version: `[workspace.package].version` moved 0.1.2 → 0.1.3 and
  `cargo update --workspace --offline` changed exactly two `Cargo.lock`
  version lines. `cargo metadata --no-deps --format-version 1` reports
  `nexir 0.1.3` and `ui 0.1.3`.
- Passed: `cargo test -p ui` 16/16, 0 failed. `cargo build -p ui --release
  --locked` exit 0 in 44.79 s compiling `nexir v0.1.3` and `ui v0.1.3`, with
  only the three pre-existing `dead_code` warnings. `cargo fmt --check` exit 0.
- `package_windows.ps1` exit 0 produced `nexir-x86_64-pc-windows-msvc.zip`
  (91.4 MiB) with nine entries: root-level `nexir.exe` (22,722,560 bytes, the
  release build), the seven FFmpeg DLLs, and `README.txt`. It contains **no
  licence, no third-party notices, and no FFmpeg source reference** — the gap
  `docs/licensing.md` §5 describes. Its DLLs came from `C:\ffmpeg\bin` (the
  local mingw build), so this archive is a packaging rehearsal, not the CI
  artifact, which is built from the pinned `ffmpeg-8.0.1-r3` archive.
- Measured the shipped DLL set against the import graph: `ui.exe` normally
  imports `avformat-62`, `avcodec-62`, `avutil-60`, `swscale-9`,
  `swresample-6` and delay-imports `nvcuda.dll` / `nvEncodeAPI64.dll`; nothing
  imports `avdevice-62.dll` or `avfilter-11.dll`, and only `avdevice` needs
  `avfilter`. With only the five imported DLLs beside it, the release binary
  passed `acceptance_smoke.ps1` 7/7 — alive 20/20 s, adapter RTX 3050/Dx12,
  `CPAL audio stream status: true`, `InteropCapability { transport:
  D3D12Win32Handle, cuda_device_ordinal: 0, driver_version: "13.3" }`. Those
  two unused DLLs are 33.8 MiB of the 91.4 MiB archive (37%). Nothing was
  dropped: load-time sufficiency is not proof for the CI-pinned build, so this
  is recorded as a roadmap candidate that must be re-measured there.
- Corrected three inaccurate `README.md` claims and the matching `AGENTS.md`
  command list. The command list said a bare `cargo build` builds "both
  crates": `cargo metadata --no-deps` reports `workspace_default_members` as
  the root package, and after touching `ui/src/main.rs` a bare `cargo build`
  recompiled only `nexir`. The "Known gaps" line said EQ, compression and noise
  reduction were unimplemented, but `src/audio/effects/` provides compressor,
  true-peak limiter, noise reduction, reverb and delay with 118 passing
  `audio::effects` tests in this run, so the gap now reads "no equaliser,
  master bus only". The delay-load bullet's "a machine without NVIDIA hardware
  still runs" was narrowed to the mechanism, because no such machine was used.
- `package_windows.ps1` output is now ignored by `.gitignore`, which also stops
  `Cargo.lock` from being ignored — it is committed and must move with each
  version bump.
- Not run / blocked: publishing. The licence choice in `docs/licensing.md` is
  the owner's, and the manual acceptance pass (Class B audible output, Class C
  desktop interaction, first start with no NVIDIA driver) has not been
  executed. Nothing was merged, tagged, or pushed.
- Restored the 636 `target/overnight-logs` scratch files (6,163,382 bytes) that
  the `cargo clean` in the CUDA checkpoint deleted, back to
  `target/overnight-logs/`. They are untracked and not Cargo's build output.
