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

## Checkpoint - 2026-12-17 (preview A/V offset on playback start)

Reported by the operator: every clip starts with roughly two seconds of silence
with the picture ahead of the sound, on every start rather than once, and a
deleted clip stayed audible after a new clip was added and after a new project.

Two separate defects in the live preview path, both the same mistake: samples
that were never heard were counted as media time.

- **Filler published into the master ring.** `MasterAudioRenderer`'s loop
  published a full block on every iteration whenever the ring had room, padding
  empty source rings with zeros; `has_input` was consulted only by the flush
  branch. The master ring is `1 << 17` samples (65,536 stereo frames, 1.365 s at
  48 kHz), so the pump filled it with silence within a millisecond of Play while
  the decode threads were still opening files.
- **Padding counted by the callback.** `audio_callback` advanced the master clock
  by `output.len() / 2`, the size of the buffer it was asked to fill, rather than
  by the samples `AudioRingBuffer::read` actually returned, and `read` zero-pads
  when the ring is short. The playhead comes from this clock
  (`tick_playhead`), so every zero the callback invented moved the picture
  through media time that was never audible, and the offset never came back.
- Pausing only paused the CPAL stream, so the silent wall was rebuilt between
  pause and resume. That is why it reproduced on every start.
- Deleting a clip went through the "decoders no longer needed" branch, which
  stopped the decoder but never asked for the renderer reset and the re-seek a
  seek performs, so the up-to-1.365 s already mixed into the master ring played
  on while the surviving clips kept their old positions.

Counting only the frames the callback actually read fixes the offset, and on its
own it would have introduced a worse bug: an empty master ring is two different
situations that look identical. Audio that has not arrived yet must not move the
playhead; a stretch of timeline with no audio stream at all is genuinely silent,
and there the silence is real media time. Without distinguishing them a video-only
clip, which has no block to prime the gate with, would freeze after 250 ms and
never move again.

Fixes:

- `src/audio/output_stream.rs`: a new `AudioGate`. Armed on seek and on playback
  start; primed when the renderer publishes its first block that came from a
  source ring, waiting for `written > 0` so an effects chain's preroll cannot
  prime it. While it is unprimed the callback emits silence without draining and
  leaves the clock at the seek target, and the renderer publishes nothing at all
  while no source has data.
- `AudioGate::expects_audio`, which is what separates the two kinds of empty
  ring. The renderer sets it from whether any source ring is registered (one
  atomic store per block, because the callback may not lock a mutex): with no
  source registered the callback treats every frame it hands the device as media
  time, so a video-only clip plays in real time; with a source registered the
  callback advances only by the samples it read, so a decode that has not arrived
  freezes the picture instead of outrunning it. The 250 ms timeout is now the
  backstop for a registered source that never delivers, not the mechanism that
  keeps silent timelines moving.
- `ui/src/app.rs`: a clip that stopped existing sets `force_seek`, which
  re-seeks the survivors to the playhead, clears the master ring, re-seeks the
  clock and re-arms the gate. `stop_playback` pauses the output stream, which its
  play/pause sync could never observe because it clears `playing` and
  `audio_was_playing` in the same statement. When the master renderer fails to
  prepare, the app tells the gate no audio is expected: the renderer is the only
  writer of the master ring, so without it the gate would freeze a preview that
  used to at least play.
- Master ring capacity was deliberately NOT reduced. With the gate in place the
  clock advances only as samples are drained, so queue depth is decode
  look-ahead rather than latency, and shrinking it would only cut the margin
  against an underrun.

Measured, in `a_decoder_later_than_the_gate_timeout_does_not_move_the_clock` (a
source that delivers its first block 800 ms after playback is asked for, with the
callback pumped at a 480-frame cadence):

- Before the fix: the ring recorded 53 padded drains, 25,440 frames = **0.530 s**
  of playhead movement while no sample was audible. The rule is
  `lateness - CLOCK_GATE_TIMEOUT`, at real-time rate and permanent: the 250 ms
  timeout did not bound the damage, it only decided when the damage started.
- After the fix: **0 frames**. The first callback that puts a nonzero sample on
  the wire still finds the clock at the position playback was asked for, so a
  late decoder costs a frozen picture instead of a permanent offset.
- The test fails with only the gate in place and the old `advance` restored,
  which is why both halves of the fix are needed.
- `a_timeline_with_no_audio_keeps_the_picture_in_real_time` holds the other side:
  over 400 ms with no source registered the clock equals the emitted frame count
  exactly, no filler is queued, and the hold returns as soon as a real clip's
  audio is the thing that is missing.

Passed: `cargo test -p nexir --lib` 427/427, `cargo test -p ui` 16/16,
`cargo test --workspace` exit 0, `cargo fmt --check` clean, and
`NEXIR_REQUIRE_NVENC=1 cargo test --workspace` exit 0 with the NVENC export and
flush cases running. Eight new tests in `src/audio/output_stream.rs` (six before,
fourteen now): the callback holds the clock, the ring and the output while
unprimed and releases them when primed; the gate times out and re-arms on reset;
a decoder later than the timeout moves nothing; a silent timeline keeps wall
time; the renderer publishes nothing while its only source ring is empty and
primes on the first real block; `reset()` re-arms and clears the queue; and a
removed source leaves nothing queued while the survivor still plays.

Behaviour this changes on purpose, not yet measured in the UI: a mid-stream
decode stall now freezes the playhead for the length of the stall instead of
slipping it forward and leaving a permanent offset. A stall of seconds therefore
looks like a paused preview rather than a preview running late.

2026-12-19: that sentence is superseded. The hold has since been seen in the UI,
and the freeze that came with a clip that had simply finished is fixed by the
2026-12-19 checkpoint below; a decoder that still owes samples holds the playhead
and now logs why.

NOT measured: the audible result. No loopback capture and no listening test has
been run, so no millisecond figure for the residual A/V offset is claimed here.
The tests close the mechanism; only a capture of the render endpoint or the
operator's ears settle the number.

## Checkpoint - 2026-12-17 (interop log flood)

- `InteropDecodeTargets::decode_into_target` logged a warning and attempted the
  CUDA import again on every frame of a source whose import always fails. On the
  reported AVI that was one `HwTransfer("Import("invalid argument")")` line per
  frame, which buried everything else the session logged. The registry already
  remembered sources known not to be interop-capable (`rejected`), for exactly
  this reason; a target that starts failing had no equivalent.
- A source now latches to the CPU upload path after three consecutive target
  failures (`SourceTarget::target_is_dead`, `TARGET_ERROR_LATCH`), checked before
  any CUDA work is issued and cleared by a success. Three warnings instead of one
  per frame forever, and no import attempted afterwards.
- `a_target_latches_to_the_cpu_path_after_three_failures` pins the rule as a free
  function, the same way `source_geometry_is_interop_capable` is tested, because
  reaching a real import failure needs NVDEC and a source the driver refuses. The
  latch path itself is therefore not exercised against a real failure.

## Checkpoint - 2026-12-19 (preview stopped on its own)

Reported by the operator: playback stopped during preview with no key press, and the transport
still showed pause, which on screen is indistinguishable from a pause. No reason was logged,
because nothing that stops the playhead had a reason to print before this.

Reproduced against the built release with injected input, on a synthetic one-clip project (8.000 s,
`duration_frames` 240): seek first, press Play, and the picture froze at frame 239 (media 7.967 s)
and stayed there for 24 s with `playing` still true; pause and Play did not recover it. Played from
frame 0 it looked alive, because it wrapped at the end forever. A pre-`dce74cf` build of the same
project ran through the same silence and kept looping, which is what moved the diagnosis off the
fixture and onto the clock change.

Mechanism: the playhead is the master clock, and `dce74cf` made that clock advance only by the
samples the callback actually read. After a seek the last block of a clip ends where the audio
really ended, not where the out point is - the decoder declared end of stream at 7.956 s, 7.957 s
and 7.948 s against an 8.000 s out point in three runs. The clock comes to rest one or two frames
short of `duration_frames()`, the end-of-timeline check never fires, and the app draws one frame
forever with `playing` still true. The clock gate was ruled out by measurement rather than by
inference: the stall report read `master ring 0 sample(s), source ring(s) 0 sample(s), gate
primed=true`, so the chain was dry and permitted to move, and nothing told it which was which.

Fixes:

- `src/audio/ring_buffer.rs`: the ring carries the producer's declaration
  (`mark_exhausted` / `is_exhausted`), which `write` and `clear` undo, because a queue emptied and
  told to seek is a fresh start and not a finished one. An empty ring only says the producer is
  behind, and the two cases want opposite things of the playhead.
- `src/audio/audio_decoder.rs`: the decoder declares itself at a clip's out point and at the end of
  the stream, and deliberately not on a demux error - a failed read is not the end of the audio, so
  that case keeps holding the playhead and warns. A decoder that fails to open declares itself from
  the spawn error branch in `ui/src/app.rs`, otherwise a bad file freezes the preview exactly like a
  clip that ran out.
- `ui/src/app.rs`: the playhead follows the audio clock while the chain can deliver, and the wall
  clock carries the picture once every registered decoder has declared itself finished and the
  source rings and the master ring are dry. A decoder that starts after such a stretch re-anchors
  the clock to the playhead, and only the clock moves, so a mid-timeline start keeps the master
  chain's state.
- `ui/src/app.rs`: two rules about `last_tick`, both earned by measurement. The frames the audio
  clock drives re-stamp it, because leaving it alone credited the first wall-driven frame with
  everything since Play: a jump from 12.000 s to 24.1 s in one frame on the gap project. The
  wall-driven branch credits only `frames_due / fps` and keeps the remainder, because stamping
  `now` there left the playhead advancing by `(0.016 * 30) as i64` = 0 frames forever, which
  reproduced the original freeze at frame 239 with the fix supposedly in place.
- `ui/src/app.rs`: the end of the timeline stops playback
  (`stop_playback("reached the end of the timeline")`, clamped to `duration_frames()`) instead of
  wrapping to frame 0, and pressing Play with the playhead at or past the end restarts from frame
  0, in `advance_playhead` so Space, both transport buttons and any later caller share the rule.
- Every path that starts, stops or holds playback now says so: play/pause requested with the frame
  and media position, the stop reason, decoder started/seeked/out point/end of stream plus a
  one-shot demux error, a clip that stopped being active, the CPAL stream error callback, and
  `report_playhead_stall`, which warns once after 500 ms with the clock that drives the playhead,
  the clock position, the decoder count, how many declared themselves finished, and the ring
  levels. It watches `playhead_frame` and re-arms whenever standing still is explained (stopped,
  just started, the frame moved); a first version that watched the audio clock and exempted the
  finished chain reported a deliberate 1.69 s pause as `playhead held ... Nothing asked for a
  pause`, contradicted by the `pause requested` line 1.7 s earlier.

Behaviour this changes on purpose, seen in the UI and not only reasoned about: the preview no
longer loops at the end of the timeline. It stops, pauses the output stream and leaves the playhead
at `duration_frames()`, and Play from there starts over at frame 0. Pressing Play at the end before
that rule existed was measured to be inert - `00:00:08:00` unchanged at +1.5 s, +4.5 s and +7.5 s,
no `play requested` line, and a second identical stop line in the log.

Passed: `cargo fmt --check` clean; `cargo test -p nexir --lib audio::` 138 passed; `cargo test
--workspace` exit 0 with 428 lib + 3 + 4 bin + 16 ui = 451 passed, 0 failed, 0 ignored, 0 skipped;
`cargo build -p ui --release --locked` exit 0. Verified by running the built app with injected
input rather than by an automated test, because the defect needs both playhead drivers and a real
device: play from frame 0 stops once at frame 240; seek to frame 7 then play stops at frame 240
after the decoder declared end of stream at 7.956 s; the gap project (12 s clip, 2 s gap, 12 s
clip) crosses the gap in real time at about 101 frames per 3.4 s of wall with the second decoder
seeking to source pts 0 at timeline pts 1260000 rather than a mid-file pts, and stops at frame 780;
pause at frame 129, hold 6.63 s, resume, zero stall warnings; Play at the end restarts and stops at
the end again; Play from frame 0 does not log a restart. Wall and media agreed to the frame
(+1.87 s showed `01:26`, +5.23 s showed `05:07`).

NOT proven: the stall warning's positive path. It fired zero times in every passing run, which is
what those runs wanted, and nothing has shown it would fire for a freeze other than the ones this
change removed; forcing one needs a test hook in the app or the operator's AVI. NOT measured: the
audible A/V offset - no loopback capture and no listening test, so nothing here is a sync number.

## Checkpoint - 2026-12-19 (LGPL FFmpeg switch and v0.1.3 licensing)

The owner chose option (b) in `docs/licensing.md`: switch the release to an LGPL
FFmpeg shared build and keep Nexir proprietary ("All rights reserved"). All of
this is on branch `release/0.1.3`, uncommitted at the time of writing.

- **Baseline.** `cargo test --workspace` on the untouched tree (GPL FFmpeg):
  `nexir` lib 428, `audio_dsp_bench` 3, `bench` 4, `ui` 16, doc-tests 0 -> 451
  passed, 0 failed, 0 ignored.
- **Pinned archive.** `release.yml` now pins
  `ffmpeg-8.0.1-r3_x64-windows-shared-lgpl-develop.zip` from
  `System233/ffmpeg-msvc-prebuilt` tag `ffmpeg-8.0.1-r3`, SHA-256
  `4a84ba543272d275060d67eadb9c0addea7360683b55d0822154881372619e43` (502,541,831
  bytes), recomputed locally and equal to the digest GitHub publishes for the
  asset. The `-develop` variant is required because only it ships `include/` and
  `lib/*.lib` for `build.rs`; the plain `shared-lgpl.zip` is a runtime-only drop.
  All seven DLL names are unchanged between the GPL and LGPL archives, so neither
  packaging script's DLL list needed editing.
- **Dev machine.** `C:\ffmpeg` swapped to the same LGPL build (old tree renamed
  to `C:\ffmpeg-gpl-8.0.1-r3-backup`, not deleted). `ffprobe -version` on it
  reports `--enable-version3`, `--enable-libopenh264`, `--enable-nvenc`,
  `--enable-amf`, and no `--enable-gpl`, `libx264` or `libx265`.
- **What the LGPL build actually contains, measured** (`ffprobe -encoders`
  etc. diffed against the GPL build):
  - `libopenh264` **is** present and `avcodec_find_encoder(AV_CODEC_ID_H264)`
    returns it — `ffmpeg -c:v h264` resolves to `libopenh264`. HEVC default
    resolves to `hevc_amf`. The earlier note in `docs/licensing.md` that the
    lookup "returns null" was wrong: the LGPL archive bundles OpenH264.
  - All `*_qsv` encoders/decoders and `*_cuvid` decoders are **gone** (built
    without `--enable-libvpl` / `--enable-cuvid`). Intel QSV export is therefore
    unavailable in the pinned build, and NVDEC decode is unavailable too — the
    2026-12-20 correction below supersedes the earlier "via the generic
    `AVHWDeviceContext` path" note. NVENC, AMF, D3D11VA/D3D12VA (in the
    libraries; not wired into Nexir's decode path), Vulkan, libvpx (VP9), libaom /
    libsvtav1 (AV1) and ProRes are present.
  - Dropped relative to GPL: `libx264*`, `libx265`, `libkvazaar`, `librav1e`,
    `libxvid`, all `*_vaapi`, `h264_d3d12va`, `av1_d3d12va`, muxers
    `chromaprint`/`pdv`, demuxers `avisynth`/`dvdvideo`/`hxvs`/`jpegxs_pipe`/
    `webp_anim`, protocol `rist`, and a few niche decoders. None is used by Nexir.
- **No silent software H.264/HEVC.** `VideoCodec::display_name` and
  `VideoCodec::requires_hardware_encoder` added (`src/export/job.rs`);
  `VideoEncoder::open` now returns `EncodeError::HardwareEncoderRequired { codec,
  probed }` instead of reaching `avcodec_find_encoder` for H.264/H.265, so it
  never falls back to OpenH264 even though FFmpeg offers it. `EncodeError` and
  `ExportError` gained `Display`; the UI shows `{e}` instead of `{:?}`. ProRes and
  VP9 still encode on the CPU. The stale "minimal libx264 context" comments on
  `CudaNvenc`/`Muxer` were corrected.
- **Licence files.** Added `LICENSE` (proprietary), `THIRD_PARTY_NOTICES.md`
  (FFmpeg source reference with archive name + SHA-256 + full configure line,
  367-crate Windows licence table measured from `cargo metadata
  --filter-platform x86_64-pc-windows-msvc`, Roboto Apache-2.0, NVIDIA headers),
  `license = "LicenseRef-Proprietary"` in `Cargo.toml`/`ui/Cargo.toml`, a
  `## Licence` section in `README.md`. Both `release.yml` and
  `package_windows.ps1` copy `LICENSE` (as `LICENSE.txt`), `THIRD_PARTY_NOTICES.md`
  and `FFMPEG_LICENSE.txt` into the ZIP, and both refuse to package a DLL whose
  `avcodec-62.dll` string contains `--enable-gpl`, `--enable-nonfree`, `libx264`
  or `libx265`.
- **Test-time licence guard.** `io::ffi::avutil::license()` / `configuration()`
  wrap `avutil_license` and `avutil_configuration`;
  `the_loaded_ffmpeg_build_is_the_lgpl_one` fails the test run if the DLL that is
  actually loaded is a GPL build (both are named `avutil-60.dll`, so the file name
  cannot be trusted). (`av_version_configuration` does not exist in FFmpeg 8.0.1 —
  it failed to link and was replaced after checking `libavutil/avutil.h`.)
- **Passed on the LGPL build:** `cargo fmt --all -- --check` exit 0;
  `cargo build --workspace` exit 0 (3 pre-existing warnings only);
  `cargo test --workspace`: `nexir` lib **432** passed (428 + 4 new), 0 failed,
  0 ignored; `audio_dsp_bench` 3; `bench` 4; `ui` 16; doc-tests 0 -> **455 passed,
  0 failed, 0 ignored**. Key cases: `nvenc_export_matches_pattern`,
  `nvenc_export_is_correct_across_resolutions_and_codecs`,
  `nvenc_flush_emits_every_frame_for_short_exports`,
  `hdr10_export_carries_10bit_pq_pixels`, `cpu_export_decodes_to_the_source_pattern`,
  `media_compatibility_matrix_imports_decodes_and_seeks`,
  `decode_interop_matches_cpu_path`, `export_interop_decodable_and_faster`,
  `the_loaded_ffmpeg_build_is_the_lgpl_one`, and the new
  `export::video_encoder::tests::*`. **Correction 2026-12-20:**
  `decode_interop_matches_cpu_path` and `export_interop_decodable_and_faster` were
  not actually exercised in that run — both early-return when `VE_TEST_FILE` /
  `VE_TEST_FILE_4K` is unset (the latter is a stub regardless), and the compat
  matrix silently skipped 4 of 9 rows because the LGPL build has no `libx264`/
  `libx265`. See the 2026-12-20 decode-negotiation checkpoint.
- **ZIP rehearsal.** `package_windows.ps1` exit 0, ZIP
  `nexir-x86_64-pc-windows-msvc.zip` (53,408,452 bytes) with 12 entries: `nexir.exe`,
  seven DLLs, `README.txt`, `LICENSE.txt`, `THIRD_PARTY_NOTICES.md`,
  `FFMPEG_LICENSE.txt`. Extracted and re-checked independently: the ZIP's
  `avcodec-62.dll` contains none of `--enable-gpl`/`--enable-nonfree`/`libx264`/
  `libx265` and does contain `--enable-version3`; the seven DLLs hash-match
  `C:\ffmpeg\bin`. The script now prints `Verified the FFmpeg build reports an
  LGPL configuration`.
- **Second round (2026-12-20):** the owner's follow-ups are implemented: asset
  renamed to `nexir-windows-x86_64.zip` (updater tests + workflow legacy-name
  guard), `v0.1.3` release body tells pre-0.1.3 users to reinstall, `epaint`'s
  OFL-1.1/UFL-1.0 texts vendored in `licenses/` and bundled into the ZIP,
  `release.yml` gained a non-publishing `workflow_dispatch` dry run, README lists
  only NVENC and AMF as supported hardware encoders, the five stale GPL DLLs in
  `target\release` were deleted, and the FFmpeg extra libraries were audited from
  the archive's `vcpkg.spdx.json`, `copyright`, `vcpkg_abi_info.txt` and vcpkg /
  upstream licence files: no GPL-only library is enabled; LensFun is **LGPL-3.0**
  and libbluray **LGPL-2.1-or-later** (the earlier GPL claims were wrong and are
  corrected in `THIRD_PARTY_NOTICES.md` §1). `avutil_license()` returns
  `LGPL version 3 or later`.
- **Not run:** publishing/tagging/pushing/merging (not asked for); CI itself
  (the workflow was not executed — only its PowerShell steps were mirrored
  locally, including the `workflow_dispatch` dry run, which was not triggered);
  the live GUI with the packaged ZIP (`acceptance_smoke.ps1` not run this time).
  Legal review of the LGPL/MPL static-library relinking point remains
  recommended (`THIRD_PARTY_NOTICES.md` §1 and §6).

## Checkpoint - 2026-12-20 (imported video was grey and stuttering)

Reported by the owner after the LGPL switch: importing `sonn.mp4` /
`04.10.2026_18.50.41_REC.mp4` showed a grey Player frame, audio was fine, and
starting playback stuttered. The log carried
`Device type d3d11va expected for hardware decoding, but got cuda.` plus
`Failed setup for format d3d11va_vld` on every frame and
`HwTransfer("Import(\"invalid argument\")")` per source.

- **Root cause (measured, not inferred).** `--enable-cuvid` is GPL, so the pinned
  LGPL archive has no CUDA hwaccel for the native decoders — `ffmpeg -decoders`
  lists ten `*_cuvid` entries in the GPL backup build and none in `C:\ffmpeg`.
  `probe_hardware_device` still created a CUDA device successfully and
  `Decoder::open` attached it, so FFmpeg negotiated software NV12 while
  `Decoder::hw_type` reported `Cuda`. `emit_frame` then called
  `av_hwframe_transfer_data` on a system-memory frame and every frame failed with
  EINVAL; `IoLayer::decode_blocking` swallowed the error in `.ok()`, so nothing
  reached the frame cache (grey) and the upload node was suppressed as if the clip
  were interop. The stutter had a second, independent cause: `hw_type != None`
  skipped `avcodec_set_thread_count(ctx, 0)`, so the software decode ran single
  threaded on top of the per-frame negotiation failure.
- **A/B evidence.** `examples/g1_decode_probe` (same code path as production:
  `Decoder::open(.., true)` then `decode_into(.., None)`) on `sonn.mp4`, one
  binary, DLLs swapped: LGPL `CPU round-trip FAILED — HwTransfer("Invalid
  argument")`; GPL backup `1.09 ms/frame` CPU and `0.62 ms/frame` interop. After
  the fix, on LGPL: `0.21 ms/frame`, no `Attached hardware decoder` line, and the
  interop arm reports `skipped — no CUDA decoder attached (hw_type=None)`.
- **Fix.** `probe_hardware_device(codec)` now skips any device type the codec does
  not advertise as a `HW_DEVICE_CTX` hw_config, via a new
  `avcodec_supports_hw_device()` shim over `avcodec_get_hw_config`. Because only
  CUDA feeds the interop path, the Windows preference list is CUDA alone:
  D3D11VA/D3D12VA stay out until a hardware-frame bridge exists, rather than
  silently becoming a third decode path. A second latent bug was fixed in the same
  place: `HwDeviceType::ffi_value()` hardcoded `D3D11Va = 11` and `D3D12Va = 13`,
  which in this FFmpeg are `VULKAN` and `AMF` (the real values are 7 and 12);
  values are now resolved by name through `av_hwdevice_find_type_by_name`. It was
  invisible only because CUDA always won the preference order.
- **New tests** (`src/tests/hw_decode_negotiation.rs`):
  `probed_device_is_always_one_the_codec_advertises`,
  `hw_device_type_values_round_trip_through_libavutil`, and
  `decoder_without_a_usable_hwaccel_still_decodes_frames_with_threads` (encodes an
  H.264 fixture with `libopenh264`, which the LGPL build does ship, decodes it
  through the production CPU path and asserts frames arrive and the software
  decode is threaded). Verified to fail on the unfixed code: the first reports
  `H.264: probe chose Cuda, but the codec does not advertise a HW_DEVICE_CTX
  config for it`, the third `decode_into failed with hw_type=Cuda: HwTransfer("Invalid argument")`.
- **Test-gap follow-ups still open.** The compat matrix still cannot encode its
  H.264/HEVC rows on the LGPL build (`libx264`), and the CUDA interop tests remain
  env-gated and therefore unevidenced on the shipped build.
- **CPU decode throughput at 4K (measured 2026-12-20, LGPL build, 12 logical
  cores, release).** The only real 4K file on the machine was `1313.mp4`
  (3840x2160 H.264, 7.8 Mb/s, 30 fps); the 4K HEVC and other 4K H.264 clips were
  generated with `libopenh264` / `h264_nvenc` because the LGPL build has no
  `libx264` and there was no real 4K HEVC sample. `examples/g1_decode_probe`
  (`G1_FRAMES=900`) over whole clips, decode + copy into the staging buffer,
  median per frame / whole-file effective:
  real 4K30 H.264 `1313.mp4` 3.17 ms = 315 fps median (365 frames in 1356.33 ms
  = 269 fps); 4K30 H.264 `libopenh264` 12 Mb/s 2.82 ms = 355 (288 frames in
  917.70 ms = 314 fps); 4K30 HEVC `hevc_nvenc` 8 Mb/s 3.77 ms = 265 (345 frames
  in 1421.82 ms = 243 fps); 4K60 H.264 `h264_nvenc` 25 Mb/s 3.51 ms = 285
  (706 frames in 2602.46 ms = 271 fps); 4K60 HEVC `hevc_nvenc` 25 Mb/s 3.75 ms =
  267 (704 frames in 2874.76 ms = 245 fps).
  `bench --media` on 2 s 4K fixtures (the `cam_4k30`/`cam_4k60` inputs were the
  hand-generated `libopenh264` / `h264_nvenc` files; `ensure_fixture` reuses an
  existing file), three runs, min-max: `cam_4k30` Decode 225.8-281.8, Render
  (upload+graph) 183.4-200.9, E2E (decode+render+NVENC) 91.0-110.1 fps;
  `cam_4k60` Decode 201.7-235.6, Render 188.1-204.3, E2E 94.9-111.7 fps. All are
  above the 60 fps 4K60 playback need (slowest decode 201.7 fps = 3.3x headroom);
  README requirements state that decoding is CPU-only and give these ranges with
  the core-count / bitrate caveat, and does not claim 4K is not real-time
  because on the measured machine it is.
- **Verification.** `cargo fmt --all -- --check` exit 0; `cargo test --workspace`:
  nexir lib **435** passed (+3), `audio_dsp_bench` 3, `bench` 4, `ui` 19, doc-tests
  0 -> **461 passed, 0 failed, 0 ignored**. NVENC/CUDA regression check against the
  GPL backup DLLs: `CPU round-trip 0.85 ms/frame`, `GPU interop 0.65 ms/frame`,
  unchanged. Not run: the live GUI on the owner's machine (the reported symptom is
  fixed at the decode layer and measured there, but the desktop acceptance pass was
  not re-executed), CI, publishing.

## Open issues

Recorded 2026-12-17 unless dated otherwise. None of these is fixed. Recorded so they are not
carried as resolved.

- **OPEN - a deleted clip stayed audible across a new clip and a new project.**
  The queued-tail mechanism is fixed (a removal now forces the re-seek that clears
  the master ring), but the operator's description is of a ghost longer than the
  1.365 s that can be queued and one that survived New Project, and no mechanism
  for that was found: `desired` is rebuilt from `query_active` every frame,
  pausing stops every decoder, and `new_project` calls `stop_playback`. Two
  unproven candidates remain - a leftover audio clip on another track, and the
  silent wall plus queued tail reading to the ear as one long ghost. Needs the
  session reproduced with the timeline visible, or the autosave file from it.
  **Not claimed fixed.**
- **OPEN - the AVI's `Import("invalid argument")`.** Root cause unknown; only the
  log flood is fixed. The candidate is a pitch or stride mismatch on the imported
  D3D11 texture for that container's geometry, which is a hypothesis and not a
  finding: it needs the file, and the file is not on this machine. The latch also
  hides the per-frame evidence, so a diagnosis needs the latch temporarily
  lifted. **2026-12-20:** the identical error reproduced on plain MP4s after the
  LGPL switch, but that turned out to be a different root cause - a CUDA device
  attached to a codec with no CUDA hw_config (see the decode-negotiation
  checkpoint) - so this AVI item stays open and is not the same bug.
- **OPEN - a mid-stream decode stall now freezes the playhead.** Deliberate, and
  a consequence of counting only frames the callback actually read: previously
  the stall slipped the playhead forward by the stall and left a permanent offset.
  The half that was open - what the preview does when the playhead holds for
  seconds - was answered on 2026-12-19 by the reproduction in the checkpoint above:
  it keeps presenting the last frame and reads exactly like a pause, which is why
  the hold now warns after 500 ms and why a chain that has finished is no longer
  held at all. What is still open is the stall itself: a decoder that is registered
  and owes samples holds the picture for as long as it owes them.
- **OPEN - 2026-12-19 - a clip's audio ends short of its out point after a seek.**
  Raw measurements, three runs: the decoder declared end of stream at 7.956 s,
  7.957 s and 7.948 s for an 8.000 s out point, and the headless probe stopped the
  clock 38-49 ms short of the out point after a seek while the pre-`dce74cf` clock
  ran past it. Harmless to playback now, because the wall clock carries the last
  frames and the end stops on purpose, but it is a real shortfall in the decoder's
  seek bookkeeping. Not investigated: which samples the seek target drops, and
  whether the out point should be read as inclusive.
- **OPEN - the audible A/V offset is unmeasured.** Class B of
  `docs/acceptance/physical-playback-harness.md` has never been executed on any
  version, so there is no before-or-after number for this fix, only the mechanism
  tests above.
- **FIXED - 2026-12-20 (was: an installed v0.1.2 will update itself into a mixed bundle).**
  `install_version` with `bin_name("nexir")` extracts only `nexir.exe` from the
  release ZIP, so a v0.1.2 machine accepting v0.1.3 would have kept the *old GPL*
  FFmpeg DLLs. Fix implemented: the v0.1.3 asset is named
  `nexir-windows-x86_64.zip` (`ui/src/self_update.rs`, `release.yml`,
  `package_windows.ps1`); `select_update`'s exact-name match makes old clients
  report "up to date", and the workflow refuses the legacy name. The v0.1.3
  release text tells v0.1.2 users to download the new ZIP. v0.1.1 and v0.1.2
  assets are left untouched. The five stale GPL DLLs in `target\release` that
  could shadow the LGPL ones during local builds were deleted.

## Checkpoint - 2026-12-22 (text clips were missing from exported video; v0.1.4)

- **FIXED - exported video showed a solid green box where a text clip was
  drawn, while the preview showed the glyphs.** Root cause:
  `ExportRenderer::ensure_graph` (`src/export/renderer.rs`) branched on still
  images, interop clips and YUV video but had no `ClipKind::Text` branch, so a
  text clip fell through to the YUV path. The scheduler never decodes a text
  clip and leaves `texture_slot: 0` on its placeholder entry, `YuvUploadNode`
  uploaded the zero-filled slot-pool buffer, and `YuvToRgbNode` converted the
  zeros to RGB: the text rectangle decoded as flat (0,82,0) green.
- **One code path for preview and export.** The per-clip text branch now lives
  in the engine as `render::text_cache::add_text_source_node` (plus
  `TextKey::from_kind`), and both the preview graph (`ui/src/app.rs::
  compile_export_graph`) and the export renderer call it. The text raster
  (`rasterize_text` -> `TextCache` -> `TextUploadNode`) was already in the
  engine; what was duplicated was the source selection, and preview and export
  now share that too. `add_effect_chain` takes explicit width/height so the
  text clip's raster size feeds the effect chain in export exactly as `clip_w`
  / `clip_h` do in the preview.
- **Recompile keying.** `ClipSignature` gained `text: Option<TextKey>`. The
  raster is baked into the upload node's staging buffer at compile time, so
  without it an edit to the words, colour, stroke colour or padding of a clip
  whose box keeps the same pixel size would hit the graph cache and export the
  stale raster for the rest of the clip.
- **Tests (failed before the fix, pass after).**
  `src/tests/export_validation.rs`: a real video clip (generated with the
  crate's own export path) on V1 and a text clip on V2 with non-default
  content, font size, glyph colour, stroke colour and width, background colour
  and padding, animated across the frame with `PositionX` keyframes. Every
  decoded frame is compared against `rasterize_text`'s own output (glyph,
  stroke and box classes, plus the bare video outside the box and a check for
  zero-fill green):
  `text_over_video_export_renders_glyphs_h264_ffmpeg_encoder`,
  `text_over_video_export_renders_glyphs_hevc_ffmpeg_encoder`,
  `text_over_video_export_renders_glyphs_nvenc_zero_copy` (H.264 + H.265 on
  the zero-copy `CudaNvenc` path; both ran on this machine). Before the fix
  all three failed with `zero-fill green pixels 9823` and 0/446 glyph pixels
  matching; after it every frame matched 446/446 glyph, 1729/1729 stroke and
  7648/7648 box samples on all four codec/encoder combinations. One unit test,
  `export::renderer::tests::clip_signature_carries_text_identity_even_when_size_is_unchanged`,
  pins the signature.
- **Divergence report (not changed, flagged only):**
  - Still images: preview uses `ui/src/image_still.rs`, export uses
    `src/render/still_image.rs` - two byte-identical copies (~250 lines) of the
    same cache/upload node, including the "all-transparent image is forced
    opaque" rule. A future fix to one will not reach the other.
  - Preview-only effect gating: preview skips blur when `blur_radius <= 0.1`,
    sharpen when `sharpen_amount <= 0.001`, vignette when
    `vignette_intensity <= 0.001`, and colour correction when all four values
    are at identity; export runs the nodes whenever the `*_enabled` flag is
    set. For a clip with an enabled effect at a zero/identity value the export
    burns a pass the preview skips (no pixel difference expected at identity,
    but the graph shape differs).
  - Preview composite has a fixed 8 clip slots, export allocates exactly the
    active clip count (min 1).
  - Preview HDR handling is one-way HDR->SDR to the SDR viewport; export is
    job-driven (by design).
- **Verification:** `cargo fmt --all --check` clean; `cargo test --workspace`
  passed 439 (nexir lib, including the 3 new text-export tests + 1 new
  signature test) + 3 (`audio_dsp_bench`) + 4 (`bench`) + 19 (`ui`) + 0
  doctests with 0 failures and 0 skipped. Clippy was run and still fails on two
  pre-existing lints outside this change (`src/export/engine.rs:849`
  `never_loop`, `src/io/ffi/hw_accel.rs:150` `not_unsafe_ptr_arg_deref`); no
  clippy finding in the files touched here. Not pushed, tagged or merged: this
  ships as v0.1.4 after owner approval.
- **Manual check against a real user clip** (a temporary copy of the harness,
  not left in the tree): `OSUR.mp4`, 1920x1080 h264, as the V1 clip with the
  same text clip on V2, exported on the zero-copy NVENC path. Frames 0, 3 and 5
  each matched the preview raster 446/446 glyph, 1649/1729 stroke (95.4%) and
  7588/7648 box (99.2%) interior samples, with the best fit within one pixel of
  the origin the transform predicts. The stroke/box misses are the pixels the
  real, high-contrast picture puts right at the box edge, not a rendering
  difference: the generated mid-grey fixture scores 100%.
- **Gap this surfaced (not fixed):** the still-image export path
  (`renderer.rs:312`) has no pixel-level test at all - the text tests above are
  the only clip-kind preview/export pixel parity tests in
  `src/tests/export_validation.rs`. The still-image branch was reviewed against
  the preview branch and matches it (same `is_still_image` decision, same
  sRGB colour transform), so this is a test gap, not a known divergence.

## Checkpoint - 2026-12-23 (v0.1.4 release preparation)

- Version: `[workspace.package].version` moved 0.1.3 -> 0.1.4 and
  `cargo update --workspace --offline` changed exactly the two `Cargo.lock`
  version lines (`nexir` and `ui`). `cargo metadata --no-deps --format-version
  1` reports `nexir 0.1.4` and `ui 0.1.4`.
- New docs: `docs/release-notes/v0.1.4.md` (text-export fix, green-box symptom,
  v0.1.3 users get the in-app update under the same asset name, known issues
  carried over from v0.1.3) and `docs/acceptance/v0.1.4.md` (manual checklist
  including exporting text over video and checking the text visually). README
  updated where it named v0.1.3 as the current release / example version; the
  pre-0.1.3 warning stays historical.
- Verification: `cargo fmt --all --check` clean; `cargo test --workspace` 439
  (nexir lib) + 3 (`audio_dsp_bench`) + 4 (`bench`) + 19 (`ui`) + 0 doctests
  passed, 0 failed, 0 ignored, rebuilt with the 0.1.4 version in the test
  binaries.
- Pushed and opened as PR #6 (base `main`, head `fix/export-text-clips`, two
  commits: the fix and this release-prep commit). Not merged, tagged or
  published as of this checkpoint; the next checkpoint records the release.
- "Release Windows" dry run (`workflow_dispatch`, run 51357899566, commit
  `86d48e4`): success, published nothing. Artifact
  `nexir-windows-x86_64-dryrun` holds `nexir-windows-x86_64.zip`, 54,875,377
  bytes, SHA-256
  `1f22ce85d4ce8b4df078d035b0aab8c8e2d2391f93d1f3fe4cfe733f595b4489`
  (re-downloaded and re-hashed locally; matches the run summary). 14 entries:
  `nexir.exe` 22,725,120 (v0.1.3: 22,703,104), 7 FFmpeg DLLs, `README.txt`,
  `LICENSE.txt`, `THIRD_PARTY_NOTICES.md`, `FFMPEG_LICENSE.txt`, `OFL-1.1.txt`,
  `UFL-1.0.txt`.
- The in-app updater replaces `nexir.exe` only, so the DLLs must not move
  between v0.1.3 and v0.1.4. Compared every file in the dry-run ZIP against
  the published v0.1.3 asset (`sha256:e574bdc9f5a6ba60f8157f67779c1a951e0f4dcc78c85e806ac310f0cea3fe3c`,
  54,885,288 bytes, matching GitHub's own asset digest): all 7 DLLs and all 6
  text files are byte-identical. `avcodec-62`
  `2fe188e24d68…`, `avdevice-62` `aed42eb41dbe…`, `avfilter-11` `10f026fd2f1a…`,
  `avformat-62` `a18bb4de4222…`, `avutil-60` `f4e3970ebae0…`, `swresample-6`
  `e6e2d9c4472d…`, `swscale-9` `1060f5bafb7d…`. The artifact's own
  `avcodec-62.dll` was re-scanned: no `--enable-gpl`, `--enable-nonfree`,
  `libx264` or `libx265`, and it reports `--enable-version3`.

## Checkpoint - 2026-12-23 (v0.1.4 released)

- Merged and published. PR #6 merged into `main` as merge commit `0d8ea5e`
  (parents `8657bba` and `dc22eab`). Annotated tag `v0.1.4` (tag object
  `d7973d8`, message `Nexir v0.1.4`) created on that merge commit and pushed
  once. No retag and no tag reuse.
- "Release Windows" tag run 51376658506 (`push`, head `0d8ea5e`): success,
  `windows` job 5m50s. Tag/version match, pinned FFmpeg checksum, LGPL scan,
  build, packaging and the asset-content check all passed, the two
  `workflow_dispatch`-only steps skipped as intended, and "Publish GitHub
  release" published the release. Only annotation: Node 20 deprecation warnings
  from `actions/checkout` and `softprops/action-gh-release`.
- Published asset: one asset, `nexir-windows-x86_64.zip`, 54,875,380 bytes,
  SHA-256 `dbaf010d7fc83077c83bc07aa1a398e8b2c4094b92c8d23e825837667f4cf6ea`
  (downloaded and re-hashed locally, matches GitHub's own asset digest). Same 14
  entries as the dry run. Re-verified file by file against the published v0.1.3
  asset: all 7 FFmpeg DLLs and all 6 text files are byte-identical - the hashes
  recorded in the previous checkpoint still hold - and only `nexir.exe` moved,
  22,725,120 (v0.1.3: 22,703,104). The `avcodec-62.dll` read out of the
  published ZIP was re-scanned: no `--enable-gpl`, `--enable-nonfree`,
  `libx264` or `libx265`, and it reports `--enable-version3`.
- **The published ZIP does not hash equal to the dry-run ZIP** (measured, not
  assumed): dry run 54,875,377 / `1f22ce85…`, published 54,875,380 /
  `dbaf010d…`. `Compress-Archive` stores each entry's file timestamp, and
  `nexir.exe` is relinked on the tag's commit - same 22,725,120 bytes, different
  content (dry run `2580fa70…`, published `2d0faeaa…`). Every DLL and text file
  is identical between the two archives, so this is a packaging artifact, not a
  content change, and the two archives can only collide if every entry's
  timestamp and bytes collide. Acceptance must therefore compare the downloaded
  ZIP with the **published asset's own SHA-256**, never with the dry-run
  summary; `docs/acceptance/v0.1.4.md` step 2 now says so, and README's
  publishing checklist records it so the next release does not rediscover it.
- **The workflow does not publish `docs/release-notes/<tag>.md`.**
  `.github/workflows/release.yml` sends a hardcoded body plus
  `generate_release_notes: true`, which is exactly what v0.1.3 published. The
  v0.1.4 notes were added to the live release body after the run with
  `gh release edit --notes-file`, verbatim except the file's "Draft release
  notes. Not published." line, which is false once published. Asset untouched
  (identical digest and `createdAt`); nothing was deleted or replaced. The
  updater is unaffected because `ui/src/self_update.rs` reads release versions
  and asset names, never the body. Making the workflow read the notes file is
  the real fix and is recorded as a candidate, not done here.
  *(Fixed later the same day: `release.yml` now assembles the body from
  `docs/release-notes/<tag>.md`; see the later 2026-12-24 checkpoint. The published
  v0.1.4 body was not edited again.)*
- Not verified: live GUI acceptance on the owner's machine, audible output
  (Class B), desktop interaction (Class C); see `docs/acceptance/v0.1.4.md`.
  *(Partly answered on 2026-12-25, when the owner ran that checklist against the
  published asset: Class A `measured`, step 5 `partially measured`, everything
  audible still unverified. See the "owner acceptance of v0.1.4 on the published
  artifact" checkpoint below.)*

## Checkpoint - 2026-12-24 (Theme G hygiene: the dead-code warnings and the inert delay-load flag)

- Both open Theme G items that needed no owner decision are closed; the
  `CHANGELOG.md` item stays open. Worked on `main` at `d8e0e0d`.
- Before, measured on `cargo check -p nexir --lib`: three warnings, naming four
  items - `true_peak_limiter.rs:58:19` "methods `phase_sum` and `coefficient`
  are never used", `true_peak_limiter.rs:101:15` "function
  `measure_true_peak_4x` is never used", `engine.rs:1027:4` "function
  `process_master_audio_effects` is never used" ("`nexir` (lib) generated 3
  warnings").
- Resolution: `#[cfg(test)]`, not deletion and not `#[allow(dead_code)]`. Every
  one of the four is referenced only from a `#[cfg(test)]` module of the same
  crate - `phase_sum` and `coefficient` from `interpolator_has_unity_dc_and_
  detects_inter_sample_peak` and `prototype_is_symmetric_and_finite`,
  `measure_true_peak_4x` from three limiter tests, and
  `process_master_audio_effects` from the three `export::engine` master-export
  tests - so deleting them would delete tests and an `#[allow]` would keep
  compiling code no shipped path reaches. Gating keeps the tests and drops the
  code from the non-test library, and each item now says why in its doc comment.
  All four are private or `pub(crate)`, so no public API moved. Matches the
  existing house pattern (`set_time_immediate` in `src/audio/effects/delay.rs`).
- After: `cargo check -p nexir --lib` and `cargo build -p ui --release` both
  report no warnings. `cargo test -p nexir --lib
  audio::effects::true_peak_limiter` 14/14 and
  `cargo test -p nexir --lib export::engine` 3/3 passed with the gated helpers
  compiled in; the lib test binary still holds 439 tests. `cargo fmt --all --
  --check` exit 0.
- `/DELAYLOAD:nvenc.dll` removed from `.cargo/config.toml`. It had been added on
  2026-07-08 (`9cca5bf`) and was never removed. Nothing imports that DLL:
  `build/nvidia-encode.def` declares `LIBRARY nvEncodeAPI64.dll` and
  `build/cuda.def` declares `LIBRARY nvcuda.dll`, and `dumpbin /dependents` on
  the release binary linked without the flag lists exactly
  `nvcuda.dll` and `nvEncodeAPI64.dll` as delay-load dependencies and no
  `nvenc.dll` - the same set the pre-change binary (built 2026-12-20, config
  last touched 2026-12-16) showed. `README.md` already named only the two real
  flags.
- Link-level re-verification after the removal: debug and release `ui` both link
  clean, and `acceptance_smoke.ps1 -Seconds 15 -Profile debug` passes 7/7 -
  alive 15/15 s, adapter NVIDIA GeForce RTX 3050/Dx12, `CPAL audio stream
  status: true`, `InteropCapability { transport: D3D12Win32Handle,
  cuda_device_ordinal: 0, driver_version: "13.3" }`, startup completed, no
  crash report, no audio failure. So the delay-load path that the two remaining
  flags carry still resolves CUDA.
- Not measured: audible output (Class B) and desktop interaction (Class C), and
  no CI release run was triggered by this change.

## Checkpoint - 2026-12-24 (release notes drive the release body; first CI workflow)

- Two release-tooling defects closed: `.github/workflows/release.yml` now builds
  the release body from `docs/release-notes/<tag>.md` on the tagged commit, and
  `.github/workflows/ci.yml` is the repository's second workflow and its first
  that runs on ordinary changes. Worked on `main` at `5f41355`.
- Behaviour of the pinned publish action was read from the pinned commit, not
  assumed. `softprops/action-gh-release` at `3bb12739c298aeb8a4eeaf626c5b8d85266b0e65`
  accepts `body_path` (its `action.yml` input list at that SHA), reads it with
  `readFileSync(path, 'utf8')` in `src/util.ts::releaseBody`, and in
  `src/github.ts` keeps `generate_release_notes`, calls the notes API, then sets
  `generate_release_notes = false` and appends the generated list to whatever body
  it was given. Two consequences, both relied on here: the body file must not
  contain the generated "What's Changed" list itself or it would appear twice, and
  a workflow-supplied body is no longer needed at all.
- New step "Assemble the release body" (`push` only, runs before publish) fails
  the run when `docs/release-notes/<tag>.md` is missing, when any line still reads
  "Draft release notes", or when the first line is not a `# ` title containing the
  tag, and otherwise writes `release-body.md` as the notes followed by
  `docs/release-notes/upgrade-notice.md`. That notice file holds the two
  paragraphs previously hardcoded in the workflow, verbatim, and is the file to
  delete when no install older than 0.1.3 needs them. Publish now passes
  `body_path: release-body.md` instead of `body:`. (Both parts of this moved in the
  2026-12-25 checkpoint below: the checks are a separate step that runs before the
  build, and "any line still reads" turned out to mean only an undecorated line.)
- Resulting body order: notes file, upgrade notice, then the generated
  "What's Changed" list. Before this change the order was: workflow boilerplate,
  generated list - and the notes file was never read. The live bodies confirm it,
  read with `gh api`: v0.1.2's is only the generated list, v0.1.3's is the
  boilerplate followed by the generated list.
- The assembly script was executed locally, extracted from the YAML with PyYAML so
  what ran was the step's own text, in five cases. Happy path: `release-body.md`
  byte-identical to notes + blank line + notice + trailing newline, 4696 bytes, no
  BOM, LF only, non-ASCII characters preserved. Missing file, draft marker and a
  title naming the wrong version each exit non-zero. Without `upgrade-notice.md` the
  body is the notes alone (4108 bytes). Correction, recorded when the step was split
  (see below): the draft case as first run did not exercise the draft check at all.
  Its marker line was written as a blockquote, `> **Draft release notes**`, and the
  check at the time was `^\s*Draft release notes`, so the line tripped the *title*
  check instead and the run passed for the wrong reason. The gap is closed, not merely
  documented - the 2026-12-25 checkpoint measures five marker shapes the old pattern
  let through into a published body. Caveat:
  the runner uses `shell: pwsh` (PowerShell 7) and this machine only has Windows
  PowerShell 5.1, so the step was exercised on 5.1; `Get-Content -Encoding utf8`
  and `[IO.File]::WriteAllText` are explicit about encoding precisely so the two
  cannot disagree (5.1's `Out-File` would have written a BOM).
- `.github/workflows/ci.yml`: `push` and `pull_request` on `main`, one job on
  `windows-2022` (the release runner's image; the link flags in
  `.cargo/config.toml` are MSVC-only, so a Linux runner would not exercise them),
  `actions/checkout` pinned to `11d5960a326750d5838078e36cf38b85af677262`, which
  is what `refs/tags/v4` resolves to today (verified by resolving the tag, and the
  same SHA the release workflow already uses), `rustup toolchain install stable`
  as the release workflow does - with `--component rustfmt` added, because the
  minimal profile that release.yml uses does not install rustfmt and the format
  step needs it - then `cargo fmt --all -- --check`,
  `cargo build --workspace --all-targets --locked`,
  `cargo test -p nexir --lib audio::effects --locked`, `cargo test -p ui --locked`.
- The workflow had to install FFmpeg first, which is what a first draft of this
  file missed: `build.rs` links `nexir` against the import libraries in
  `C:\ffmpeg\lib`, and every binary that links `nexir` - each test binary included -
  loads the FFmpeg DLLs at process start. Proof of the second half, measured:
  launching `target\debug\deps\nexir-6a33e9adcac7752d.exe` with `C:\ffmpeg\bin`
  removed from `PATH` exits with status `-1073741515`, i.e. `0xC0000135`
  `STATUS_DLL_NOT_FOUND`, with no output at all, before any test is selected,
  while the same binary runs normally with it on `PATH`. So the workflow downloads
  the same pinned archive as the release workflow - URL, checksum and extraction
  layout copied from it - and appends `C:\ffmpeg\bin` to `GITHUB_PATH` with
  `[IO.File]::AppendAllText`, because `Out-File -Append -Encoding utf8` would write
  a BOM on PowerShell 5.1 and a BOM mid-file would corrupt the `GITHUB_PATH` entry.
  The archive was not re-downloaded here: it is 502,541,831 bytes, its checksum and
  `include`/`lib`/`bin` layout are already exercised by every release run (most
  recently run 51376658506, which passed), and the URL answers `HEAD` with HTTP 200
  and that same content length. The pin is therefore duplicated between the two
  workflows; that duplication is recorded as open work, not accepted silently.
- The LGPL scan is deliberately not duplicated into CI: the checksum pins the exact
  bytes, and it is publication, not testing, that the licence check protects.
- Why the gate is not `cargo test --workspace`, measured on this machine:
  `cargo test -p nexir --lib` runs 439 tests and failed exactly one of them in
  each of two consecutive full runs, a different test each time
  (`tests::yuv_upload::yuv_upload::unaligned_width_uploads_correctly_via_the_general_path`,
  then
  `tests::shared_buffer::shared_buffer::bytes_written_through_cuda_are_visible_through_wgpu`),
  438 passed both times, each failure panicking inside wgpu 0.19.4 with
  `Error in Queue::submit: Validation Error` / `Caused by: Parent device is lost`,
  and each failing test passed when re-run on its own. This is with a GPU present
  (RTX 3050); with none, `GpuDevice::new_headless` cannot get an adapter at all.
  Intermittent, not broken: the same suite is recorded as 439 passed, 0 failed
  earlier the same day in `docs/release-notes/v0.1.4.md`. A gate that fails for
  reasons unrelated to the change is a gate that gets ignored, so the flake has to
  be fixed before the gate widens.
- Local numbers for what CI now runs: `cargo fmt --all -- --check` exit 0;
  `cargo build --workspace --all-targets --locked` finished in 1m 23s;
  `cargo test -p nexir --lib audio::effects` 118 passed, 0 failed;
  `cargo test -p ui` 19 passed, 0 failed. Both workflow files parse as YAML, and
  `release.yml` now has 13 steps with the new one immediately before publish.
- Warnings in the build: locally, with cargo 1.98.1, `--all-targets` surfaced one
  ("value assigned to `stop_reason` is never read" in `examples/audio_stop_probe.rs`).
  The CI runner's cargo 1.101.0 surfaces more, listed under the run record below.
  Neither the CI job nor the release job treats warnings as errors, so nothing here
  is a gate change; the difference is toolchain drift, recorded so the next reader
  does not mistake CI's extra warnings for a regression from this change.
- README's release procedure is rewritten for this: the notes file becomes step 3,
  on the release branch before the tag exists; the manual
  `gh release edit --notes-file` step is gone; the published digest is recorded in
  the notes file afterwards, in a docs commit, and the published body is left as
  published. README's Testing section states what CI runs and why the lib suite is
  not part of it.
- **First real CI run, on its own pull request.** Run 51662458669, `pull_request`,
  head `c630044`, all eight steps green; job wall time 9m 1s on `windows-2022`.
  Per-step: checkout 5s, Install stable Rust 19s, toolchain 1s, Install the pinned
  FFmpeg 17s, Check formatting 1s, Build all targets 346s, Audio DSP tests 147s, UI
  tests 1s. Test lines from the log: `118 passed; 0 failed; 0 ignored; 321 filtered
  out` and `19 passed; 0 failed; 0 ignored`. This settles the two things that were
  reasoned about rather than measured: the 502,541,831-byte FFmpeg archive installs
  in 17 seconds on a runner (GitHub-to-GitHub, not the slow download assumed here),
  and the test binaries start and run there, so the `C:\ffmpeg\bin` `GITHUB_PATH`
  entry was both necessary and sufficient. Runner toolchain after the install step:
  `rustc 1.101.0` / `cargo 1.101.0`; the image had 1.100.1 and the step reported
  `stable-x86_64-pc-windows-msvc updated - rustc 1.101.0 ... (from rustc 1.100.1)`
  while downloading 7 components. That run did not need the `--component rustfmt`
  added afterwards - the image supplies rustfmt - so the flag is defensive, and run
  51808933810 (head `57bc3c4`, the first head containing it) is green too: 8/8 steps,
  10m 44s, `118 passed; 0 failed; 321 filtered out` and `19 passed; 0 failed`, same
  toolchain. Four more runs have landed since: heads `1b95721` and `594bd14` (the
  latter 7m 12s), and the first run on `main` itself, 51811687065 (`push`, merge
  commit `913e431`, 10m 50s, 8/8 steps). Every run on the merged tree has been green
  up to this point, and the honest range on an uncached Windows runner was
  346-422s for the build step and 7m 12s - 10m 50s for the job; the runs recorded in
  the 2026-12-25 checkpoints below widen that range, so no run count is stated here.
- What cargo 1.101.0 shows in that run's log that local cargo 1.98.1 does not, all
  of it pre-existing and none of it failing the job:
  - `LINK : warning LNK4199: /DELAYLOAD:nvcuda.dll ignored; no imports found from
    nvcuda.dll` and the same for `nvEncodeAPI64.dll`, surfaced by rustc's
    `linker_messages` lint during the `nexir` build-script link - a link that
    legitimately imports neither DLL. This is the diagnostic that describes exactly
    the flag removed earlier today: a `/DELAYLOAD` naming a DLL the link does not
    import is inert. It also shows why that removal had to be proved with
    `dumpbin /dependents` on the final executable rather than by the absence of a
    link error.
  - `unused dependency ash`, `unused dependency pkg-config`,
    `unused dependency env_logger` from the `nexir` manifest. Checked against the
    tree: `ash` is a direct `[dependencies]` entry with no `ash::` anywhere in the
    source, so it is either a leftover or a Linux/Vulkan version-unification pin,
    which are different remedies; `pkg-config` is a `[build-dependencies]` entry with
    no call in `build.rs`, only the comment at `build.rs:45` describing a
    pkg-config path that is not taken; `env_logger` is a `[dev-dependencies]` entry
    used by `src/tests/export_validation.rs:1234` and four examples. None of the
    three was removed here - each needs its own check, recorded as open work.
  - `stop_reason` twice, once attributed to the `audio_stop_probe` example and once
    to `probe_image`, plus `nexir (build script) generated 1 warning` (the LNK4199
    pair) and `nexir (manifest) generated 2 warnings`.
- Not verified by this change: a real Actions run of the modified release workflow.
  Its new "Assemble the release body" step executes only on a tag push, so the first
  real test of the release-notes path is the next release; the failure modes were
  exercised locally against the step's own extracted script instead. The `CI`
  workflow, by contrast, has now really run - see the record above. Audible output
  (Class B) and desktop interaction (Class C) are still unverified, as before.

## Checkpoint - 2026-12-25 (the release-notes checks moved before the build, and the draft-marker net widened)

- `release.yml` split one step into two. "Verify the release notes" is now step 4,
  directly after "Verify tag matches workspace version" and before the 502,541,831-byte
  FFmpeg download; "Assemble the release body" stays where it was, immediately before
  publish, and now only concatenates. The reason for the position: a missing notes
  file, a leftover draft marker and a copied title are the only failures in this
  workflow that are knowable from the tag alone, and the workflow had 422 seconds of
  build in front of them. Both steps keep `if: github.event_name == 'push'`, which is
  what keeps a `workflow_dispatch` dry run from checking notes at all - a dispatch run
  has no tag, so `github.ref_name` would be the branch name and the check would fail
  on its own input.
- The draft check was then rewritten, because the split is what exposed how narrow it
  was. The old test was `$text -match '(?im)^\s*Draft release notes'`, which fires only
  when the line begins with the phrase after whitespace. Measured against the shapes
  people actually write, it let five of fifteen through, and "let through" here means
  the workflow published a release body containing the marker. It now removes every
  non-letter from the line and requires `draftreleasenotes` at the start, so decoration
  anywhere in the marker collapses to the same prefix, and it quotes the offending line
  in the error so a false positive is diagnosable in one glance.
  - Two implementations were tried, not one. A decoration character class anchored at
    line start (`^[ \t>#*_~+\-]*Draft\s+release\s+notes`) caught 13 of 15 marker forms
    and missed `1. Draft release notes` and `> **Draft** release notes`, with no false
    positives; the strip-to-letters version caught 15 of 15 and still rejected all ten
    control sentences, including `The workflow fails if any line still reads "Draft
    release notes".` - a real sentence keeps the words before the phrase, so it does not
    start with it. The character-class version was rejected on that measurement.
  - What it does fire on that is arguably prose: a genuine sentence that merely *begins*
    with "Draft release notes". That is the acceptable direction to be wrong, because the
    message quotes the line and the fix is to reword it.
- Both changes were measured against the step's own text, extracted from the YAML with
  PyYAML and run as a child `powershell.exe` per step, so the new pair really runs as two
  processes the way Actions does and no variable survives between them. Baseline is the
  combined step as merged in PR #9, read from `origin/main`. Inputs are the real
  `docs/release-notes/v0.1.4.md` and `upgrade-notice.md`, with the marker on line 3 under
  a valid title on line 1 wherever a marker is involved. `new` is this branch, `old` is
  PR #9.

  | Case | Input | new | old | Output |
  |---|---|---|---|---|
  | happy | notes + notice, tag `v0.1.4` | 0 | 0 | byte-identical, 4696 B |
  | no-notice | notes only | 0 | 0 | byte-identical, 4108 B |
  | missing | no `v9.9.9.md` | 1 | 1 | no body written |
  | wrong-title | `v0.9.9.md` titled `# Nexir v0.1.4` | 1 | 1 | no body written |
  | no-hash | `v0.9.9.md` opening `## What's new` | 1 | 1 | no body written |
  | draft-bare | `Draft release notes. Not published.` | 1 | 1 | no body written |
  | draft-blockquote-bold | `> **Draft release notes** - not published yet.` | 1 | **0** | old published 4,734 chars with the marker in it |
  | draft-bold | `**Draft release notes**` | 1 | **0** | old published 4,711 chars, marker leaked |
  | draft-heading | `## Draft release notes` | 1 | **0** | old published 4,710 chars, marker leaked |
  | draft-list | `1. Draft release notes` | 1 | **0** | old published 4,710 chars, marker leaked |
  | draft-bold-first-word | `> **Draft** release notes - not published` | 1 | **0** | old published 4,729 chars, marker leaked |
  | mention-not-marker | prose quoting the phrase mid-sentence | 0 | 0 | byte-identical, 4763 B |
  | draft-lowercase-sentence | `Drafting notes: none needed.` | 0 | 0 | byte-identical, 4726 B |

  13/13 as expected. Every case that should publish produces bytes identical to PR #9's
  step; every failure case exits 1, writes no body, and fires the check it is named for:
  "is still marked as a draft. Remove that line before tagging. Found: '<line>'",
  "must open with a '# ' title naming v0.9.9. Found: '# Nexir v0.1.4'", "not found".
  The quoted line was checked byte-exact against the input from a file rather than the
  console, which wraps it. `no-hash` also confirms `^#\s` rejects `## ` - a second-level
  heading is not a title.
- Still not verified, unchanged: no Actions run of `release.yml` itself. Steps 4 and 13
  run only on a tag push, so their first real execution is the next release; the table
  above is the evidence that the two changes preserve what gets published.

## Checkpoint - 2026-12-25 (acceptance_smoke.ps1's audio check could not fail)

- Found while preparing the v0.1.4 owner acceptance run. `acceptance_smoke.ps1` selected
  log lines with `-like`, and in `-like` the brackets are a **character class**, not
  literal text. `'*[audio] Failed*'` therefore asks for one of a/u/d/i/o immediately
  followed by `" Failed"`, and the line the application writes is
  `[ERROR] ui::app - [audio] Failed to update preview effects: {error}` (`ui/src/app.rs:832`) -
  a `]` before the space, not one of those letters. Measured both ways on that exact
  string: `-like` False, `.Contains` True. So `no-audio-failure` was a check that no log
  could fail, and it was one of the seven reported as passing in the harness document's
  2026-12-14 Class A record. That record now says six of the seven carried evidence; the
  log from that run is gone, so nothing can be recovered about 2026-12-14 itself.
- Audited for the same hazard elsewhere: `acceptance_smoke.ps1` had seven `-like` tests
  and only this one contains brackets, so the other six were correct but fragile - a
  needle with `[`, `*` or `?` would have broken the same way silently. `package_windows.ps1`
  was checked too and uses `.Contains()` and `-notcontains`, which are literal; it has no
  `-like` or `-match` at all. All seven tests now go through one helper,
  `Find-LogLine`, that matches with `.Contains()`, so the trap has no remaining door, and
  the CPAL gate compares `'status: true'` the same way.
- Shown rather than asserted, by extracting the parsing block *and* the `no-audio-failure`
  verdict lines verbatim from both versions and running each against the same logs. Both
  sides come from commits (`origin/main` and this branch), never the working tree: an
  earlier run read the working tree for the "new" side and so compared PR #9 against itself
  whenever the wrong branch happened to be checked out. The harness now refuses to run
  unless the new side really contains `Find-LogLine`. Inputs 1-19 are the real bytes of
  `target\debug\nexir_log.txt`; the last column is the extracted verdict statement's own
  output, which is what feeds `$allPass` and `exit`.

  | Log | old | new |
  |---|---|---|
  | startup log only | `[PASS] none` | `[PASS] none` |
  | + `[audio] Failed to update preview effects: MixerBusy` | `[PASS] none` | **`[FAIL] "[audio] Failed" present in log`** |
  | + `NEXIR CRASH REPORT` | `[PASS] none` | `[PASS] none` |
  | + `[encoder] Failed to open hardware encoder (error code -1)` | `[PASS] none` | `[PASS] none` |
  | `CPAL audio stream status: false` | `[PASS] none` | `[PASS] none` |

  The middle row is the point: one real application log line now turns the script's
  `[FAIL]` and therefore `$allPass` and `exit 1`, where before it produced `PASS`. Every
  other row is identical between the two versions, including the `encoder` row - a
  different "Failed" line that must not count as an audio failure, and does not. The
  `-like`-versus-`.Contains` form of the CPAL gate was compared directly on all five
  inputs and agreed on every one, including `status: false`, so that swap is measured as
  behaviour-preserving rather than assumed.
- Not done here: the script was not run end to end, because that builds `ui` and opens a
  real window on the operator's desktop. It parses with zero errors under the
  `Language.Parser`, and the extracted blocks above are its own text.

## Checkpoint - 2026-12-25 (owner acceptance of v0.1.4 on the published artifact)

- The owner executed `docs/acceptance/v0.1.4.md` against the **published asset**, not
  a local build. Operator `hydrylmz`. Machine: Windows 11 Pro build 26300, NVIDIA
  GeForce RTX 3050 on driver 610.88 (`nvidia-smi`; the driver store reports the same
  driver as `32.0.16.1088`, and the `driver_version: "13.3"` in the logs is the NVENC
  API version, not this package version). `FFMPEG_LIB_DIR` unset and no `nexir.exe` on
  `PATH`; a separate install under `OneDrive\Desktop\nexir` exists on the machine and
  was not used. The ZIP was downloaded from the v0.1.4 release and re-hashed before
  use: 54,875,380 bytes, SHA-256
  `dbaf010d7fc83077c83bc07aa1a398e8b2c4094b92c8d23e825837667f4cf6ea`. It was extracted
  to a fresh folder, `%TEMP%\nexir-v0.1.4-acceptance\app`, whose `nexir.exe` is
  22,725,120 bytes, SHA-256
  `2d0faeaa9707b4f32fa4bfa2ec16b48ba984a5d4167dc525a037433814cb43f7`.
- `ui/src/main.rs` opens `nexir_log.txt` with `.truncate(true)`, so for the extracted
  ZIP the log sits **beside `nexir.exe`** and every relaunch destroys the previous
  session's evidence. Four sessions were run with the log copied out before each
  relaunch, into `evidence\` beside the exe: `01-startup.txt` (4,217 B,
  `WhatsApp Video 2026-08-26 at 12.46.58.mp4`, 7.7 s), `02-text-over-video.txt`
  (7,784 B, `314343.mp4`, 62.89 s), `03-video-only.txt` (6,458 B, the same clip with
  the timeline shortened to 83 frames) and `04-playback-sonn-audio.txt` (9,572 B,
  `34342432.mp4`, 2.767 s). Those files stay on the operator's disk and out of git:
  they contain absolute paths into `Downloads`.
- **Checklist step 2 (contents and digests) - `measured`, separately from the log
  checks.** Re-run against the downloaded ZIP and the extracted folder here, not taken
  from the release checkpoint: the ZIP is 54,875,380 bytes and
  `dbaf010d7fc83077c83bc07aa1a398e8b2c4094b92c8d23e825837667f4cf6ea`, equal to the
  digest GitHub serves for the asset; it holds 14 entries (`nexir.exe`, the 7 FFmpeg
  DLLs and `README.txt`, `LICENSE.txt`, `THIRD_PARTY_NOTICES.md`, `FFMPEG_LICENSE.txt`,
  `OFL-1.1.txt`, `UFL-1.0.txt`); and every one of those 13 non-executable entries is
  byte-identical to the published v0.1.3 asset (54,885,288 bytes,
  `e574bdc9f5a6ba60f8157f67779c1a951e0f4dcc78c85e806ac310f0cea3fe3c`), compared file by
  file. So an in-app update that replaces only `nexir.exe` still matches the DLLs on
  disk.
- **Class A (steps 3-4: launch and startup log) - `measured`.** All four logs contain
  `NexirApp::new: completed successfully!`, `CPAL audio stream status: true` and
  `[decoder] no hardware device usable by this codec — using threaded software
  decode`. `Attached hardware decoder` appears zero times across the four files. No
  `NEXIR CRASH REPORT` in any of them and no `nexir_crash.log` in the folder; no
  `[ERROR]` and no `Failed` line either; the only `[WARN]` in any session is the
  pre-existing `egui_wgpu::renderer ... Bgra8UnormSrgb` line.
  - The operator reported `9/9` from `zip_acceptance.ps1 -Mode Check`. That count is
    nine **log** assertions, not a folder content check: `gpu-adapter-selected`,
    `cpal-stream-open`, `interop-probed`, `startup-completed`, `no-crash-report`,
    `no-audio-failure`, `no-hardware-decoder`, `software-decode-line` and
    `no-invalid-argument-flood`. The last two switch to informational when a log has no
    `[decoder]` line at all, so a genuine `9/9` means media had been decoded in that
    session.
  - Re-run here against each captured log in its own sandbox: all four report
    `RESULT: 9 passed, 0 failed, 0 informational`, so the operator's number holds for
    every session and not only the first.
  - That script is the owner-side companion used for this run; it is not in the
    repository. The nine assertion names are listed above so this record stays
    checkable without it.
- **Class C, step 5 (the headline check) - `partially measured`.** The operator
  confirmed that the text clip on V2 over the picture matched the preview in the
  **exported file**. The export it came from is in the log: `canvas 1920x1080, 1886
  total frames` (`02-text-over-video.txt:51`), `[export] backend: CudaNvenc (NVENC)`
  (`:49`), `encoded packets: video=1886, audio=2948` (`:82`). The specific frames
  compared were not recorded, which is why the step is not a complete Class C record.
- **The export did carry the second clip.** The export render graph compiled
  `2 clip(s)` in the text session (`02-text-over-video.txt:55`) and `1 clip(s)` in the
  session with the text removed (`03-video-only.txt:46`). Audio rules out the boring
  explanation: that single-clip session muxed `audio=131`, so an audio source does not
  add a clip to the render graph and the second clip in the text session is the text
  clip. That is graph-shape evidence, not pixel evidence, so it does not upgrade the
  label above.
- **Step 6 - the export ran, the comparison did not.** `83 total frames`
  (`03-video-only.txt:42`) and `encoded packets: video=83, audio=131` (`:71`). The
  picture comparison against a v0.1.3 export of the same timeline was not performed,
  so nothing in this record says the no-text export matches v0.1.3.
- That audio count was checked rather than assumed, because a video-only export of the
  wrong length would be a bug. 131 packets at 1024 samples and 48 kHz is 2.795 s
  against 83/30 = 2.767 s of video, and the same arithmetic on the full-length session
  gives 2948 * 1024 / 48000 = 62.89 s, which is exactly that clip's duration. So the
  shortened timeline was muxed correctly and no bug is indicated.
- **Step 7 - `measured` for stop and restart, not verified for sync.**
  `04-playback-sonn-audio.txt` carries four `playback stopped: reached the end of the
  timeline (frame 83, media 2.767 s)` lines, five `play requested at the end of the
  timeline: restarting from frame 0` lines and nine `play requested from the UI` lines.
  Whether audio and video are in sync after such a restart is a listening judgement,
  and no listener confirmed it.
- **Steps 8 and 9 - not verified.** The operator did not confirm that `sonn.mp4`
  imports and plays, or that a master effect produced an audible change. The logs
  could not have settled either question: no log line names an imported video file,
  and none records a master-effect toggle. Step 10, the in-app update path from a
  v0.1.3 install, was not performed.
- **One audio outlier, no cause claimed.** `04-playback-sonn-audio.txt:71` reads
  `first audible block published 256 ms after the clock gate was armed`. That session
  has ten `first audible block published` lines against nine `play requested from the
  UI` lines, and the 256 ms line sits between a decoder out-point line and a
  `playback stopped` line with no play, seek or decoder start before it, so the log
  does not identify what triggered it. The other nine values in that session and all
  seven in the other three sessions are 15-22 ms.
- Two deviations from the checklist, recorded rather than smoothed over: sessions 1 and
  3 opened with `[recovery] project restored from autosave` instead of an empty
  project, and the operator shortened the timeline to 83 frames deliberately for the
  second export.
- **Consequences.** `docs/release-notes/v0.1.4.md`'s "Not verified" line is replaced by
  this record in the same change. The live v0.1.4 release body was not edited, and the
  text proposed for it is new rather than a correction: measured against the body as
  `gh api` serves it, that body contains no `Not verified`, `Class B` or `Class C`
  text at all today. Audible output (Class B) stays unmeasured on every version,
  consistent with `docs/acceptance/physical-playback-harness.md`.

## Checkpoint - 2026-12-26 (the lib suite's `Parent device is lost` flake: cause found, test-only fix)

- **Mechanism.** `src/tests/export_validation.rs` spawned one `PrefetchWorker` per test
  harness and threw the handle away (`let _ = spawn_prefetch_worker(worker)`), and nothing
  ever set that worker's shutdown flag. `PrefetchWorker::run` leaves its loop on the flag or
  when its request channel disconnects (`src/io/prefetch.rs:46-53`), but the worker owns
  `Arc<IoLayer>` and `IoLayer` owns the channel's only sender (`src/io/io_layer.rs:29`), so
  the channel can never disconnect and the flag was the only exit nobody used. Every worker
  therefore outlived its test and pinned its harness's `IoLayer`, its `FrameSlotPool`, its
  decoders and its `wgpu::Device` — and each harness builds its own D3D12 device
  (`src/render/device.rs:112`), so N survivors means N devices with their own heaps,
  descriptor heaps and command allocators, each with debug-layer shadow copies in a debug
  build. The repo already knew this: `ClipHarness::drop` (`src/bin/bench.rs:3903`) stops its
  worker for exactly this reason and says so. The test harness never got the same treatment.
- **Why the symptom is `Parent device is lost`.** Leaking, the suite peaks at 27.8-28.2 GB of
  process private bytes, 138-143 threads and 36.9-46.8 GiB of system commit. When the driver
  cannot make the next allocation the D3D12 debug layer reports
  `EXECUTION ERROR #834: MAP_OUTOFMEMORY_RETURN` — "Kernel memory failure. There might be a
  memory leak." — and the failing D3D12 call returns `0x887A0005`
  (`DXGI_ERROR_DEVICE_REMOVED`). `wgpu-hal-0.19.5/src/auxil/dxgi/result.rs:23-32` maps every
  HRESULT except `E_OUTOFMEMORY` to `DeviceError::Lost`, `wgpu-core-0.19.4` renders that as
  `Parent device is lost`, and `wgpu-0.19.4/src/backend/wgpu_core.rs:3006` panics it as
  `Validation Error`. The first thread to lose dies, so the failing test name changes run to
  run and the test passes when re-run alone. Four surfaces, all reproduced here in the unfixed
  build and all absent in the fixed one: `Error in Queue::submit: Validation Error / Caused
  by: Parent device is lost` in
  `tests::yuv_upload::...unaligned_width_uploads_correctly_via_the_general_path`, the test the
  2026-12-24 note names; `wgpu error: Validation Error / Caused by: Parent device is lost` in
  `tests::yuv_upload::...write_texture_path_matches_the_staging_path`;
  `Queue creation failed: 0x887A0005` at
  `GpuDevice::new_headless().expect("headless GpuDevice")`; and
  `In Queue::write_buffer / Creation of a resource failed for a reason other than running out
  of memory` on `ve-export-dispatch`, which `src/export/engine.rs:295-307` reports as
  `Failed("dispatch thread panicked: ...")` so the waiting test sees an assertion mismatch.
- **Why it is intermittent, measured.** The unfixed build drives system commit to 36.9-46.8
  GiB; the fixed build peaks at 17.5-26.2 GiB. This box has 15.86 GiB of RAM and a
  system-managed pagefile that rests at 16,382 MB, which puts the commit limit at about
  31.9 GiB — 36.9 GiB once the pagefile had grown to 21,548 MB, 39.9 GiB at 23,614 MB. A run
  of the unfixed build therefore survives only if Windows has grown the pagefile in time: with
  it grown to 23,614 MB the unfixed build failed 2 of 12 runs, and after it settled back to
  16,382 MB the unfixed build failed 3 of 3 consecutive runs while the fixed build passed both
  of its runs, nothing else about the machine changed. That is the whole of the intermittency,
  and it is why the 2026-12-24 note's "failed exactly one of 439" understates the
  distribution: across clean runs of the unfixed build here, 5 of 15 runs failed, with one, two
  or three tests failing and never the same set twice. Test parallelism is not the variable —
  the same demand at `--test-threads=1`: with one thread the 14 export tests still climb to
  109-126 threads and 23.9-24.0 GB of private bytes and release neither, because the leak is
  per harness, not per thread.
- **Fix (test-only).** `Harness` keeps the `JoinHandle` and stops the worker in `Drop`: the
  `ClipHarness` pattern, plus a `join` so the memory is really back before the next test
  allocates (`ClipHarness` only sets the flag, which is enough there because a benchmark
  measures wall time, not the next allocation). Measured with the same pinned FFmpeg, GPU
  idle, 12 test threads: process private bytes 27.8-28.2 GB down to 7.4-7.8 GB, threads
  138-143 down to 44-59, and the 14 export tests run serially go from 23.9-24.0 GB and
  109-126 threads to 3.8-3.9 GB and 26-42 threads. On the GPU the unfixed build drives the
  8,192 MiB card to 7,566-7,845 MiB (92-96% of it); the fixed build peaked at 4,235-4,875 MiB
  in the ten runs that started from a verified idle baseline of 832-1,160 MiB, and its rise
  over that baseline was 3,066-3,836 MiB across the 18 runs where the baseline was recorded.
  Absolute peaks are the weaker figure here: WDDM reports 0 MiB for the test process in
  `nvidia-smi --query-compute-apps`, so GPU numbers are machine-wide, and six runs started
  while the driver still held a predecessor's ~4.0 GiB, which inflates their peak without
  moving the delta. Private bytes and thread count are per-process and carry the claim. `cargo fmt --all -- --check` exit 0,
  `cargo build --workspace --all-targets --locked` exit 0 (only the pre-existing `stop_reason`
  warning in `examples/audio_stop_probe.rs`), `cargo test -p nexir --lib` 439 passed / 0 failed
  in 35.18 s, and 29 clean full-suite runs of the fixed build at 439 passed / 0 failed with
  zero `EXECUTION ERROR` lines against 5 failures in 15 clean runs of the unfixed build.
- **Still open, deliberately not in this change.**
  - The suite's remaining working set is roughly 3.5 GB for 12 concurrent GPU tests, against a
    settled idle baseline of 0.8-1.2 GB. That is a legitimate peak and the unbounded ratchet is
    gone, but 12 concurrent GPU tests on an 8 GiB card still leaves no headroom for anything
    else using the machine. If it flakes again the levers are parallelism and the per-harness
    387 MB `FrameSlotPool`.
  - Nothing in `src` or `ui/src` handles GPU device loss. `ui/src/main.rs:141` `expect`s the
    device and `src/export/engine.rs:295-307` turns a panicking dispatch thread into
    `Failed("dispatch thread panicked: ...")`, so a real removal in the app is a hard stop with
    a misleading message. Pre-existing, unrelated to the leak, needs its own change.
  - The leak was never app-reachable: the app spawns one worker for the whole process
    (`ui/src/app.rs:262`) and its export path deliberately spawns none, holding the receiver
    open instead (`ui/src/app.rs:2065-2074`). `examples/export_test.rs:68` has the same
    dropped-handle shape but builds one harness per process, so it leaks once and stops.
  - `ci.yml` still does not run the lib suite, for the adapter reason recorded at
    `ci.yml:19-36` and not only the flake. Widening CI is a separate decision; this change
    removes the flake half of the reason recorded there.

## Checkpoint - 2026-12-26 (a lost graphics device no longer kills the editor)

- **The failure.** A driver reset took the window down with no message. The
  mechanism is that `Queue::submit` returns `()`, so there is no `Result` for a lost
  device to travel back on; wgpu routes it to its uncaptured-error sink and the
  default handler PANICS (`wgpu-0.19.4/src/backend/wgpu_core.rs:3005-3006`,
  "Handling wgpu errors as fatal by default"). From inside `NexirApp::render` the
  panic unwound through the winit event-loop closure and the process ended, with
  `nexir_crash.log` as the only trace. This closes the item the checkpoint above
  left open as "nothing in `src` or `ui/src` handles GPU device loss".
  *Corrected 2026-12-27:* the route described here is wrong for `Queue::submit`,
  which bypasses the sink and panics unconditionally at `:2225`; the sink route is
  real but belongs to failed resource creations, which is how the 2026-12-26 death
  actually arrived. See the 2026-12-27 checkpoint.
- **Engine (PR #15, commit 1).** `GpuDevice` owns a `DeviceLoss` flag, and the
  WINDOWED constructor (`new_with_surface`, one caller: `ui/src/main.rs`) installs a
  handler that records a loss instead of panicking. Every other wgpu error still
  panics, so a bug in the render graph stays loud and still writes a crash log, and
  `new_headless` is untouched, so all 453 lib tests keep failing on GPU errors
  exactly as before. `set_device_lost_callback` is not used because in wgpu 0.19.4
  it fires only when the device is dropped, replaced or destroyed
  (`wgpu-core-0.19.4/src/global.rs:2232-2234`, `:2266`,
  `wgpu-core-0.19.4/src/resource.rs:386-390`) and cannot observe a reset.
  `is_device_lost_text` matches the three strings this stack really emits and
  deliberately does NOT match "Surface is lost", which is the resize case.
- **UI (PR #15, commit 2).** `ui/src/frame_guard.rs` turns both shapes of a dead GPU
  - the flag, and a loss that arrives as a panic before the flag was set - into a
  value. On a fatal frame `NexirApp::on_gpu_fatal` writes the project and shows a
  native `rfd` dialog naming the file it wrote and saying the next start will offer
  to recover it. egui cannot show that message: the window, the preview and the
  blit pipeline are the same dead device. The save is deliberately NOT
  `autosave.flush`, which hands the snapshot to a worker thread and returns; only
  `AutosaveHandle::shutdown` drains, and a process that is ending cannot spend what
  it has left on a promise about later. `src/autosave.rs` gains
  `write_snapshot_now`, which writes on the calling thread under its own temp name,
  so an inline flush can never share a file with a worker that is mid-write: both
  rename onto the same destination and a rename is atomic, so whichever lands last
  is a complete project, never a mixture of two snapshots.
- **Export (PR #15, commit 3).** A lost GPU mid-export now says so, instead of
  reporting `dispatch thread panicked: Validation Error / Parent device is lost`,
  which read as a fault in the user's project. And a failed export's file is moved
  to `<stem>.incomplete<ext>`: `finalise_sync` runs unconditionally, so a failed
  export used to leave a playable, truncated file at exactly the path the user asked
  for, and "plays but is short" is how a truncated H.264 file looks by eye.
- **The FFmpeg bug that blocked the above, now fixed.** The first version of that
  rename failed with `... (os error 32)`, ERROR_SHARING_VIOLATION.
  `avformat_open_output_pb` opened the AVIOContext and nothing ever closed it:
  `finalise_sync` and `MuxerInner::drop` called `avformat_free_context`, which frees
  the context and its streams but deliberately leaves `pb` to the caller who opened
  it. So every export held its output file open until the process exited, unnoticed
  because the only code that ever touched such a file was a `let _ = remove_file(..)`
  in a test. `avformat_close_output_pb` in `src/shim.c` (`pb` is a struct field, so
  it needs a shim) is now called before `avformat_free_context` in `finalise_sync`,
  in `Drop`, and on the write-header failure path where no `Muxer` is ever
  constructed to own the context.
- **Verification.** `cargo test -p nexir --lib` 453 passed / 0 failed in 34.98 s;
  `cargo test -p ui` 27 passed / 0 failed; `cargo fmt --all -- --check` exit 0;
  `cargo build --workspace --all-targets --locked` exit 0; CI run 51998198445 green
  on PR #15, merged into `main` as `b19b635`. New tests fail before the code that
  satisfies them: 5 of 6 `frame_guard` tests failed against a stub that called
  `render()` unconditionally, and
  `missing_audio_source_fails_once_after_video_worker_stops` failed at its new
  assertion until the `avio_close` shim existed. The unchanged path was smoke-run
  on `main` after the merge: `target\debug\ui.exe` started, enumerated two Dx12
  adapters (`NVIDIA GeForce RTX 3050` and `Microsoft Basic Render Driver`),
  selected the RTX 3050, compiled its shaders, opened the CPAL stream, and was
  still alive with its window 25 s later with no crash log written - so the new
  error handler and per-frame guard cost nothing on a machine where nothing is
  wrong.
- **Not measured, stated plainly.** No test forces a device loss, so the loss path
  itself has not been exercised - not by a real TDR, which is not reproducible on
  demand here, and not by a simulated one, because wgpu 0.19.4 exposes no
  `Device::kill` or `is_lost`. What is verified is the classification of the exact
  text the 2026-12-24 failures produced, the guard's behaviour for each
  `FrameOutcome`, and the save-then-dialog path given an outcome.
- **Still open.** Nothing reconnects: the fix saves, tells the user, and exits, and
  recovering the preview without a restart would mean rebuilding the device, the
  surface, and every wgpu resource the render graph holds.

## Checkpoint - 2026-12-27 (a reset that arrived as "resource creation failed")

- **The failure the previous checkpoint did not catch.** The release build of
  `b19b635` died at 23:34:47 on 2026-12-26 with `panicked at src/render/device.rs:316:
  wgpu error: Validation Error ... In Device::create_texture note: label =
  `transient_texture` Creation of a resource failed for a reason other than running
  out of memory.` That is the guard's own `else` branch, so the guard was live and
  decided a dead GPU was a bug in our render graph.
- **It was a real reset, proven outside the app.** `nvlddmkm` logged event 153 at
  23:34:45 and twice at :46, one to two seconds before the panic at 23:34:47, and
  those events are still readable in the System log. Windows Error Reporting had
  filed a LiveKernelEvent 117 (VIDEO_TDR_FAILURE, P2 = `nvlddmkm.sys`) with a
  WATCHDOG dump during the investigation; that record and the dump have since
  rotated off disk, so the event log is the durable half of the proof. The other
  half is the user's own account: the removal had been forced deliberately, with
  DirectX Caps Viewer, which also makes the case reproducible on demand.
- **The app's log files were not usable as evidence, which is half of this fix.**
  `target\release` now holds a 32-line `nexir_log.txt` (last write 23:35:23) that is
  a clean session - start, stale-autosave delete, `[recovery] project restored from
  autosave`, playback, pause, `[autosave] worker thread exiting cleanly` - next to a
  `nexir_log.txt.prev`. That name is not produced by the app. It is what
  `acceptance_smoke.ps1:56` writes when it copies the log aside to keep one generation of
  prior evidence - a line that has been in the script since 2026-12-14, and nothing else
  in this repository makes that name - so "something outside this investigation wrote that
  folder" never named a real mechanism. Its conclusion was right anyway: those files do
  not describe the dying session. What is kept is the crash report itself, hash-checked as
  `9ACC2331…` in `%LOCALAPPDATA%\Temp\opencode\nexir-crash-20261226-2334\`; a session's
  own log is exactly the artefact that a relaunch destroys, hence the retention change
  below.
- **Root cause is an ordering in `wgpu-hal`, not a missing string.** The DXGI code
  does reach wgpu; it is dropped on the way out. `Device::create_texture` completes
  and returns (`wgpu_core.rs:1245-1252`), and inside it
  `create_texture_resource` null-checks the resource it got back
  (`wgpu-hal-0.19.5/src/dx12/suballocation.rs:168`, and `:119`, `:305`, `:343` for
  the other three resource paths) *before* `into_device_result`
  (`wgpu-hal-0.19.5/src/dx12/device.rs:439`, `auxil/dxgi/result.rs:21-32`) could map
  `DXGI_ERROR_DEVICE_REMOVED` to "Device is lost". So the first texture after a reset
  is indistinguishable, by wording, from a bad descriptor - which is why the previous
  checkpoint's comment claiming "DXGI removal codes do not need matching" was wrong
  for the resource paths and is corrected in `src/render/device.rs`.
- **Two arrival paths, and only one of them reaches the handler - which is what
  three comments in `device.rs` had wrong.** wgpu 0.19.4 reports a loss two ways.
  Errors that reach the error *sink* (`handle_error`,
  `wgpu-0.19.4/src/backend/wgpu_core.rs:234`) call the installed handler, whose
  default panics (`:3005-3006`): that is the 2026-12-26 shape, and the only shape
  this PR's probe can see. `Queue::submit` never uses the sink - `queue_submit`
  (`:2225`) calls `handle_error_fatal`, an unconditional
  `panic!("Error in {operation}: {f}")` (`:278-282`), and `handle_error` appears
  nowhere in `wgpu-core-0.19.4/src/device/queue.rs` (0 occurrences), so nothing in
  wgpu offers a submit loss to a handler that could intercept it. `Device::poll`,
  `Surface::get_current_texture_view` and `Surface::present` behave the same way.
  Consequence, now written into the code: `GpuDevice::loss` can stay clear through a
  real reset, so `is_lost() == false` is not evidence the device is healthy, and the
  `catch_unwind` in `ui/src/frame_guard.rs` is not a convenience backstop - it is the
  only handler this path has.
- **Fix: ask the driver instead of reading the wording.** `GpuDevice::new_with_surface`
  hands the handler a `RemovalProbe`: for any error the wording matcher does not
  recognise, the handler calls `ID3D12Device::GetDeviceRemovedReason`. `S_OK` means
  the device is fine and the error stays a panic; anything else is a lost device,
  marked as such and logged with the HRESULT - `DXGI_ERROR_DEVICE_REMOVED`, `_HUNG`,
  `_RESET` or otherwise, because a driver that fails "is your device still there?" is
  not in a state to render a frame. The raw device is an `AddRef`'d clone taken at
  construction via `Device::as_hal`, the same escape hatch
  `src/interop/external_texture.rs` already uses.
- **Why the handle is taken at construction and not inside the handler, measured.**
  `as_hal` from inside the handler does work on its own - it read-locks only the
  backend's device registry (`wgpu-core-0.19.4/src/resource.rs:919-925`,
  `registry.rs:42`) and answered in 0.28-0.74 s while a report was in flight, which
  `tests/handler_as_hal_probe.rs` now guards. But the handler runs while wgpu holds
  `Mutex<ErrorSinkRaw>` (`wgpu-0.19.4/src/backend/wgpu_core.rs:248`), so a *second*
  wgpu call that reports an error re-locks a non-reentrant mutex and blocks forever:
  a one-off probe that nested `create_texture` inside the handler had still not
  returned after 20 s. Holding the handle removes the second call entirely. The
  alternative of keeping `Arc<wgpu::Device>` in the sink is a reference cycle -
  `wgpu::Device` is not `Clone` in 0.19.4 and its `Arc` lives inside the device it
  points at - so it would keep the D3D12 device alive for the life of the process.
- **The log of the session that just ended no longer vanishes.** `nexir_log.txt` was
  opened with `.truncate(true)` and `nexir_crash.log` was overwritten by the panic
  hook, so in code the launch after a crash destroys the evidence the crash produced:
  the log that explains what the dying session was doing, and the crash report that
  says why it died. `ui/src/session_log.rs` now moves both aside as
  `<stem>.prev.<ext>` before this launch opens or writes them, and says in the new
  log where the previous session went. Exactly one previous session is kept, so
  nothing accumulates.
- **Verification.** `cargo test --workspace` 497 passed / 0 failed / 0 ignored: 457
  lib tests in 34.52 s, 32 in `ui`, 5 in the two bench binaries, 1 in the new
  `handler_as_hal_probe`; `cargo test -p nexir --lib render::device` 10 passed;
  `cargo fmt --all -- --check` exit 0; `cargo build --workspace` exit 0 with no
  warnings. The new lib test `a_working_device_answers_that_it_is_still_usable` is
  the one that earns the right to swallow a panic: a real, healthy device answers
  `S_OK`, so a bad texture descriptor still panics and still writes a crash log.
  `only_the_most_recent_previous_session_is_kept` drives three launches and asserts
  one archive holding the immediately-previous session.
- **Forced-removal repro on this build, 2026-12-27: the editor survives.** Running
  `target\release\ui.exe` built from `85fe6c1` (SHA-256 `C5867365…82D3B`) and forcing
  the removal through DirectX Caps Viewer produced, in this order:
  `[ERROR] wgpu_hal::auxil::dxgi::result - Signal fence failed: 0x887A0005`
  (`DXGI_ERROR_DEVICE_REMOVED`); then `[ERROR] ui::app - [gpu] fatal frame failure,
  ending the session: Error in Queue::submit: Validation Error / Caused by: Parent
  device is lost`; the **"Graphics device lost"** dialog naming the autosave file;
  `[autosave] wrote …untitled.nexp.autosave`; and a clean worker exit. The panic
  report (`Location: …wgpu-0.19.4\src\backend\wgpu_core.rs:2225`) was caught by
  `guard_frame`, the next start logged `[recovery] project restored from autosave`
  and brought the edit back, and the dying session survived as `nexir_log.prev.txt`
  plus `nexir_crash.prev.log`, with the new session's first lines saying where they
  went. So the dialog title, the save-before-exit, the recovery and the retention all
  work on the real thing rather than on a stub.
- **What the repro did not exercise, which is the point of the probe's scope note.**
  The reset arrived through `handle_error_fatal`, so neither the handler nor the
  probe was involved: there is no `[gpu] D3D12 reports the device as removed` line,
  and `GetDeviceRemovedReason` has still never been called by the running app. The
  `0x887A0005` in the log is wgpu-hal's own fence-signal logging, not an answer from
  our probe. Still unverified therefore: the probe branch and the HRESULT it would
  print, which needs a loss that reaches the sink (a texture created after the reset,
  the 2026-12-26 shape) rather than a submit; a loss during export; two instances
  sharing one log folder; and the non-DX12 path, where the probe is `None` and
  behaviour is the unchanged panic. `RemovalProbe::from_wgpu` itself does run on
  every windowed start, the repro included, so construction is proven in place even
  though its answer is not.
- **Export shares the preview's device - correcting this checkpoint's first
  wording.** There is one `GpuDevice` per app: `NexirApp.device: Arc<GpuDevice>`
  (`ui/src/app.rs:154`) is `Arc::clone`d into `ExportEngine::new`
  (`ui/src/app.rs:2094`) and into the export IO layer (`:2089`), and
  `GpuDevice::new_headless` is called nowhere in `ui/src` or `src/export` (0
  occurrences each; every call site in the repository is a test, example or bench).
  So a reset mid-export is not a second device failing in isolation: it is the same
  device the window draws with, dying underneath an encoder on the export's dispatch
  thread, where `guard_frame` is not on the stack. That is why export stays on the
  untested list rather than being covered by the repro above, which forced the
  removal with the preview rendering and no export running.
- **Two things to know about the retention.** It keeps exactly one previous session,
  so the start after the repro replaced the 2026-12-26 pair it had just archived with
  the repro's own - the originals of that evidence exist only in
  `%LOCALAPPDATA%\Temp\opencode\nexir-crash-20261226-2334\`. And the known race
  stands: a reset that has not settled can answer `S_OK`, and then the sink-routed
  shape panics anyway, exactly as it did before this change.

## Checkpoint - 2026-12-27 (an export does not own its name until it finishes)

- **PR #19, merged into `main` as `abae9b5`.** It replaces the mechanism this document
  described for PR #15 commit 3, so read that bullet with this one: an export is no
  longer written at the requested path and moved to `<stem>.incomplete<ext>` *if it
  failed*. It is written at `<stem>.incomplete<ext>` in the first place and renamed
  onto the requested path only by the dispatch thread, after `finalise_sync()` closed
  the muxer. The old shape had two holes. The rename hung off the `Failed` branch, so a
  cancelled export left its truncated file at exactly the name the user asked for; and
  nothing at all ran if the process ended first, because the export coordinator was a
  detached thread (`spawn(…).map_err(…)?;` discarded the `JoinHandle`) and `ui/src/main.rs`
  contained 0 occurrences of `export` - neither exit path, `CloseRequested` nor the
  fatal-frame path after `on_gpu_fatal`, cancelled or waited.
- **The rule, now written into `README.md`:** the requested path is written only on
  full success. Failure, cancellation, a crash or a kill leave `<stem>.incomplete<ext>`.
  The commit is one `std::fs::rename`, which on Windows replaces an existing destination
  (probed with a two-file program and pinned by
  `commit_output_replaces_an_existing_file_in_one_step`), so a previous export at that
  path is never unlinked before the new file is in place - a failed re-export leaves the
  good file from last time readable. A rename that cannot happen is reported as a
  failure naming both paths, never as `Done`.
- **Why `Done` was reachable on a dead device.** Export renders on the preview's device
  (see the correction bullet above), a sink-routed loss is recorded on `GpuDevice` and
  the handler returns, and nothing on the export thread looked. So a submit that died on
  a dead device could leave every frame already encoded and the job report success.
  `terminal_phase` now asks `device.is_lost()` before reporting `Done` and puts
  `loss_reason()` in the failure message. `is_device_lost_text` is not widened, for the
  reason the previous checkpoint gives: wording is not evidence.
- **Both exit paths now cancel and wait, with a budget.** `ExportDispatch` keeps the
  handle on `ProgressReceiver` (so `start()`'s signature is unchanged and no caller
  moved), and `NexirApp::stop_export_for_exit` polls `JoinHandle::is_finished()`: 15 s
  for an ordinary window close, 3 s once the device is gone. **The 3 s is a judgement,
  not a measurement** - no device loss has been forced during an export, so nothing about
  that path's timing is known. A thread parked in a driver call is caught by the timeout
  and logged as `the export thread was still running after …` rather than hanging exit.
- **One export at a time, because the flag had to be honest first.** Guards on
  `open_export_settings` (before the save dialog, so playback is no longer stopped for a
  request that is dropped) and `start_export` (the panel can be open with a path chosen
  when a first export starts); the refusal is an `rfd` dialog that says why, because the
  Export window has no Close button while a job runs and its status line is overwritten
  by the next progress update. That guard is only safe because `export_progress` is now
  cleared on every terminal phase: it was cleared on `Done` and `Failed` but **not** on
  `Cancelled`, which left the window spinning with no Close button forever and, once the
  guard existed, would have refused every later export until Nexir restarted.
  `export_in_progress(bool)` and `export_terminal_status(&ExportPhase)` take values
  rather than `&self` so the policy is testable with no window, device or egui context -
  the shape `frame_guard` uses. Standing gap, unchanged: the app still has **no cancel
  control**; the only "Cancel" is `ui/src/layout/export_settings.rs:314`, which closes
  the settings dialog before any job exists, so a cancel today comes only from an exit
  path, from `bench.rs`, or from a test.
- **Verification.** What was run here: `cargo fmt --all -- --check` exit 0;
  `cargo check -p nexir --all-targets` exit 0 - which caught two `Muxer::open` callers
  outside the engine, the `colour_plumbing` fixture writer and `examples/test2.rs`, that a
  bare `cargo build --workspace` never compiles; `cargo build --workspace` exit 0 with
  no new warnings;
  `cargo test -p nexir --lib export::engine::tests` 13 passed; `export::progress` 3
  passed; `cargo test -p ui` 37 passed (32 before, 5 new); and three export integration
  tests - the cancel test, which now also asserts nothing is left at the requested path
  and the partial is at the `.incomplete` name against a real muxer, the CPU export, and
  the missing-audio-source failure. Of those the CPU export is the load-bearing one: it
  opens the finished file **at the requested name** through a real muxer and demuxer, so
  it fails if the commit step is wrong. CI `Format, build, GPU-free tests` succeeded on
  head `3a6004f` (run 52116339386) and that was checked before merging.
- **Run by the owner, reported as passing.** Five things, in the owner's own words:
  `cargo test --workspace`, `cargo clippy`, a healthy export, a second export, and closing
  the window. The last three are the manual steps PR #19 asked for under those headings -
  a healthy export with unmodified settings, a second export requested while one is
  running, and closing the window. Recorded as reported and nothing more: no counts,
  per-test names, durations, log excerpts or timings were supplied for any of them, so none
  are written down here. In particular nothing here says how long closing the window took
  or what its log said.
- **Correction to the entry above, recorded 2026-12-27.** `cargo clippy` appears there as
  reported passing, and it cannot have been passing: `cargo clippy --workspace --all-targets`
  exits non-zero on the very tree that entry describes, with two deny-by-default errors -
  `clippy::never_loop` in `src/export/engine.rs` (849 when the v0.1.4 checkpoint named it, 887
  by then) and `clippy::not_unsafe_ptr_arg_deref` at `src/io/ffi/hw_accel.rs:150`. Those two
  lints are the same two that checkpoint listed as pre-existing, so this file held both "clippy
  still fails on these two" and "clippy passed" about one command. Only one of them describes
  `cargo clippy --workspace --all-targets`. Which invocation produced the report is not
  recoverable from what was supplied - a narrower target, or a warning list read as a clean
  exit, would both explain it - so nothing is asserted about it here. The reported line is left
  exactly as reported; the conflict is answered by this note rather than by editing the report.
  Consequence going forward: both errors are fixed in the final checkpoint of this file, and a
  clippy pass may only be recorded as "`cargo clippy --workspace --all-targets` exit 0", the
  form used there.
- **What is still not exercised.** A forced device loss **during an export** has never been
  observed: the two dxcap runs PR #19 asked for - dialog left open, and OK clicked
  immediately - were not reported, so the 3 s budget, the `Failed`-instead-of-`Done` report
  on a lost device, and what the export thread does while a fatal dialog is open are all
  reasoned from the code and its unit tests, not seen in a running app. **The 3 s remains a
  judgement, not a measurement** - no timing for it has been reported. Also unobserved:
  whether a window close during an export finishes inside the 15 s budget or has to log
  `the export thread was still running after …`, since no log was supplied for the close
  that was run; an export killed mid-write by `Stop-Process`; and the export path reaching
  the loss probe at all, which the previous checkpoint lists as open.
- **`acceptance_smoke.ps1` checked and left alone, no code change.** Its assertions are
  startup and initialisation log substrings, it never starts an export, and its exit-code
  contract is untouched, so nothing in it conflicts with the staging rule. Checking it
  corrected one line of the previous checkpoint, which is fixed there rather than argued
  here: `Copy-Item $log "$log.prev"`, in the script since 2026-12-14, is the only thing in
  this repository that produces `nexir_log.txt.prev`, which that checkpoint had read as
  foreign to it. Worth noting for the future: the script stops the app with
  `Stop-Process -Force`, which makes it the natural harness if anyone ever wants to drive
  the killed-mid-export case.
- **Left as it is, on purpose.** Two exports are refused rather than queued. And a container
  killed before its trailer was written is still not playable - the rule is about where it
  lands, not about making it open. This bullet also recorded that `ExportPhase::Cancelled`
  carries no message, an owner decision of 2026-12-27 that stopped being true the same day:
  the next checkpoint gives the phase the staged path, so a cancellation names the file in
  the status line and no longer only in the log line `[export] cancelled; the unfinished
  file stays at …`.

## Checkpoint - 2026-12-27 (the Export window grew a Cancel button, and an export that stops answering became visible)

PR #21, `fix/export-cancel-and-abandoned-channel`. Both halves come from the standing gap
the previous checkpoint named: the engine honoured cancellation, nothing in the app could
ask for it.

- **The Cancel button.** `ui/src/app.rs:1173-1182`, inside the progress branch, guarded by
  `add_enabled_ui(!export_cancelling, …)`: the click calls `ProgressReceiver::cancel()` and
  takes the button away, relabelled `Cancelling...`. `export_cancelling` is a latch, not a
  request - set by one click, cleared by whatever ends the export - so a second click could
  only ask twice, and the greyed button is what says so. `start_export` clears it, so a fresh
  job is never born cancelling.
- **The line survives the updates that arrive after the click.** `export_progress_line`
  returns `None` while the latch is set and the caller leaves `export_status` alone rather
  than replacing it. Without that the window flips back to a percentage on the next frame -
  the renderer finishes the frame in flight and the encoder workers drain, all of them
  reporting - which reads as a Cancel that did nothing. The bar keeps moving on purpose: that
  is the export winding down, and the only sign left that nothing is stuck. Only a terminal
  phase replaces the text. The updates in between are not hypothetical: `ProgressReceiver::cancel`
  only sets the atomic flag (`progress.rs:237`), and a parked render loop reports `Paused`
  every 50 ms (`renderer.rs:891-892`) while the encoder workers drain, so without the latch the
  line would be overwritten inside one frame.
- **`ExportPhase::Cancelled(String)`.** The phase now carries the staged path, so the status
  line reads `Export cancelled. The unfinished file is at C:\Videos\movie.incomplete.mp4`.
  The phase is all that crosses the channel and the staging name is derived inside the engine,
  so without a payload the app could say only that the export was cancelled, not where its
  partial is - the first thing anyone wants to know about a file they now have to find and
  delete. Match sites updated: `engine::terminal_phase` and its test, `ui::export_terminal_status`
  and its tests, three places in `src/tests/export_validation.rs`, and `src/bin/bench.rs`. The
  existing cancel integration test now asserts the payload equals the path the file was
  actually left at, so a payload that lied would fail.
- **The quieter bug.** The dispatch thread reports a terminal phase on every path out of its
  body, including through `catch_unwind`, but a death *outside* that region does not:
  `queue.finish()`, `finalise_sync()`, the rename. `try_recv()` collapses "nothing yet" and
  "nothing ever again" into the same `None`, so the app could not tell a running export from a
  dead one; `export_progress` stayed set, the window spun, and the one-export rule then
  refused every later export until Nexir restarted. `ProgressReceiver::poll`
  (`src/export/progress.rs:221`) reads the update and the disconnection in the one call,
  because the `TryRecvError` is what separates them and it consumes an update when there is
  one - the first shape of this code read `try_recv()` and a disconnect check apart, and that
  is the ordering trap. `Receiver::is_disconnected` is unstable on this toolchain, which is
  the second reason for not doing it that way. `classify_export_poll` yields
  `Update | Abandoned | Idle`; `Abandoned` logs and sets a failure line naming the
  `.incomplete` rule, clearing `export_progress` and the latch. `mpsc` serves buffered values
  before reporting the disconnection, so an export that completed is never read as one that
  died quietly; that precedence is spelled out at `classify_export_poll` and pinned from both
  sides.
- **Cancelled while paused, and during audio encoding.** Read, then pinned. The render loop
  re-checks cancel *inside* `while is_paused()` (`renderer.rs:887-890` CPU, `:1045-1048` GPU),
  which sleeps 50 ms, so a cancel issued while parked lands at the next tick instead of waiting
  for a resume that may never come;
  `cancelling_a_paused_export_reports_cancelled_and_names_the_staged_file` parks a real export,
  waits to see `Paused` on the channel, then cancels it **without ever resuming**, so the pause
  loop is the only way it can pass. Audio checks the flag in the encode callback
  (`engine.rs:962`) and returns before the tail frame and encoder flush (`:994`), with the
  coordinator joining the audio thread (`:366`) before `finalise_sync()` (`:381`). Granularity
  is unchanged: one frame, one audio chunk. A thread parked inside `nvenc_reclaim_slot` or a
  driver call is not cancellable at all, which is what the bounded exit wait is for.
- **Verification.** `cargo fmt --all -- --check` exit 0. `cargo check --workspace --all-targets`
  exit 0, one pre-existing warning in `examples/audio_stop_probe.rs`. `cargo test --workspace`:
  **515 passed, 0 failed** (lib 467, `ui` 40, two bench binaries 3 and 4, `handler_as_hal_probe`
  1). Narrower: `export::progress` 5, `export::engine::tests` 13, `ui` 40, and the two cancel
  integration tests with `--test-threads=1`. New and GPU-free: 3 in `ui`, 2 in `progress`, 1 in
  `export_validation`, plus extended assertions in `engine::tests` and the cancel test.
- **`cargo clippy --workspace --all-targets` fails on this tree, and did before it: 2
  deny-by-default errors, both outside the diff.** `clippy::never_loop` at
  `src/export/engine.rs:887`, in a function this PR does not touch - the file's only hunks are
  at 1221-1229 and 1403, and the loop is byte-identical on `main` - and
  `clippy::not_unsafe_ptr_arg_deref` at `src/io/ffi/hw_accel.rs:150`, a file with 0 diff lines
  here. Clippy 1.98 also lists pre-existing style warnings across the audio and export modules.
  Left alone: fixing an audio decode loop and an FFI signature is unrelated work, and CI
  (`Format, build, GPU-free tests`) does not run clippy.
- **Tooling note, from a mistake made while writing this.** `Add-Content` on Windows PowerShell
  appended this checkpoint as bytes that left the file invalid UTF-8, so it was restored from
  `HEAD` and written with the editor tool instead. Worth remembering for any future log append
  in this repository: append documentation through an editor, not `Add-Content` or `>>`.
- **Not observed, owed by the owner.** All of it: Cancel mid-export (expect `Cancelling...`
  held against a moving bar, then the staged path and a Close button, and nothing at the
  requested path); a second export started after a cancel, where the refusal must not fire; a
  cancel that arrives after the rename has committed, where the honest answer is
  `Export complete!` because the export really did finish first; and closing the window just
  after a cancel. The abandoned-channel branch has **no manual trigger** - it needs a dispatch
  thread to die outside `catch_unwind` - so it is reasoned from the code and its unit tests and
  nothing more. If a real run ever shows that line, the branch fired and the log around it is
  worth keeping.

## Checkpoint - 2026-12-27 (`cargo clippy --workspace --all-targets` exits 0, which as far as this file records has never been true)

PR #22, `fix/clippy-deny-level-errors`. Two deny-by-default lints had been carried since before
v0.1.4, named in this file twice and fixed nowhere. Until they were fixed, `cargo clippy` was not
a command whose result meant anything, which is what let one entry record it as passing (see the
correction above).

- **`clippy::never_loop`, `src/export/engine.rs:887`.** The audio decoder drain that runs after
  the flush packet wrapped `receive_frames` in a `loop`, and every `ReceiveState` variant broke
  out of it on the first pass, so the loop had never run twice. The closure it calls already
  loops internally (`engine.rs:751`) until the codec returns `AVERROR_EAGAIN` or `AVERROR_EOF` or
  the clip's sample budget is met, so a second iteration could not have drained anything further
  even in principle. Replaced by the single call with its `?`, which is the same execution: one
  call, error propagated, state discarded. No `#[allow]` - the lint was describing dead
  structure, so the structure is what went.
- **`clippy::not_unsafe_ptr_arg_deref`, `src/io/ffi/hw_accel.rs:150`.** `probe_hardware_device`
  took `*const AVCodec` and was a **safe** function, and its first step hands that pointer to
  `avcodec_supports_hw_device`, whose shim body calls `avcodec_get_hw_config(codec, i)` in a loop
  (`src/shim.c:54`). So `probe_hardware_device(std::ptr::null())` was callable from safe code and
  was undefined behaviour inside FFmpeg - exactly the shape this lint exists for, and the reason
  silencing it was not an option: an `#[allow]` keeps the hole and hides the report. It is now
  `pub unsafe fn` with the precondition in a `# Safety` section (a live, initialised `AVCodec`,
  the kind `avcodec_find_decoder` returns, alive for the duration), and the two callers carry
  `// SAFETY:` notes naming what proves them: `src/io/decoder.rs:153`, where the same function
  null-checked the pointer at its top, and `src/tests/hw_decode_negotiation.rs`, where the null
  case skips the iteration. The inner `unsafe` blocks were kept and are not flagged on this
  toolchain (edition 2021); the function body below the doc comment is otherwise unchanged.
- **Before and after, same machine, same command.** Parent head `c4b0aa5`: **exit 101**, 2 errors,
  `nexir (lib)` 19 warnings, `nexir (lib test)` 41. This head: **exit 0**, 0 errors, the same 19
  and 41. No warning appeared or changed count, including no `unused_unsafe` from the new
  `unsafe fn`.
- **Warnings that become visible are not warnings that were added.** The lib failed to compile
  under clippy, the run aborted (`build failed, waiting for other jobs to finish...`), and the
  measured parent run produced no warning line for `ui`, the examples or `bench` at all: this
  command had not reached them. It reaches them now, and they report: `ui` 5 distinct warnings
  (`collapsible_if` at `app.rs:1514`, `inspector.rs:1856`, `media_pool.rs:369`, `timeline.rs:691`,
  and `items_after_test_module` in `inspector.rs`), `examples/audio_stop_probe.rs` 2,
  `examples/g3_drain_probe.rs` 2, `src/bin/bench.rs` 1 (`too_many_arguments` at 5823). Left
  alone: they are warn-level, they are not this PR's subject, and folding eight style fixes in
  would hide a change that is two lines of contract.
- **Verification.** `cargo fmt --all -- --check` exit 0; `cargo clippy --workspace --all-targets`
  exit 0; `cargo test --workspace` **515 passed, 0 failed** (lib 467, `ui` 40, bench binaries 3
  and 4, `handler_as_hal_probe` 1). Named, because they are what cover the drain line: the 15
  `export_validation` tests with `--test-threads=1`, among them
  `ffmpeg_audio_export_matches_direct_master_chain`,
  `external_audio_is_muxed_at_its_timeline_duration` and
  `overlapping_audio_clips_share_one_timeline_program`, which compare PCM and would fail if the
  drain stopped producing samples; and `probed_device_is_always_one_the_codec_advertises`, which
  covers the changed signature without a GPU.
- **Hardware correction to what this file keeps saying.** On the machine these runs were made on,
  the NVENC tests do **not** skip: `nvenc_export_matches_pattern` printed `gpu export: 10
  packet(s)` and `worst channel delta 1/255`, and the test asserts `was_nvenc` before its pixel
  checks, so a silent FFmpeg fallback fails it. CUDA interop and NVENC are live here, and the
  zero-copy path was part of the 515. Earlier checkpoints that said the GPU path was not
  exercised describe their own machines and runs; this one is not making that statement.
- **Not run.** Nothing in the behaviour-claim rests on an unrun test: both changed lines are hit
  by the suite above. What remains unobserved is the same list PR #21 owed - the manual Export
  window steps - which this PR does not touch.

## Checkpoint - 2026-12-28 (the warn-level clippy findings PR #22 exposed are fixed, and the owner's manual export runs came back)

Two things belong to this date and they are kept apart deliberately: PR #23,
`fix/clippy-warnings-ui-examples-bench`, whose numbers this file measured; and reports from the
owner's own machine, which are claims this file did not measure and does not upgrade.

**PR #23 - the ten warn-level items PR #22 named and left alone**

- **Four `collapsible_if` sites** (`ui/src/app.rs:1514`, `ui/src/layout/inspector.rs:1856`,
  `ui/src/layout/media_pool.rs:369`, `ui/src/layout/timeline.rs:691`). Each became one let-chain, so
  the outer condition still short-circuits the `if let`: the import dialog opens only on a click, the
  track fader moves only on a drag or click that has a pointer position, and the output stream pauses
  only when audio was playing and the stream exists. This form needs edition 2024, which `ui` has and
  the lib does not, so none of these four is a pattern that transfers to `src`.
- **`items_after_test_module`, `ui/src/layout/inspector.rs`.** The file opened with
  `master_effect_tests` at line 38 and then carried 1.8k lines of items after it, which is why the
  lint's report listed nearly the whole file. The module moved to the bottom, unchanged. That is also
  now true of every test module in `ui`: after this move, all eight sit at the end of their file
  (`main.rs` only declares `mod history_tests;` and `mod media_pool_tests;` at the top).
- **`unused_assignments`, `examples/audio_stop_probe.rs:213`.** `stop_reason` was initialised to an
  empty string no path ever read - each `break` writes the verdict, and the only read is the line
  after the loop. It is now declared uninitialised and immutable, so the invariant the lint had
  proved becomes a compile error if anyone ever assigns to it twice.
- **`if_same_then_else`, `examples/audio_stop_probe.rs:251`.** The old-clock branch and the
  expects-no-audio branch had the same body on purpose: the probe runs one fixture under both rules.
  The conditions are merged with `||` and the reason is written in the branch. `||` keeps the short
  circuit, so `gate.expects_audio()` is still not consulted in old-clock mode.
- **`unnecessary_cast` and `while_let_loop`, `examples/g3_drain_probe.rs`.** A `usize as usize`
  removed, and the post-EOF drain now reads `while let Ok(Some(frame)) = dec3.drain_into(&mut buf3)`.
  It still ends on `Ok(None)`, on `Err`, and on the frame it was searching for, which is exactly what
  the `Ok(None) | Err(_) => break` arm did.
- **`too_many_arguments`, `src/bin/bench.rs:5823` - the one suppression.** `run_interop_class` takes
  eight arguments and now carries `#[allow(clippy::too_many_arguments)]` with the reason in its doc
  comment: the parameters are one fixture description (inputs, size, repeats, frames) plus a label and
  the probed capability, and that file already allows this on its five other pass runners. Grouping
  them into a struct is a refactor this change has no business making.
- **Deliberately untouched: the lib's own style warnings.** `nexir (lib)` 19 and `nexir (lib test)` 41
  before this PR, the same after, including `drop_non_drop` at `src/export/engine.rs:894` and `:1008`.
  Those sit in audio and export code, not in the shell, and they are a separate decision from keeping
  a mechanical pass mechanical.
- **Before and after, same machine, same command.** Parent head `8d053fb`: exit 0; `ui` 5,
  `examples/audio_stop_probe.rs` 2, `examples/g3_drain_probe.rs` 2, `src/bin/bench.rs` 1, lib 19, lib
  test 41. This head: exit 0; those four targets report **nothing**, lib 19, lib test 41.
  `cargo fmt --all -- --check` exit 0; `cargo test --workspace` **515 passed, 0 failed, 0 ignored**
  (lib 467, `ui` 40, `audio_dsp_bench` 3, `bench` 4, `handler_as_hal_probe` 1), NVENC tests running
  rather than skipping as the previous checkpoint says they do on this machine. CI runs only
  `Format, build, GPU-free tests` and does not run clippy, so the clippy exit 0 recorded here is a
  local measurement and is labelled as one every time it is written down.
- **What this cannot claim.** No test covers the four collapsed conditions or the probe's merged
  branch. Their equivalence is argued from evaluation order above; the suite is a regression net for
  the rest of the workspace, not evidence about those lines.

**Owner-reported passes on the manual list PR #21 owed**

- **Reported by the owner, no log attached.** Cancel mid-export, then Close, then a new export started
  afterwards; and a device-loss run with dxcap as the capture source. Reported as passing. No log
  file, no timings, no screenshots came with that, so what is on record is the **claim**: this file
  says nothing about how long the cancel took to land or what the log printed, because neither was
  supplied.
- **What the report does settle.** The Cancel path has been seen in a running app rather than only in
  its unit tests, and a second export started after a cancel is reported as not tripping the
  one-export guard. The abandoned-channel branch is still unobserved in the same way as before: it has
  no manual trigger, because it needs a dispatch thread to die outside `catch_unwind`.
- **What stays unmeasured: the 3 s exit wait.** `EXPORT_LOSS_EXIT_WAIT` was called a judgement, not a
  measurement, when this file first recorded it, and it is still a judgement. The device-loss run that
  came back carried no timing, so it cannot be read as evidence that 3 s is long enough or too short,
  and the earlier checkpoints that said a forced device loss during an export had never been observed
  stay as written for their own runs. Closing this needs a dxcap loss with an export in flight and a
  stopwatch on the window close - not another verbal pass.

## Checkpoint - 2026-12-28 (PR #24: the export queue now says when its encoder is gone, and the faststart claim carried in `spice-timpani` is measured dead)

`spice-timpani` (`989ec82`, kept on `origin` as the backup this audit started with, 258
commits behind `main`, merge base `15e36f5`) was re-read against `main` item by item before
anything was taken from it. Most of its code commit had already happened on `main`, in a
different shape; three things had not. They are PR #24,
`fix/export-encoder-gone-propagation`, merged as `259cac9`, and its branch is deleted.

**The bug, and why it was not about unwraps**

- **`EncoderQueue::push` returned `()`** and logged a disconnected sender at `debug`. The
  `Receiver` sat in a `Mutex<Option<..>>` inside the queue that nothing ever dropped, and
  the channel is a `SyncSender` of depth 8. So when the CPU encoder worker left with an
  error, the render thread went on rendering into a queue nobody read and parked inside
  `send` at the ninth queued frame.
- **What that cost.** `main` already had the panic handling (`catch_unwind` over the
  dispatch body, `panic_message`, workers returning `Result<(), String>` and joined with
  their payloads mapped to errors) and the staged output lifecycle. None of it runs behind
  a parked thread: `queue.finish()` and the worker joins sit after the render, so a dead
  encoder produced an export that kept reporting progress, a Cancel that was only a flag
  read once per frame, and an encoder error that was never reported at all.
- **The shape of the fix.** The worker closes the queue through a guard created on its
  first line, so `?`, `return` and a panic all disconnect it (`queue.rs:91`/`:102`,
  `engine.rs:483`); `push` returns `PushFailed::WorkerFinished`; the render turns that into
  `RenderError::EncoderGone` with the frame number that was lost. The coordinator keeps the
  render error's variant long enough to prefer the *worker's own* reason when the render
  stopped only because that worker was gone, because "the worker had finished" names a
  symptom. Every other render failure keeps the precedence it had, checked against each
  writer into `first_error`; the staged path, the cancel latch and the device-loss paths are
  untouched, and their tests still pass.
- **One panic on the app's own thread** went with it: `Muxer::open` built its C string with
  `CString::new(output.to_str().unwrap()).unwrap()`, outside any `catch_unwind`, because
  `ExportEngine::start` is called from the Export window's handler. An interior NUL, or a
  lone surrogate on Windows, closed the window instead of showing an error. Measured, not
  argued: with the old expression restored both new tests fail by panicking, one at
  `to_str().unwrap()`, one at `CString::new(..).unwrap()`; with `output_path_arg` they pass.

**The claim that did not survive measurement**

- `spice-timpani` moved `movflags=faststart` above `avformat_write_header` on the theory
  that `Muxer::open` sets it too late and no exported .mp4 had ever been faststart. That is
  wrong on the pinned FFmpeg build, and the three cases were run here rather than debated:
  the option after the header write, which is what `main` does, gives
  `ftyp, free, moov, mdat`; the option before `avio_open`, which is what the branch wanted,
  gives the same order; deleting the option gives `ftyp, free, mdat, moov` and turns the new
  test red. FFmpeg logs `Starting second pass: moving the moov atom to the beginning of the
  file` from the **trailer** write, so the deadline the call site has to meet is
  `Muxer::finalise_sync`, not `avformat_write_header`.
- So `muxer.rs` keeps its ordering. What was kept from that part of the branch is the test:
  `top_level_mp4_boxes` walks a finished export's top-level boxes and
  `cpu_mp4_export_is_faststart` asserts `moov` before `mdat`, on VP9 so it needs no GPU.
  Until now nothing in this repository asserted anything about where the index landed.

**What the audit found already fixed, and one thing deliberately not taken**

- Already on `main`, so not ported: the dispatch `catch_unwind`, `panic_message`, workers
  returning `Result` and their joins, muxer write failures returned as `MuxError::Write` and
  tracked by every caller, `queue.finish()`, `finalise_sync` with the commit-or-abandon of
  `<stem>.incomplete<ext>`, and the `sws_getContext` null guard. The audio thread the branch
  treated as dead weight is the mixer, the per-clip DSP and the AAC encoder.
- **Not taken, because it conflicts:** the branch's `ProgressSender::report_fail` from inside
  a worker. `main`'s dispatch thread owns the single terminal report; a worker reporting its
  own `Failed` races it, which would break the one-terminal-phase tests and the
  commit-versus-abandon decision. `cpu_mp4_export_is_faststart`'s doc comment records the
  faststart measurement so the moved line is not re-attempted from the branch's notes.

**Numbers, before and after, same machine, same commands**

- Parent head `8ee05fb`: `cargo fmt --all -- --check` exit 0;
  `cargo clippy --workspace --all-targets` exit 0 with `nexir (lib)` 19 and
  `nexir (lib test)` 41; `cargo test --workspace` **515 passed, 0 failed, 0 ignored**.
- Head `2ab62a1`, re-measured on the PR head before merging: fmt exit 0; clippy exit 0 with
  **the same 19 and 41**, per-message counts identical too, so nothing was added;
  `cargo test --workspace` **522 passed, 0 failed, 0 ignored** (lib 474, `ui` 40,
  `audio_dsp_bench` 3, `bench` 4, `handler_as_hal_probe` 1) - seven tests more than the
  parent, all of them in the four areas above. NVENC tests ran rather than skipping.
- CI `Format, build, GPU-free tests` passed in 7m38s on `2ab62a1` (run 52366933595). CI
  still runs neither clippy nor `export_validation`, so every clippy and export number in
  this entry is a local measurement and is labelled as one.

**What stays unmeasured: a worker dying while the queue is full**

- That is the exact case this change exists for, and **no test observes it end to end**. What
  is measured is one link away: `export::queue::tests` shows a `push` parked on a full queue
  coming back as `WorkerFinished` when the worker's guard drops, and shows a panicking
  worker closing the queue; and for the coordinator's side,
  `missing_audio_source_fails_once_after_video_worker_stops` shows a joined worker's `Err`
  becoming exactly one `ExportPhase::Failed` with nothing at the requested path and the
  partial file kept at the staging name.
- What nobody has produced is the middle: a video worker that fails **while eight frames
  are already queued**, seen through `ExportEngine`. There is no fault hook on an export
  thread, and adding one is a bigger decision than this port. Anyone reading the queue unit
  tests as the end-to-end case is reading more than they prove.

**What stays unmeasured: a worker that hangs instead of exiting**

- Issue **#25**, opened without a fix. The guard only runs when the worker returns, so a
  worker blocked in `encode_frame`, in `av_interleaved_write_frame`, or on the muxer's own
  mutex still parks `push` forever; `SyncSender::send` and `Mutex::lock` have no timeout,
  and the window's only ways out are a terminal phase or `ExportPoll::Abandoned`, which
  needs every `ProgressSender` dropped. The bounded waits that exist are elsewhere: NVENC's
  event waits (`ENCODE_WAIT_TIMEOUT_MS`) and `RenderError::GpuTimeout`.
- Also unverified by construction: "nothing sets `panic = "abort"`" was read from
  `Cargo.toml`, `ui/Cargo.toml` and `.cargo/config.toml` (the only `rustflags` there are
  `/DELAYLOAD`). No run forced an abort to show the guard not running, so the unwinding the
  queue tests depend on is a build-configuration fact, not an observed one.

## Checkpoint - 2026-12-29 (PR #27 and #28: Cancel reaches a parked `push`, and a worker that never comes back is detached instead of waited for)

**Why two PRs share one entry**

- Issue #25 was opened by the entry above as "a worker that hangs instead of exiting", without
  a fix. Its two halves landed on `main` a day apart and only the second one had been
  described anywhere: **#27** (`fix/export-cancel-reaches-parked-push`, merged as `92bac91`)
  freed the render thread, **#28** (`fix/export-detach-hung-worker`, merged as `7fe1209`) freed
  the dispatch thread. Both are recorded here, in this appended entry; nothing above it was
  edited. #28's branch was deleted once its `main` CI was green.

**What #27 changed: `push` is no longer deaf to Cancel**

- `EncoderQueue::push` was a blocking `SyncSender::send`, so a render thread parked on a full
  queue could not observe cancellation - Cancel latched a flag that is only read at the
  per-frame checks, and the loop never got back to one. `push` now loops on `try_send` with a
  5 ms wait (`PUSH_RETRY_WAIT`) between attempts and re-reads `ExportControl::is_cancelled`
  each time; on `Full` the same item is retried, so no frame is dropped or reordered.
  `Disconnected` still means `PushFailed::WorkerFinished`, and Cancel is its own
  `PushFailed::Cancelled`, which the renderer turns into the same graceful stop as its
  per-frame cancel check. Terminal reporting stayed on the dispatch thread; pause is
  unchanged.
- That was the first half only, and the entry says so in its own commit message: with a truly
  hung worker, `queue.finish()` (itself a blocking `send(AllDone)`) and the two worker joins
  still parked the dispatch thread, so the user still saw `Cancelling...` forever.

**What #28 changed: a cancelled export gets an ending even if a worker never returns**

- **One deadline, only after a cancel.** When the teardown starts with `is_cancelled()`
  already true, `CANCELLED_WORKER_GRACE` (10 s) is turned into a single `Instant` shared by the
  queue's stop signal **and** both worker waits, so the three steps cannot add up to more than
  the grace. An export that was not cancelled keeps the old unbounded `queue.finish()` and
  unbounded joins: a slow flush or a slow finalise is never cut off, and
  `an_uncancelled_teardown_waits_for_a_slow_worker_past_the_grace` pins that.
- **`EncoderQueue::finish_by(deadline)`** applies `push`'s retry shape to `AllDone` and returns
  whether it was handed over. `finish()` keeps its blocking form for exports that ran to the
  end.
- **Each worker became a `Worker`**: a thread plus a completion channel (the closure sends as
  its last act, so the wait is a `recv_timeout` rather than a poll; a panic drops the sender,
  which reads as "gone" and leaves the payload for `join`) and a `WorkerLease`. Past the
  deadline the `JoinHandle` is simply dropped - std's detach, no signal, no kill, no new
  `unsafe`.
- **Nothing a detached worker may still use is touched.** `packet_stats()`, `finalise_sync()`
  and `commit_output()` are skipped and dispatch drops only its own `Arc` clones, so
  `MuxerInner::drop` cannot run while that worker may still be inside `write_packet`, and the
  partial stays at `<stem>.incomplete<ext>` and is never committed. Dispatch reports the
  terminal phase itself: the detach sets `first_error`, `terminal_phase` weighs `error` before
  `cancelled`, and the user gets a `Failed` naming the worker and the 10 s it waited. That the
  detached worker still owns a `ProgressSender` is exactly why `Abandoned` could never have
  arrived on its own.
- **A second export while a detached worker is alive is refused, not attempted.** It still owns
  the `AVCodecContext` and the hardware session, and it holds the abandoned container open
  while a new export to the same target stages to the same name. `DetachedRegistry` stores
  `Weak` leases only - it cannot keep a worker alive - and hands back the refusal sentence;
  `ExportEngine::start` fails with `ExportError::WorkerDetached`, and the UI asks the same
  registry before the save dialog so the refusal is a dialog rather than a late error line.
  The block ends when the worker's closure returns, or when Nexir is restarted: it is
  process-wide, and that is the scope of the encoder session and the open file.
- Ownership needed no restructuring: the muxer, the queue and the encoders were already
  `Arc`-plus-worker-stack, so detaching meant "do not join, do not finalise, do not commit, do
  not drop anything shared". The GPU device and `ExportRenderer` belong to dispatch and no
  worker touches them, so they still drop normally.

**Numbers, before and after, same machine, same commands**

- Parent `92bac91`: `cargo fmt --all -- --check` exit 0;
  `cargo clippy --workspace --all-targets` exit 0 with `nexir (lib)` 19 and
  `nexir (lib test)` 41; `cargo test --workspace` **524 passed, 0 failed, 0 ignored**
  (lib 476, `ui` 40, plus the 3 + 4 + 1 benches and probes).
- Head `1152e0c`, re-measured on the PR head before merging: fmt exit 0; clippy exit 0 with
  **the same 19 and 41**; `cargo test --workspace` **537 passed, 0 failed, 0 ignored** (lib 488,
  `ui` 41) - thirteen tests more than the parent: three in `export::detached`, three in
  `export::queue::finish_by`, five in `export::engine::tests::cancelled_workers`, one in
  `tests::export_validation`, one in `ui`. NVENC is live on this machine, so the export
  tests ran rather than skipping.
- CI `Format, build, GPU-free tests` passed on both PR heads: 8m45s on `a3a0f01` (run
  52460111309) and 9m33s on `1152e0c` (run 52470532924). CI still runs neither clippy nor
  `export_validation`, so every clippy and export number here is a local measurement.
- The push run on `main` came back green as well: the same job passed in 11m48s on the merge
  commit `7fe1209` (run 52472455410), and #28's branch - local and remote - was deleted after
  that, not before.

**Tests that fail forward instead of hanging**

- The first version of these tests proved the fix only by hanging: with the teardown reverted
  to the old blocking shape, the two parked-worker tests were still parked after five minutes.
  They now run `stop_workers` on a helper thread and wait with `recv_timeout`, and the queue
  and lease tests read a signal from a channel with a timeout instead of joining. The timeout
  path releases the fake workers **and** closes the queue before panicking - closing drops the
  `Receiver`, the only thing that wakes a `finish` parked on a slot that will never free - so a
  failure does not inherit the hang it reports. `EncoderQueue::close` is `pub(crate)` for that
  one caller and says so in its doc.
- Measured negative controls, all thirteen new tests: with `stop_workers` reverted to blocking
  `finish()` plus unbounded joins, `a_cancelled_teardown_gives_up_on_parked_workers_and_names_them`
  and `a_full_queue_and_parked_workers_share_one_deadline` **fail** on their 2 s trip-wire and
  the run finishes in **4.34 s**; the other eleven pass, because they do not go through
  `stop_workers` - that control cannot catch their regressions. With `finish_by` reduced to the
  old blocking `finish`, the deadline test fails on its trip-wire and the delivery test fails
  on its assertion, in **2.13 s**; the closed-queue test passes on both shapes because it
  behaves the same on both.
- Stability, measured: the eleven threaded tests were run six times under the default parallel
  harness and the two lease tests and the `start()` refusal fifteen times each, no failures.
  That pass exposed a real flake **in the tests** - a fake worker signalled its exit while
  still holding the lease clone, so "the refusal cleared" raced the thread's unwinding - and
  the clone is dropped before the signal now.
- There is still **no fault hook in production code**. Every hung worker here is a fake in a
  test; what is proven is the teardown contract, not a driver actually wedging.

**Chosen or reasoned, not measured**

- **10 s is a policy value**, not a measurement. It is injected as a parameter, so the tests
  run on 80 ms and nothing in the suite waits for the real grace.
- The claim that a second export is unsafe while a detached worker lives is an **ownership
  argument**, not a reproduction: a wedged NVENC call cannot be produced on demand, which is
  also why the failure had to be faked. Measured is only that the refusal appears while a
  lease is alive and clears when the worker exits.
- The end of the exit story - the process tearing down with a wedged worker thread still
  alive, and the driver reclaiming its session - is platform behaviour that was not observed
  here. What is measured is the wait in front of it: `ExportDispatch::wait` is asserted to give
  up on a dispatch thread that never returns, and that is the only wait
  `stop_export_for_exit` performs, with 15 s on window close and 3 s on device loss. The app
  never joins an encoder worker, so a detached worker does not block closing.

**What is still unprotected, and why #25 stays open**

- **The inline NVENC / zero-copy path has no worker to detach.** `render_segment` calls
  `nvenc_submit_frame` and the dispatch thread calls `video_enc.flush()` itself, so a wedged
  driver call there parks **dispatch**, every timeout in this design is owned by dispatch, and
  none of them can fire. `ENCODE_WAIT_TIMEOUT_MS` bounds our waits on completion events, not
  the driver call. The bounded exit waits in `main.rs` are what stands between that state and
  a hung window close - the user gets a late exit and no terminal report, which is the
  original #25 symptom. Fixing it means moving the NVENC encode and flush onto a worker that
  owns the `EncodeInterop` session and `param_enc`, giving it the same lease and completion
  discipline, keeping that worker's CUDA context, registered resources, NV12 buffers and
  completion events owned by its own thread so nothing frees them while it may touch them, and
  removing dispatch's inline flush and finalise from that path. **That work is deliberately not
  started.**
- **The muxer's mutex is avoided, not bounded.** After a cancel dispatch never calls into it,
  which is stronger than a timeout on a lock that could not be cancelled anyway; but a worker
  blocked in `av_interleaved_write_frame` on a stalled or removable volume is still blocked for
  the life of the process, and the partial file stays where it is. A condvar instead of the
  5 ms `try_send` step is likewise still open.
- Issue **#25 therefore stays open**, with a comment on it listing exactly these two remainders
  (#28's own text carries the same list). A repro of a genuinely wedged encoder is still
  nobody's; the evidence the issue asked for has not been produced, only bounded teardown
  around a faked one.

## Checkpoint - 2026-12-29 (#25 step 3: the NVENC encode, flush and mux moved onto a worker that owns the session)

**What moved**

- The zero-copy path's driver calls left the dispatch thread. `EncodeInterop` — the session, the
  registered NV12 buffers, the bitstream buffers, the completion events — is now owned by a
  `Worker` with `WorkerRole::Video`, and that thread is the only caller of `encode_frame`,
  `reclaim_slot` and the end-of-stream flush. Before this the dispatch thread did all three inline
  between rendering frames, so every NVENC call was a call the thread that renders, muxes and
  reports the export had to survive, and a driver that never returned parked the whole export — no
  cancel, no ending, no progress. That is #25's symptom, and the entry above named this as the hole
  that the cancel and detach work could not reach.
- **The render thread kept only what is not driver state**: `Nv12SlotViews` (one
  `Arc<wgpu::Buffer>` per pipeline slot, plus the pitch the NVENC registration declared) and the
  `SlotGate` half of the hand-off. `SharedBuffer::buffer` became `Arc<wgpu::Buffer>` for this,
  because `wgpu::Buffer` is not `Clone` in wgpu 0.19.4 — and it is already `Send + Sync`, so this is
  a handle clone and **not** a new `unsafe impl`. D3D12 owns the memory (CUDA only imports it), so
  whichever side holds the last reference releases the resource, and `SharedBuffer::Drop` still runs
  once, in its existing order, on whichever thread that turns out to be. That is what lets a worker
  a cancelled export had to detach keep its encoder input alive: nothing else frees, unmaps or
  reuses those buffers, and it has no path to the renderer's device either.
- **The hand-off is one token per picture, not a per-slot permission slip**
  (`export::queue::slot_gate`): the render thread marks a slot written when it *queues* a picture,
  the worker marks it busy when NVENC *accepts* it, and sends the slot's token when NVENC has
  finished reading it. Both counters are load-bearing, each against one specific failure:
  - releasing purely because "the encoder is idle" sends a second token for the same encode as soon
    as anything drains eagerly, and the next request then consumes a stale token and writes a buffer
    the driver is still mapping — corrupted frames, and no error anywhere to say so;
  - waiting on a slot nothing was ever queued into waits for a token that cannot exist. That is what
    the first version of this did, and it hung **every NVENC export on frame 0**; the unit tests did
    not catch it, the real encoder tests hung. `SlotGate::needs_release` is the question that
    decides whether to ask, and it is also the fast path that keeps an encoder which is keeping up
    from costing a queue round trip per frame.
- **`QueueItem::GpuFrame` and `QueueItem::NeedSlot`** join `Frame`, `SegmentDone` and `AllDone`.
  `NeedSlot` is not an optimisation: a token only ever comes from the worker draining NVENC, and a
  worker with nothing queued is parked in `pop`, so a render thread that merely waited would
  deadlock at the first wrap-around of the slot ring, waiting for the release that its own
  not-yet-submitted frame was supposed to cause.
- **Both backends now spawn a video worker**, so `stop_workers`, `CANCELLED_WORKER_GRACE`,
  `WorkerLease` and the detach rules apply to NVENC exactly as they apply to libavcodec. A wedged
  encoder now ends as `WorkerDetached` naming the worker instead of a frozen Export window.
- **`param_enc` did not move**, which contradicts the plan sketched in the entry above ("a worker
  that owns the `EncodeInterop` session and `param_enc`"), deliberately: it is a parameter-only
  libavcodec context whose only use was `Muxer::open`, which copies what it needs including
  extradata. Sending it with the session would move an `AVCodecContext` free to whenever a detached
  thread happened to exit, so it is bound in the dispatch closure and freed where it always was.
- Ordering the code depends on: `mark_written` before the queue push (the worker can answer while
  the push is still in flight); `mark_busy` only after a successful `encode_frame`, because a
  rejected picture never became a mapping and must not sit marked busy awaiting a release that
  cannot come; `release_freed` after both `reclaim_slot` and `encode_frame`;
  `release_freed(|_| false)` after the EOS flush, so a render thread finishing its last segment is
  never left in a wait nobody can answer; and a worker that fails or panics drops its
  `SlotReleaser`, which the render side reads as `WorkerFinished` so the coordinator reports the
  worker's real error instead of stalling.

**Behaviour changes a user can see**

- `Rendering` progress now advances when a frame is handed to the worker, not when the driver
  accepted it; the worker's `Encoding` count still counts accepted pictures. Both still report the
  same total, and this is what the CPU path has always done.
- A failing NVENC mux write now fails the export. The inline path logged it and carried on, which
  produced a file with a hole in it reported as a success.
- The EOS flush moved from the dispatch thread to the worker's `AllDone` arm, so a hung flush is a
  detachable worker rather than a hung export.

**Measured**

Machine: RTX 3050, driver 32.0.16.1088, the pinned LGPL FFmpeg at `C:/ffmpeg`, Windows. Harness:
`examples/nvenc_export_probe.rs`, added by this branch — `src/bin/bench.rs` already had an NVENC
mode but it drives `EncodeInterop` directly and never builds an `ExportEngine`, so it cannot see
which thread the encoder calls run on, which is exactly what changed here. The probe runs the path
the Export window runs, one export per process, on a fixed empty-timeline canvas; the before
numbers come from a second checkout of `d27ca95` carrying the same probe file, run alternating A/B
against the branch build.

| 300 frames, blank canvas | `d27ca95` | this branch | runs |
|---|---|---|---|
| 1920x1080 @ 30 | median 443.4 fps (434.6–448.5) | median 441.4 fps (438.3–447.8) | 7 alternating pairs |
| 3840x2160 @ 30 | median 124.75 fps (124.2–125.1) | median 124.35 fps (124.1–124.7) | 6 alternating pairs |

- **No throughput win is claimed.** On a blank canvas the encoder is not the bottleneck, so the
  honest result is parity: about 0.5 % slower at 1080p (inside the spread of identical runs) and
  about 0.3 % at 4K.
- **The measurement caught a 2.5× regression that the tests did not.** The first version of the
  hand-off polled `wait_until_free` with `sleep(PUSH_RETRY_WAIT)` (5 ms), which cost a whole sleep
  interval on most frames: **178 fps against 443 fps**. Every unit test passed at that speed. A
  timed `recv_timeout` — same cancel bound, wakes the moment a token lands — is what produced the
  441 above. Only taking the baseline first caught it.
- The existing NVENC export tests decode the same frame counts and PTS sequence as before the
  change, which is the "the output did not change" evidence.
  `NEXIR_REQUIRE_NVENC=1 cargo test -p nexir --lib -- nvenc` → **8 passed, 0 failed, 19 s** (the 8th
  test is new, below).
- `cargo fmt --check` clean. `cargo clippy --workspace --all-targets` adds no warnings — the only
  lint on a changed file is the pair of `std::mem::drop` warnings in `engine.rs` that the base build
  reports at the same two places.
- `cargo test --workspace` passes except `profiling::tests::a_consistent_latency_series_is_not_flagged`,
  which is pre-existing and environmental: it sleeps 10 ms twenty times and fails once measured
  throughput drifts more than 10 % from the latency it stamped (observed: 88.0 vs 100.0 FPS). It
  passes in isolation on this branch **and** on `d27ca95`, and fails in the full parallel suite on
  this branch **and** on `d27ca95` unchanged. Unrelated to export; not touched here.

**Tests added, and their honest limit**

- `export::queue`: a hung encoder, simulated as a `SlotReleaser` that never releases, with the
  render thread parked on the wait — Cancel ends it. Negative control: an encoder that does return
  the slot ends the same wait normally with nothing cancelled, so the cancel test cannot pass on a
  `wait_until_free` that simply always reports cancellation. A worker that went away mid-wait
  reports `WorkerFinished`, not `Cancelled`. Per-slot keying (slot 3 stays needed while its own
  picture is still in NVENC), the untouched-slot fast path, the already-released fast path, and
  release-at-most-once.
- `export::renderer`: `SlotWaitFailed::Cancelled` stops the segment (`Ok(false)`) and
  `WorkerFinished` becomes `RenderError::EncoderGone`, because collapsing the two turns a dead
  encoder into a silent "user cancelled".
- `src/tests/export_validation.rs`:
  `cancelling_a_zero_copy_nvenc_export_ends_it_and_frees_the_dispatch_thread` — the real driver,
  600 frames, cancelled after 16 have been handed over, asserting one terminal `Cancelled` **and**
  that `wait_for_dispatch` returns. The second assertion is the one that can see the #25 symptom; a
  terminal phase on its own cannot.
- Every wait above carries its own bound, so a regression fails instead of hanging the suite.
- **No fault hooks were added to production code.** Every hung encoder above is a fake in a test.
- **A genuinely wedged driver has still never been reproduced here.** What is measured is that the
  waits the render thread now owns are reachable by Cancel, and that a real-driver export cancels
  and frees its dispatch thread. What a driver that actually hangs would do afterwards remains
  reasoned, not observed.

**Still open, so #25 is not closed by this entry**

- **A wedged GPU is not covered.** The render thread's `poll(WaitForSubmissionIndex)` is still
  unbounded and this branch does not touch it: a GPU that stops making progress parks an export the
  way a wedged encoder used to. #25 is about the encoder path, and that is what this is.
- The muxer lock is still avoided rather than bounded (the remainder above, unchanged).
- `EncoderQueue::push` still retries on a 5 ms interval, so a render thread parked on a *full*
  queue still notices Cancel up to one interval late. The slot wait no longer does.

## Checkpoint - 2026-12-29 (#25 merged: PR #30, and the manual checks that closed it)

PR #30 merged into `main` as `0641fa2` (merge commit, head `e07e646` unchanged since it was
opened, CI green), and issue **#25 closed** as `COMPLETED` at the same moment. The branch is gone
locally and on origin.

**Owner-reported manual checks — not agent-verified**

The four checks below were run by hand on a machine with a real GPU by the project owner, on
2026-12-29, and the result is reported second-hand. They matter because they are the four things the
automated suite cannot show for the zero-copy path: it never exercises the UI, never destroys a
device mid-export, and never starts a second export after a cancel in the same process.

* Normal export produces the expected file.
* Cancel, then export again from the same session: the second export works. This is the check with
  the most force behind it. Anything the cancelled export failed to release — an encoder session, a
  registered NV12 buffer, the CUDA context — shows up here rather than never, because NVENC allows
  only a few concurrent sessions (the same cap that makes the existing tests drop their probe
  session before starting) and because a worker that had to be detached would still be holding its
  `Arc<wgpu::Buffer>` handles.
* Device loss during an export is handled, i.e. it still reports as a lost device rather than as
  something wrong with the project.
* Closing the Export window during an export is handled.

None of the four is something this session observed: the suite never drives the UI, never loses a
device on purpose, and never runs a second export in a process that cancelled one. That is why they
are recorded separately instead of being folded into the measured list above, which is only what was
run here. They are claims this file did not measure and does not upgrade.

With those in, #25's remaining risk is the one the entry above lists and this merge does not change:
a **wedged GPU** (the render thread's unbounded `poll(WaitForSubmissionIndex)`), the unbounded
muxer lock, and the 5 ms `push` retry interval. A genuinely hung driver has still never been
reproduced, so the detach behaviour on the NVENC path is still an ownership argument rather than an
observation.

## Checkpoint - 2026-12-29 (the profiling timing flake: wall time is injected, not slept)

`profiling::tests::a_consistent_latency_series_is_not_flagged` had been failing in the full parallel
suite on every machine tried, including in the two entries above, where it is recorded as
environmental and left alone. It is fixed, by removing the thing it depended on rather than by
loosening anything.

**The cause, stated exactly.** The report's own self-check compares mean latency with throughput and
warns above a 10 % disagreement. The fixture needed those two numbers to *agree*, and the only way it
had to produce wall time was `sleep(10 ms)` twenty times. Windows' default timer resolution is 15.6 ms
and a parallel suite makes the overshoot worse, so the run took ~230 ms rather than ~200 ms:
throughput 88.0 FPS against a latency-implied 100.0 FPS, 12 % apart, flagged, assertion failed. The
test was not measuring the report at all; it was measuring sleep granularity, which is why it failed
identically on `d27ca95` and on this branch and passed 5/5 in isolation, where nothing else was
contending for the timer.

**The fix.** `ProfileReport`'s only self-generated quantity was the run's wall time — stage durations,
GPU spans and the latency intervals are all `Duration`s the caller already passes in — so
`ProfilingSessionInner::report(wall_time)` is now the computation, `generate_report()` calls it with
`start_time.elapsed()` exactly as before, and a private `#[cfg(test)] generate_report_at(wall_time)`
calls it with a supplied value. Four tests stopped sleeping:

| Test | Was | Now |
|---|---|---|
| `reported_fps_is_throughput_not_the_inverse_of_cpu_work` | `sleep(120ms)`, band `100 < fps < 600` | 120 ms supplied, `fps == 500.0` and `cpu_bound_fps == 1000.0` |
| `realtime_factor_is_measured_against_wall_time` | `sleep(500ms)`, band `1.0 < x < 4.0` | 500 ms supplied, `realtime_factor == 2.0` |
| `a_latency_series_that_disagrees_with_throughput_is_flagged` | `sleep(200ms)`, ratio `> 1.5` | 200 ms supplied, 1000 FPS implied vs 200 FPS measured |
| `a_consistent_latency_series_is_not_flagged` | 20 × `sleep(10ms)` | 200 ms supplied, both series exactly 100 FPS |

Removing the timing turned three of them from bands into exact equalities, which is the part worth
the change: a band exists only because the fixture could not say what number it expected.

**`#[cfg(test)]` and not a `Clock` trait, on purpose.** A trait with a system and a fixed
implementation was the other option and is the wrong size here: `Instant` cannot be fabricated, so it
would have meant re-plumbing `start_time`, `StageTimer` and every `Instant::now()` in the file to make
a quantity that was never the problem go away. The seam is one private function, invisible outside the
module, and `generate_report` has no path to it.

**Measured.** `cargo test -p nexir --lib` three consecutive times in the full parallel suite: **500
passed / 0 failed each time** — the run that previously failed 2/2. Full workspace suite **549 passed /
0 failed** (500 lib + 3 + 4 + 1 + 41), the first clean full-suite run on this machine; `cargo
fmt --check` clean; `cargo clippy --workspace --all-targets` unchanged at 19 lib / 41 lib-test
warnings, none of them new. Four mutations, each caught by the test that owns the behaviour:
warning tolerance 0.1 → 100 caught by the disagreeing-series test; throughput computed from the CPU sum
(the original bug) caught by three tests including the consistent-series one; `generate_report`
returning a fabricated 50 ms caught by the new control test; `realtime_factor` dropping its
`/ target_fps` caught by the realtime test.

**The control that keeps the seam honest.** `generate_report_reads_the_real_clock_and_supplying_one_does
_not_stick` — a test that *can* name the wall time is also a test that could assert anything, so this
one asserts the real report sees a clock advancing between two calls, that the reported time covers
time the session was actually alive, and that `generate_report_at` is an argument rather than a
mutation of session state. Its bound is taken by spinning, not sleeping, so it does not reintroduce the
dependency it removes. The threshold in the report's self-check is untouched at 10 %, and the
disagreeing-series test is the negative control proving the warning still fires; that pair is the
reason this is a fix and not a suppression.

**Still recorded elsewhere and now stale.** `.github/workflows/ci.yml`'s long comment counts this test
among the 16 reasons it refuses to run the full suite. That claim is out of date; the comment is
rewritten by the CI change rather than patched twice here.

## Checkpoint - 2026-12-29 (PR #34: CI runs clippy at `-D warnings` and the whole suite, and the encoder tests now say so when they cannot run)

Third of the five items in this chain, and it had to be third: a workflow cannot be
trusted to run the whole suite while one of its tests fails about once in four runs, so
PR #33 (the profiling report takes its wall time as an argument instead of sleeping for
it) merged first, as `5a9f355`. This PR is one change with three parts, because each part
is only honest with the others: the crate compiles clippy-clean, CI runs clippy at
`-D warnings`, and CI runs the whole workspace suite and prints what it could not run.
A clippy gate that nothing had ever run would be decoration; a full suite whose twenty-one
encoder tests silently passed while encoding nothing would be worse than the scoped run it
replaces.

### Before, measured

`clippy 0.1.98 (48a229ceae 2026-09-01)`, base `d21e81e`,
`cargo clippy --workspace --all-targets --locked -- -D warnings`: **exit 101**.

Without `-D warnings` the same command exits 0 and reports `nexir (lib)` **19 warnings**
and `nexir (lib test)` **41 warnings (19 duplicates)** - 41 distinct sites:
12 `field_reassign_with_default`, 11 `chunks_exact_to_as_chunks`, 4 `manual_slice_fill`,
3 `unnecessary_map_or`, 3 `drop_non_drop`, 2 `manual_repeat_n`, 2 `doc_lazy_continuation`,
and one each of `assertions_on_constants`, `items_after_test_module`, `let_and_return` and
`while_let_loop`. `ui`, the examples and `src/bin/bench.rs` came in clean: those were
PRs #22 and #23, and the 2026-12-28 checkpoint recorded the lib's own 19 and 41 as
"deliberately untouched". This is that decision, taken.

### After, same machine, same command

**exit 0, 0 warnings**, and `cargo fmt --all -- --check` exit 0. Nothing was relaxed to
get there: no crate-level or module-level `#[allow]` was added, and the only suppressions
in the diff are three statement-level `#[allow(clippy::drop_non_drop)]` (`engine.rs:1401`,
`engine.rs:1518`, `tests/export_validation.rs:348`), each with its reason on the statement.
Those three are a closure or a sink being dropped so that its `&mut` borrow ends before
the next call takes it again; `drop` on a type with no `Drop` impl is exactly what the lint
sees, and the alternative it implies - letting the binding reach the end of its block -
does not compile. Deleting the `drop` is not a style preference here, it is a borrow-check
error.

### Then CI's `stable` moved to 1.101, and it disagreed

The first CI run of this PR failed at the new clippy step. Not on something this branch
introduced: `dtolczyk/rustup@v1.2.3` installed `rustc 1.101.0 (2026-12-22)` where this
machine has `1.98.1`, and that release tightened two lints that the 41 sites this PR
already fixed had not included:

- `unnecessary closure used with bool::then`, **10 sites**: `io/interop_decode.rs` (2),
  `render/resource.rs` (1), `src/bin/bench.rs` (6), `examples/b_decode_split_probe.rs` (2).
  `.then(|| <arithmetic>)` became `.then_some(<same arithmetic>)`. The bodies only read
  fields and divide, so evaluating eagerly changes nothing; and because the divisions are
  floating-point, a zero divisor in the branch that was not taken would produce `inf` or
  `NaN` rather than a panic - and that value is discarded anyway.
- `the loop variable i is used to index track_ids`, **1 site**: `timeline/mutation.rs:661`
  in `insert_clip_ripple`. `for i in 0..store.len()` became
  `for (i, &clip_track) in store.track_ids.iter().enumerate()`. Same index sequence,
  because `store.len()` is `ids.len()` (`store.rs:134`) and `TimelineStore::assert_coherent`
  (`store.rs:185`) asserts `track_ids.len() == ids.len()`; that is the SoA invariant the
  file is built on, now said in the loop instead of in a comment.

Still no `allow` of any kind added. Both toolchains are clean now - clippy 0.1.98 and
0.1.101 each exit 0 on `--workspace --all-targets -- -D warnings`, and `cargo fmt --all
-- --check` exits 0 under rustfmt 1.9.0 (from 1.98.1) and 1.12.0 (from 1.101.0). The full
suite was re-run after these eleven fixes too: `cargo test --workspace --locked` again
558 passed / 0 failed with no encoder skip line, which is the number quoted below.

### The fixes are mechanical, and one file proves the claim

`noise_reduction.rs` is the largest entry in the diff - 110 lines added, 111 deleted - and
almost all of it is the `#[cfg(test)] mod tests` (231 lines) moving from the middle of the
file to the end, which is what
`items_after_test_module` asks for. Byte-precise proof, taken from the blobs rather than
from a diff that cannot show a move: sorted non-blank lines of `origin/main`'s version
against this head's differ by exactly five lines out and two in -
`let wola = Self { … }; wola` becoming `Self { … }`, which is `let_and_return`. Nothing
else in that file changed.

The other classes are equivalences that do not need a proof of that size, but they are
stated so a reviewer can check them:

- **`chunks_exact(n)` / `chunks_exact_mut(n)` → `as_chunks::<n>().0` / `as_chunks_mut::<n>().0`**
  (11 sites: `audio_decoder.rs`, `video_encoder.rs`, `gpu_timer.rs`, four audio effect
  tests, `fused_grade.rs`). Same partition, same length (`len / n`), same panic-free
  contract; where the original iterator was zipped or mapped, the replacement adds
  `.iter()` / `.iter_mut()` on the `&[[T; N]]` slice. `gpu_timer.rs` needed no `.iter()`
  because a `for` over a slice is already an `IntoIterator` over references.
- **`x = Default::default(); x.field = v;` → a struct literal with `..Default::default()`**
  (12 sites, all in `#[cfg(test)] mod` blocks in `chain.rs` and `compressor.rs`). Field
  order in the literal matches the order the assignments happened in. One pair became
  `CompressorConfig { detector: Rms, ..peak_config.clone() }` where the second config had
  been built by cloning the first and mutating one field - same resulting value, and now
  the field that differs is the only one written.
- **`for s in &mut buf { *s = v }` → `buf.fill(v)`** (4), **`extend(std::iter::repeat(0.0, n))`
  → `repeat_n(0.0, n)`** (2), **`map_or(true, f)` → `is_none_or(f)`** (3, in
  `export/progress.rs`: those three predicates decide whether the export dispatch thread
  has finished, and `Option::is_none_or` is the same truth table with the name of the
  question).
- **`assert!(!cfg!(windows), …)` → `if cfg!(windows) { panic!(…) }`** in
  `render/device.rs`. `assert!` on a compile-time constant is a runtime check that can
  never fail, which is what `assertions_on_constants` objects to. The arm is the
  "no backend matched at all" arm; on a Windows build it must always fail, and the
  rewritten form says that without pretending the condition is data. It cannot be
  unit-tested: reaching it needs a host where no wgpu backend resolves, and this
  repository has never had one.
- **`while let Ok(…) = … { break unless … }` → the loop the condition already expresses** in
  `tests/hw_decode_negotiation.rs`, and a blank `///` line before a continued sentence in
  `bench_media.rs` for `doc_lazy_continuation`, which was making rustdoc swallow the
  following paragraph.

### CI: what `.github/workflows/ci.yml` does now

Job renamed `Format, clippy, build, full test suite`. Two steps added, two replaced:

- **`cargo clippy --workspace --all-targets --locked -- -D warnings`.** The workflow still
  installs its pinned FFmpeg first, because nothing links without it. The toolchain is
  still floating `stable`, which both workflows already chose; that is a real consequence
  and it is written in the file - a new clippy release can redden CI on code that passed
  the day before, and the remedy is to fix the site or allow one statement with a reason,
  never to loosen the gate.
- **`cargo test --workspace --locked -- --nocapture`**, piped through `Tee-Object`, followed
  by a step-end list of every line containing ` SKIP `, then `exit $code` where `$code` is
  cargo's exit code. It replaces the two scoped steps (`audio::effects`, `-p ui`), both of
  which are subsets of it. `--nocapture` is not cosmetic: libtest captures the output of a
  *passing* test, and a skip prints from a test that then passes, so without it the skip
  list would be empty - which is the failure mode this whole section exists to prevent.
- The header comment no longer argues for scoping. It records what the 2026-12-26
  measurement actually showed (423 passed / 16 failed on a driver-less `windows-2022`
  runner), what has since handled those 16 (fifteen encoder tests, plus the timing
  assertion PR #33 fixed), and what a run on that image therefore does **not** prove:
  nothing about an encoder, a muxer or exported pixels, named test by test in the log.

### The guard: what "skipped" had to become

Twenty-one tests depend on an H.264 or HEVC encoder that opens. They now ask, once per
codec,
by calling the thing the export calls - `VideoEncoder::open` on a probe job built from
`ExportJob::preset_web_h264` (`src/tests/mod.rs::hardware_encoder_or_skip`) - and on
failure print `[<module>] SKIP <test>: <reason>` and return. A cheaper question was
rejected because it lies: `avcodec_find_encoder_by_name("h264_nvenc")` answers on a
driver-less host, because the build registers the encoder and it is `avcodec_open2` that
cannot load `nvEncodeAPI64.dll`; a name lookup reports "available" on exactly the machines
where the export then fails. `NEXIR_REQUIRE_NVENC=1` turns a skip into an assertion
failure, which is how a machine that does have an encoder proves it ran the encoder path
instead of routing around it.

Coverage, not "some tests skip now": 16 guard sites in `tests/export_validation.rs` (14
test bodies and the two shared case helpers `run_nvenc_case` / `run_text_export_case`) and
4 in `tests/colour_plumbing.rs`, which together cover 21 tests - the three NVENC matrix and
zero-copy cases reach it through the helpers. Three of those tests previously relied on
`nvenc_available_or_skip`, which asks about CUDA interop and so does not fail on a machine
that has CUDA interop but no vendor encoder; each now carries its own guard, with the
reason at the call site.

**The probe has a control test, because a probe that leaked a session would be a lie of a
different shape.** `the_encoder_probe_leaves_the_encoder_usable` runs both codec probes and
then requires a real forced-CPU export to reach `Done` and write a file, so a leaked codec
context fails by name instead of showing up as the next test in the suite failing for an
unrelated reason.

**Encoder opens are serialised suite-wide, and that was measured, not assumed.** With the
probe added and four tests opening encoders without a lock, five full-suite runs on this
machine lost two of them to `avcodec_open2` under parallel load
(`encoder_context_carries_requested_color_description` and
`node_decodes_the_pattern_using_the_signalled_matrix`, with `OpenEncodeSessionEx failed:
invalid version (15)` and `No capable devices found` from `hevc_nvenc` in the same logs);
six consecutive runs after every encoder open took `tests::cuda_lock()` reported no such
failure. A refused open is otherwise indistinguishable from an absent encoder, which is the
one question the probe is asking.

### Verification

All local, all on this machine (RTX 3050, driver 32.0.16.1088, `C:/ffmpeg` LGPL build):

- `cargo fmt --all -- --check` exit 0. `cargo clippy --workspace --all-targets --locked --
  -D warnings` exit 0.
- `cargo test --workspace --locked -- --nocapture`: **558 passed / 0 failed** three times in
  a row, and a fourth run of the same command without `--nocapture` reported the same 558
  with exit 0 (lib 509, `ui` 41, `src/bin/bench.rs` 4, `handler_as_hal_probe` 1,
  `audio_dsp_bench` 3, doc-tests 0). Includes the profiling test PR #33 fixed - none of
  these runs carries a `--skip`.
- `NEXIR_REQUIRE_NVENC=1 cargo test -p nexir --lib`: **509 passed / 0 failed**, no
  encoder-related skip line printed, and the control test
  `the_encoder_probe_leaves_the_encoder_usable` ran and passed rather than retiring. The
  other half of the proof: the guards do not hide a machine that could have run the tests.
- **Simulated CI host**, by emptying `hw_candidates` in `src/export/video_encoder.rs` (both
  rows, H.264 and H.265) so `HardwareEncoderRequired` is what every export sees. All three
  runs below were made after the merge of #33 and none of them carries a `--skip`:
  - guards live: `cargo test --workspace --locked -- --nocapture` → **558 passed / 0
    failed**, 21 encoder skip lines (29 ` SKIP ` lines in total, the other eight being
    `media_compat`'s own pre-existing fixture skips). This is what the CI job should look
    like on a driver-less runner.
  - probe forced to answer "available", same simulated host: `cargo test -p nexir --lib` →
    **488 passed / 21 failed**, and the twenty-one are named test by test in the log -
    which is what this job would look like without the guards, and what it looked like in
    the 2026-12-26 measurement.
  - the same simulated host with `NEXIR_REQUIRE_NVENC=1`: the same twenty-one tests fail
    with `NEXIR_REQUIRE_NVENC is set but no <codec> encoder opened here`.
  `hw_candidates` and the probe were restored afterwards and verified unchanged against the
  commit (`git status` shows neither file dirty).
- CI's own run of the new job is what remains: this file has never claimed a Windows runner
  result it did not read.

### Reasoned, not measured

- The claim that WARP serves the full suite on `windows-2022` rests on PR #14's throwaway
  measurement at 439 tests, not on this suite at 509. What is new here - the guard -
  removes the only known reason that suite failed there, and the guard path itself was
  exercised here by simulation rather than by a driver-less run.
- Which `media_compat` fixtures can be encoded on the runner. Those tests have their own
  pre-existing skip and their own printed reason; eight of them skip on this machine
  because the external `ffmpeg` cannot write the fixture, and CI's list will say which
  happen there.
- Whether floating `stable` breaks the clippy step next week. Not measurable; the file says
  what to do if it does.

### What this closes and what it does not

Closes the open decision recorded in `docs/plans/08-next-roadmap-draft.md` as "Decide
whether to widen `.github/workflows/ci.yml` to a scoped `nexir` lib gate": the gate is
wider than scoped now, and there is no hand-maintained exclusion list, because the
exclusions are per-test facts rather than filters in a workflow file. Does not close: the
unbounded `poll(WaitForSubmissionIndex)` wait in `src/export/renderer.rs`, and the unbounded
muxer lock in `src/export/engine.rs`. Those are the next two items, and neither is fixed by
anything in this PR.

## Checkpoint - 2026-12-29 (the export's GPU waits are bounded, and they no longer report a frame as finished when it is not)

Branch `fix/bounded-gpu-wait`, off `main` at `8cde2fa`. Not merged: the owner's manual export
runs are listed at the end and this file does not pre-empt them.

### What the code actually did

Four places waited on the GPU in the export, all with
`Device::poll(Maintain::WaitForSubmissionIndex)`: the two frame-readback entries in
`src/export/readback.rs` (`map_read`, `map_strip_unmap`, the software-encoder path), and the
two hand-off points in `src/export/renderer.rs` where a finished texture is passed to NVENC.
`readback.rs` additionally parked on `Receiver::recv()` with no timeout behind that poll.

The wait was not merely unbounded. It lied, and the lie came out as success:

- `wgpu-core-0.19.4/src/device/resource.rs:331-338` calls `Device::wait(fence, index,
  CLEANUP_WAIT_MS)` — 5 000 ms, `device/mod.rs:36` — **discards the `bool` it returns**, and
  then sets `last_done_index = index_to_wait_for` regardless. On dx12 (`wgpu-hal-0.19.5/
  src/dx12/device.rs:1557-1638`) that `bool` is `Ok(false)` on `WAIT_TIMEOUT`.
- So after 5 s the submission counted as complete. `triage_mapped` released the buffer, the
  `map_async` callback fired `Ok`, and `map_strip_unmap` handed the encoder the contents of a
  staging buffer the GPU was still writing. At the NVENC sites the same lie handed the
  encoder a texture mid-write.
- Neither case was an error path. A GPU that fell more than 5 s behind produced a video with
  a torn frame in it and an export that reported success. The `recv()` behind the poll was
  the genuinely unbounded part: `Device::poll` errors do not return to the caller in 0.19
  (`wgpu-0.19.4/src/backend/wgpu_core.rs:1420` routes them to `handle_error_fatal`), so a
  poll that died left the thread waiting on a channel whose producer had already run.

### The mechanism now

`src/export/gpu_wait.rs` holds one loop and two signals. `bounded_wait` drives a
non-blocking `Maintain::Poll`, checks the channel, compares against its own deadline, and
pauses 250 µs. The signal is the callback `wgpu` was always going to call:

- a buffer's `map_async` callback for a readback — per buffer rather than per submission;
- `Queue::on_submitted_work_done` for a submission, registered immediately after `submit` and
  carried in `inflight` in place of the `SubmissionIndex`.

That second one is the part worth writing down. `wgpu-core-0.19.4/src/device/life.rs:407-411`
attaches the closure to the newest live submission, and `triage_submissions` (`life.rs:346-373`)
fires it only when that submission retires, decided from the value handed in — which under
`Maintain::Poll` is `get_fence_value`, a read, not a wait. `device_poll` runs the collected
closures before returning (`device/global.rs:2118`), so the loop's own poll is enough to
deliver them.

The blocking wait could not be kept as a fast path in front of the callback. Calling
`poll(WaitForSubmissionIndex)` is what corrupts `last_done_index`, and through `triage_mapped`
that is exactly how a false `Ok` reaches the map callback: a hybrid would have kept the bug it
was meant to detect. So no blocking poll call remains in `src/export/` — `git grep -n
"Maintain::Wait" -- src/export` returns two lines, both of them prose: a comment in
`renderer.rs` describing what was removed, and a doc line in `gpu_wait.rs`.

Failure text is preserved on purpose. `RenderError::GpuTimeout` became `GpuTimeout(String)`
carrying the reason, because `engine.rs:587` formats the render error with `{:?}` and
`describe_failure` classifies it with `is_device_lost_text`; a recorded device loss seen during
a wait therefore still reaches the user as "the driver reset it" rather than as a mystery
failure, and a wait that ran out still does not.

`GPU_WAIT` is 30 s. A healthy frame through the export's GPU path is about 15 ms — 66.9 FPS
at 4K30 under `bench --export`, the reading already cited in `src/export/readback.rs` — and the
readback itself measured 1.4 ms (1080p) and 5.3 ms (4K) here, so the bound is 2 000× the frame,
5 600× the readback, and 6× the timeout it replaces: a slow-but-healthy frame is not what fails
an export here.

### Measured

RTX 3050, driver 32.0.16.1088, `C:/ffmpeg` LGPL build.

**NVENC export throughput, `examples/nvenc_export_probe.exe`** (empty timeline, so a pipeline
overlap measurement; one export per process, base and candidate alternating in the same loop,
as that example's own header requires). Both binaries built from the committed tree, run against
each other on this machine:

| Canvas | Frames | main (`WaitForSubmissionIndex`) | branch (bounded work token) | Δ |
| --- | --- | --- | --- | --- |
| 1920×1080 | 600 | 460.0 fps (457.2–460.6), n=5 | 459.2 fps (454.9–461.7), n=5 | −0.2% |
| 3840×2160 | 240 | 121.2 fps (120.9–121.4), n=5 | 121.4 fps (119.8–121.7), n=5 | +0.2% |

An earlier draft of the branch, at 2 ms pacing, had also measured parity: +0.13% at 1080p
(n=7) and +0.2% at 4K (n=5), and a re-run of that draft at 4K came back at exactly 0.0%. The
spread between two runs of the *same* binary is of the same size as every difference in these
tables, so what they show is parity and not the sign of any of them. That is enough to keep the
token hand-off, which was never claimed to be faster; it is there because the submission index
could not be trusted.

**What the pacing costs, measured rather than argued.** The first draft paused 2 ms between
polls. A throwaway harness (built, run, deleted; not committed) timed the bounded wait against
the old `poll(WaitForSubmissionIndex)` + `recv()` on the same device, same copies, same process,
300 rounds each, alternating which style went first so that neither owned the round's first
wait:

| Canvas | old poll + recv | bounded at 2 ms | bounded at 250 µs (final) |
| --- | --- | --- | --- |
| 1920×1080 | 1.37 ms mean / 1.31 median | 2.36 / 2.39 (**+1.00 ms**) | 1.65 / 1.58 (**+0.28 ms**) |
| 3840×2160 | 5.32 ms mean / 5.36 median | 7.04 / 7.19 (**+1.70 ms**) | 5.63 / 5.68 (**+0.31 ms**) |

A pause is also the granularity at which a finished frame is noticed, so 2 ms was a real cost:
a third of a 4K readback, spent waiting to be told it had ended. That is why the constant is
250 µs and why its doc comment carries these numbers. At 1080p the final figure is +20% on a
1.4 ms wait, in an export that spends 15 ms a frame, on the encoder path that does not use
readback at all.

**Tests.** 12 new: 6 beside the code in `src/export/gpu_wait.rs`, and 6 in `src/tests/gpu_wait.rs`
— 5 of those against a real device, the sixth being the one that only records what the other
five cannot show. `cargo test --workspace --locked`: **570 passed / 0 failed** (lib 521, `ui` 41,
bench 4, `handler_as_hal_probe` 1, `audio_dsp_bench` 3), zero ignored, and no encoder-guard `SKIP`
report at all — this machine has NVENC, so nothing was skipped. The only occurrence of "skip" in
the log is the test name `which_widths_can_skip_the_repack`. `cargo fmt --all -- --check` exit 0
under rustfmt 1.9.0 and 1.12.0; `cargo clippy --workspace --all-targets -- -D warnings` exit 0
under clippy 0.1.98 and 0.1.101.

**The tests were shown to bite, by mutation.** Each mutant was applied, run, and reverted, with
the restored file's hash compared against the pre-mutation snapshot. The only edits to
`gpu_wait.rs` after these runs were the pacing constant and doc text, neither of which changes
what a mutant breaks:

- `bounded_wait` reporting a timeout unconditionally: 8 of the 12 fail.
- the deadline comparison removed: `a_wait_that_never_gets_a_result_stops_at_its_limit` does
  not return; killed after 60 s. A test that would have passed nothing.
- the drive step removed, so the device is never polled: the negative control and both device
  waits each return at the bound — 30.03 s, 30.50 s, 30.52 s in the log. This is the proof
  that the poll, and not the bound, is what delivers a healthy frame: with no poll a real GPU's
  completed work is never noticed at all.

The mutation runs initially disagreed with themselves — a "pristine" re-run failed after a
revert — because `Copy-Item` preserves the snapshot's older mtime and cargo reused the mutated
binary. Touching the restored file fixed the harness, and every number above is from a run
whose source was verified afterwards.

### Reasoned, not measured

- **No wedged GPU has ever been produced here**, so "an export that cannot get its frame now
  fails instead of shipping a torn one" rests on the `wgpu-core` source above and on the drive
  mutation, not on an observed wedge. The 30 s bound has therefore never fired in anger.
- **A callback firing early cannot be observed by a test**, and `src/tests/gpu_wait.rs` says so
  in its own `what_these_tests_cannot_show_is_on_the_record`: every instrument that reads the
  result of a submission has to wait for it. The early-false-`Ok` this change removes came from
  a >5 s operation, which no test here runs.
- **TDR interaction.** Windows resets a wedged GPU after roughly 2 s, so a real hang usually
  arrives as a device loss or a `handle_error_fatal` panic — paths this change leaves alone —
  rather than as our bound. The bound is for a fence that neither signals nor resets.
- **`GPU_WAIT = 30 s` is a policy choice**, not a measurement. Its anchors are in its doc
  comment; nothing here proves 30 s is the right number, only that it is far above a healthy
  frame and above the value being replaced.

### Found and not changed

- `ui/src/app.rs:796,801,2533,2537` — the eyedropper and chroma-key colour picks call
  `poll(Maintain::Wait)` on the same `GpuDevice` the export runs on (`ui/src/app.rs:2165` passes
  `Arc::clone(&self.device)` to `ExportEngine::new`). This matters more than it looks.
  `Device::maintain` (`wgpu-core-0.19.4/src/device/resource.rs:322-338`) applies the same
  `CLEANUP_WAIT_MS`-and-discard-the-`bool` behaviour to `Maintain::Wait` as it did to
  `WaitForSubmissionIndex`, and `Maintain::Wait` waits for *everything*: a colour pick that
  times out retires every submission on the device, including the export's, and fires this
  branch's callbacks with a completion the GPU never produced. So the branch makes the
  export's own waits honest and bounded; it does not make the device honest, and a ≥5 s GPU
  stall plus a colour pick is still a route to a false `Ok`. Not fixed here because a colour
  pick has no file to corrupt, and because making one able to fail is a UI behaviour change of
  its own. Named in `src/export/gpu_wait.rs` and asked about as manual check 5 below.
- `src/io/interop_decode.rs:761` waits with `WaitForSubmissionIndex` on the import decode path.
  Same mechanism, different thread and different hot loop; changing it needs an import
  throughput measurement of its own. Its comment now says the export site moved and this one
  did not.
- `src/render/gpu_timer.rs:347,406` (profiling) and the eleven sites in `src/bin/bench.rs`,
  where the blocking poll is the thing being measured, not a correctness hazard.
- The `WaitForSubmissionIndex` uses in `src/tests/*` are tests reading their own results.

### Manual checks asked of the owner

Nothing here was run through the UI, and none of it is a substitute for the two exports:

1. A normal 4K and a 1080p NVENC export from the Export window, with the log open: expect no
   `never completed` line, and the same output file as before the change.
2. Cancel mid-export, twice: once at the start and once while the GPU is behind (a long
   timeline, several effects). Cancellation was previously unreachable for up to 5 s inside the
   hand-off wait; it should now feel immediate and still report `Cancelled`, naming the staged
   `.incomplete` file.
3. A forced driver reset during an export (the TDR trick used for the 2026-12-26/27 checkpoints)
   and a look at the failure text: it should still read as a lost device, which is what
   `a_loss_still_reads_as_a_loss_after_the_engine_wraps_it` pins in code but cannot show on
   hardware.
4. A software-encoder export, i.e. a job whose encoder is not NVENC, so `ExportBackend::Cpu`
   and the readback path run for real. No automated figure exists for that path's end-to-end
   throughput on this machine — the probe table above is the NVENC path, and the pacing table is
   the wait in isolation.
5. The colour pick on the shared device, because of the limit described above: start a long
   export, then use the eyedropper in the Inspector a handful of times, and pick a chroma-key
   colour. Nothing should change about the export, and the picks should still return the right
   colour. If an export ever reports a strange frame around a colour pick, that is the
   `Maintain::Wait` in `ui/src/app.rs`, not this change.

### What this closes and what it does not

Closes the first of the two items the 2026-12-29 PR #34 checkpoint named as unfixed: "the
unbounded `poll(WaitForSubmissionIndex)` wait in `src/export/renderer.rs`", including its two
readback siblings. Does not close: the unbounded muxer lock and write in
`src/export/engine.rs`, which is the next item, and the import-path wait named above.
