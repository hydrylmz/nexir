# Physical Playback & Desktop Interaction Acceptance Harness

## Purpose

The master audio-effects theme was closed with project-owner sign-off on
2026-12-13 for the physical-device playback and interactive desktop
acceptance item. That sign-off was an owner decision, not a measurement:
the last captured machine evidence was device/stream initialization only.

This harness makes that item reproducible where hardware and desktop
automation are available, and makes the boundary between what automation
can and cannot prove explicit. It is the entry point referenced by
`docs/plans/07-repository-hardening-followup.md` (Task 3).

## Evidence Classes

Every run must record the three classes below **separately**. A result in
one class is never evidence for another.

| Class | What counts as evidence | Automatable in this repo? |
|---|---|---|
| A. Device/stream initialization | Log lines from a real launch: adapter selection, CPAL stream status, InteropCapability probe, startup completion, absence of crash reports | Yes — `acceptance_smoke.ps1` |
| B. Audible output | A human listener confirming a known test signal at a physical device, or a loopback recording of the render endpoint showing non-silent PCM at the expected times | No listener or loopback capture tooling in this repo |
| C. Desktop interaction | Real mouse/keyboard input producing the expected UI state change, observed by the operator | No desktop automation harness in this repo |

Labels used in results: `measured`, `partially measured`,
`not reproducible in this environment`.

**Stream initialization is never audible evidence.** A CPAL stream in
`play` state with status `true` proves only that an endpoint was opened.

## Prerequisites

1. **Physical audio device** — a working render endpoint (speakers or
   headphones) set as the default output. The smoke script lists present
   hardware via `Win32_SoundDevice` as context; CPAL opens the default
   endpoint.
2. **GPU/runtime** — any wgpu-compatible adapter. The application logs the
   selected adapter name, vendor, and backend. Optional CUDA/NVENC support
   is delay-loaded; its absence is recorded by the InteropCapability probe
   and is not a failure of this harness.
3. **Media fixture** — a deterministic clip **with an audio track**,
   generated with the `ffmpeg` command below. The repository commits no
   playback fixture. A `test_export.mp4` found in the working tree is export
   **output** from `examples/test2.rs` or `examples/export_test.rs`, not an
   input clip, and **must not be used** as an audible-playback fixture. The
   same applies to `test_export.incomplete.mp4`: since PR #19 an export is
   written under that name and renamed onto its requested path only on full
   success, so an `.incomplete` file is the partial of an export that did not
   finish. It is an artefact of the same kind, never a fixture, and safe to
   delete.
4. **Deterministic input mechanism** — for Class C, one of:
   - a human operator following the scripted procedure below (minimum
     viable, what this harness documents), or
   - OS-level UI automation (e.g. Windows UI Automation) driving the real
     window — not present in this repository, or
   - egui-level input injection in a headless test — deterministic, but it
     exercises the egui layer, not the desktop/windowing stack, so it does
     not satisfy Class C on its own.

## Fixture Generation

Following the repository convention (`src/bench_media.rs`): fixtures are
generated with the `ffmpeg` CLI, not committed. `NEXIR_FFMPEG` overrides
the binary location; `ffmpeg` on `PATH` is the normal case.

A 10-second 440 Hz tone with a visible test pattern:

```text
ffmpeg -f lavfi -i "sine=frequency=440:duration=10" ^
       -f lavfi -i "testsrc2=size=640x360:rate=30" ^
       -c:a aac -b:a 128k -c:v libx264 -pix_fmt yuv420p ^
       -shortest acceptance_tone.mp4
```

(PowerShell: use `` ` `` line continuations; in cmd use `^` as above.)
The expected audible result is a steady 440 Hz tone for 10 seconds.

## Entry Points

### Automated: `acceptance_smoke.ps1` (Class A only)

```text
powershell -ExecutionPolicy Bypass -File .\acceptance_smoke.ps1 [-Seconds 15] [-Profile debug|release]
```

Builds `ui`, launches it for the window, stops it, and asserts on the
application log (`target\<profile>\nexir_log.txt`):

- process stayed alive for the full window
- `Selected GPU Adapter: ...` line present
- `CPAL audio stream status: true`
- `InteropCapability probed: ...` line present
- `NexirApp::new: completed successfully!`
- no `NEXIR CRASH REPORT` in the log
- no `[audio] Failed` in the log

Exit code 0 = all checks passed. The script prints the verbatim evidence
lines; attach its output to any acceptance record. It never claims
Classes B or C.

### Manual: audible output (Class B)

1. Generate the fixture (above). Connect and select the physical output
   device.
2. Launch the application (`cargo run -p ui`).
3. Import `acceptance_tone.mp4` through the media pool, add it to the
   timeline, and start preview playback.
4. Record, with timestamp and operator name:
   - the moment playback starts and stops,
   - whether a continuous 440 Hz tone is audible for the clip duration,
   - whether level is present after the master bus (any master effect
     enabled should be heard as a change, e.g. limiter bypass vs. on),
   - any dropout, glitch, or silence during playback.
5. A positive record requires the operator to have heard the expected
   signal; a launch without playback is a failed run, not a skipped one.

Optional instrumentation (not in this repo): a WASAPI loopback capture of
the render endpoint analysed for non-silent RMS would upgrade this class
from operator-reported to machine-measured.

### Manual: desktop interaction (Class C)

1. Launch the application.
2. Perform and record each step's observed result:
   - drag a clip between tracks,
   - trim a clip edge with the mouse,
   - delete a selected clip (Delete) and ripple-delete (Shift+Delete),
   - undo/redo the deletion,
   - adjust a master-effect control in the inspector and observe the
     timeline/preview response,
   - resize the window and confirm the layout reflows.
3. A positive record names the operator, date, and the outcome of each
   step.

## Recording a Run

Append a dated section to `docs/plans/00-project-status.md` with:

- the smoke script output (Class A),
- the Class B and C records or an explicit
  `not reproducible in this environment` statement with the missing
  prerequisite,
- the overall label: `measured` (all three classes), `partially measured`
  (A plus some of B/C), or `not reproducible in this environment`.

## Current Record — 2026-12-14

- Class A — `measured`: `acceptance_smoke.ps1 -Seconds 15` passed 7/7
  checks. Qualification recorded later: six of those seven carried evidence.
  The seventh, `no-audio-failure`, tested `-like '*[audio] Failed*'`, and in
  `-like` the brackets are a character class, so the pattern never matched the
  line the application writes — the check could not fail for any log. The run's
  log is gone, so that one assertion cannot be re-checked either way; the record
  below stands on the other six. Fixed in `acceptance_smoke.ps1` (see
  `docs/plans/00-project-status.md`, 2026-12-25). Adapter: NVIDIA GeForce
  RTX 3050 (Vendor 0x10DE, Backend Dx12);
  `CPAL audio stream status: true`; InteropCapability probed with
  `transport: None` (CUDA interop delay-load not engaged on this machine);
  no crash report. Present audio hardware: Realtek High
  Definition Audio, NVIDIA High Definition Audio, USB audio device (all
  `OK`).
- Class B — `not reproducible in this environment` as automation: no
  loopback capture tooling in the repository; requires the manual
  procedure above. Owner sign-off of 2026-12-13 remains the standing
  evidence.
- Class C — `not reproducible in this environment` as automation: no
  desktop automation harness; requires the manual procedure above.
- Overall: **partially measured** (initialization measured; audible output
  and desktop interaction not).
