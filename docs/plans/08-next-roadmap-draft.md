# Next Roadmap — Draft

## Status

Draft, not an active plan. Two owner inputs are missing and both change the
ordering below:

1. The licensing decision in `docs/licensing.md` — option (a) a GPL-compatible
   licence, or option (b) an LGPL FFmpeg build. Theme A is the rest of that work
   and cannot start before the choice.
2. The v0.1.3 manual acceptance result from
   `docs/acceptance/physical-playback-harness.md`. If that run reports a defect,
   the defect becomes the first theme and everything below shifts.

Nothing here is approved work. Each theme is a candidate, with the measurement
or code fact that motivates it.

## Measured inputs this draft relies on (2026-12-16)

- `dumpbin /dependents` on the release build: normal imports are
  `avformat-62.dll`, `avcodec-62.dll`, `avutil-60.dll`, `swscale-9.dll`,
  `swresample-6.dll`; delay imports are `nvcuda.dll` and `nvEncodeAPI64.dll`.
- `avformat-62.dll` imports `avcodec-62.dll` and `avutil-60.dll`. Nothing in
  that graph imports `avdevice-62.dll` or `avfilter-11.dll`, and only
  `avdevice-62.dll` needs `avfilter-11.dll`.
- `package_windows.ps1` produced a 91.4 MiB ZIP whose entries are the executable,
  seven FFmpeg DLLs, and `README.txt`. No licence or notice file is in it.
- `NEXIR_REQUIRE_NVENC=1 cargo test` passes with the NVENC cases running
  (5/5 resolution matrix, 4/4 flush lengths), so the zero-copy export path now
  has live hardware coverage on this machine.
- `cargo metadata --no-deps` reports `workspace_default_members` as the root
  package only, confirmed by a bare `cargo build` not recompiling `ui` after
  `ui/src/main.rs` was touched.
- Three `dead_code` warnings in the `nexir` lib, in both debug and release
  builds.

## Theme A — Licence compliance for the distributed ZIP

Blocked on the owner's choice recorded in `docs/licensing.md`. Either option
needs:

- A `LICENSE` for Nexir and a `license` field in `Cargo.toml`.
- `THIRD_PARTY_NOTICES` covering FFmpeg, the Rust crates (measured: 367 packages
  in the Windows resolve graph, all permissive, none copyleft), and the
  Apache-2.0 Roboto font that is compiled into the binary.
- A written source location for the exact bundled FFmpeg build, with archive
  name, SHA-256, and configuration.
- `.github/workflows/release.yml` ("Package release asset") and
  `package_windows.ps1` (the `README.txt` block) copying those files into the
  ZIP. Neither does today, which the 2026-12-16 packaging run confirmed.
- A decision about the already-published `v0.1.1` and `v0.1.2` assets.

Acceptance: a ZIP built from the release branch contains the licence files, and
`README.md` states the licence. Verification: run the packaging script and list
the archive entries.

## Theme B — Keep in-app updates from bricking installed machines

`install_version` in `ui/src/self_update.rs` configures the GitHub backend with
`.bin_name("nexir")`, so an in-app update replaces `nexir.exe` only; the FFmpeg
DLLs come from the original ZIP and are never touched. The executable imports
`avcodec-62.dll` and the other four by name, measured above. If a future release
bumps an FFmpeg SONAME — which every library major bump does — installs that
updated in place will fail at process load, and the only recovery path lives
inside the application that no longer starts.

Work:

- Choose the policy: verify the DLL set before installing, refuse the update
  with an explicit message naming the mismatch, or install the whole archive
  instead of only the binary.
- Encode the expected SONAMEs in the binary and compare them against the
  installation directory at startup and before an update.
- Cover the mismatch case with a test that needs no network.

Acceptance: an install with a mismatched DLL set either refuses the update or
repairs the DLLs, and says which file is wrong.

## Theme C — Make the tested FFmpeg the shipped FFmpeg

CI builds against `System233/ffmpeg-msvc-prebuilt` `ffmpeg-8.0.1-r3`, SHA-256
pinned in `release.yml`, while this development machine uses `C:\ffmpeg` =
`N-125093-gd2d371d10d-20260618`, a mingw-crossed build. `package_windows.ps1`
packages from `C:\ffmpeg\bin`, so a locally built ZIP is not the CI artifact and
no test run on this machine exercises the binaries users actually get. Decode,
colour, and export behaviour is exactly the surface that differs between builds.

Work:

- Point `VE_FFMPEG_LIB_DIR` at the pinned archive on developer machines, or add
  a script that installs the pinned archive into a known path.
- Record the FFmpeg build configuration and library versions in the test log and
  in the release benchmark provenance JSON, so an evidence record names the
  build it was produced against.

Acceptance: `cargo test` output and the benchmark JSON both report an FFmpeg
version and configuration that match `release.yml`.

## Theme D — Stop shipping DLLs nothing loads

`release.yml` validates seven FFmpeg DLLs as required and
`package_windows.ps1` copies the same seven, but on the build measured here
neither the release executable nor any imported FFmpeg DLL needs
`avdevice-62.dll` or `avfilter-11.dll`; that pair is 33.8 MiB of the measured
91.4 MiB archive, 37% of it. Nexir never calls `libavfilter` — no `avfilter`,
`av_graph` or `av_buffersrc` reference exists in `src/`, `ui/` or `examples/` —
and `build.rs` does not link `avdevice`. Supporting measurement: with only the
five imported DLLs beside it, `target/release/ui.exe` passed
`acceptance_smoke.ps1` 7/7.

Work:

- Run `dumpbin /dependents` over the CI-built release executable and over the
  DLLs inside the pinned archive, then drop from both packaging paths whatever
  is genuinely unreachable, keeping a measured list rather than a guessed one.
- Re-check after any FFmpeg bump.

Acceptance: the ZIP contains exactly the DLLs the release binary's import graph
requires, and the release notes record the command that proved it. Do not remove
either DLL before checking the pinned archive's own import graph: the claim
above is measured on the mingw build, and a successful start is load-time
evidence only — it does not exclude a late `LoadLibrary` on a path the smoke run
never reaches.

## Theme E — Close acceptance Classes B and C

Class A (device/stream initialization) is automated and passes, in debug and in
release. Class B (audible output) and Class C (desktop interaction) have never
been executed: the 2026-12-13 closure was an owner sign-off, and v0.1.2 and
v0.1.3 inherit it.

Work:

- One documented Class B run with a loopback capture of the render endpoint
  showing non-silent PCM at the expected times, using the generated 440 Hz
  fixture the harness specifies.
- The same capture answers the question the 2026-12-17 clock-gate fix left open:
  how large the residual A/V offset is. That fix is proved at the mechanism
  level by tests and not at all by ear or by measurement, so the capture should
  report the delay between a marker the eye sees and the same marker the mic
  hears, before and after, with the device buffer size quoted as the floor.
- One recorded execution of the Class C scripted procedure.
- First start on a machine with no NVIDIA driver. The branch it depends on — the
  delay-load failing and `InteropCapability::probe` returning `None` — is the
  path this machine took before the 2026-12-16 fix, but no non-NVIDIA machine
  has been used.

Acceptance: one acceptance record with a label per class and the evidence lines
attached, never one class inferred from another.

## Theme F — Behaviour the README still lists as untested

Each of these is a coverage hole rather than a missing feature:

- Media-compatibility matrix across codecs × containers × operations.
- End-to-end crash recovery, missing-media relinking, and corrupted-project
  handling; the UI and autosave plumbing exist and is untested end to end.
- HDR input (PQ/HLG or 10-bit source decode). Only HDR output is covered.
- A/V sync across track counts, sample rates, and frame rates. It is currently
  tested in one configuration.
- Editor UX automation, which needs a display and a decision about `rfd`.

Order these against the owner's product priorities; none is urgent on evidence.

## Theme G — Hygiene needing no owner input

- The three `dead_code` warnings: methods `phase_sum` and `coefficient` and
  function `measure_true_peak_4x` in `src/audio/effects/true_peak_limiter.rs`,
  and function `process_master_audio_effects` in `src/export/engine.rs`. Delete
  them or keep them behind an `#[allow]` that states why.
- `/DELAYLOAD:nvenc.dll` in `.cargo/config.toml` names a DLL nothing imports —
  the NVENC import library is generated from `build/nvidia-encode.def` as
  `nvEncodeAPI64.dll`. The flag is inert; delete it or record why it stays.
- A `CHANGELOG.md`, so release notes stop being reconstructed from tags.

## Sequencing

Theme A gates the v0.1.3 publication. Theme B is the only candidate that can
silently damage existing users, so it belongs before any FFmpeg bump — the kind
of bump Themes C and D are likely to trigger. Themes E and F need machines or
time this environment does not have; they are scheduled, not skipped.
