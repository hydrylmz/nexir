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

**Done 2026-12-19 on `release/0.1.3`** with option (b), LGPL FFmpeg. Recorded in
`docs/licensing.md` and the checkpoint in `00-project-status.md`.

- ✅ `LICENSE` for Nexir ("All rights reserved") and `license` in
  `Cargo.toml`/`ui/Cargo.toml`.
- ✅ `THIRD_PARTY_NOTICES.md` covering FFmpeg, the 367 crates in the Windows
  resolve graph (all permissive), and the Apache-2.0 Roboto font.
- ✅ The FFmpeg source reference: archive
  `ffmpeg-8.0.1-r3_x64-windows-shared-lgpl-develop.zip`, SHA-256
  `4a84ba543272d275060d67eadb9c0addea7360683b55d0822154881372619e43`, and the
  configure line read back from the DLL.
- ✅ `release.yml` and `package_windows.ps1` copy `LICENSE.txt`,
  `THIRD_PARTY_NOTICES.md` and `FFMPEG_LICENSE.txt` into the ZIP and refuse a GPL
  DLL; the built ZIP was extracted and checked.
- ⏳ Still open: the already-published `v0.1.1`/`v0.1.2` assets, and the update
  asset name (see Theme B — a v0.1.2 install pulling v0.1.3 would keep its GPL
  DLLs). `THIRD_PARTY_NOTICES.md` §6 lists both plus the OFL/UFL font texts that
  `epaint` embeds.

Original acceptance (met): a ZIP built from the release branch contains the
licence files, and `README.md` states the licence.

## Theme B — Keep in-app updates from bricking installed machines

`install_version` in `ui/src/self_update.rs` configures the GitHub backend with
`.bin_name("nexir")`, so an in-app update replaces `nexir.exe` only; the FFmpeg
DLLs come from the original ZIP and are never touched. The executable imports
`avcodec-62.dll` and the other four by name, measured above. If a future release
bumps an FFmpeg SONAME — which every library major bump does — installs that
updated in place will fail at process load, and the only recovery path lives
inside the application that no longer starts.

Work:

- **Now also a licence question, added 2026-12-19.** `select_update` only offers a
  release that carries the exact asset name `nexir-x86_64-pc-windows-msvc.zip`, and
  an in-place update replaces `nexir.exe` alone. So a v0.1.2 install that updates
  to v0.1.3 keeps the **GPL** FFmpeg DLLs it downloaded in 2026 and ends up with a
  mixed bundle. Proposal awaiting the owner's approval: publish v0.1.3 under a new
  asset name (old clients then answer "up to date" and must reinstall from the
  linked ZIP), and have clients from v0.1.3 on look for that new name.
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

**First two bullets done 2026-12-24**; see the checkpoint of the same date in
`00-project-status.md`. So are the two release-tooling candidates recorded in that
file's v0.1.4 checkpoint: the release body now comes from
`docs/release-notes/<tag>.md`, and a `CI` workflow checks pushes and pull requests
against `main`. Three bullets are open.

- ✅ The three `dead_code` warnings: methods `phase_sum` and `coefficient` and
  function `measure_true_peak_4x` in `src/audio/effects/true_peak_limiter.rs`,
  and function `process_master_audio_effects` in `src/export/engine.rs`.
  Resolved with `#[cfg(test)]` rather than deletion or `#[allow]`: all four are
  referenced only from a `#[cfg(test)]` module of the same crate, so gating
  keeps every test that uses them and drops the code from the shipped library.
  `cargo check -p nexir --lib` now reports no warnings.
- ✅ `/DELAYLOAD:nvenc.dll` in `.cargo/config.toml` named a DLL nothing imports —
  the NVENC import library is generated from `build/nvidia-encode.def` as
  `nvEncodeAPI64.dll`. The flag was inert and has been removed; the two names
  that are imported (`nvcuda.dll` from `build/cuda.def`, `nvEncodeAPI64.dll`)
  stay delay-loaded, and `README.md` already documented only those two.
- ⏳ A `CHANGELOG.md`, so release notes stop being reconstructed from tags.
- ⏳ Decide whether to widen `.github/workflows/ci.yml` to a scoped `nexir` lib
  gate. Both reasons for excluding the suite have now been retired by
  measurement, so this item is a decision and not an investigation.
  - The flake: the `Parent device is lost` failures of 2026-12-24 were a
    test-only prefetch-worker leak. PR #13 fixed it; 29 clean full-suite runs,
    0 failures (2026-12-26 checkpoint of `00-project-status.md`).
  - The adapter: `new_headless` does not need a REAL GPU. A driver-less
    `windows-2022` runner (only video controller `Microsoft Hyper-V Video`,
    `System32\d3d10warp.dll` present) gets a WARP device and the suite runs
    there. Measured 2026-12-26, PR #14 run 51994241218 at 266a2af, when the suite
    held 439 tests: canary module `render::resource` 8 passed / 0 failed; full
    suite 423 passed / 16 failed / exit 101 in 15.22 s. The 16 are 15
    `HardwareEncoderRequired` (the H.264/H.265 fixtures and exports need NVENC,
    AMF or QSV; a software encoder is declined on purpose) and 1 timing assertion
    in `src/profiling.rs` that a shared VM cannot satisfy. With
    `--skip export_validation --skip colour_plumbing --skip
    a_consistent_latency_series_is_not_flagged`: 420 passed / 0 failed / exit 0
    in 9.55 s.
  - So the trade is one `cargo test` step plus a hand-maintained exclusion list,
    against the risk that the list silently stops matching what actually needs
    hardware. CI currently gates on formatting,
    `cargo build --workspace --all-targets --locked`, and the two adapter-free
    suites (`audio::effects` 118 tests, `ui` 27 tests) and nothing more.
- ⏳ The pinned FFmpeg archive is declared twice now, in `.github/workflows/release.yml`
  and in `.github/workflows/ci.yml` (URL, SHA-256, extraction into `C:\ffmpeg`). CI
  cannot build without the import libraries and no test binary starts without the
  DLLs, so both workflows need it, but two pins drift. A shared composite action
  would fix that; it touches the workflow that publishes binaries, so it is worth
  its own change, and Theme C may change the pin anyway.
- ⏳ Three dependencies cargo 1.101.0 reports unused in the `nexir` manifest
  (CI run 51662458669; local cargo 1.98.1 does not report them). Checked by hand:
  `ash` is a direct `[dependencies]` entry with no `ash::` in the tree, so it is
  either a leftover or a Linux/Vulkan version-unification pin for `wgpu-hal` - the
  remedies differ, so it needs a decision, not a deletion. `pkg-config` is a
  `[build-dependencies]` entry that `build.rs` never calls; only the comment at
  `build.rs:45` describes a pkg-config path that is not taken. `env_logger` is a
  `[dev-dependencies]` entry that really is used, by
  `src/tests/export_validation.rs:1234` and four examples. None of the three was
  touched here because each needs its own verification.
- ⏳ CI logs carry `LINK : warning LNK4199: /DELAYLOAD:nvcuda.dll ignored; no
  imports found from nvcuda.dll` (and the same for `nvEncodeAPI64.dll`) on every
  link that does not import them, e.g. the `nexir` build-script binary, because
  `.cargo/config.toml` passes the flags to every link and rustc 1.101 shows linker
  stdout through the `linker_messages` lint. Harmless, but it is noise in a log a
  reviewer reads. Either scope the flags per target (see the bullet above) or
  decide the lint is worth silencing with a stated reason.
- ⏳ `.cargo/config.toml` sets `[build] rustflags` for the whole machine, so the
  MSVC-only `/DELAYLOAD` and `delayimp.lib` arguments are passed on any host OS.
  Harmless today because the project only builds for Windows; scoping them under
  `[target.x86_64-pc-windows-msvc]` is what a Linux runner would need. Not
  measured on a non-Windows host — this is read from the config's shape, and the
  CI workflow is `windows-2022` so nothing depends on it yet.

## Sequencing

Theme A gates the v0.1.3 publication. Theme B is the only candidate that can
silently damage existing users, so it belongs before any FFmpeg bump — the kind
of bump Themes C and D are likely to trigger. Themes E and F need machines or
time this environment does not have; they are scheduled, not skipped.
