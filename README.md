# Nexir

A GPU-accelerated non-linear video editor written in Rust. Timeline editing,
a wgpu compute/render effect chain, FFmpeg decode, and H.264/HEVC export with a
zero-copy CUDA→NVENC path on NVIDIA hardware.

Nexir is a working editor rather than a finished product: the engine core
(timeline, render graph, decode, audio, export, colour) is covered by tests, and
the desktop shell is usable but rougher. See [Status](#status) for what is
verified and what is not.

## Workspace layout

Two crates:

| Crate | Kind | What it is |
|---|---|---|
| `nexir` | library | the engine: timeline, rendering, I/O, audio, sync, export |
| `ui` | binary | the desktop app: `winit` event loop + `egui` panels |

### `nexir` — engine modules

| Module | Responsibility |
|---|---|
| `timeline/` | structure-of-arrays clip store, tracks, query/mutation, effects, markers, timecode |
| `render/` | wgpu render graph, WGSL shaders, effect chain, still-image and text rasterisation |
| `io/` | FFmpeg demuxer/decoder, frame cache, slot pool, prefetch worker |
| `audio/` | FFmpeg audio decode, mixer (pan/fade/limiter), master-bus effects (compressor, true-peak limiter, noise reduction, reverb, delay), CPAL ring-buffer output |
| `sync/` | master clock, A/V drift corrector, presentation decisions, sync probing |
| `scheduler/` | frame scheduler with render islands |
| `export/` | export engine, partitioner, renderer, encoders, muxer, progress |
| `interop/` | CUDA/D3D12 interop: shared buffers, NVDEC decode, NVENC encode, RGB→NV12 |
| `colour/` | YUV matrices, HDR transfer functions, `.cube` LUT parsing, ΔE |
| `profiling.rs` | per-stage frame timing and report tables |
| `project.rs`, `project_file.rs`, `autosave.rs` | project model, `.nexp` save/load, autosave + recovery |

### `ui` — desktop shell

`winit` + `egui`, with panels for the viewport, timeline, inspector, media pool,
top bar, export settings, and the crash-recovery and media-relink dialogs.
Preview frames are blitted from the render graph's output texture onto an egui
texture. Projects save to `.nexp` (JSON, `format_version: 1`) through native
`rfd` file dialogs.

## Pipeline

Decode and render:

```
FFmpeg demux → decode (CPU — the shipped LGPL FFmpeg build has no cuvid) → YUV upload
  → YuvToRgbNode → per-clip effects → CompositeNode → tone map
  → RGBA16Float FINAL_COLOR
```

The render graph is compiled from the scheduler's per-frame clip set, cached, and
recompiled only when the active clips, their dimensions, or their effects change.
Everything downstream of `YuvToRgbNode` works in linear RGBA16Float.

Export takes one of two paths off `FINAL_COLOR`:

- **`CudaNvenc`** — zero-copy. `Nv12EncodeNode` converts RGBA16Float → NV12
  directly into a D3D12/CUDA shared buffer that NVENC reads as
  `NV_ENC_INPUT_RESOURCE_TYPE_CUDADEVICEPTR`. The frame never touches system
  memory. Four pipeline slots keep the GPU ahead of the encoder.
- **`FfmpegEncoder`** - readback + libavcodec. Still probes `h264_nvenc` /
  `hevc_nvenc` (then AMF) and stops with
  `EncodeError::HardwareEncoderRequired` if none opens — there is no software
  H.264/HEVC fallback ([why](#no-software-h264hevc-encoding)) — so for those two
  codecs it is always a GPU encode; what it gives up is the zero-copy upload.
  Chosen when CUDA
  interop is unavailable, for codecs outside NVENC's H.264/HEVC scope (ProRes,
  VP9), or when the output's bit depth or range cannot be signalled by the direct
  interop session — 10-bit HDR10 exports go here for exactly that reason.

An export owns its name only when it finishes. The container is created at
`<stem>.incomplete<ext>` and renamed onto the path that was asked for only
after the muxer trailer is written and the shared `GpuDevice` has been asked
whether it is still alive - so a file at the chosen path means that export
completed, and a failed, cancelled, crashed or killed one leaves its partial
under the `.incomplete` name. A previous export at the requested path is never
overwritten by one that did not finish.

Effects (all WGSL compute): colour correction, gaussian blur, sharpen, vignette,
chroma key, 3D LUT, tone map, 2D transform with corner pin and mattes, plus
blend modes in the compositor.

## Colour

- Timeline PTS are in a 90 kHz timebase (`Rational { num: 1, den: 90_000 }`);
  the default frame rate is 30/1.
- BT.601 / BT.709 / BT.2020 matrices, limited and full range, 8/10/12-bit, in
  both directions, unit-tested against a round-trip.
- Colour metadata comes from the decoded frame rather than the container, and is
  part of the render graph's cache key.
- SDR export tone-maps HDR sources down to Rec.709. HDR10 export (BT.2020 + PQ,
  10-bit) skips the tone map and attaches SMPTE ST 2086 mastering-display and
  CTA-861.3 content-light-level metadata to both the encoder and the container.

## Building

### Requirements

- Rust (edition 2021 for `nexir`, 2024 for `ui`)
- **FFmpeg development libraries** at `C:/ffmpeg/` on Windows. Override the
  location with `VE_FFMPEG_LIB_DIR`. `build.rs` links `avformat`, `avcodec`,
  `avutil`, `swscale`, `swresample`. Use an **LGPL shared** build: the one CI
  pins, and the one the release ZIP ships, is
  `ffmpeg-8.0.1-r3_x64-windows-shared-lgpl-develop.zip` from
  [`System233/ffmpeg-msvc-prebuilt`](https://github.com/System233/ffmpeg-msvc-prebuilt/releases/tag/ffmpeg-8.0.1-r3)
  — see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) for the checksum and
  build configuration. A GPL build links and ships `libx264`/`libx265`, which
  would put a GPL obligation on the whole release, and
  `package_windows.ps1` refuses to package one.
- **A GPU** with `PUSH_CONSTANTS`. `TEXTURE_BINDING_ARRAY` +
  `SAMPLED_TEXTURE_AND_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING` are used when
  present and fall back cleanly when not. DX12 is forced on Windows and Vulkan
  on Linux, because CUDA interop shares memory through
  `D3D12_HANDLE_TYPE_WIN32` / `VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD`.
- **For H.264 / H.265 export:** a working hardware encoder — NVIDIA NVENC or AMD
  AMF. There is no CPU fallback for these two codecs
  ([why](#no-software-h264hevc-encoding)); export stops early with an explanation
  instead. Apple ProRes and VP9 encode on the CPU. Decoding and playback need no
  hardware encoder.
- **Video decoding is CPU-only.** The shipped LGPL FFmpeg build has no hardware
  video decoder (`--enable-cuvid` is GPL, and the D3D11VA/D3D12VA path is not
  wired into the decode pipeline), so every imported clip is decoded by FFmpeg's
  software decoders on the CPU threads. Measured on a 12-logical-core CPU
  (release build, LGPL DLLs, 3840×2160) against the **60 fps** real-time target:
  - **4K H.264:** 269–315 fps effective over whole 12 s clips (real 4K30
    H.264 at 7.8 Mb/s, and 4K30 / 4K60 at 12–25 Mb/s), 202–282 fps for
    demux+decode on 2 s fixtures.
  - **4K HEVC:** 243–267 fps effective over whole 12 s clips at 8–25 Mb/s.
  - **Upload + render graph:** 183–204 fps; decode+render+NVENC export
    91–112 fps.

  So **4K playback is real-time on that test machine**, with at least ~3.3×
  headroom on the slowest measured 4K clip (201.7 fps decode on 4K60 H.264).
  Decode cost scales with core count, bitrate and codec profile, and the test
  machine had 12 logical cores: a machine with fewer cores has proportionally
  less headroom, and a much higher-bitrate 4K clip costs more per frame, and
  there is no GPU decode to fall back on.
- **For NVENC export:** an installed NVIDIA driver. The CUDA driver is loaded as
  `nvcuda.dll`, which the consumer driver puts in `System32`, so it needs to be
  neither copied next to the executable nor shipped in the release ZIP. The CUDA
  **Toolkit** is not required: `build.rs` generates the import library from
  `build/cuda.def` with `lib.exe`.
- `.cargo/config.toml` sets `/DELAYLOAD:nvcuda.dll` and
  `/DELAYLOAD:nvEncodeAPI64.dll`, so a missing NVIDIA driver becomes a runtime
  capability probe instead of a load-time process kill.

### Commands

```bash
cargo build --workspace          # both crates
cargo run -p ui                  # launch the editor
cargo test --workspace           # unit + integration tests
cargo test -p nexir --lib        # engine tests only
cargo run -p nexir --bin bench --release   # frame-timing benchmarks
```

The workspace root is itself a package, so its default member is `nexir`
alone: a bare `cargo build` or `cargo test` there does not touch `ui`. Pass
`--workspace`, or `-p ui`, to build and test the application.

The benchmark suite needs the FFmpeg DLLs beside the binary it builds; if
`target/release/` lacks them, copy them from `target/debug/`. The NVIDIA DLLs
(`nvcuda.dll`, `nvEncodeAPI64.dll`) come from the system driver and are never
copied or shipped. Anything it cannot measure prints `n/a`, and a benchmark
whose hardware is missing prints a skip with the reason rather than a row of
zeros.

### Windows releases and updates

Build a redistributable Windows archive from a Developer PowerShell prompt:

```powershell
.\package_windows.ps1
```

This creates `nexir-windows-x86_64.zip`, containing `nexir.exe`, the required
FFmpeg runtime DLLs, `README.txt`, `LICENSE.txt`, `THIRD_PARTY_NOTICES.md`,
`FFMPEG_LICENSE.txt`, `OFL-1.1.txt` and `UFL-1.0.txt`. Extract the complete archive
into a directory the current user can write to (for example, under
`%LOCALAPPDATA%`); installing under `Program Files` can prevent the updater from
replacing the executable without UAC elevation.

Nexir checks `hydrylmz/nexir` releases in the background and only accepts the
exact asset name above. When a release has a version newer than the running
application, the UI offers **Update & Restart**. The initial ZIP provides the
runtime DLLs, while subsequent in-app updates replace only `nexir.exe`, so do
not delete the DLLs from the installation directory.

> **Before updating a pre-0.1.3 install:** up to v0.1.2 the ZIP bundled a GPL
> FFmpeg build and in-app updates replace only `nexir.exe`. A v0.1.2 install
> that updated in place to v0.1.3 would keep the old GPL DLLs next to the new
> binary. Install v0.1.3 from its ZIP into a fresh or emptied folder instead.
> The asset was renamed to `nexir-windows-x86_64.zip` in v0.1.3, so pre-0.1.3
> builds look for the old name, find nothing, and report "up to date"; they are
> not offered the update automatically.

> **Updating from v0.1.3:** v0.1.4 keeps the asset name and bundles the same
> FFmpeg DLLs as v0.1.3, so it is a normal in-app update: **Update & Restart**
> replaces only `nexir.exe`.

#### Publishing the next release

The authoritative version is `[workspace.package].version` in the root
`Cargo.toml`; both the `nexir` and `ui` packages inherit it. To publish a new
release (for example, `0.1.4` after `0.1.3`):

1. Create a branch from the current `main`; do not prepare a release from an
   unrelated or dirty working tree.
2. Change the workspace version in `Cargo.toml` from the current version to
   the new one and refresh `Cargo.lock`. Verify that both workspace packages
   report the new version with `cargo metadata --no-deps --format-version 1`.
3. Write `docs/release-notes/<tag>.md` (for example `docs/release-notes/v0.1.5.md`)
   on that same branch. The release workflow uses that file as the release body,
   so it must be merged before the tag exists. The workflow reads it verbatim and
   fails the run if it is missing, if any line begins with "Draft release notes"
   in any decoration (bare, bold, blockquoted, heading, list item), or if the first
   line is not a `# ` title containing the tag. Because the body
   comes from the tagged commit, it cannot contain the published asset's digest,
   which does not exist yet: write "recorded after release" there and add the
   digest to this file in a later docs commit, leaving the published body alone.
   `docs/release-notes/upgrade-notice.md` is appended to every body; delete that
   file once no install older than 0.1.3 needs the warning in it.
4. Run the relevant tests and a locked release build:
   `cargo test -p ui`, then `cargo build -p ui --release --locked` from a
   Developer PowerShell prompt with the documented FFmpeg prerequisites.
5. Commit the version, lockfile and release-notes changes together, open a pull
   request, and merge it into `main`. Tests and the release build happen before
   this merge, because the merge commit is what gets tagged.
6. Tag the merge commit with the exact matching annotated tag and push it:

   ```powershell
   git switch main
   git pull --ff-only origin main
   git tag -a v0.1.4 -m "Nexir v0.1.4"
   git push origin v0.1.4
   ```

7. Optionally dry-run the **Release Windows** workflow first: from the Actions
   tab choose **Release Windows** → **Run workflow** on the release branch. It
   builds, packages and prints the ZIP's SHA-256 and contents, but does not
   publish anything.
8. Watch the **Release Windows** workflow on the tag. It rejects a tag that
   differs from the Cargo workspace version, rejects a `docs/release-notes/<tag>.md`
   that is missing, still drafted, or titled for another version, builds with
   `--locked`, creates `nexir-windows-x86_64.zip`, and publishes the GitHub
   release using the notes file as the body followed by the generated
   "What's Changed" list. Nothing about the body is written by hand after this.
9. On the release page, confirm that the ZIP exists and contains root-level
   `nexir.exe`, all required FFmpeg DLLs, and the licence files (`LICENSE.txt`,
   `THIRD_PARTY_NOTICES.md`, `FFMPEG_LICENSE.txt`, `OFL-1.1.txt`,
   `UFL-1.0.txt`), and that the body is the notes you merged.
10. Record the **published** asset's SHA-256 (`gh release view <tag> --json
    assets --template "{{range .assets}}{{.name}} {{.digest}}{{end}}"`) in the
    acceptance checklist and in `docs/release-notes/<tag>.md`, in a docs commit.
    It is not the hash the dry run printed: `Compress-Archive` stores each entry's
    file timestamp and `nexir.exe` is relinked on the tag's commit, so the archives
    differ whenever the binary or an entry timestamp differs. Only the entry
    contents carry over — check the FFmpeg DLLs and licence files hash-match the
    previous release, which is what the in-app updater depends on. The published
    body is left as published; the file on `main` carries the digest.

Before v0.1.5 the body was not the notes: the workflow sent its own fixed text and
the notes had to be pasted in afterwards with `gh release edit --notes-file`, which
is how v0.1.4's live page ended up describing a dry-run artifact. Editing a body
that way is still possible and still changes only the body (the asset keeps its
digest, and the updater reads release versions and asset names, not the body), but
it should not be needed.

Always increment the version and create a new tag. Never move, delete, or reuse
a public release tag to repair a failed release; merge the fix, increment the
patch version, and publish a new tag instead. Existing installations will then
detect the strictly newer semantic version and offer **Update & Restart**.

## Testing

Tests live beside the code they cover, plus `src/tests/` for the integration
suite: render graph hazards and pixel output, playback and seek, A/V sync,
CUDA shared buffers, the RGB→NV12 shader, and end-to-end export validation that
decodes the exported file and compares pixels against the source pattern.

Two environment properties gate parts of the suite:

- **A graphics device is required; a real GPU is not.** `src/tests/` creates a
  headless wgpu device and these tests fail rather than skip without one — but a
  machine with no GPU driver still provides one, because wgpu's DirectX backends
  can build a software adapter (WARP, `System32\d3d10warp.dll`). Measured on
  `windows-2022` on 2026-12-26, on a runner whose only video controller is
  `Microsoft Hyper-V Video`: 423 of the 439 tests then in the suite pass there.
  The 16 that fail need either a hardware video encoder (15) or a clock a shared
  VM cannot hold (1).
- **H.264/H.265 tests need a hardware encoder, and CUDA/NVENC tests skip when the
  hardware is absent.** The export and colour-matrix fixtures open NVENC, AMF or
  QSV; with none of them they fail with `HardwareEncoderRequired` rather than
  skip, because a software encoder is declined on purpose. Set
  `NEXIR_REQUIRE_NVENC=1` to turn the CUDA skips into failures on a machine that
  is supposed to have it. `NEXIR_KEEP_EXPORT=1` keeps exported files for
  inspection.

The **CI** workflow (`.github/workflows/ci.yml`) runs on every pull request that
targets `main` and every push to it, on `windows-2022`. It installs the same pinned
FFmpeg the release workflow installs - the workspace links against it, and no test
binary even starts without the DLLs on `PATH` - then runs
`cargo fmt --all -- --check`, `cargo build --workspace --all-targets --locked`, and
the two suites that need no adapter: `cargo test -p nexir --lib audio::effects`
(118 tests) and `cargo test -p ui` (27 tests). It does not yet run the whole
`nexir` lib suite, and the reason is no longer the one this paragraph used to
give. The `Parent device is lost` flake that motivated it was a test-only
prefetch-worker leak, fixed by PR #13; and a driver-less runner is not shut out
either, because WARP gives the suite a device (see the bullet above). What is
left is narrower and measured: 15 of the failures there are the H.264/H.265
fixtures and exports demanding a hardware encoder that the runner does not have,
and 1 is a timing assertion that cannot hold on a shared VM. Exclude exactly
those and the same suite is 420 passed / 0 failed on that runner in 9.55 s, so a
scoped lib gate is available; `cargo test -p nexir --lib` in full remains an
on-GPU local check until someone decides the exclusion list is worth maintaining.

`nvchk/` holds standalone C probes that back every "measured" or "verified"
claim in `src/interop/`. They are deliberately outside the Cargo build and are
not run by `cargo test`; see `nvchk/README.md`.

## Status

Verified by tests:

- timeline store mutation, query, effects, markers, timecode
- render graph scheduling, hazard ordering, effect pipeline, composite output
- YUV↔RGB matrix math across every matrix × range × bit depth
- RGB→NV12 encode shader: colour, chroma siting, two-plane layout, pitch
- CUDA/D3D12 shared buffers in both directions
- export decodes back to the source pattern on both backends, across resolutions
  and codecs, with sane PTS/DTS and correct colour tags in the container
- HDR10 export carries real 10-bit PQ pixels, not SDR pixels with HDR tags
- A/V drift stays bounded over a simulated 3-hour playback
- master audio effect chain: compressor, true-peak limiter, noise reduction,
  reverb, delay — 118 tests covering parameter smoothing, latency, bypass,
  reset, and preview/export agreement

Known gaps:

- no equaliser, and effects run on the master bus only — per-track and per-clip
  effect chains are deferred
- no media-compatibility matrix across codecs × containers × operations
- crash recovery, missing-media relinking, and corrupted-project handling have
  UI and autosave plumbing but no end-to-end tests
- editor UX is untested automatically — `rfd` needs a display
- HDR *input* (PQ/HLG or 10-bit source decode) is untested; only HDR output is
- A/V sync is tested in one configuration, not across track counts, sample
  rates, and frame rates

Contributor notes, conventions, and the gotchas worth knowing before touching
the FFI or the export path are in [`AGENTS.md`](AGENTS.md).

## Licence

Nexir is proprietary software — "All rights reserved" — see
[`LICENSE`](LICENSE). Running it for your own use is permitted; copying,
modifying, redistributing, relicensing, selling or reverse engineering it is not,
absent written permission.

That reservation stops at Nexir's own code. What Nexir is built from and ships
alongside keeps its own licence, and one of those licences is the reason the
release is built the way it is:

- **FFmpeg** (GNU LGPL v3) ships as seven DLLs next to `nexir.exe`. It is linked
  through those DLLs at run time and never compiled into `nexir.exe`, so swapping
  in a rebuilt FFmpeg works — which is the relinking the LGPL asks for. The exact
  upstream archive, tag and SHA-256 the DLLs came from are recorded in
  [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md), and the release ZIP carries
  the licence text as `FFMPEG_LICENSE.txt`.
- **Rust crates** (MIT / Apache-2.0 / BSD / Zlib / ISC / Unicode-3.0 family) and
  the **Roboto** font (Apache-2.0) are itemised in `THIRD_PARTY_NOTICES.md`
  against the licences their own manifests declare.
- **NVIDIA's `nvcuda.dll` and `nvEncodeAPI64.dll`** belong to the driver already
  on the user's machine. They are delay-loaded, never copied, never shipped.

### No software H.264/HEVC encoding

The LGPL choice is what makes a GPU encoder a requirement for H.264 and HEVC.

`libx264` and `libx265` are GPL code, and a GPL FFmpeg would put a GPL obligation
on everything shipped beside it. Nexir is closed source, so the pinned build is
the LGPL one and contains neither encoder. The consequence is deliberate:

| Codec | On the CPU | On the GPU |
|---|---|---|
| H.264 | no | NVENC, AMF |
| H.265 / HEVC | no | NVENC, AMF |
| Apple ProRes | yes — FFmpeg's own encoder | — |
| VP9 | yes — libvpx | — |

The linked build does contain `libopenh264`, Cisco's binary H.264 encoder, and
`avcodec_find_encoder` will offer it as the default for H.264. Nexir declines it:
`VideoCodec::requires_hardware_encoder` makes H.264 and HEVC stop with
`EncodeError::HardwareEncoderRequired` — one sentence, shown verbatim in the UI
— rather than quietly shipping an OpenH264 encode whose quality the product does
not undertake to support.

Decoding is not affected. H.264, HEVC, AV1 and VP9 decode is LGPL code, and
playback needs no GPU encoder.
