# Licensing audit and options — decision required

Status: **audit complete, decision pending with the project owner.** This is an
engineering audit of what the release ships, not legal advice. Before the choice
is implemented, a lawyer should read the selected option.

The blocker: `package_windows.ps1` and `.github/workflows/release.yml` put a
**GPL** FFmpeg build's DLLs into the downloadable ZIP next to `nexir.exe`, and
the repository has **no `LICENSE`, no third-party notices, and no source
reference** for the bundled FFmpeg.

Already distributed: `hydrylmz/nexir` is a **public** repository with **no
licence detected** by GitHub, and releases `v0.1.1` (3 downloads) and `v0.1.2`
(15 downloads) already publish `nexir-x86_64-pc-windows-msvc.zip` containing
those DLLs. The in-app updater keeps pushing new builds to installed machines.
Whatever is decided here also applies to what is already out there.

## 1. What the release contains

| Component | Where it comes from | Licence | Shipped in ZIP |
|---|---|---|---|
| `nexir.exe` | this repository | **none declared** | yes |
| `avcodec-62.dll`, `avdevice-62.dll`, `avfilter-11.dll`, `avformat-62.dll`, `avutil-60.dll`, `swresample-6.dll`, `swscale-9.dll` | CI: `System233/ffmpeg-msvc-prebuilt`, `ffmpeg-8.0.1-r3_x64-windows-shared-gpl-develop.zip`, SHA-256 pinned in `release.yml` | **GPL** (the variant is named `-gpl-`) | yes |
| NVIDIA driver DLLs (`nvcuda.dll`, `nvEncodeAPI64.dll`) | the user's installed driver | NVIDIA driver licence | **no** — loaded at run time |
| `assets/Roboto-Regular.ttf` | Google Roboto 2.001047 | **Apache-2.0** (stated in the font's own name table) | compiled into the binary |
| 367 Rust crates | crates.io | see §2 | linked into `nexir.exe` |
| NVENC / CUDA declarations | hand-written in `src/interop/ffi/` | no vendor header is redistributed | no |

Two different FFmpeg builds are in play, which is worth knowing when reasoning
about compliance:

- **CI / release build** — MSVC, `…-shared-gpl-develop.zip` (the table above).
- **This developer machine** — `C:\ffmpeg` is a *different* GPL build:
  `N-125093-gd2d371d10d-20260618`, cross-compiled with mingw/gcc,
  `C:\ffmpeg\LICENSE.txt` is the **GPL v3** text, and `ffmpeg -buildconf` reports
  `--enable-gpl --enable-version3 … --enable-libx264 --enable-libx265` with
  `--disable-libfdk-aac` (no `--enable-nonfree`). Its `avcodec-62.dll` (98 MB)
  imports no `libx264*.dll`/`libx265*.dll`, i.e. those encoders are statically
  absorbed into it.

Both are GPL, so the compliance question is the same either way, but day-to-day
testing is not being done against the binary that ships.

## 2. Rust dependencies and assets — clean

Method (re-runnable): `cargo metadata --filter-platform x86_64-pc-windows-msvc
--format-version 1` and group `packages[].license`. That resolve graph contains
**367 packages, every one with a licence**, and **none of them is GPL, LGPL,
AGPL, MPL, EUPL or CDDL** — the full set is MIT, Apache-2.0, BSD-2/3, ISC, Zlib,
BSL-1.0, 0BSD, Unicode-3.0, CC0-1.0, CDLA-Permissive-2.0 and dual-licensed
combinations of those. The remaining 213 `Cargo.lock` entries are not in the
Windows graph (Linux/Android-only crates such as `alsa`) and are not in the
shipped binary; they were not individually licence-checked.

Consequence: **all copyleft exposure in this release comes from FFmpeg.** The
Rust side is compatible with either option below.

## 3. Option (a) — keep the GPL FFmpeg, licence Nexir GPL-compatibly

Nexir links FFmpeg (through `src/shim.c` and the import libraries) and ships its
DLLs, so the distributed program is, on the FSF's reading, one GPL-covered
combined work. Option (a) accepts that and complies with it.

What it costs:

- Add a GPL-compatible `LICENSE` (GPL-3.0-only is the usual choice, matching the
  `LICENSE.txt` of the dev build), `THIRD_PARTY_NOTICES`, and a line stating
  where the corresponding FFmpeg source is, in the repository, in the ZIP, and
  in `README.md`. Both `release.yml` and `package_windows.ps1` must copy them in.
- Keep the source of the exact tagged build publicly available — already the
  case, since the repository is public and the workflow rejects a tag that
  disagrees with the Cargo version.
- Nothing in the code changes. No feature is lost.

What it means commercially:

- Anyone may copy, modify, rebrand and resell Nexir, provided they pass on the
  same freedoms. A closed-source paid edition of *this* build is not possible
  without relicensing, which in practice means either contributor assignment
  agreements from every author or removing the GPL component.
- Charging for the software is still allowed; the constraint is on the source
  obligation, not on price. Selling a hosted/service version is the common way
  GPL projects monetise.
- No relicensing work is needed later. This is the cheap, fast, defensible path.

## 4. Option (b) — switch to an LGPL FFmpeg build, keep Nexir proprietary

The upstream project already publishes the other half of the same release:
replace the URL/SHA-256 in `release.yml` with the `…-shared-lgpl-…` archive and
keep shipping FFmpeg as **DLLs** (already true). Because the linkage stays
dynamic, Nexir's own code can keep a proprietary licence, and the obligations
shrink to: ship the LGPL text, provide the source of FFmpeg and of any patch to
it, keep re-linking possible (the DLLs do that), and list the bundled libraries.
Each upstream archive already contains `LICENSE.txt`, `share/ffmpeg/copyright`
and an SPDX SBOM (`share/ffmpeg/sbom.spdx.json`), which is the material §5 asks
for.

What it breaks — checked against the code, not assumed:

1. **`libx264` and `libx265` are gone.** They are GPL-only, so an LGPL build
   omits them. `VideoEncoder::open` (`src/export/video_encoder.rs`) probes
   `h264_nvenc|h264_amf|h264_qsv` and `hevc_nvenc|hevc_amf|hevc_qsv` **first**,
   and only then falls back to `avcodec_find_encoder(codec_id)`. FFmpeg has no
   native H.264 or HEVC *encoder*, so on a machine where no vendor encoder opens
   that lookup returns null and the export fails with `EncodeError::CodecNotFound`
   instead of quietly encoding on the CPU.
   - On a machine with an NVIDIA/AMD/Intel encoder available: **no visible change.**
   - On a machine with none: H.264 and HEVC export stop working. Today they work,
     on the CPU, through `libx264`/`libx265`.
   - Note: the doc comments on `VideoEncoderBackend::CudaNvenc` call `param_enc`
     "a minimal libx264 context". That is inaccurate — it calls the same
     `VideoEncoder::open`, which prefers a vendor encoder. So the flagship
     zero-copy NVENC path does **not** pin `libx264`; only the last-resort
     fallback does.
2. **HEVC software fallback has no LGPL-quality encoder.** Options are
   `libkvazaar` (LGPLv2.1+, behind x265) or nothing. HDR10 export currently
   resolves `hevc_nvenc` first, so a machine with NVENC is unaffected; a machine
   without one loses its 10-bit HEVC encoder.
3. **H.264 software fallback** can be restored with `libopenh264`
   (BSD-2-Clause, binary redistribution under Cisco's royalty terms) at a
   quality/speed cost versus x264, or left out deliberately.
4. **Unaffected:** decode (FFmpeg's own decoders are LGPL), ProRes via
   `prores_aw` (native), VP9 via `libvpx-vp9` (BSD-style), AAC/Opus/MP3 via
   native or LGPL encoders. Nexir never calls `libavfilter` — no `avfilter`,
   `av_graph` or `av_buffersrc` reference exists in `src/`, `ui/` or
   `examples/` — so GPL-only filters are not in play; `avfilter-11.dll` is only
   shipped because `avdevice` needs it.
5. **Re-verification cost.** The FFmpeg build underpins decode, colour and
   export. Switching it means re-running the export/HDR/media-compat suites and
   re-doing the manual acceptance pass, and it should also be switched on
   developer machines so tests are not run against a GPL build that no longer
   matches what ships.

What it means commercially:

- Nexir stays closed-source and can be sold or commercialised normally.
- Compliance is an ongoing duty, not a one-off: every FFmpeg bump must keep
  shared linkage, keep the notices in the ZIP, and keep a source reference for
  the exact build. Adding any GPL-only library later silently breaks it.
- Legal review is more worthwhile here than under (a), because the boundary
  (dynamic linking, what counts as an "open combination" for the optional
  libraries) is where the risk sits.

## 5. Required either way (not part of the decision)

1. `LICENSE` for Nexir plus `THIRD_PARTY_NOTICES` covering FFmpeg, the crates
   listed in §2 as groups, and the Apache-2.0 Roboto font.
2. A statement of **where the corresponding FFmpeg source is**: the upstream
   repository and release tag, the exact archive file name, its SHA-256, and the
   build configuration — for the current build that is
   `System233/ffmpeg-msvc-prebuilt`, tag `ffmpeg-8.0.1-r3`, archive
   `ffmpeg-8.0.1-r3_x64-windows-shared-gpl-develop.zip`, SHA-256
   `3e4f020329143410b1e3872acee1406b57e30796e9ca5244cfe2f0e7c0d1503b`, plus that
   project's build recipes.
3. Both `.github/workflows/release.yml` ("Package release asset") and
   `package_windows.ps1` (the `README.txt` block before the ZIP step) must copy
   these files into the ZIP; neither does today.
4. `README.md` gains a licence section, and `Cargo.toml` a `license` field.
5. A decision about the already-published `v0.1.1`/`v0.1.2` assets.

## 6. What the owner must decide

| | (a) GPL licence, keep FFmpeg as-is | (b) LGPL FFmpeg, keep Nexir closed |
|---|---|---|
| Work now | documents only | new FFmpeg build + full re-verification |
| Software features | unchanged | H.264/HEVC CPU export lost or degraded |
| Closed-source sales | no | yes |
| Copying by others | allowed, must stay open | allowed, must stay open (FFmpeg part only) |
| Ongoing compliance | one licence file | permanent build-hygiene duty |

Pick (a), (b), or a third route (e.g. ship the software without FFmpeg DLLs and
require users to provide their own). Then have the choice reviewed before
`LICENSE` is committed and v0.1.3 is published.
