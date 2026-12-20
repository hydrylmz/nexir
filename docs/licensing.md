# Licensing audit and options — option (b) chosen, implemented on `release/0.1.3`

Status: **decided and implemented on 2026-12-19.** The owner chose option (b): the
release ships an LGPL FFmpeg shared build and Nexir stays proprietary. The audit
below is kept as the record of why, with the parts that measurement corrected
marked as such. This is an engineering audit, not legal advice; the recommendation
that a lawyer read the chosen option before v0.1.3 is published still stands.

What was done, and what is still the owner's call, is in
[`THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md) §6 and the
`Checkpoint - 2026-12-19 (LGPL FFmpeg switch and v0.1.3 licensing)` entry in
[`plans/00-project-status.md`](plans/00-project-status.md).

The blocker this document described: `package_windows.ps1` and
`.github/workflows/release.yml` put a **GPL** FFmpeg build's DLLs into the
downloadable ZIP next to `nexir.exe`, and the repository had **no `LICENSE`, no
third-party notices, and no source reference** for the bundled FFmpeg.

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
Each upstream archive contains `LICENSE.txt`, `share/ffmpeg/copyright` and an
SPDX file (`share/ffmpeg/vcpkg.spdx.json`), but only the licence text is useful
here: `copyright` is byte-identical to `LICENSE.txt` (the LGPLv3 text) and the
SPDX file describes only the `ffmpeg` port and its binary package, with
`LicenseRef-vcpkg-null` and no per-dependency licences. The per-library licences
in `THIRD_PARTY_NOTICES.md` §1 therefore come from the vcpkg port manifests and
the upstream projects' own licence files, which is §5's material.

What it breaks — checked against the code, not assumed:

1. **`libx264` and `libx265` are gone.** They are GPL-only, so an LGPL build
   omits them. `VideoEncoder::open` (`src/export/video_encoder.rs`) probes
   `h264_nvenc|h264_amf|h264_qsv` and `hevc_nvenc|hevc_amf|hevc_qsv` **first**,
   and only then falls back to `avcodec_find_encoder(codec_id)`.
   - *Corrected by measurement on 2026-12-19:* this paragraph predicted the
     fallback lookup would "return null". It does not. The pinned LGPL archive
     bundles **`libopenh264`**, and `ffmpeg -c:v h264` against that build resolves
     to `libopenh264`; `-c:v hevc` resolves to `hevc_amf`. So the choice was never
     "fails with `CodecNotFound` versus CPU encode" — a silent OpenH264 encode was
     available and would have been used. The shipped behaviour refuses it by
     policy (`VideoCodec::requires_hardware_encoder` →
     `EncodeError::HardwareEncoderRequired`) rather than shipping a quality this
     product does not undertake to support.
   - On a machine with an NVIDIA/AMD encoder available: **no visible change.**
   - On a machine with none: H.264 and HEVC export stop working, with a message
     that says what to do. Today they work, on the CPU, through
     `libx264`/`libx265`.
   - Note: the doc comments on `VideoEncoderBackend::CudaNvenc` called `param_enc`
     "a minimal libx264 context". That was inaccurate — it calls the same
     `VideoEncoder::open`, which prefers a vendor encoder. So the flagship
     zero-copy NVENC path does **not** pin `libx264`; only the last-resort
     fallback did. The comment is fixed.
2. **HEVC software fallback has no LGPL-quality encoder.** Options are
   `libkvazaar` (LGPLv2.1+, behind x265) or nothing. HDR10 export currently
   resolves `hevc_nvenc` first, so a machine with NVENC is unaffected; a machine
   without one loses its 10-bit HEVC encoder. *Measured:* the pinned archive does
   not carry `libkvazaar` at all, and its HEVC candidates resolve to `hevc_amf`.
3. **H.264 software fallback** can be restored with `libopenh264`
   (BSD-2-Clause, binary redistribution under Cisco's royalty terms) at a
   quality/speed cost versus x264, or left out deliberately. *Decided 2026-12-19:*
   left out deliberately. The encoder is in the DLLs and works (a 1-second
   Constrained Baseline clip encoded with `-c:v libopenh264` is valid); Nexir does
   not ask for it.
3b. **New finding: Intel QSV and the `*_cuvid` decoders are gone too.** The LGPL
   archive is configured without `--enable-libvpl` and without `--enable-cuvid`,
   so `h264_qsv`/`hevc_qsv` and every `*_cuvid` decoder are absent from the
   shipped DLLs (the GPL build on the developer machine had them). `VideoEncoder::open`
   still lists the QSV names; the lookup returns null and the next candidate is
   tried, so nothing crashes — but the practical hardware set is NVENC and AMF.
   **NVDEC decode is not available in the LGPL build** (corrected 2026-12-20):
   `--enable-cuvid` is GPL, and the native decoders have no CUDA hw_config without
   it. The generic `AVHWDeviceContext` route does not replace it — attaching a CUDA
   device to the native H.264 decoder made FFmpeg decode in software while
   `Decoder::hw_type` reported `Cuda`, and `av_hwframe_transfer_data` then failed
   with EINVAL on every frame (grey preview, stuttering single-threaded decode).
   `probe_hardware_device` now attaches a device only if the codec advertises it
   (`avcodec_get_hw_config`, `HW_DEVICE_CTX`), so import decode runs on threaded
   CPU decode. `decode_interop_matches_cpu_path` / `export_interop_decodable_and_faster`
   "passed" only because both are gated on `VE_TEST_FILE` / `VE_TEST_FILE_4K` and
   neither variable was set; the NVDEC interop path is not exercised against this
   build. A licence-clean GPU decode path is D3D11VA/D3D12VA (measured with the
   pinned CLI: `-hwaccel d3d11va` 60 frames 0 errors, 19.8x) and needs a
   hardware-frame bridge into the render graph — tracked as separate work.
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

Status on `release/0.1.3` (2026-12-19):

1. ✅ `LICENSE` for Nexir ("All rights reserved", `LicenseRef-Proprietary` in
   `Cargo.toml`), `THIRD_PARTY_NOTICES.md` covering FFmpeg, the 367 crates in the
   Windows binary (licence groups) and the Apache-2.0 Roboto font.
2. ✅ A statement of **where the corresponding FFmpeg source is**:
   `System233/ffmpeg-msvc-prebuilt`, tag `ffmpeg-8.0.1-r3`, archive
   `ffmpeg-8.0.1-r3_x64-windows-shared-lgpl-develop.zip`, SHA-256
   `4a84ba543272d275060d67eadb9c0addea7360683b55d0822154881372619e43`, plus the
   build configuration read back from the DLL (`--enable-version3`, no
   `--enable-gpl`), in `THIRD_PARTY_NOTICES.md` §1.
3. ✅ Both `.github/workflows/release.yml` and `package_windows.ps1` copy
   `LICENSE` (as `LICENSE.txt`), `THIRD_PARTY_NOTICES.md` and the FFmpeg
   `LICENSE.txt` (as `FFMPEG_LICENSE.txt`) into the ZIP, and refuse a GPL DLL.
4. ✅ `README.md` has a `## Licence` section (including "No software H.264/HEVC
   encoding") and `Cargo.toml`/`ui/Cargo.toml` carry
   `license = "LicenseRef-Proprietary"`.
5. ✅ **Decided 2026-12-20 (owner):** the published `v0.1.1`/`v0.1.2` assets are
   left as they are, and the v0.1.3 release text tells their users to download
   the new ZIP. The updater protection is implemented: the release asset was
   renamed to `nexir-windows-x86_64.zip` (`ui/src/self_update.rs`,
   `.github/workflows/release.yml`, `package_windows.ps1`), so `select_update`'s
   exact-name match makes a pre-0.1.3 client report "up to date" instead of
   pulling a new `nexir.exe` and keeping its GPL DLLs. Tests
   `update_asset_is_not_the_legacy_name` and `legacy_asset_name_is_ignored` pin
   it, and the workflow refuses to publish under the old name.
6. ✅ `epaint`'s OFL-1.1 (Noto Emoji) and UFL-1.0 (Ubuntu Light) texts are
   vendored in `licenses/OFL-1.1.txt` and `licenses/UFL-1.0.txt` and shipped in
   the ZIP by both packaging paths. See `THIRD_PARTY_NOTICES.md` §2 and §6.

## 6. What the owner must decide

**Decided 2026-12-19: (b).** Kept below as the record of the trade-off.

| | (a) GPL licence, keep FFmpeg as-is | (b) LGPL FFmpeg, keep Nexir closed |
|---|---|---|
| Work now | documents only | new FFmpeg build + full re-verification |
| Software features | unchanged | H.264/HEVC CPU export lost; Intel QSV lost with the pinned archive |
| Closed-source sales | no | yes |
| Copying by others | allowed, must stay open | allowed, must stay open (FFmpeg part only) |
| Ongoing compliance | one licence file | permanent build-hygiene duty |

Since decided (2026-12-20): leave the v0.1.1/v0.1.2 assets untouched, rename the
v0.1.3 asset so old updaters do not offer it, and vendor the OFL/UFL font texts
(§5 items 5 and 6). Have the choice reviewed by a lawyer before v0.1.3 is
published.
