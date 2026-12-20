# Third-party notices

Nexir is proprietary ("All rights reserved", see [`LICENSE`](LICENSE)). It is
built from, links against, and ships software written by others. This file names
it and says what each piece lets you do.

The FFmpeg section is the one that imposes obligations on the shipped binaries,
so it records the exact build rather than a description of one.

---

## 1. FFmpeg — GNU LGPL version 3

Nexir links FFmpeg as **shared libraries** (`avcodec`, `avformat`, `avutil`,
`swscale`, `swresample`, `avdevice`, `avfilter`) against a prebuilt MSVC package
published as `ffmpeg-8.0.1-r3`, unmodified. The Windows release ZIP ships these
DLLs next to `nexir.exe`:

| File | SONAME |
|---|---|
| `avcodec-62.dll` | libavcodec 62.11.100 |
| `avdevice-62.dll` | libavdevice 62.1.100 |
| `avfilter-11.dll` | libavfilter 11.4.100 |
| `avformat-62.dll` | libavformat 62.3.100 |
| `avutil-60.dll` | libavutil 60.8.100 |
| `swresample-6.dll` | libswresample 6.1.100 |
| `swscale-9.dll` | libswscale 9.1.100 |

### Where this exact build comes from

| | |
|---|---|
| Upstream project | <https://github.com/System233/ffmpeg-msvc-prebuilt> (automated MSVC/vcpkg builds of FFmpeg) |
| FFmpeg version | n8.0.1 |
| Release tag | `ffmpeg-8.0.1-r3` |
| Archive | `ffmpeg-8.0.1-r3_x64-windows-shared-lgpl-develop.zip` |
| Download | <https://github.com/System233/ffmpeg-msvc-prebuilt/releases/download/ffmpeg-8.0.1-r3/ffmpeg-8.0.1-r3_x64-windows-shared-lgpl-develop.zip> |
| SHA-256 | `4a84ba543272d275060d67eadb9c0addea7360683b55d0822154881372619e43` |
| Size | 502,541,831 bytes |
| CRT linkage | static (`/MT`) |
| Library linkage | dynamic (`--enable-shared --disable-static`) |
| Licence of the package | LGPL v3 (`--enable-version3`, no `--enable-gpl`, no `--enable-nonfree`); the archive's own `LICENSE.txt` is the LGPL v3 text and ships in the release ZIP as `FFMPEG_LICENSE.txt` |

The checksum is the value published by GitHub for the release asset and was
recomputed over the downloaded archive. `.github/workflows/release.yml` pins the
same archive and refuses to build on a mismatch, and both it and
`package_windows.ps1` additionally scan `avcodec-62.dll` for
`--enable-gpl`, `--enable-nonfree`, `libx264` and `libx265` before packaging —
the configuration string FFmpeg compiles into that DLL is the build's own
statement of what it is.

Build configuration reported by the shipped `avcodec`/`ffprobe`:

```
--prefix='D:/a/_temp/vcpkg/packages/ffmpeg_x64-windows' --toolchain=msvc --enable-version3 --enable-pic --disable-doc --enable-runtime-cpudetect --disable-autodetect --enable-pic --disable-doc --enable-runtime-cpudetect --disable-autodetect --enable-debug --target-os=win32 --cc=cl.exe --cxx=cl.exe --windres=rc.exe --ld=link.exe --ar='ar-lib lib.exe' --ranlib=':' --enable-avcodec --enable-avdevice --enable-avformat --enable-avfilter --enable-swresample --enable-swscale --enable-zlib --enable-bzlib --enable-lzma --enable-iconv --enable-libfreetype --enable-libfribidi --enable-libfontconfig --enable-libharfbuzz --enable-libass --enable-libopus --enable-libvorbis --enable-libtheora --enable-libspeex --enable-libmp3lame --enable-libsoxr --enable-libopenmpt --enable-libilbc --enable-libmodplug --enable-libtesseract --enable-libgme --enable-libdav1d --enable-libaom --enable-libvpx --enable-libwebp --enable-libopenjpeg --enable-libsnappy --enable-libopenh264 --enable-liblensfun --enable-libjxl --enable-libshaderc --enable-libsvtav1 --enable-libvvenc --enable-sdl2 --enable-libxml2 --enable-libsrt --enable-libssh --enable-openssl --enable-libzmq --enable-libmysofa --enable-libbluray --enable-cuda --enable-nvenc --enable-ffnvcodec --enable-amf --enable-vulkan --enable-opencl --enable-opengl --enable-w32threads --enable-d3d11va --enable-d3d12va --enable-dxva2 --enable-mediafoundation --enable-ffplay --enable-ffmpeg --enable-ffprobe --enable-cross-compile --disable-static --enable-shared --extra-cflags='-DHAVE_UNISTD_H=0' --pkg-config='D:/a/_temp/vcpkg/downloads/tools/msys2/3e71d1f8e22ab23f/mingw64/bin/pkg-config.exe' --enable-optimizations --extra-cflags=-MT --extra-cxxflags=-MT --extra-ldflags='-libpath:D:/a/_temp/vcpkg/installed/x64-windows/lib' --arch=x86_64 --enable-asm --enable-x86asm
```

### Meeting the LGPL

* Nexir links the libraries **at run time through the DLLs** and does not
  redistribute FFmpeg object code inside `nexir.exe`, so a user can replace the
  DLLs with a rebuilt FFmpeg — the relinking the LGPL requires.
* The LGPL text is shipped as `FFMPEG_LICENSE.txt`, and this file identifies the
  exact upstream source, tag, archive name and checksum, which is how to obtain
  the corresponding source: the upstream repository builds it from FFmpeg
  `n8.0.1` with the configuration above.
* Nexir does not modify FFmpeg.

### Why the LGPL build and not the GPL one

A GPL FFmpeg would mean `libx264`/`libx265` inside the shipped DLLs and a GPL
obligation over the whole bundle. Nexir is closed source, so it ships LGPL.

The consequence is deliberate and user-visible: **Nexir does not encode H.264 or
H.265/HEVC on the CPU.** Exporting those codecs goes through a hardware encoder
(NVIDIA NVENC or AMD AMF) and stops with an explanatory message when none opens.
The linked build does contain `libopenh264`, and `avcodec_find_encoder` hands it
out as the default H.264 encoder — measured, not assumed: encoding `-c:v h264`
with this build resolves to `libopenh264`, and `-c:v hevc` to `hevc_amf`. Nexir
never asks: `VideoCodec::requires_hardware_encoder` refuses the fallback rather
than silently shipping an encode whose quality the product does not want to stand
behind. Apple ProRes and VP9 use FFmpeg's own encoders and do work on the CPU.

Decoding is unaffected: H.264/HEVC playback is LGPL code and needs no hardware
encoder.

### What this build drops relative to a GPL one

Measured by listing both builds' components
(`ffprobe -encoders / -decoders / -muxers / -demuxers`) and diffing. Nothing here
is used by Nexir, but the list is the honest price of the switch:

| Dropped | Why it matters to Nexir |
|---|---|
| `libx264`, `libx264rgb`, `libx265`, `libxvid`, `libxavs2`, `libkvazaar`, `librav1e`, `libopencore_amr*`, `libtwolame` | The intended change: no GPL encoders. Nexir's H.264/HEVC path is NVENC/AMF, and its ProRes/VP9 encoders are FFmpeg-native, so nothing that used to work stops working. |
| every `*_qsv` encoder and decoder (`h264_qsv`, `hevc_qsv`, `av1_qsv`, `vp9_qsv`, …) | Built without `--enable-libvpl`. **Intel QSV export is therefore not available with the pinned archive**, even though `VideoEncoder::open` still lists `h264_qsv`/`hevc_qsv` as candidates — the lookup returns null and the next candidate is tried. |
| every `*_cuvid` decoder (`h264_cuvid`, `hevc_cuvid`, `av1_cuvid`, …) | Built without `--enable-cuvid`, and `--enable-cuvid` is GPL so it never appears in an LGPL build. **This does remove hardware video decode from the shipped product.** The generic `AVHWDeviceContext` route does not replace it: with no CUDA hw_config the native decoders fall back to software internally, so `Decoder::hw_type` used to report `Cuda` while the frames were in system memory, and `av_hwframe_transfer_data` then failed with EINVAL on every frame (grey preview, stuttering playback). `probe_hardware_device` now consults `avcodec_get_hw_config` and attaches nothing the codec cannot use; import decode is CPU decode. Recovering NVDEC in a licence-clean way means D3D11VA/D3D12VA, not cuvid. |
| every `*_vaapi` encoder/decoder, `h264_d3d12va`, `av1_d3d12va` | Linux/VAAPI is out of scope, and the D3D12VA encoders were never used. |
| muxers `chromaprint`, `pdv`; demuxers `avisynth`, `dvdvideo`, `hxvs`, `jpegxs_pipe`, `webp_anim`; protocol `rist` | None is reachable from Nexir's import or export paths. |
| decoders `libaribb24`/`libaribcaption` (teletext), assorted game `adpcm_*`, `ahx`, `libdavs2`, `libuavs3d`, `libzvbi_teletextdec` | Niche sources. Note that the media-compatibility matrix no longer exercises H.264/HEVC against this build: its fixtures are encoded with `libx264`/`libx265`, so those rows print a skip (5 of 9 rows ran on 2026-12-20). |

`libilbc` and `libspeex` are present here and were absent from the GPL build, and
`h264_vulkan`/`hevc_vulkan`/`hevc_d3d12va`/`av1_mf` join the hardware encoders.
`libvpx` (VP9), `libaom`/`libsvtav1` (AV1), `libopenh264`, NVENC, AMF, MediaFoundation
and Vulkan are still there. D3D11VA/D3D12VA decode exists in the libraries but is
not wired into Nexir's decode path, and NVDEC decode is not available in this
build at all (see the table above).

`io::ffi::avutil::tests::the_loaded_ffmpeg_build_is_the_lgpl_one` asserts this at
test time by reading `av_version_configuration()` out of the library that is
actually loaded, because an LGPL and a GPL package are both named
`avcodec-62.dll` and a stale GPL copy sitting next to the test binary wins the
search.

### Third-party libraries built into the FFmpeg DLLs

The archive is an upstream `all-lgpl` build: besides FFmpeg itself it statically
links the libraries below into the seven shipped DLLs. They are not separate
DLLs — `dumpbin /dependents` on all seven shows imports only from each other and
from Windows system DLLs (`KERNEL32`, `USER32`, `ole32`, `bcrypt`, `CRYPT32`,
`WS2_32`, …). Each row is one vcpkg port from the archive's
`share/ffmpeg/vcpkg_abi_info.txt`, enabled by the configure flag shown.

How the licences were checked, because the archive's own SPDX file does **not**
carry them: `share/ffmpeg/vcpkg.spdx.json` (SPDX-2.2) describes only the
`ffmpeg` port, the `ffmpeg:x64-windows` binary and the port's source resource,
all with `licenseConcluded: LicenseRef-vcpkg-null`, and has no per-dependency
licence data. `share/ffmpeg/copyright` is byte-identical to `LICENSE.txt` — the
LGPLv3 text (SHA-256 `da7eabb7bafdf7d3ae5e9f223aa5bdc1eece45ac569dc21b3b037520b4464768`),
not per-library notices. The SPDX expressions below were therefore read from the
vcpkg port manifests (`ports/<port>/vcpkg.json` on vcpkg master) and, where the
port manifest has no `license` field, from the upstream project's own licence
file. `ffprobe -version` re-reads the configuration from the DLLs and
`avutil_license()` returns `LGPL version 3 or later`; the configuration contains
`--enable-version3` and no `--enable-gpl`/`--enable-nonfree`.

| Flag | Port | Licence (SPDX) |
|---|---|---|
| `--enable-zlib` | `zlib` | `Zlib` |
| `--enable-bzlib` | `bzip2` | `bzip2-1.0.6` |
| `--enable-lzma` | `liblzma` | `0BSD` |
| `--enable-iconv` | `libiconv` | `LGPL-2.1-or-later` (vcpkg manifest has no field; port installs `COPYING.LIB` = LGPL for the library; `COPYING` = GPL applies to the `iconv` program, not the library) |
| `--enable-libfreetype` | `freetype` | `FTL OR GPL-2.0-or-later` — dual; usable under the permissive FTL |
| `--enable-libfribidi` | `fribidi` | `LGPL-2.1-or-later AND Unicode-3.0` |
| `--enable-libfontconfig` | `fontconfig` | `MIT` |
| `--enable-libharfbuzz` | `harfbuzz` | `MIT-Modern-Variant AND MIT` |
| `--enable-libass` | `libass` | `ISC` |
| `--enable-libopus` | `opus` | `BSD-3-Clause` |
| `--enable-libvorbis` | `libvorbis` | `BSD-3-Clause` |
| `--enable-libtheora` | `libtheora` | `BSD-3-Clause` (vcpkg manifest has no field; upstream `COPYING` is the BSD-3-Clause-style licence) |
| `--enable-libspeex` | `speex` | `BSD-3-Clause` |
| `--enable-libmp3lame` | `mp3lame` | `LGPL-2.0-only` |
| `--enable-libsoxr` | `soxr` | `LGPL-2.1-or-later` (vcpkg manifest has no field; upstream `LICENCE` says LGPL v2.1 or later) |
| `--enable-libopenmpt` | `libopenmpt` | `BSD-3-Clause` |
| `--enable-libilbc` | `libilbc` | `BSD-3-Clause` |
| `--enable-libmodplug` | `libmodplug` | Public domain (vcpkg manifest has no field; upstream `COPYING` dedicates it to the public domain) |
| `--enable-libtesseract` | `tesseract` | `Apache-2.0` |
| `--enable-libgme` | `libgme` | `LGPL-2.1-or-later` |
| `--enable-libdav1d` | `dav1d` | `BSD-2-Clause AND ISC` |
| `--enable-libaom` | `aom` | `BSD-2-Clause AND BSD-3-Clause AND MIT AND ISC` |
| `--enable-libvpx` | `libvpx` | `BSD-3-Clause AND ISC` |
| `--enable-libwebp` | `libwebp` | `BSD-3-Clause` |
| `--enable-libopenjpeg` | `openjpeg` | `BSD-2-Clause` |
| `--enable-libsnappy` | `snappy` | `BSD-3-Clause` (vcpkg manifest has no field; upstream `COPYING` is BSD-3-Clause) |
| `--enable-libopenh264` | `openh264` | `BSD-2-Clause` |
| `--enable-liblensfun` | `lensfun` | `LGPL-3.0` (vcpkg manifest has no field; upstream `README.md` states LGPL-3.0, and FFmpeg's `configure` lists `liblensfun` in `EXTERNAL_LIBRARY_VERSION3_LIST`, requiring `--enable-version3`; one header carries LGPL-2.0-or-later wording. **Not GPL** — an earlier revision of this file said GPLv3, which was wrong) |
| `--enable-libjxl` | `libjxl` | `BSD-3-Clause` |
| `--enable-libshaderc` | `shaderc` | `Apache-2.0` |
| `--enable-libsvtav1` | `svt-av1` | `BSD-3-Clause-Clear` (vcpkg manifest has no field; upstream `LICENSE.md`) |
| `--enable-libvvenc` | `vvenc` | `BSD-3-Clause-Clear` |
| `--enable-sdl2` | `sdl2` | `Zlib` |
| `--enable-libxml2` | `libxml2` | `MIT` |
| `--enable-libsrt` | `libsrt` | `MPL-2.0 AND BSD-3-Clause AND Zlib AND Unlicense` |
| `--enable-libssh` | `libssh` | `LGPL-2.1-only` |
| `--enable-openssl` | `openssl` | `Apache-2.0` |
| `--enable-libzmq` | `zeromq` | `MPL-2.0` |
| `--enable-libmysofa` | `libmysofa` | `BSD-3-Clause` |
| `--enable-libbluray` | `libbluray` | `LGPL-2.1-or-later` (vcpkg manifest; upstream `COPYING` is the LGPL 2.1 text. **Not GPL** — an earlier revision of this file said GPLv2+, which was wrong) |
| `--enable-ffnvcodec` | `ffnvcodec` | `MIT` (vcpkg manifest has no field; the NVIDIA headers' own permission notice) |
| `--enable-amf` | `amd-amf` | `MIT` |
| `--enable-vulkan` | `vulkan` | `Apache-2.0` with some `MIT` files (vcpkg manifest has no field; Vulkan-Headers `LICENSE.md`) |
| `--enable-opencl` | `opencl` | `Apache-2.0 AND (MIT OR WTFPL)` |

**GPL-only libraries: none.** `freetype` is the only row that offers a GPL option
and it is dual-licensed under the permissive FTL as well. The remaining copyleft
rows are LGPL (`fribidi`, `mp3lame`, `soxr`, `libgme`, `lensfun`, `libiconv`,
`libssh`, `libbluray`) or MPL-2.0 (`libsrt`, `zeromq`); LGPL/MPL are weak
copyleft, not GPL. Because these LGPL/MPL components are linked statically into
the FFmpeg DLLs rather than shipped as their own DLLs, the relinking/source
offer for *them* (as distinct from FFmpeg itself) is a point for the legal review
already recommended before publishing; the upstream archive provides the shared
FFmpeg DLLs and its source reference, and the upstream `all-lgpl` build is what
the package labels itself. Nexir does not call any of these extra libraries
directly, but they are compiled into the DLLs it ships.

---

## 2. Rust crates

Measured on the Windows resolve graph, walking **normal** dependencies from the
`ui` binary and excluding dev-dependencies: `nexir.exe` statically links **367**
crates. All 367 declare a licence in their own `Cargo.toml`; the count is exacting
enough to reproduce with the command below.

| Licence expression | Crates |
|---|---|
| `MIT OR Apache-2.0` | 191 |
| `MIT` | 51 |
| `Apache-2.0 OR MIT` | 21 |
| `Unicode-3.0` | 18 |
| `Apache-2.0` | 16 |
| `MIT/Apache-2.0` | 15 |
| `Unlicense OR MIT` | 8 |
| `MIT OR Apache-2.0 OR Zlib` | 7 |
| `BSD-3-Clause` | 6 |
| `Zlib OR Apache-2.0 OR MIT` | 5 |
| `ISC` | 4 |
| `Apache-2.0/MIT` | 3 |
| `MIT OR Zlib OR Apache-2.0` | 2 |
| `Apache-2.0 OR ISC OR MIT` | 2 |
| `Zlib` | 2 |
| `BSD-3-Clause OR Apache-2.0` | 2 |
| `BSD-2-Clause OR Apache-2.0 OR MIT` | 2 |
| `BSL-1.0` | 2 |
| `0BSD OR MIT OR Apache-2.0` | 1 |
| `Apache-2.0 OR BSL-1.0` | 1 |
| `Apache-2.0 / MIT` | 1 |
| `MIT OR Apache-2.0 OR Apache-2.0 WITH LLVM-exception` | 1 |
| `Apache-2.0 AND ISC` (`ring`) | 1 |
| `MIT / Apache-2.0` | 1 |
| `(MIT OR Apache-2.0) AND OFL-1.1 AND LicenseRef-UFL-1.0` (`epaint`) | 1 |
| `CDLA-Permissive-2.0` (`webpki-roots`) | 1 |
| `(MIT OR Apache-2.0) AND Unicode-3.0` (`unicode-ident`) | 1 |
| `CC0-1.0` | 1 |

Dual- and multi-licensed crates are offered under any one of the listed options;
Nexir takes the MIT or Apache-2.0 option wherever both are offered. Every licence
in the table is permissive (or a public-domain dedication / Unicode data licence);
none requires Nexir itself to be open source, and none is copyleft. Note that an
unfiltered `cargo metadata` on the workspace also lists Linux/Android/other-target
crates and dev-dependencies (`alsa`, `r-efi`, …) that do not end up in the Windows
binary; the 367 above is the set that does.

The named dependencies, with the licence each one declares:

* `nexir` (library): `ash` `bytemuck` `cpal` `d3d12` `dashmap` `half` `image`
  `imageproc` `log` `lru` `num_cpus` `pollster` `raw-window-handle` `rayon`
  `rustfft` `rusttype` `serde` `serde_json` `wgpu` `wgpu-hal` `winapi` — all MIT
  or Apache-2.0, except `cpal` (Apache-2.0) and `dashmap` `imageproc` `lru` (MIT).
* `ui` (application): `egui` `egui-wgpu` `egui-winit` `wgpu` `bytemuck` `half`
  `image` `log` `serde_json` `semver` `env_logger` `num_cpus` (MIT or Apache-2.0),
  `rfd` `self_update` (MIT), `winit` (Apache-2.0).
* `epaint` (egui's paint crate) additionally carries `OFL-1.1` and
  `LicenseRef-UFL-1.0` for **font material it embeds**, alongside its
  MIT/Apache-2.0 code. The crate ships four font files — `Hack-Regular.ttf`
  (MIT / Bitstream Vera), `NotoEmoji-Regular.ttf` (OFL-1.1),
  `Ubuntu-Light.ttf` (UFL-1.0) and `emoji-icon-font.ttf` (MIT) — with their
  licence texts under `fonts/` in the crate (`OFL.txt`, `UFL.txt`,
  `Hack-Regular.txt`, `emoji-icon-font-mit-license.txt`). The OFL-1.1 and
  UFL-1.0 texts are vendored in [`licenses/`](licenses/) and shipped in the
  release ZIP as `OFL-1.1.txt` and `UFL-1.0.txt`; they are byte-identical to the
  `epaint` crate's `fonts/OFL.txt` (4,301 bytes, SHA-256
  `6a73f9541c2de74158c0e7cf6b0a58ef774f5a780bf191f2d7ec9cc53efe2bf2`) and
  `fonts/UFL.txt` (4,769 bytes, SHA-256
  `0cebe8aa1ba75c4fdf57946d6109ed0a8ce12ae6bb420bad4e4f302c5c147d78`).
* `unicode-ident` and the `icu_*`/`zerovec`/`yoke` family are Unicode-3.0.
* `webpki-roots`, used by `self_update`'s TLS, is CDLA-Permissive-2.0 (the
  Mozilla root certificate store).
* `ring` is `Apache-2.0 AND ISC`.

To reproduce this table against the lockfile that produced a given build:

```powershell
$m = cargo metadata --format-version 1 --filter-platform x86_64-pc-windows-msvc |
       ConvertFrom-Json
$byId = @{}; $m.packages | ForEach-Object { $byId[$_.id] = $_ }
$nodes = @{}; $m.resolve.nodes | ForEach-Object { $nodes[$_.id] = $_ }
$ui = ($m.packages | Where-Object { $_.name -eq 'ui' -and -not $_.source }).id
$seen = [Collections.Generic.HashSet[string]]::new()
$queue = [Collections.Generic.Queue[string]]::new(); $queue.Enqueue($ui)
while ($queue.Count) {
  $id = $queue.Dequeue(); if (-not $seen.Add($id) -or -not $nodes[$id]) { continue }
  foreach ($d in $nodes[$id].deps) {
    $kinds = $d.dep_kinds | ForEach-Object kind
    if ($kinds -contains 'dev' -and -not ($kinds | Where-Object { $_ -ne 'dev' })) { continue }
    $queue.Enqueue($d.pkg)
  }
}
$seen | ForEach-Object { $byId[$_] } | Where-Object source |
  Group-Object license | Sort-Object @{e={[int]$_.Count}} -Descending |
  Select-Object Count, Name
```

---

## 3. Roboto font

`assets/Roboto-Regular.ttf` is embedded into `nexir.exe` for text rendering.

> Roboto Regular, version 2.001047. Copyright 2015 Google Inc. All rights
> reserved. Designed by Christian Robertson. Licensed under the Apache License,
> Version 2.0 — <http://www.apache.org/licenses/LICENSE-2.0>. Roboto is a
> trademark of Google.

The licence terms are read from the font file's own name table.

---

## 4. NVIDIA headers and driver components

`nvchk/ffnvcodec/` holds NVIDIA's `nvEncodeAPI.h` and CUDA dynamic-loading
headers (Copyright NVIDIA Corporation, MIT licence — the permission notice is in
each file's header). They are used only by the standalone probes in `nvchk/`,
are not compiled into Nexir, and are not redistributed in the release archive.

`nvcuda.dll` and `nvEncodeAPI64.dll` are loaded at run time from the NVIDIA
driver the user already installed. They are delay-loaded, never copied, and
never shipped, so no NVIDIA binaries are distributed with Nexir.

---

## 5. Not third-party software

* **GitHub Actions runners and toolchain** (MSVC, Windows SDK, Rust) build the
  release and are not redistributed.
* The workflow pins `actions/checkout` and `softprops/action-gh-release` by
  commit; both are MIT and run on GitHub, so nothing of theirs ships to users.

---

## 6. Open items

Things a reviewer should look at before relying on this file as complete:

1. **Font licence texts.** Done: `OFL-1.1.txt` and `UFL-1.0.txt` are vendored in
   `licenses/`, listed in §2, and copied into the ZIP by both
   `.github/workflows/release.yml` and `package_windows.ps1`. The other two
   `epaint` fonts (Hack, emoji-icon-font) are MIT, covered by the crate's own
   licence. The OFL/UFL texts are shipped as standalone files rather than
   appended to this file.
2. **FFmpeg's bundled third-party libraries.** Audited in §1: every port listed
   in the archive's `vcpkg_abi_info.txt` has its SPDX licence recorded, and
   **no GPL-only library is enabled** (LensFun is LGPL-3.0, libbluray is
   LGPL-2.1-or-later; an earlier revision wrongly called them GPL). The archive's
   `vcpkg.spdx.json` carries no per-dependency licence data and `copyright` is
   only the LGPLv3 text, so the table comes from vcpkg port manifests and
   upstream licence files. Open point for legal review: the LGPL/MPL components
   are statically linked inside the FFmpeg DLLs, so relinking/source obligations
   for those components should be confirmed. `soxr`'s vcpkg manifest has no
   licence field; its licence is taken from upstream `LICENCE`.
3. **Published `v0.1.1` and `v0.1.2` assets** are left untouched and still
   contain the GPL FFmpeg build and no licence files. The v0.1.3 release text
   tells their users to download the new ZIP, and the asset was renamed
   (`nexir-windows-x86_64.zip`) so pre-0.1.3 in-app updaters — which match the
   exact old name — report "up to date" instead of updating only `nexir.exe`
   while keeping the GPL DLLs.
4. **This file is engineering documentation, not legal advice.**
