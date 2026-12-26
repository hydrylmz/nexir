# Nexir Agent Guide

Nexir is a Rust GPU video editor. The workspace contains the `nexir` engine library and the `ui` winit/egui desktop application. The active roadmap is in `docs/plans/00-project-status.md`.

## Start Here

1. Check `git status --short --branch` before touching files.
2. Read the relevant file in `docs/plans/`.
3. Read `ARCHITECTURE.md` before broad source exploration.
4. Use the codebase-memory MCP tools for structural queries and call chains before broad source searches; use the local CLI only when MCP tools are unavailable.
5. Never discard dirty files, reset branches, or remove worktrees unless the user explicitly approves it.

## Commands

```text
cargo build --workspace
cargo test --workspace
cargo test -p nexir --lib
cargo test -p nexir --lib audio::effects
cargo test -p ui
cargo run -p ui
```

The workspace root is a package, so its default member is `nexir` only: a bare `cargo build` or `cargo test` there never compiles or tests `ui`. Pass `--workspace` or `-p ui` when the application must be covered.

Tests require a graphics device for the headless wgpu integration tests, but not a real GPU: with no driver wgpu falls back to WARP and most of the suite still passes (measured on a driver-less `windows-2022` runner: 423 of the 439 tests then in the suite). The tests that really need hardware are the H.264/H.265 fixtures and exports, which require NVENC, AMF or QSV and fail with `HardwareEncoderRequired` without one; CUDA/NVENC tests may skip when hardware is unavailable. Report skips and environment failures separately from passes.

## Workspace Map

- `src/timeline`: structure-of-arrays timeline and mutations.
- `src/render`: wgpu graph, resources, and WGSL effects.
- `src/io`: FFmpeg demux, decode, cache, and prefetch.
- `src/audio`: decode, mixer, CPAL output, and master DSP effects.
- `src/export`: render, encode, mux, and progress.
- `src/interop`: CUDA/D3D12 sharing, NVDEC, and NVENC.
- `src/project.rs` and `src/project_file.rs`: project state and `.nexp` persistence.
- `ui/src`: desktop shell, inspector, timeline, media pool, and preview integration.

## Audio Rules

- Internal DSP is planar stereo `f32` at 48 kHz with blocks from 1 through 2,048 frames.
- Prepared processors own all runtime buffers; `process` must not allocate, resize, lock, log, perform I/O, or construct processors.
- Sanitize non-finite samples before they enter persistent state.
- Preserve latency when bypassing an effect.
- Reset clears all state deterministically.
- Preview and export must use the same chain and agree for identical PCM and legal block partitions.
- Keep the legacy soft limiter as a compatibility configuration, never as a new UI effect.

## Rendering and FFI Rules

- `TimelineStore` is structure-of-arrays; every new clip property must update every mutation path.
- FFmpeg struct fields go through `src/shim.c` wrappers.
- Any CUDA FFI symbol must also be added to `build/cuda.def` using the driver's exported `_v2` name where applicable.
- Imported graph resources are never returned to the transient texture pool.
- NVENC pitch is one invariant shared by registration, picture parameters, and shader push constants.
- `fused_grade.wgsl` intentionally duplicates the three source shader bodies; update both paths together.
- Do not claim GPU, CUDA, timing, memory, or allocation results without an actual measurement.

## Windows Dependencies

- **FFmpeg must be an LGPL shared build**, on a developer machine and in CI. The
  pinned archive is named in `.github/workflows/release.yml` and documented in
  `THIRD_PARTY_NOTICES.md`; `package_windows.ps1`, that workflow, and the
  `io::ffi::avutil::tests::the_loaded_ffmpeg_build_is_the_lgpl_one` test all
  refuse a GPL build, because Nexir ships "All rights reserved" and a GPL
  `avcodec` would put a GPL obligation on the whole bundle. Do not "fix" a GPL
  failure by relaxing those checks; replace `C:/ffmpeg` instead.
- **H.264 and HEVC export requires a hardware encoder (NVENC or AMF).** There is
  no software fallback on purpose: the linked build has no `libx264`/`libx265`, and
  the `libopenh264` encoder it does have is declined by
  `VideoCodec::requires_hardware_encoder`. A missing GPU encoder must stay an early
  `EncodeError::HardwareEncoderRequired` with readable `Display` text, not a
  silent CPU encode. Intel QSV is probed but the pinned archive lacks `libvpl`, and
  the `*_cuvid` wrapper decoders are absent too. **There is no hardware video
  decode in the shipped build.** `--enable-cuvid` is GPL, so the LGPL archive has
  no CUDA hwaccel for the native decoders: attaching a CUDA device makes FFmpeg
  decode in software and `Decoder::hw_type()` would lie about it.
  `probe_hardware_device` therefore asks the codec (`avcodec_get_hw_config`)
  before attaching, and video imports decode on the CPU. Do not "restore" NVDEC
  by re-attaching the CUDA device, and do not add `h264_cuvid`-style lookups; the
  licence-clean route is D3D11VA/D3D12VA (measured: `-hwaccel d3d11va` decodes at
  19.8x on the pinned build), which needs a hardware-frame bridge.
- FFmpeg development libraries default to `C:/ffmpeg`; override with `VE_FFMPEG_LIB_DIR`.
- `nvcuda.dll` (the CUDA driver DLL the NVIDIA driver installs) and
  `nvEncodeAPI64.dll` are delay-loaded for optional NVIDIA support. Keep the
  `LIBRARY` name in `build/cuda.def`, the `/DELAYLOAD` name in
  `.cargo/config.toml`, and the name probed in `src/interop/capability.rs`
  identical.
- Native probes under `nvchk/` are outside Cargo and must remain independent of `build.rs`.

## Change Discipline

- Make the smallest correct change.
- Preserve unrelated user changes.
- Use `apply_patch` for manual edits.
- Add focused tests before or with behavior changes.
- Run `cargo fmt --check` and the narrowest relevant tests before broad tests.
- Update the relevant plan and `00-project-status.md` when a milestone changes state.
- Do not commit unless the user asks for a commit.
- If there is no selectable task, report it and stop. Do not commit.

## Indexing

The repository uses codebase-memory through the configured OpenCode MCP server. The graph is indexed as project `C-Users-bmiko-nexir` (the current tool version keys the project by repository path, ignoring the `--name` flag); agents should call MCP tools automatically and the user does not need to run commands.

The executable is installed at:

```text
C:/Users/bmiko/AppData/Local/Programs/codebase-memory-mcp/codebase-memory-mcp.exe
```

Use these PowerShell commands only as a fallback when structural MCP tools are unavailable:

```text
$cbm = "C:/Users/bmiko/AppData/Local/Programs/codebase-memory-mcp/codebase-memory-mcp.exe"
& $cbm cli list_projects
& $cbm cli index_status --project C-Users-bmiko-nexir --diagnostics summary --format json
& $cbm cli search_graph --name-pattern ".*Pattern.*" --label Function
& $cbm cli trace_path --function-name "FunctionName" --direction both --depth 3
& $cbm cli get_architecture
& $cbm cli detect_changes
```

Before structural exploration, check `list_projects` and `index_status`. Re-index after large source/module changes or plan cleanup:

```text
& $cbm cli index_repository --repo-path "C:/Users/bmiko/nexir" --mode full --persistence true
```

Use graph results for symbols, callers, callees, architecture, and impact. Use Glob/Grep/Read for Markdown, literals, configs, Git state, and coverage-gap fallbacks. Before exhaustive or negative claims, check graph coverage and read any reported partial or unusable ranges directly.
