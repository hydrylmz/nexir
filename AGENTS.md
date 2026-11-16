# Nexir Agent Guide

Nexir is a Rust GPU video editor. The workspace contains the `nexir` engine library and the `ui` winit/egui desktop application. The active roadmap is in `docs/plans/00-project-status.md`.

## Start Here

1. Check `git status --short --branch` before touching files.
2. Read the relevant file in `docs/plans/`.
3. Read `ARCHITECTURE.md` before broad source exploration.
4. Use the codebase-memory index for structural queries and call chains when available.
5. Never discard dirty files, reset branches, or remove worktrees unless the user explicitly approves it.

## Commands

```text
cargo build
cargo test
cargo test -p nexir --lib
cargo test -p nexir --lib audio::effects
cargo test -p ui
cargo run -p ui
```

Tests require a working GPU for headless wgpu integration tests. CUDA/NVENC tests may skip when hardware is unavailable. Report skips and environment failures separately from passes.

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

- FFmpeg development libraries default to `C:/ffmpeg`; override with `VE_FFMPEG_LIB_DIR`.
- `cuda.dll` and `nvEncodeAPI64.dll` are delay-loaded for optional NVIDIA support.
- Native probes under `nvchk/` are outside Cargo and must remain independent of `build.rs`.

## Change Discipline

- Make the smallest correct change.
- Preserve unrelated user changes.
- Use `apply_patch` for manual edits.
- Add focused tests before or with behavior changes.
- Run `cargo fmt --check` and the narrowest relevant tests before broad tests.
- Update the relevant plan and `00-project-status.md` when a milestone changes state.
- Do not commit unless the user asks for a commit.

## Indexing

The repository uses codebase-memory. Check project existence and generation before structural exploration. Re-index after large source/module changes or plan cleanup. Use coverage checks before exhaustive or negative claims. Fall back to Glob/Grep for Markdown, literals, configs, and Git state.
