#![allow(
    clippy::large_enum_variant,
    clippy::missing_transmute_annotations,
    clippy::should_implement_trait,
    clippy::too_many_arguments,
    clippy::type_complexity
)]

pub mod audio;
pub mod autosave;
/// Locally generated real-media fixtures, shared by `src/bin/bench.rs` and
/// `src/tests/media_compat.rs`. Not `#[cfg(test)]`: a `[[bin]]` target cannot see
/// a test-only module, and the alternative was a second copy of the ffmpeg
/// locator and its skip contract.
pub mod bench_media;
pub mod colour;
pub mod engine;
pub mod export;
pub mod interop;
pub mod io;
pub mod profiling;
pub mod project;
pub mod project_file;
pub mod render;
pub mod scheduler;
pub mod sync;
pub mod timeline;

#[cfg(test)]
mod tests;
