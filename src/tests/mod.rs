// src/tests/mod.rs
//
// Each file here wraps its tests in a `mod <same name as the file>` block, so
// clippy's `module_inception` fires once per file in this directory (every one of
// them: the inner module is named after its file by convention).  That nesting is
// deliberate: it is what lets a single test be named
// unambiguously on the command line, e.g.
//
//     cargo test -p nexir --lib tests::export_validation::export_validation::nvenc_export_matches_pattern
//
// Renaming the inner modules to satisfy the lint would change every test path
// for no benefit, so it is allowed for this module tree only.
//
// Every file in this directory has to be declared below or it does not compile, and
// `export_integration` was missing from this list for as long as it existed - its
// tests never ran, and the file had rotted to a compile error. If you add a file
// here, add the line, and run `cargo test -p nexir --lib` once without a filter: a
// module that is absent fails nothing.
#![allow(clippy::module_inception)]

use crate::export::job::{ExportJob, VideoCodec};
use crate::timeline::rational::Rational;

// pub mod delta_e_tests;
// pub mod lut_tests;
pub mod abgr10_repack;
pub mod av_sync;
pub mod colour_plumbing;
pub mod export_integration;
pub mod export_validation;
/// P2.3 — the fused colour-correction/LUT/chroma-key pass against the three nodes it
/// replaces. Needs a GPU and nothing else: no CUDA, no NVENC, no files.
pub mod fused_grade;
/// The export's bounded GPU waits — the frame readback and the NVENC hand-off — against
/// a real device. Needs a GPU and nothing else: no CUDA, no NVENC, no files.
pub mod gpu_wait;
pub mod hw_decode_negotiation;
pub mod interop_correctness;
pub mod media_compat;
pub mod nv12_encode;
pub mod playback_smoke;
pub mod project_persistence;
pub mod render_integration;
pub mod shared_buffer;
pub mod yuv_upload;

/// Serialises every test that puts the CUDA primary context current.
///
/// **Not because a second bind fails — that part is fixed.**
/// `CudaContext::with_context` is `cuCtxSetCurrent`, which has no floating
/// requirement and lets one context be current to many threads at once (see that
/// function's doc comment and `examples/g2e_interop_target_probe.rs`). The old
/// `cuCtxPushCurrent` implementation *did* fail that way: push needs the context
/// FLOATING, `AV_CUDA_USE_PRIMARY_CONTEXT` puts FFmpeg's decoder in it, and every
/// push after the first `Decoder::open` returned `CUDA_ERROR_INVALID_CONTEXT`
/// while the unconditional pop stripped a context it had never placed.
///
/// What the lock still guards is the CUDA WORK inside the closures. Every
/// `CudaContext` in this process wraps one `CUcontext` —
/// `CudaContext::new` calls `cuDevicePrimaryCtxRetain` for the device, so two test
/// modules each holding their "own" `Arc<CudaContext>` hold the same one — and one
/// stream, so two tests issuing copies or opening NVENC sessions concurrently
/// interleave on shared state. `cuCtxSynchronize` is context-wide: a test that
/// calls it waits for the other test's work too, and one that destroys a resource
/// does so while another is reading it.
///
/// So the lock lives HERE rather than per-module: `export_validation` had its own
/// `export_lock` and `shared_buffer` would have had another, and two locks guarding
/// one resource is not guarding it.
///
/// Held across the whole body of any test that touches CUDA, not just the CUDA
/// call: a test that maps a buffer, runs a wgpu dispatch and then reads back must
/// not have another test's session open and close in between.
pub fn cuda_lock() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    // A panicking test poisons the mutex; ignore that rather than cascading one
    // failure into "every other CUDA test also failed".
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

/// The ONE CUDA primary context for the whole test binary, retained once and
/// never released.
///
/// **One owner, for the same reason there is one lock**, and this was learned the
/// expensive way. `CudaContext::new` calls `cuDevicePrimaryCtxRetain` and `Drop`
/// calls the matching release, and every `CudaContext` in the process wraps the
/// same `CUcontext`. A second module holding its own `OnceLock<Arc<CudaContext>>`
/// is a second retain/release pair on one resource — and the symptom is not a
/// failure in the module that added it: `tests::export_validation`'s three NVENC
/// tests began reporting *"the export engine selected the FFmpeg backend"*,
/// because `EncodeInterop::open` was refused against a context a second owner had
/// disturbed. All six passed when that module ran alone, which is exactly the
/// shape gotcha 4 describes.
///
/// Never released on purpose: with tests in parallel threads, a context that dies
/// when one test finishes makes an unrelated test fail for reasons that have
/// nothing to do with the code under test.
///
/// Returns `None` when the host has no interop capability, which callers must turn
/// into a printed skip rather than a failure.
pub fn shared_cuda_ctx(
    capability: &crate::interop::capability::InteropCapability,
) -> Option<std::sync::Arc<crate::interop::cuda_context::CudaContext>> {
    static CUDA: std::sync::OnceLock<
        Option<std::sync::Arc<crate::interop::cuda_context::CudaContext>>,
    > = std::sync::OnceLock::new();
    CUDA.get_or_init(|| {
        if !capability.is_available() {
            return None;
        }
        match crate::interop::cuda_context::CudaContext::new(capability) {
            Ok(c) => Some(std::sync::Arc::new(c)),
            Err(e) => {
                eprintln!("[tests] CudaContext::new failed: {e:?}");
                None
            }
        }
    })
    .clone()
}

/// Whether this machine can open an H.264/HEVC encoder, and a printed skip when it
/// cannot.
///
/// H.264 and HEVC are hardware-only on purpose: the pinned LGPL FFmpeg has no
/// `libx264`/`libx265`, and [`VideoCodec::requires_hardware_encoder`] declines the
/// `libopenh264` it does have. On a host with no vendor encoder - a GPU-less CI image,
/// or a developer machine with the NVIDIA driver uninstalled - those exports therefore
/// fail with `EncodeError::HardwareEncoderRequired` before a single frame is rendered,
/// and a test that asserts on the exported file cannot pass here for any reason having to
/// do with this crate. Skipping is the honest outcome; skipping *silently* would turn
/// "nothing was encoded" into a green tick, so every skip names the caller, the test, the
/// codec and what was not exercised, and `.github/workflows/ci.yml` collects those lines
/// into a list it prints. `NEXIR_REQUIRE_NVENC=1` turns the skip into a failure, for a run
/// that intends to prove the encoder path.
///
/// **The answer comes from [`VideoEncoder::open`] on a probe job - the call the export
/// itself makes** - because every cheaper question lies.
/// `avcodec_find_encoder_by_name("h264_nvenc")` answers on a driver-less host too: the
/// encoder is registered by the build, and it is `avcodec_open2` that cannot load
/// `nvEncodeAPI64.dll`. A name lookup would report "available" on exactly the machines
/// where the export then fails. Whether a codec is registered and whether it opens are
/// different questions, and only the second one decides the test.
///
/// Cached per codec because the probe opens a real encoder session and about twenty tests
/// ask. `VideoEncoder`'s `Drop` frees the codec context, so the session does not outlive
/// the call; `the_encoder_probe_leaves_the_encoder_usable` is the control that keeps that
/// claim from rotting, since a probe that leaked a session would quietly fail the next
/// export instead of this test.
///
/// **Callers hold `tests::cuda_lock()`** (`export_validation`'s `export_lock()` is that
/// same lock). This is not a stylistic rule: NVENC's concurrent-session cap is
/// process-wide, so an open refused because another test holds a session is
/// indistinguishable from a host that has no encoder at all - and the second is the
/// question being asked. Measured on this machine: in five full-suite runs with this probe
/// in place, two tests that open encoders outside the lock failed `avcodec_open2` under
/// parallel load (`encoder_context_carries_requested_color_description` once,
/// `node_decodes_the_pattern_using_the_signalled_matrix` once, with
/// `OpenEncodeSessionEx failed: invalid version (15)` and `No capable devices found` from
/// `hevc_nvenc` in the same logs); three further runs of that set and six consecutive runs
/// after every encoder open took the lock reported no such failure. Both tests hold the
/// lock now, along with every other encoder open in the suite, and this probe runs under it
/// too.
pub fn hardware_encoder_or_skip(caller: &str, codec: VideoCodec, test: &str) -> bool {
    use std::sync::OnceLock;

    static H264: OnceLock<bool> = OnceLock::new();
    static H265: OnceLock<bool> = OnceLock::new();

    let cache = match codec {
        VideoCodec::H264 => &H264,
        VideoCodec::H265 => &H265,
        _ => return true,
    };
    if *cache.get_or_init(|| open_encoder_probe(codec)) {
        return true;
    }

    let require = std::env::var("NEXIR_REQUIRE_NVENC")
        .map(|v| v != "0" && !v.is_empty())
        .unwrap_or(false);
    assert!(
        !require,
        "NEXIR_REQUIRE_NVENC is set but no {codec:?} encoder opened on this machine"
    );
    eprintln!(
        "[{caller}] SKIP {test}: {codec:?} requires a hardware encoder (NVENC, AMF or QSV) \
         and none opened here. Nothing was encoded, so the encoder, the muxer and the \
         pixels were not exercised."
    );
    false
}

/// The probe behind [`hardware_encoder_or_skip`]: one `VideoEncoder::open`, no frames, no
/// file. The job is a real preset rather than a struct literal so the probe cannot drift
/// from an export by carrying a field combination no preset produces.
fn open_encoder_probe(codec: VideoCodec) -> bool {
    let mut job = ExportJob::preset_web_h264(
        // Never written: `open` prepares an encoder context, it is the muxer that touches
        // the path. It has to be a plausible path because that is what a job carries.
        std::env::temp_dir().join("nexir-encoder-probe.mp4"),
        0,
        // One second of a 90 kHz timeline at 30 fps. The encoder is opened and dropped
        // without a frame, so only the geometry and the depth decide anything.
        90_000,
        640,
        360,
        Rational { num: 30, den: 1 },
        Rational {
            num: 90_000,
            den: 1,
        },
    );
    job.video_codec = codec;
    match crate::export::video_encoder::VideoEncoder::open(&job) {
        Ok(_encoder) => true,
        Err(e) => {
            eprintln!("[tests] {codec:?} encoder probe: {e}");
            false
        }
    }
}
