//! Zero-copy NVENC export throughput, measured through the real `ExportEngine`.
//!
//! `src/bin/bench.rs` has an NVENC mode, but it drives [`EncodeInterop`] directly: it never
//! builds an `ExportEngine`, so it cannot see which thread the encoder calls run on — which is
//! exactly what issue #25 changed. This probe runs the path the Export window runs: the dispatch
//! thread renders and queues, the NVENC worker encodes and muxes, [`ProgressReceiver`] reports.
//!
//! # What it measures, and what it does not
//!
//! The timeline is empty on purpose: every frame is the same blank canvas, so the GPU cost per
//! frame is constant and a difference between two builds comes from the encode pipeline rather
//! than from edit complexity. That is a pipeline-overlap measurement. It says nothing about a
//! real edit with decoded sources, where decode and uploads dominate and NVENC is usually not
//! the bottleneck at all.
//!
//! One export per process, and the process is the unit of comparison. An export leaves work
//! behind it — the NVENC session is torn down asynchronously, the driver's clocks take a moment
//! to settle, and the output file is still being scanned when the process exits — so a second
//! export inside the same process measures the first one's tail as much as its own.
//!
//! ```text
//! cargo build --release --example nvenc_export_probe
//! NEXIR_PROBE_FRAMES=600 .\target\release\examples\nvenc_export_probe.exe
//! NEXIR_PROBE_SIZE=3840x2160 .\target\release\examples\nvenc_export_probe.exe
//! ```
//!
//! Prints one line so two builds can be compared with the same input:
//!
//! ```text
//! probe: 300 frames of 1920x1080@30 in 1.81 s -> 165.5 fps
//! ```
//!
//! Requires NVENC; prints `SKIP:` and exits 0 without it, so it stays safe to try anywhere.
//!
//! # Reproducing a before/after comparison
//!
//! Keep `NEXIR_PROBE_FRAMES` fixed across the two builds and run each several times — this
//! machine moves by tens of percent between identical runs (other processes holding the encoder,
//! clocks, AV scanning the output file), so the median of at least five is the number to quote,
//! and the spread belongs next to it. Record the GPU and driver with the result. A difference
//! smaller than the spread is not a result.

use nexir::export::engine::ExportEngine;
use nexir::export::job::{AudioCodec, Container, CpuPreset, ExportJob, VideoCodec, VideoQuality};
use nexir::export::progress::{ExportPhase, ProgressReceiver};
use nexir::interop::capability::InteropCapability;
use nexir::interop::cuda_context::CudaContext;
use nexir::io::frame_cache::FrameCache;
use nexir::io::io_layer::IoLayer;
use nexir::io::slot_pool::FrameSlotPool;
use nexir::render::device::GpuDevice;
use nexir::scheduler::frame_scheduler::FrameScheduler;
use nexir::timeline::rational::Rational;
use nexir::timeline::source::SourceRegistry;
use nexir::timeline::store::TimelineStore;
use nexir::timeline::track::TrackList;
use std::sync::Arc;
use std::time::{Duration, Instant};

const FPS: u32 = 30;
/// 300 frames = 10 s of timeline: long enough that opening the session and the end-of-stream
/// flush are a few percent of the run instead of half of it.
const DEFAULT_FRAMES: u32 = 300;
/// Project timebase is 90 kHz everywhere in Nexir.
const PROJECT_TB: i64 = 90_000;

/// `WxH`, for a run where the encoder is more of the work. 1080p blank frames encode fast
/// enough that the GPU is the bottleneck and both builds are GPU-bound, which is a parity result
/// and nothing more; a bigger frame is how you tell whether the overlap buys anything.
const DEFAULT_SIZE: (u32, u32) = (1920, 1080);

fn main() {
    env_logger::builder().is_test(false).init();

    let frames: u32 = std::env::var("NEXIR_PROBE_FRAMES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(DEFAULT_FRAMES);
    let (width, height) = std::env::var("NEXIR_PROBE_SIZE")
        .ok()
        .and_then(|v| {
            let (w, h) = v.split_once('x')?;
            Some((w.parse().ok()?, h.parse().ok()?))
        })
        .unwrap_or(DEFAULT_SIZE);

    let device = Arc::new(pollster::block_on(GpuDevice::new_headless()).expect("headless device"));
    let capability = InteropCapability::probe(&device);
    if !capability.is_available() {
        println!(
            "SKIP: CUDA interop is unavailable (transport={:?}); the zero-copy path cannot run.",
            capability.transport
        );
        return;
    }
    let cuda_ctx = match CudaContext::new(&capability) {
        Ok(ctx) => Some(Arc::new(ctx)),
        Err(e) => {
            println!("SKIP: the CUDA context failed to open ({e:?})");
            return;
        }
    };

    let shaders =
        Arc::new(nexir::render::shader::registry::ShaderRegistry::compile_all(&device).unwrap());
    let compute = Arc::new(nexir::render::compute::ComputePipelineCache::new());

    let output = std::env::temp_dir().join(format!("nexir_nvenc_probe_{}.mp4", std::process::id()));
    let seconds = run_once(
        &device,
        &capability,
        cuda_ctx.as_ref(),
        &shaders,
        &compute,
        frames,
        width,
        height,
        output.clone(),
    );
    let _ = std::fs::remove_file(&output);
    println!(
        "probe: {frames} frames of {width}x{height}@{FPS} in {:.2} s -> {:.1} fps",
        seconds.as_secs_f64(),
        frames as f64 / seconds.as_secs_f64()
    );
}

#[allow(clippy::too_many_arguments)]
fn run_once(
    device: &Arc<GpuDevice>,
    capability: &InteropCapability,
    cuda_ctx: Option<&Arc<CudaContext>>,
    shaders: &Arc<nexir::render::shader::registry::ShaderRegistry>,
    compute: &Arc<nexir::render::compute::ComputePipelineCache>,
    frames: u32,
    width: u32,
    height: u32,
    output: std::path::PathBuf,
) -> Duration {
    let job = ExportJob {
        output_path: output,
        container: Container::Mp4,
        video_codec: VideoCodec::H264,
        audio_codec: AudioCodec::Aac,
        width,
        height,
        frame_rate: Rational::new(FPS as i64, 1),
        quality: VideoQuality::Crf(23),
        audio_bitrate: 192_000,
        render_threads: 4,
        project_tb: Rational::new(1, PROJECT_TB),
        pts_in: 0,
        pts_out: frames as i64 * PROJECT_TB / FPS as i64,
        cpu_preset: CpuPreset::Medium,
        output_color: nexir::timeline::source::ColorInfo::bt709(),
        hdr10: None,
    };

    // An empty timeline: the scheduler hands the renderer a clip-free frame state and the graph
    // renders the blank canvas. No decoder is involved, which is the point.
    let sources = Arc::new(std::sync::RwLock::new(SourceRegistry::new()));
    let pool = Arc::new(FrameSlotPool::new(device));
    let cache = Arc::new(FrameCache::new(Arc::clone(&pool), 128));
    let (prefetch_tx, prefetch_rx) = std::sync::mpsc::sync_channel(64);
    let io_layer = Arc::new(IoLayer::new(
        Arc::clone(&device.device),
        Arc::clone(&pool),
        Arc::clone(&cache),
        Arc::clone(&sources),
        prefetch_tx,
        Rational::new(1, PROJECT_TB),
        // Export never gets an interop decode registry; the comment in `ui/src/app.rs`'s export
        // wiring explains why.
        Arc::new(nexir::io::interop_decode::InteropDecodeTargets::disabled(
            Arc::clone(device),
        )),
    ));
    let shutdown = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let worker = nexir::io::prefetch::PrefetchWorker::new(
        prefetch_rx,
        Arc::clone(&io_layer),
        Arc::clone(&cache),
        Arc::clone(&shutdown),
    );
    let _prefetch = nexir::io::prefetch::spawn_prefetch_worker(worker);

    let scheduler = Arc::new(FrameScheduler::new(io_layer, width, height));
    let engine = ExportEngine::new(
        Arc::clone(device),
        job,
        scheduler,
        Arc::new(std::sync::RwLock::new(TimelineStore::new())),
        Arc::new(std::sync::RwLock::new(TrackList::new())),
        sources,
        capability.clone(),
        cuda_ctx.map(Arc::clone),
        // The whole reason this probe exists: the zero-copy path.
        false,
    );

    let mut receiver: ProgressReceiver = engine
        .start(Arc::clone(shaders), Arc::clone(compute))
        .expect("the export failed to start");

    let started = Instant::now();
    let mut end = String::from("no terminal update");
    loop {
        let (update, disconnected) = receiver.poll();
        if let Some(update) = update {
            if matches!(
                update.phase,
                ExportPhase::Done | ExportPhase::Failed(_) | ExportPhase::Cancelled(_)
            ) {
                end = format!("{:?}", update.phase);
                break;
            }
        } else if disconnected {
            break;
        }
    }
    let elapsed = started.elapsed();
    assert!(
        end.starts_with("Done"),
        "the export did not finish normally: {end}"
    );
    assert!(
        receiver.wait_for_dispatch(Duration::from_secs(30)),
        "the dispatch thread did not finish"
    );
    elapsed
}
