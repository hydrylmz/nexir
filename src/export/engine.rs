use crate::audio::effects::{AudioEffectChain, AudioEffectChainConfig, ProcessSpec};
use crate::audio::ffi::avresample::{swr_free, SwrContext};
use crate::export::audio_encoder::AudioMuxEncoder;
use crate::export::detached::{DetachedRegistry, WorkerLease};
use crate::export::job::ExportJob;
use crate::export::muxer::Muxer;
use crate::export::partitioner::SegmentPartitioner;
use crate::export::progress::{
    progress_channel, ExportControl, ExportDispatch, ExportPhase, ProgressReceiver, ProgressSender,
};
use crate::export::queue::{slot_gate, EncoderQueue, QueueItem, SlotReleaser};
use crate::export::renderer::{ExportRenderer, RenderError};
use crate::export::video_encoder::{VideoEncoder, VideoEncoderBackend};
use crate::interop::capability::InteropCapability;
use crate::interop::cuda_context::CudaContext;
use crate::interop::encode_interop::EncodeInterop;
use crate::io::ffi::avutil::AVRational;
use crate::io::ffi::avutil::{av_frame_free, AVFrame};
use crate::render::compute::ComputePipelineCache;
use crate::render::device::{is_device_lost_text, GpuDevice};
use crate::render::shader::registry::ShaderRegistry;
use crate::scheduler::frame_scheduler::FrameScheduler;
use crate::timeline::source::SourceRegistry;
use crate::timeline::store::TimelineStore;
use crate::timeline::track::TrackList;
use std::path::{Path, PathBuf};
use std::sync::mpsc;
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// How long a cancelled export waits for its workers to wind down before detaching them.
///
/// A chosen policy value, not a measured one: ten seconds is far longer than any encoder
/// needs to finish its last frame and flush, and short enough that a wedged driver does not
/// leave the Export window saying "Cancelling..." for the rest of the session.
///
/// It applies only after a cancel - including a cancel that arrives while the export is
/// already winding down, which starts the grace from that moment. A normal export keeps its
/// unbounded waits, so a slow finalisation is never cut off. See [`stop_workers`].
const CANCELLED_WORKER_GRACE: Duration = Duration::from_secs(10);

/// How long one step of the export's teardown is while nobody has cancelled.
///
/// The teardown's waits stay unbounded for an export that ran to the end - a slow
/// finalisation is not a hung one - but they are taken in slices this long, with the cancel
/// flag read between them. That is what makes the difference between "unbounded" and
/// "unreachable": a user who cancels while the last frames are still being flushed gets the
/// same ending as one who cancels during the render, and the grace runs from the press.
///
/// Twenty milliseconds is two frames of nothing next to the ten-second grace it precedes,
/// and small enough that a Cancel during the drain feels like a Cancel anywhere else. It
/// costs one wakeup per slice on a thread that is waiting anyway.
const TEARDOWN_POLL: Duration = Duration::from_millis(20);

/// How often a teardown that is waiting without a cancel says it is still waiting.
///
/// The honest alternative to putting a cap on the unbounded wait, which is what the entry
/// above refuses to do, is leaving evidence: with a heartbeat in the session log, "slow
/// finalisation" and "hung worker" can be told apart after the fact instead of being argued
/// about. One line per worker per interval, and only while nothing was cancelled.
const TEARDOWN_HEARTBEAT: Duration = Duration::from_secs(30);

/// Which encoder worker the dispatch coordinator is stopping.
#[derive(Clone, Copy, Debug)]
enum WorkerRole {
    Video,
    Audio,
}

impl WorkerRole {
    /// The name in the user-facing messages: what a user has to recognise as stuck.
    fn label(self) -> &'static str {
        match self {
            WorkerRole::Video => "video encoder",
            WorkerRole::Audio => "audio encoder",
        }
    }

    /// The thread name, unchanged from before the coordinator learned to stop waiting,
    /// because it is what the existing log lines are keyed on.
    fn thread_name(self) -> &'static str {
        match self {
            WorkerRole::Video => "ve-encoder",
            WorkerRole::Audio => "ve-audio-enc",
        }
    }
}

/// What asking a worker to stop came back with.
#[derive(Debug)]
enum WorkerOutcome {
    /// The worker returned without an error, so its stack frame is gone and everything it
    /// owned with it.
    Clean,
    /// The worker's own report, or its panic message.
    Failed(String),
    /// The worker was still inside its closure when the grace ran out, so its `JoinHandle`
    /// was dropped, which detaches the thread, and its lease was registered to refuse a new
    /// export until it exits.
    ///
    /// It is never killed, and nothing it owns is touched from here. std cannot stop a thread
    /// that is inside a driver call, and the alternative - freeing an encoder session or a
    /// container that the worker may still be writing to - is a crash rather than a failed
    /// export. See [`crate::export::detached`].
    Detached,
}

/// One stopped worker: which one it was, and what came back from it.
struct StoppedWorker {
    role: WorkerRole,
    outcome: WorkerOutcome,
}

/// An encoder worker, plus the two things the coordinator needs to wait for it without
/// blocking forever.
///
/// `done` is the worker's own completion signal: the closure sends on it as its last act, so
/// a bounded wait can use `recv_timeout` instead of polling, and a panic drops the sender
/// instead, which reads as "no more signals coming" and still leaves the panic payload for
/// `join`.
///
/// `lease` is the proof of life the rest of the process checks before starting another
/// export. The worker's closure owns one strong clone for exactly as long as it runs, so the
/// count says whether that frame is still on the stack; see [`crate::export::detached`].
struct Worker {
    role: WorkerRole,
    handle: JoinHandle<Result<(), String>>,
    done: mpsc::Receiver<()>,
    lease: Arc<WorkerLease>,
}

impl Worker {
    fn spawn(
        role: WorkerRole,
        staging: &Path,
        work: impl FnOnce() -> Result<(), String> + Send + 'static,
    ) -> std::io::Result<Self> {
        let lease = WorkerLease::new(role.label(), staging);
        let lease_for_worker = Arc::clone(&lease);
        let (done_tx, done_rx) = mpsc::channel();
        let handle = std::thread::Builder::new()
            .name(role.thread_name().into())
            .spawn(move || {
                let _lease = lease_for_worker;
                let result = work();
                // Deliberately the last statement: a worker that has said it is done is one
                // non-blocking `join` away, and a worker that panicked never gets here, which
                // `stop` reads as a closed channel rather than a timeout.
                let _ = done_tx.send(());
                result
            })?;
        Ok(Self {
            role,
            handle,
            done: done_rx,
            lease,
        })
    }

    /// Wait for this worker, detaching it if `deadline` passes first.
    ///
    /// `deadline` is the teardown's one shared deadline, and it is `None` while nobody has
    /// cancelled: the wait is then unbounded, as it has always been - an export that ran to
    /// the end has a worker that is reading, and a slow finalisation is not a hung one. It is
    /// not blind, though. The wait is taken in [`TEARDOWN_POLL`] slices with `control` read
    /// between them, so a cancel that arrives after the teardown had already started sets the
    /// deadline *then*, and the grace runs from the press rather than from an entry that
    /// happened to be tens of seconds earlier. Before this the cancel flag was read once, at
    /// the start of `stop_workers`, and a user who cancelled during the end-of-stream drain -
    /// exactly where a wedged encoder sits - got a progress bar that never ended.
    fn stop(
        self,
        deadline: &mut Option<Instant>,
        control: &ExportControl,
        grace: Duration,
        detached: &DetachedRegistry,
    ) -> WorkerOutcome {
        let Worker {
            role,
            handle,
            done,
            lease,
        } = self;
        let waiting = Instant::now();
        let mut next_heartbeat = TEARDOWN_HEARTBEAT;
        loop {
            let step = match *deadline {
                // The grace is running: spend what is left of it here. With `step` equal to
                // the remainder, a timeout below *is* the expiry check, and a signal that
                // arrives while the grace runs is still taken.
                Some(at) => at.saturating_duration_since(Instant::now()),
                None => TEARDOWN_POLL,
            };
            match done.recv_timeout(step) {
                // Returned, or panicked and dropped the sender. Either way that thread is on
                // its way out, so `join` below cannot park this one.
                Ok(()) | Err(mpsc::RecvTimeoutError::Disconnected) => break,
                Err(mpsc::RecvTimeoutError::Timeout) => {}
            }
            if deadline.is_some_and(|at| Instant::now() >= at) {
                log::error!(
                    "[export] {} did not stop within the grace period; detaching it and \
                     leaving everything it owns alone",
                    role.label()
                );
                // Registered while this thread still holds its own strong clone, which is
                // dropped on the way out of `stop`: the entry therefore dies exactly when
                // the worker's closure returns, and never keeps the worker alive itself.
                detached.register(&lease);
                // Dropping a `JoinHandle` is std's detach: no signal, no kill, no join.
                drop(handle);
                return WorkerOutcome::Detached;
            }
            if deadline.is_none() {
                if control.is_cancelled() {
                    *deadline = Some(Instant::now() + grace);
                    log::info!(
                        "[export] cancelled while the {} is still winding down: waiting up to \
                         {grace:?} for it, and for anything after it, before detaching",
                        role.label()
                    );
                } else if waiting.elapsed() >= next_heartbeat {
                    next_heartbeat += TEARDOWN_HEARTBEAT;
                    log::info!(
                        "[export] still waiting for the {} after {}s; nothing has been \
                         cancelled, so it is not being cut off",
                        role.label(),
                        waiting.elapsed().as_secs()
                    );
                }
            }
        }
        match handle.join() {
            Ok(Ok(())) => WorkerOutcome::Clean,
            Ok(Err(error)) => WorkerOutcome::Failed(error),
            Err(payload) => WorkerOutcome::Failed(format!(
                "{} worker panicked: {}",
                role.label(),
                ExportEngine::panic_message(payload)
            )),
        }
    }
}

/// Tell the queue to stop, then stop every worker.
///
/// The waits are unbounded while the export has not been cancelled - an export that ran to
/// the end has a worker that is reading, and a slow finalisation is not a hung one - but they
/// are reachable by Cancel at every point: each step is short, the flag is read between the
/// steps, and once it is set, `grace` from that moment bounds the rest. Before this the flag
/// was sampled once, before the first wait; a cancel that arrived after that was ignored, and
/// since the last act of an export is where a wedged encoder shows up (the end-of-stream
/// flush is a driver call), that was a real hole rather than a theoretical one.
///
/// The deadline is shared rather than one per step, so the stop signal plus the joins cannot
/// add up to more than one grace: a deadline that has already passed detaches at once.
///
/// A worker that was never started - the NVENC path has no video worker - is simply absent
/// from `workers`, which is in stop order.
fn stop_workers(
    queue: &EncoderQueue,
    workers: Vec<Worker>,
    control: &ExportControl,
    grace: Duration,
    detached: &DetachedRegistry,
) -> Vec<StoppedWorker> {
    let mut deadline = control.is_cancelled().then(|| Instant::now() + grace);

    // The stop signal first: a worker that is reading needs `AllDone` to flush. The queue
    // may never take it - a full queue whose worker is inside a driver call never frees a
    // slot - so it is offered one slice at a time with the flag read in between, rather
    // than parked in a blocking send until something nobody can see happens.
    loop {
        if queue.is_closed() {
            // The worker is gone. The joins below carry its reason; a signal here would only
            // be refused, and refusing it in a loop would be a spin.
            break;
        }
        match deadline {
            Some(at) => {
                if !queue.finish_by(at) {
                    log::warn!(
                        "[export] the encoder queue did not take the stop signal before the \
                         grace ran out"
                    );
                }
                break;
            }
            None => {
                if queue.finish_by(Instant::now() + TEARDOWN_POLL) {
                    break;
                }
                if control.is_cancelled() {
                    deadline = Some(Instant::now() + grace);
                    log::info!(
                        "[export] cancelled while the encoder queue was still full: waiting \
                         up to {grace:?} for it to take the stop signal"
                    );
                }
            }
        }
    }

    workers
        .into_iter()
        .map(|worker| {
            let role = worker.role;
            StoppedWorker {
                role,
                outcome: worker.stop(&mut deadline, control, grace, detached),
            }
        })
        .collect()
}

/// What it costs the user when a worker never stopped: an ending they can act on, and no file.
///
/// The partial is deliberately described as unusable. Without a worker that came back, nothing
/// could write the container's trailer, and closing it from here would mean finalising a
/// `AVFormatContext` the detached worker may still be writing to.
///
/// Where the partial is comes from [`staged_note`], which `terminal_phase` appends to every
/// failure that left one behind.
fn detached_worker_message(role: WorkerRole, grace: Duration) -> String {
    format!(
        "The export was cancelled, but the {} did not respond within {}s, so Nexir stopped \
         waiting for it and left it running. Nothing was written to the path you asked for, and \
         the unfinished file left behind cannot be played, because Nexir could not close it while \
         that worker might still be writing to it. Nexir refuses a new export until that worker \
         exits; if it does not come back on its own, restart Nexir (close the app and open it \
         again).",
        role.label(),
        grace.as_secs()
    )
}

struct AudioDecodeResources {
    frame: *mut AVFrame,
    swr: *mut SwrContext,
}

impl AudioDecodeResources {
    fn new(frame: *mut AVFrame, swr: *mut SwrContext) -> Self {
        Self { frame, swr }
    }
}

impl Drop for AudioDecodeResources {
    fn drop(&mut self) {
        unsafe {
            if !self.frame.is_null() {
                av_frame_free(&mut self.frame);
            }
            if !self.swr.is_null() {
                swr_free(&mut self.swr);
            }
        }
    }
}

pub struct ExportEngine {
    device: Arc<GpuDevice>,
    job: Arc<ExportJob>,
    scheduler: Arc<FrameScheduler>,
    timeline: Arc<std::sync::RwLock<TimelineStore>>,
    tracks: Arc<std::sync::RwLock<TrackList>>,
    sources: Arc<std::sync::RwLock<SourceRegistry>>,
    capability: InteropCapability,
    cuda_ctx: Option<Arc<CudaContext>>,
    force_cpu: bool,
    master_audio_effects: AudioEffectChainConfig,
}

impl ExportEngine {
    pub fn new(
        device: Arc<GpuDevice>,
        job: ExportJob,
        scheduler: Arc<FrameScheduler>,
        timeline: Arc<std::sync::RwLock<TimelineStore>>,
        tracks: Arc<std::sync::RwLock<TrackList>>,
        sources: Arc<std::sync::RwLock<SourceRegistry>>,
        capability: InteropCapability,
        cuda_ctx: Option<Arc<CudaContext>>,
        force_cpu: bool,
    ) -> Self {
        Self {
            device,
            job: Arc::new(job),
            scheduler,
            timeline,
            tracks,
            sources,
            capability,
            cuda_ctx,
            force_cpu,
            master_audio_effects: AudioEffectChainConfig::legacy_default_master(),
        }
    }

    /// Use the project's prepared master chain for export. The default
    /// constructor intentionally retains the legacy limiter for API and file
    /// compatibility with callers that do not own a project configuration.
    pub fn with_master_audio_effects(
        mut self,
        master_audio_effects: AudioEffectChainConfig,
    ) -> Self {
        self.master_audio_effects = master_audio_effects;
        self
    }

    pub fn start(
        self,
        shaders: Arc<ShaderRegistry>,
        compute_cache: Arc<ComputePipelineCache>,
    ) -> Result<ProgressReceiver, ExportError> {
        // A worker detached from an earlier cancelled export is still running: it may hold
        // an encoder session (NVENC/AMF/QSV) and the abandoned `<stem>.incomplete<ext>`
        // container open, so a second export could collide with both. Refuse until it has
        // exited. See `crate::export::detached`.
        if let Some(reason) = DetachedRegistry::global().reason() {
            return Err(ExportError::WorkerDetached(reason));
        }
        self.job.validate().map_err(ExportError::JobInvalid)?;

        let (prog_tx, mut prog_rx) = progress_channel(self.job.total_frames());

        // Select the encoder backend: zero-copy NVENC, or libavcodec resolving
        // h264_nvenc/hevc_nvenc/AMF/QSV. H.264 and HEVC have no software
        // fallback (see `VideoCodec::requires_hardware_encoder`), so an
        // unavailable GPU encoder fails here, before any frame is rendered.
        // force_cpu overrides auto-detection.
        let video_enc = if self.force_cpu {
            log::info!("[export] backend: FfmpegEncoder (forced by user)");
            VideoEncoderBackend::FfmpegEncoder(
                VideoEncoder::open(&self.job).map_err(ExportError::EncoderOpen)?,
            )
        } else {
            let backend = VideoEncoderBackend::select(
                &self.job,
                &self.capability,
                self.cuda_ctx.as_ref(),
                &self.device,
            )
            .map_err(ExportError::EncoderOpen)?;
            match &backend {
                VideoEncoderBackend::CudaNvenc { .. } => {
                    log::info!("[export] backend: CudaNvenc (NVENC)")
                }
                VideoEncoderBackend::FfmpegEncoder(_) => log::info!(
                    "[export] backend: FfmpegEncoder (libavcodec; resolves \
                     h264_nvenc/hevc_nvenc first, so this is still a GPU encode \
                     when one opens — see the reason logged by select())"
                ),
            }
            backend
        };
        let audio_enc = AudioMuxEncoder::open(&self.job).map_err(ExportError::EncoderOpen)?;

        let enc_video_tb = AVRational {
            num: self.job.frame_rate.den as i32,
            den: self.job.frame_rate.num as i32,
        };
        let enc_audio_tb = AVRational { num: 1, den: 48000 };

        // The container is created at `<stem>.incomplete<ext>` and renamed onto
        // `job.output_path` only by the dispatch thread, after the trailer is
        // written. A process that dies during an export - killed, crashed, or
        // exiting through a device loss - therefore never leaves a new file at the
        // path the user asked for, and never touches one that is already there.
        // See `incomplete_path`.
        let staging_path = incomplete_path(&self.job.output_path);

        let muxer = Arc::new(
            Muxer::open(
                &self.job,
                &staging_path,
                &video_enc,
                &audio_enc,
                enc_video_tb,
                enc_audio_tb,
            )
            .map_err(ExportError::MuxerOpen)?,
        );

        let is_gpu = matches!(video_enc, VideoEncoderBackend::CudaNvenc { .. });
        let mut video_enc_opt = Some(video_enc);

        // The worker's half of the slot hand-off, taken out here and moved into the worker
        // below. `None` on the CPU path, which does not need it.
        let mut slot_releaser: Option<SlotReleaser> = None;

        // The zero-copy path's NVENC session goes to a worker thread of its own (issue #25),
        // so the two threads that touch a pipeline slot each hold only their half of it:
        //
        //   worker:  `EncodeInterop` — the session, the registered NV12 buffers, the
        //            bitstream buffers, the completion events. Every driver call.
        //   renderer: `Nv12SlotViews` — a cloned `wgpu::Buffer` per slot plus the pitch, and
        //            a `SlotGate` that says when the worker has let a slot go.
        //
        // The split works because a cloned `wgpu::Buffer` keeps the shared D3D12 allocation
        // alive, so whichever thread outlives the other cannot free memory the survivor is
        // still using. That is what lets a worker a cancelled export had to detach keep its
        // encoder buffers, instead of having them freed underneath it. See
        // `crate::export::detached` and `crate::export::queue::slot_gate`.
        let backend = if is_gpu {
            // RGB → NV12 in our own shader.  Built from the JOB's output colour
            // description, which is the whole point: NVENC receives YUV that
            // already carries this matrix and performs no conversion of its own,
            // so `Muxer::open`'s tags are authoritative by construction rather
            // than a claim about what the driver happened to do.
            let nv12 = crate::interop::nv12_encode::Nv12EncodeNode::new(
                &self.device,
                self.job.output_color,
                self.job.width,
                self.job.height,
            );
            let session = match video_enc_opt.as_ref() {
                Some(VideoEncoderBackend::CudaNvenc { enc, .. }) => enc,
                _ => unreachable!("is_gpu is only true for the CudaNvenc backend"),
            };
            let slots = session.slot_views();
            let (releaser, gate) = slot_gate(slots.count());
            slot_releaser = Some(releaser);
            crate::export::renderer::ExportBackend::GpuNvenc { slots, gate, nv12 }
        } else {
            let readback = crate::export::readback::FrameReadback::new(
                &self.device,
                self.job.width,
                self.job.height,
            )
            .map_err(|e| {
                ExportError::EncoderOpen(crate::export::video_encoder::EncodeError::Interop(e))
            })?;
            crate::export::renderer::ExportBackend::Cpu { readback }
        };

        let queue = Arc::new(EncoderQueue::new());
        let timeline_clone = Arc::clone(&self.timeline);
        let tracks_clone = Arc::clone(&self.tracks);
        let sources_clone = Arc::clone(&self.sources);
        let segments = SegmentPartitioner::partition(&self.job);

        let job_clone = Arc::clone(&self.job);
        let queue_clone = Arc::clone(&queue);
        let device_clone = Arc::clone(&self.device);
        let scheduler_clone = Arc::clone(&self.scheduler);
        let shaders_clone = Arc::clone(&shaders);
        let compute_cache_clone = Arc::clone(&compute_cache);

        // Spawn the video encoder worker. Both paths get one, and the difference is only what
        // it owns: the CPU worker takes bytes out of the queue and encodes them, the zero-copy
        // worker takes slot numbers and drives `EncodeInterop`. In both cases the coordinator
        // stops this worker before finalising the shared muxer, and detaches it if a cancelled
        // export's grace runs out first. See `Worker` and `stop_workers`.
        let mut param_enc_for_dispatch: Option<VideoEncoder> = None;
        let muxer_for_video = Arc::clone(&muxer);
        let prog_tx_video = prog_tx.clone();
        let video_worker = if is_gpu {
            let (enc, param_enc) = match video_enc_opt.take() {
                Some(VideoEncoderBackend::CudaNvenc { enc, param_enc }) => (enc, param_enc),
                _ => unreachable!("is_gpu is only true for the CudaNvenc backend"),
            };
            // `param_enc` is a second, parameter-only libavcodec context whose sole job was to
            // give `Muxer::open` an `AVCodecContext` to copy stream parameters from. It is not
            // driver state the encoder needs, so it does not travel with the session: binding
            // it in the dispatch closure instead keeps the point it is freed exactly where it
            // always was, at the end of the export, rather than whenever the worker happens to
            // return — including after a detach, where that would be an unrelated thread's
            // business.
            param_enc_for_dispatch = Some(param_enc);
            let releaser = slot_releaser
                .take()
                .expect("the GPU path builds a slot releaser with its backend");
            let queue_for_nvenc = Arc::clone(&queue);
            Some(
                Worker::spawn(WorkerRole::Video, &staging_path, move || {
                    Self::nvenc_encoder_thread(
                        queue_for_nvenc,
                        enc,
                        muxer_for_video,
                        prog_tx_video,
                        releaser,
                    )
                })
                .map_err(ExportError::ThreadSpawn)?,
            )
        } else {
            let video_enc = video_enc_opt.take().unwrap();
            Some(
                Worker::spawn(WorkerRole::Video, &staging_path, move || {
                    Self::encoder_thread(queue_clone, video_enc, muxer_for_video, prog_tx_video)
                })
                .map_err(ExportError::ThreadSpawn)?,
            )
        };

        // Spawn audio encode thread — decodes audio from source clips and muxes it.
        let job_clone2 = Arc::clone(&self.job);
        let muxer_for_audio = Arc::clone(&muxer);
        let timeline_audio = Arc::clone(&self.timeline);
        let tracks_audio = Arc::clone(&self.tracks);
        let sources_audio = Arc::clone(&self.sources);
        let prog_tx_audio = prog_tx.clone();
        let master_audio_effects = self.master_audio_effects.clone();
        let audio_worker = Worker::spawn(WorkerRole::Audio, &staging_path, move || {
            Self::audio_thread(
                job_clone2,
                timeline_audio,
                tracks_audio,
                sources_audio,
                audio_enc,
                muxer_for_audio,
                prog_tx_audio,
                master_audio_effects,
            )
        })
        .map_err(ExportError::ThreadSpawn)?;

        // Spawn render/dispatch thread. This coordinator owns completion: every
        // producer is stopped and joined before the muxer is finalized once.
        let muxer_for_dispatch = Arc::clone(&muxer);
        let prog_tx_dispatch = prog_tx.clone();
        let total_frames_count = self.job.total_frames();
        // Needed on the dispatch thread to commit or abandon the staged file, and to
        // ask the shared device whether it is still alive.
        let output_path = self.job.output_path.clone();
        let device_for_check = Arc::clone(&self.device);
        let dispatch = std::thread::Builder::new()
            .name("ve-export-dispatch".into())
            .spawn(move || {
                log::info!(
                    "[export] dispatch thread started, {} segment(s)",
                    segments.len()
                );

                // Keeps the parameter-only libavcodec context alive for exactly as long as it
                // lived before the NVENC session moved to a worker of its own: to the end of
                // this thread. Bound, never read — `Muxer::open` copied what it needed.
                let _param_enc = param_enc_for_dispatch;

                /// Why the render stopped, carrying the one fact the coordinator still
                /// needs after it has joined the encoder worker.
                enum RenderStop {
                    /// The render failed on its own account, so its message is the
                    /// export's error, as it has always been.
                    Failed(String),
                    /// The render stopped because the encoder worker was already gone.
                    /// That says nothing about *why* the worker left, and the coordinator
                    /// reaches the reason by joining it, so this is the one message that
                    /// may be replaced below.
                    WorkerGone(String),
                }

                let render_result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(
                    || -> Result<ExportRenderer, RenderStop> {
                        let mut renderer = ExportRenderer::new(
                            Arc::clone(&device_clone),
                            Arc::clone(&scheduler_clone),
                            Arc::clone(&job_clone),
                            Arc::clone(&timeline_clone),
                            Arc::clone(&tracks_clone),
                            Arc::clone(&sources_clone),
                            shaders_clone,
                            compute_cache_clone,
                            backend,
                        );

                        for (i, seg) in segments.iter().enumerate() {
                            if prog_tx.control().is_cancelled() {
                                log::info!(
                                    "[export] dispatch detected cancellation before segment {i}"
                                );
                                break;
                            }
                            log::info!("[export] starting segment {i}/{}", segments.len());
                            renderer
                                .render_segment(seg, &queue, &prog_tx)
                                .map_err(|e| {
                                    let message = format!("render_segment {i} failed: {e:?}");
                                    match e {
                                        RenderError::EncoderGone(_) => {
                                            RenderStop::WorkerGone(message)
                                        }
                                        _ => RenderStop::Failed(message),
                                    }
                                })?;
                            log::info!("[export] segment {i} complete");
                            if prog_tx.control().is_cancelled() {
                                break;
                            }
                        }
                        Ok(renderer)
                    },
                ));

                let mut first_error = None;
                // Set when the render stopped only because the encoder worker had gone. See
                // the `StoppedWorker` loop below, which prefers the worker's own reason over
                // this message.
                let mut render_stopped_at_dead_worker = false;
                if video_worker.is_none() {
                    // Unreachable through `start`, which spawns a video worker for both
                    // backends. Kept because a missing worker would otherwise read as an
                    // export that finished with no video in it.
                    first_error.get_or_insert_with(|| "missing video worker".to_string());
                }
                let renderer = match render_result {
                    Ok(Ok(renderer)) => Some(renderer),
                    Ok(Err(RenderStop::Failed(error))) => {
                        first_error = Some(error);
                        None
                    }
                    Ok(Err(RenderStop::WorkerGone(error))) => {
                        render_stopped_at_dead_worker = true;
                        first_error = Some(error);
                        None
                    }
                    Err(payload) => {
                        first_error = Some(format!(
                            "dispatch thread panicked: {}",
                            Self::panic_message(payload)
                        ));
                        None
                    }
                };

                // There is no NVENC end-of-stream flush here any more, and that is the point of
                // issue #25. It used to run on this thread, which is the thread that also
                // renders, muxes and reports the export: one `nvEncEncodePicture` or
                // `WaitForSingleObject` that never returned parked the whole export with no
                // cancel and no ending. The flush now happens in `nvenc_encoder_thread`, as the
                // answer to `QueueItem::AllDone`, so it is covered by the stop signal, the
                // grace below, and the detach rules like every other worker's last act.
                //
                // The encoder must always be told to stop, including after render errors,
                // cancellation, and panics, and a worker that already failed may be gone.
                //
                // A cancelled export must not wait for that stop forever: the thread whose
                // queue slot it needs may be the one that is never going to read again, which is
                // what left the Export window saying "Cancelling..." with no ending at all.
                // `stop_workers` bounds the whole teardown by one deadline shared by the stop
                // signal and both joins, running from whenever the cancel is seen, and reports
                // which workers it had to leave behind.
                let stopped = stop_workers(
                    &queue,
                    video_worker.into_iter().chain([audio_worker]).collect(),
                    prog_tx.control(),
                    CANCELLED_WORKER_GRACE,
                    DetachedRegistry::global(),
                );

                // The workers that were still inside their closures, in stop order. Empty for
                // every export that has not lost a worker, which is the condition the shared
                // muxer is guarded by below.
                let mut detached_workers: Vec<WorkerRole> = Vec::new();
                for StoppedWorker { role, outcome } in stopped {
                    match outcome {
                        WorkerOutcome::Clean => {}
                        WorkerOutcome::Failed(error) => {
                            if matches!(role, WorkerRole::Video) && render_stopped_at_dead_worker {
                                // The render could only say the worker had gone; this is the
                                // reason the worker gave for going, and it is the one worth
                                // reporting. It replaces rather than joins the list because
                                // `first_error` is exactly that render message here, and the two
                                // describe one failure seen from either end of the queue.
                                first_error = Some(error);
                            } else {
                                first_error.get_or_insert(error);
                            }
                        }
                        WorkerOutcome::Detached => {
                            // This thread's report is the only ending that will ever come: the
                            // worker keeps its own progress sender alive for as long as it runs,
                            // so the channel never reads as abandoned either. Setting an error is
                            // also what makes `terminal_phase` below report a failure rather than
                            // a plain cancel - it checks `error` before `cancelled`.
                            first_error.get_or_insert_with(|| {
                                detached_worker_message(role, CANCELLED_WORKER_GRACE)
                            });
                            detached_workers.push(role);
                        }
                    }
                }

                if let Err(reason) = close_container(&detached_workers, || {
                    finalise_container(&muxer_for_dispatch)
                }) {
                    first_error.get_or_insert(reason);
                }

                // A loss recorded on the shared `GpuDevice` is invisible to this
                // thread: the uncaptured-error handler notes it and returns, and a
                // later submission then panics inside `catch_unwind` above. But a
                // submit that died on a dead device can leave every frame already
                // encoded, so reaching here with no error is not proof the file is
                // trustworthy. Ask before reporting success.
                let device_loss = device_for_check.is_lost().then(|| {
                    device_for_check
                        .loss_reason()
                        .unwrap_or_else(|| "no reason was recorded".to_string())
                });

                let frames_done = renderer.as_ref().map_or(0, |r| r.frames_done);
                let (frames, phase) = terminal_phase(
                    first_error,
                    prog_tx_dispatch.control().is_cancelled(),
                    device_loss,
                    frames_done,
                    total_frames_count,
                    &staging_path,
                    &output_path,
                );
                if let ExportPhase::Failed(ref error) = phase {
                    log::error!("[export] dispatch thread error: {error}");
                }
                prog_tx_dispatch.report(frames, phase);
            })
            .map(ExportDispatch::new)
            .map_err(ExportError::ThreadSpawn)?;

        // Keeping the handle is the only way the app can tell, on the way out, that
        // this thread has finished with the container. See `ExportDispatch`.
        prog_rx.attach_dispatch(dispatch);

        Ok(prog_rx)
    }

    fn panic_message(payload: Box<dyn std::any::Any + Send>) -> String {
        if let Some(s) = payload.downcast_ref::<String>() {
            s.clone()
        } else if let Some(s) = payload.downcast_ref::<&str>() {
            s.to_string()
        } else {
            "(unknown panic payload)".to_string()
        }
    }

    fn encoder_thread(
        queue: Arc<EncoderQueue>,
        mut video_enc: VideoEncoderBackend,
        muxer: Arc<Muxer>,
        prog_tx: ProgressSender,
    ) -> Result<(), String> {
        // Runs on every path out of this function - `?`, `return`, or a panic - because it
        // is what disconnects the queue. While the receiver is alive, a render thread
        // parked on a full queue waits for a slot this worker is never going to free: the
        // export would keep reporting progress with the encoder dead, Cancel would not
        // reach a thread blocked inside `send`, and the error this function returns would
        // never be reported at all, because the dispatch thread never gets as far as
        // joining this one.
        let _queue_closed_on_exit = queue.close_on_exit();

        let mut frames_encoded = 0usize;
        loop {
            match queue.pop() {
                Some(QueueItem::Frame(raw)) => {
                    let mut mux_error = None;
                    let mut sink = |pkt: *mut crate::io::ffi::avutil::AVPacket| {
                        if mux_error.is_none() {
                            if let Err(e) = muxer.write_packet(pkt, true) {
                                mux_error = Some(format!("video mux write failed: {e:?}"));
                            }
                        }
                    };
                    video_enc
                        .encode_frame(&raw, &mut sink)
                        .map_err(|e| format!("encode_frame failed: {e:?}"))?;
                    if let Some(e) = mux_error {
                        return Err(e);
                    }
                    frames_encoded += 1;
                    prog_tx.report(frames_encoded, ExportPhase::Encoding);
                }
                Some(QueueItem::SegmentDone { .. }) => {}
                Some(QueueItem::NeedSlot { .. }) | Some(QueueItem::GpuFrame { .. }) => {
                    // Zero-copy items belong to `Self::nvenc_encoder_thread`. A CPU encoder
                    // cannot encode them and cannot release a slot it never had, so reporting
                    // the mismatch beats dropping frames from the middle of a file.
                    return Err(
                        "the CPU encoder worker was handed a zero-copy queue item — backend \
                         mismatch"
                            .to_string(),
                    );
                }
                Some(QueueItem::AllDone) | None => {
                    let mut mux_error = None;
                    let mut sink = |pkt: *mut crate::io::ffi::avutil::AVPacket| {
                        if mux_error.is_none() {
                            if let Err(e) = muxer.write_packet(pkt, true) {
                                mux_error = Some(format!("video flush mux write failed: {e:?}"));
                            }
                        }
                    };
                    video_enc
                        .flush(&mut sink)
                        .map_err(|e| format!("video flush failed: {e:?}"))?;
                    if let Some(e) = mux_error {
                        return Err(e);
                    }
                    return Ok(());
                }
            }
        }
    }

    /// The zero-copy NVENC encoder worker: the only thread that talks to the encoder session.
    ///
    /// This is issue #25. Before it, the dispatch thread owned `EncodeInterop` and called
    /// `encode_frame` / `reclaim_slot` / `flush` inline between rendering frames, so every
    /// NVENC driver call was a call the thread that renders, muxes and reports the export had
    /// to survive. A driver that never returned parked the whole export: no cancel, no ending,
    /// no progress. Here the same three calls happen on a worker with a role, a lease and a
    /// queue, which puts them under the stop signal, the cancelled-export grace and the detach
    /// rules the CPU encoder has always been under — and it means the failure mode of a wedged
    /// encoder is a reported `WorkerDetached` instead of a frozen window.
    ///
    /// # What the two threads hold
    ///
    /// The worker owns the session and every driver resource in the pipeline: the registered
    /// NV12 buffers, the bitstream buffers, the completion events. The render thread holds only
    /// `Nv12SlotViews` (one cloned `wgpu::Buffer` per slot, plus the pitch the registration
    /// declared) and the `SlotGate` half of the hand-off below. Nothing else frees those buffers:
    /// each side has its own strong reference, which is what keeps a worker that a cancelled
    /// export had to detach from having its encoder input freed underneath it.
    ///
    /// # The protocol
    ///
    /// | item | meaning | what this thread does |
    /// |---|---|---|
    /// | [`QueueItem::NeedSlot`] | the render thread wants to write `slot` again | blocks in the driver until NVENC has released it, muxes what came out, hands the slot back |
    /// | [`QueueItem::GpuFrame`] | NV12 for `pts` is ready in `slot` | submits it, muxes whatever came out, counts one encoded frame |
    /// | [`QueueItem::AllDone`] / queue closed | no more frames | the end-of-stream flush, muxed, then exit |
    ///
    /// `NeedSlot` is not an optimisation. A slot only ever comes free because this thread drains
    /// NVENC, and a thread with an empty queue is parked in `pop`; a render thread that merely
    /// waited for its slot would therefore deadlock on the first frame that wrapped around the
    /// slot ring, waiting for the release that its own not-yet-submitted frame was supposed to
    /// cause.
    ///
    /// # Progress reporting
    ///
    /// `frames_encoded` counts pictures this thread handed to the driver, which is what the CPU
    /// worker's counter has always meant. The render thread's own `Rendering` count now advances
    /// when a frame is queued rather than when the driver accepted it; both phases report the
    /// same total, as on the CPU path.
    fn nvenc_encoder_thread(
        queue: Arc<EncoderQueue>,
        mut enc: EncodeInterop,
        muxer: Arc<Muxer>,
        prog_tx: ProgressSender,
        mut release: SlotReleaser,
    ) -> Result<(), String> {
        // Runs on every path out of this function - `?`, `return`, or a panic - because it is
        // what disconnects the queue. See `Self::encoder_thread` for the full argument; the GPU
        // path needs it for the same reason, with `SlotGate` in place of a parked `push`.
        let _queue_closed_on_exit = queue.close_on_exit();

        let mut frames_encoded = 0usize;
        loop {
            match queue.pop() {
                Some(QueueItem::NeedSlot { slot }) => {
                    // The render thread is waiting on this, so this is the one place the
                    // pipeline is allowed to block in the driver. It blocks on the OLDEST
                    // in-flight picture, bounded by `ENCODE_WAIT_TIMEOUT_MS` inside
                    // `EncodeInterop`, which poisons the session rather than waiting twice —
                    // identical to what this call did when the render thread made it itself.
                    let packets = enc
                        .reclaim_slot(slot)
                        .map_err(|e| format!("reclaim_slot({slot}) failed: {e:?}"))?;
                    Self::mux_nvenc_packets(&muxer, packets, "slot reclaim")?;
                    release.release_freed(|busy_slot| enc.slot_is_busy(busy_slot));
                }
                Some(QueueItem::GpuFrame { pts, slot }) => {
                    let packets = enc
                        .encode_frame(pts, slot)
                        .map_err(|e| format!("encode_frame failed: {e:?}"))?;
                    // Marked only after the driver took the picture. One it rejected never
                    // became a mapping, so its slot must not sit marked busy waiting for a
                    // release that can never be produced.
                    release.mark_busy(slot);
                    Self::mux_nvenc_packets(&muxer, packets, "encode submit")?;
                    // `encode_frame` already drains whatever finished early, so this can hand
                    // slots back before the render thread has to ask for them.
                    release.release_freed(|busy_slot| enc.slot_is_busy(busy_slot));
                    frames_encoded += 1;
                    prog_tx.report(frames_encoded, ExportPhase::Encoding);
                }
                Some(QueueItem::Frame(_)) => {
                    // A CPU readback frame here means the render thread and this worker disagree
                    // about the backend. Failing loudly is the only honest option: encoding it
                    // is impossible, dropping it silently is a file with frames missing.
                    return Err(
                        "the NVENC worker was handed a CPU readback frame — backend mismatch"
                            .to_string(),
                    );
                }
                Some(QueueItem::SegmentDone { .. }) => {}
                Some(QueueItem::AllDone) | None => {
                    // End of stream: everything NVENC buffered for reordering comes out here, in
                    // decode order. This is the worker's last driver call, and the reason a hung
                    // one is now a detachable worker rather than a hung export.
                    let packets = enc
                        .flush()
                        .map_err(|e| format!("NVENC flush failed: {e:?}"))?;
                    Self::mux_nvenc_packets(&muxer, packets, "NVENC flush")?;
                    // NVENC holds nothing any more, so every slot really is free. Handing them
                    // back on the way out means a render thread still finishing its last segment
                    // is never left in a wait this thread can no longer answer.
                    release.release_freed(|_| false);
                    log::info!("[export] NVENC worker finished, {frames_encoded} frame(s) encoded");
                    return Ok(());
                }
            }
        }
    }

    /// Hand a batch of NVENC bitstreams to the muxer, in the order NVENC produced them (decode
    /// order).
    ///
    /// Only the encoder worker calls this; the audio worker writes interleaved packets to the
    /// same container through its own `Arc<Muxer>`, which is why the muxer is shared and
    /// internally locked.
    ///
    /// A failed write ends the export. The inline NVENC path this replaces logged and carried on
    /// — a file with a hole in it, reported as a success.
    fn mux_nvenc_packets(
        muxer: &Muxer,
        packets: Vec<crate::interop::encode_interop::EncodedPacket>,
        context: &str,
    ) -> Result<(), String> {
        for packet in &packets {
            if packet.bytes.is_empty() {
                continue;
            }
            let mut mux_error = None;
            let mut sink = |pkt: *mut crate::io::ffi::avutil::AVPacket| {
                if mux_error.is_none() {
                    if let Err(e) = muxer.write_packet(pkt, true) {
                        mux_error = Some(format!("NVENC mux write failed ({context}): {e:?}"));
                    }
                }
            };
            crate::export::video_encoder::write_nvenc_packet(packet, &mut sink)
                .map_err(|e| format!("NVENC packet hand-off failed ({context}): {e:?}"))?;
            if let Some(e) = mux_error {
                return Err(e);
            }
        }
        Ok(())
    }

    /// Decode audio from all clips in the export range, apply per-clip DSP, and
    /// encode into the muxer. Respects track mute/solo, per-clip volume/pan/fades,
    /// and track gain/pan. Applies a soft limiter to each AAC frame before encoding.
    fn audio_thread(
        job: Arc<ExportJob>,
        timeline: Arc<std::sync::RwLock<TimelineStore>>,
        tracks: Arc<std::sync::RwLock<TrackList>>,
        sources: Arc<std::sync::RwLock<SourceRegistry>>,
        mut audio_enc: AudioMuxEncoder,
        muxer: Arc<Muxer>,
        prog_tx: ProgressSender,
        master_audio_effects: AudioEffectChainConfig,
    ) -> Result<(), String> {
        use crate::audio::ffi::avresample::{
            swr_alloc_set_opts, swr_convert, swr_get_delay, swr_init, AV_CH_LAYOUT_STEREO,
            AV_SAMPLE_FMT_FLTP,
        };
        use crate::io::decoder::Decoder;
        use crate::io::demuxer::{Demuxer, Packet};
        use crate::io::ffi::avcodec::{
            avcodec_ctx_get_channel_layout, avcodec_ctx_get_channels, avcodec_ctx_get_sample_fmt,
            avcodec_ctx_get_sample_rate, avcodec_receive_frame, avcodec_send_packet,
        };
        use crate::io::ffi::avutil::{
            av_frame_alloc, av_frame_get_data, av_frame_get_nb_samples, AVERROR_EAGAIN, AVERROR_EOF,
        };

        // Per-clip DSP params collected from the timeline + track list
        #[allow(dead_code)]
        struct ClipDsp {
            src_id: crate::timeline::ids::SourceId,
            clip_t_in: i64,
            clip_t_out: i64,
            src_mat_in: i64,
            speed: f32,
            volume: f32, // clip vol × track gain
            pan: f32,    // clip pan + track pan, clamped
            fade_in_pts: i64,
            fade_out_pts: i64,
            muted: bool,
        }

        // Collect clips with audio that overlap the export range, with track DSP
        let clip_list: Vec<ClipDsp> = {
            let store = timeline.read().unwrap();
            let srcs = sources.read().unwrap();
            let trks = tracks.read().unwrap();
            let any_soloed = trks.any_soloed();
            let n = store.len();
            let mut clips = Vec::new();
            for i in 0..n {
                let t_in = store.pts_in_at(i);
                let t_out = store.pts_out_at(i);
                // Skip clips outside export range
                if t_out <= job.pts_in || t_in >= job.pts_out {
                    continue;
                }
                let src = store.source_id_at(i);
                // Skip clips whose source has no audio
                if srcs.audio_info(src).is_err() {
                    continue;
                }
                // Respect track mute/solo
                let track_id = store.track_id_at(i);
                let (track_gain, track_pan, track_active) = if let Some(t) = trks.get(track_id) {
                    (t.gain, t.pan, t.is_active(any_soloed))
                } else {
                    (1.0, 0.0, true)
                };
                if !track_active {
                    continue;
                }
                let clip_muted = store.audio_muted_at(i);
                let clip_vol = store.volume_at(i);
                let clip_pan = store.pan_at(i);
                let combined_vol = clip_vol * track_gain;
                let combined_pan = (clip_pan + track_pan).clamp(-1.0, 1.0);
                clips.push(ClipDsp {
                    src_id: src,
                    clip_t_in: t_in,
                    clip_t_out: t_out,
                    src_mat_in: store.source_in_at(i),
                    speed: store.speed_at(i),
                    volume: combined_vol,
                    pan: combined_pan,
                    fade_in_pts: store.fade_in_pts_at(i),
                    fade_out_pts: store.fade_out_pts_at(i),
                    muted: clip_muted,
                });
            }
            // Sort by timeline in-point
            clips.sort_by_key(|c| c.clip_t_in);
            clips
        };

        // Packet sink records the first mux failure so the worker can propagate it.
        let mut mux_error = None;
        let mut mux_sink = |pkt: *mut crate::io::ffi::avutil::AVPacket| {
            if mux_error.is_none() {
                if let Err(e) = muxer.write_packet(pkt, false) {
                    mux_error = Some(format!("audio mux write failed: {e:?}"));
                }
            }
        };

        let frame_size = audio_enc.frame_size();
        // One timeline-aligned program buffer. Clips sum into their timeline
        // positions; gaps remain zero and overlap does not extend the export.
        let sample_numer = (job.pts_out - job.pts_in) as i128 * 48_000;
        let sample_denom = job.project_tb.den as i128;
        let total_samples = ((sample_numer + sample_denom - 1) / sample_denom) as usize;
        let mut accum_left = vec![0.0f32; total_samples];
        let mut accum_right = vec![0.0f32; total_samples];

        // Reusable swr output buffer
        let swr_out_capacity = frame_size * 2 + 64;
        let mut swr_left: Vec<f32> = vec![0.0; swr_out_capacity];
        let mut swr_right: Vec<f32> = vec![0.0; swr_out_capacity];

        for dsp in clip_list {
            if prog_tx.control().is_cancelled() {
                log::info!("[export] audio thread detected cancellation");
                return Ok(());
            }
            if dsp.muted {
                continue; // muted clips contribute silence — skip decoding
            }

            let path = {
                let srcs = sources
                    .read()
                    .map_err(|_| "source registry lock poisoned".to_string())?;
                (*srcs
                    .path(dsp.src_id)
                    .ok_or_else(|| format!("audio source {:?} has no path", dsp.src_id))?)
                .clone()
            };

            let mut demuxer = Demuxer::open(&path)
                .map_err(|e| format!("failed to open audio source {}: {e:?}", path.display()))?;

            let audio_info = demuxer
                .audio_stream()
                .cloned()
                .ok_or_else(|| format!("audio source {} has no audio stream", path.display()))?;

            let mut decoder =
                Decoder::open(&audio_info, audio_info.codecpar, false).map_err(|e| {
                    format!("failed to open audio decoder for {}: {e:?}", path.display())
                })?;

            // Set up SwrContext for this source
            let (in_ch_layout, in_sample_fmt, mut in_sample_rate) = unsafe {
                let ctx = decoder.ctx();
                let sr = avcodec_ctx_get_sample_rate(ctx);
                let mut cl = avcodec_ctx_get_channel_layout(ctx);
                let channels = avcodec_ctx_get_channels(ctx);
                let fmt = avcodec_ctx_get_sample_fmt(ctx);
                if cl == 0 {
                    cl = if channels == 1 { 4 } else { 3 };
                }
                (cl as i64, fmt as i32, sr as i32)
            };

            // Adjust input sample rate to stretch/squash the audio according to speed
            in_sample_rate = (in_sample_rate as f32 * dsp.speed).round() as i32;

            let s = unsafe {
                swr_alloc_set_opts(
                    std::ptr::null_mut(),
                    AV_CH_LAYOUT_STEREO as i64,
                    AV_SAMPLE_FMT_FLTP,
                    48_000,
                    in_ch_layout,
                    in_sample_fmt,
                    in_sample_rate,
                    0,
                    std::ptr::null_mut(),
                )
            };
            if s.is_null() {
                return Err(format!(
                    "failed to allocate audio resampler for {}",
                    path.display()
                ));
            }
            if unsafe { swr_init(s) } < 0 {
                let _resources = AudioDecodeResources::new(std::ptr::null_mut(), s);
                return Err(format!(
                    "failed to initialize audio resampler for {}",
                    path.display()
                ));
            }
            let frame = unsafe { av_frame_alloc() };
            if frame.is_null() {
                let _resources = AudioDecodeResources::new(std::ptr::null_mut(), s);
                return Err("failed to allocate audio decode frame".to_string());
            }
            let resources = AudioDecodeResources::new(frame, s);
            let swr = resources.swr;

            // Effective export overlap for this clip
            let eff_t_in = dsp.clip_t_in.max(job.pts_in);
            let eff_t_out = dsp.clip_t_out.min(job.pts_out);

            if eff_t_out <= eff_t_in {
                continue;
            }

            // Translate effective timeline range to source material range (90 kHz project TB)
            let src_seek_pts = dsp.src_mat_in
                + crate::timeline::rational::speed_scale_pts(eff_t_in - dsp.clip_t_in, dsp.speed);
            let src_end_pts = dsp.src_mat_in
                + crate::timeline::rational::speed_scale_pts(eff_t_out - dsp.clip_t_in, dsp.speed);

            // Seek demuxer to just before the start of required audio. Keep the
            // first packet at or after the requested PTS so it is decoded exactly
            // once by the regular send/receive loop.
            demuxer
                .seek(src_seek_pts, job.project_tb)
                .map_err(|e| format!("audio seek failed for {}: {e:?}", path.display()))?;
            decoder.flush();

            let stream_seek_pts = job
                .project_tb
                .rescale_pts(src_seek_pts, audio_info.time_base);
            let stream_end_pts = job
                .project_tb
                .rescale_pts(src_end_pts, audio_info.time_base);
            let mut pending_packet: Option<Packet> = None;
            if src_seek_pts > 0 {
                loop {
                    match demuxer.next_audio_packet() {
                        Ok(Some(pkt)) => {
                            if pkt.pts == i64::MIN || pkt.pts >= stream_seek_pts {
                                pending_packet = Some(pkt);
                                break;
                            }
                        }
                        Ok(None) => break,
                        Err(e) => {
                            return Err(format!(
                                "audio demux failed for {}: {e:?}",
                                path.display()
                            ));
                        }
                    }
                }
            }

            // Running sample counter and the clip's sample offset in the program.
            let mut samples_decoded: u64 = 0;
            let clip_offset =
                (((eff_t_in - job.pts_in) as i128 * 48_000) / job.project_tb.den as i128) as usize;
            let clip_numer = (eff_t_out - eff_t_in) as i128 * 48_000;
            let clip_denom = job.project_tb.den as i128;
            let clip_sample_count = ((clip_numer + clip_denom - 1) / clip_denom) as usize;

            // Hard cap: stop decoding once the required timeline overlap is full.
            // Sources with missing packet PTS must not drain through source EOF.
            let max_audio_samples = clip_sample_count as u64;

            enum ReceiveState {
                NeedInput,
                Eof,
                Full,
            }

            let mut receive_frames = |samples_decoded: &mut u64| -> Result<ReceiveState, String> {
                unsafe {
                    loop {
                        let recv_ret = avcodec_receive_frame(decoder.ctx(), frame);
                        if recv_ret == AVERROR_EAGAIN {
                            return Ok(ReceiveState::NeedInput);
                        }
                        if recv_ret == AVERROR_EOF {
                            return Ok(ReceiveState::Eof);
                        }
                        if recv_ret < 0 {
                            return Err(format!(
                                "audio decode failed for {}: FFmpeg error {recv_ret}",
                                path.display()
                            ));
                        }

                        let nb = av_frame_get_nb_samples(frame) as usize;
                        if nb == 0 {
                            continue;
                        }
                        let out_max =
                            (nb as i64 * 48_000_i64 / in_sample_rate as i64 + 32) as usize;
                        if swr_left.len() < out_max {
                            swr_left.resize(out_max, 0.0);
                            swr_right.resize(out_max, 0.0);
                        }
                        let in_data = av_frame_get_data(frame) as *const *const u8;
                        let mut out_planes: [*mut u8; 2] = [
                            swr_left.as_mut_ptr() as *mut u8,
                            swr_right.as_mut_ptr() as *mut u8,
                        ];
                        let converted = swr_convert(
                            swr,
                            out_planes.as_mut_ptr(),
                            out_max as i32,
                            in_data,
                            nb as i32,
                        );
                        if converted < 0 {
                            return Err(format!(
                                "audio resample failed for {}: FFmpeg error {converted}",
                                path.display()
                            ));
                        }
                        if converted > 0 {
                            let converted = converted as usize;
                            let remaining =
                                clip_sample_count.saturating_sub(*samples_decoded as usize);
                            let mix_count = converted.min(remaining);
                            crate::audio::audio_mixer::AudioMixer::mix_clip_chunk(
                                &mut accum_left,
                                &mut accum_right,
                                &swr_left[..mix_count],
                                &swr_right[..mix_count],
                                clip_offset + *samples_decoded as usize,
                                dsp.clip_t_in,
                                dsp.clip_t_out,
                                dsp.fade_in_pts,
                                dsp.fade_out_pts,
                                dsp.volume,
                                dsp.pan,
                                false,
                                1.0,
                                0.0,
                                true,
                                job.pts_in,
                            );
                            *samples_decoded += mix_count as u64;
                            if *samples_decoded >= max_audio_samples {
                                return Ok(ReceiveState::Full);
                            }
                        }
                    }
                }
            };

            let mut reached_source_end = false;
            while samples_decoded < max_audio_samples {
                if prog_tx.control().is_cancelled() {
                    break;
                }
                let packet = if let Some(pkt) = pending_packet.take() {
                    Some(pkt)
                } else {
                    match demuxer.next_audio_packet() {
                        Ok(packet) => packet,
                        Err(e) => {
                            return Err(format!(
                                "audio demux failed for {}: {e:?}",
                                path.display()
                            ));
                        }
                    }
                };
                let Some(pkt) = packet else {
                    reached_source_end = true;
                    break;
                };
                if pkt.pts != i64::MIN && pkt.pts > stream_end_pts {
                    reached_source_end = true;
                    break;
                }

                loop {
                    let send_ret = unsafe { avcodec_send_packet(decoder.ctx(), pkt.as_ptr()) };
                    if send_ret == AVERROR_EAGAIN {
                        if matches!(receive_frames(&mut samples_decoded)?, ReceiveState::Full) {
                            break;
                        }
                        continue;
                    }
                    if send_ret < 0 {
                        return Err(format!(
                            "audio packet submit failed for {}: FFmpeg error {send_ret}",
                            path.display()
                        ));
                    }
                    break;
                }
                if matches!(receive_frames(&mut samples_decoded)?, ReceiveState::Full) {
                    break;
                }
            }

            // At real source/range EOF, drain delayed codec frames before flushing
            // the resampler. Cancellation skips extra work but still frees state.
            if reached_source_end
                && samples_decoded < max_audio_samples
                && !prog_tx.control().is_cancelled()
            {
                let send_ret = unsafe { avcodec_send_packet(decoder.ctx(), std::ptr::null()) };
                if send_ret < 0 && send_ret != AVERROR_EOF {
                    return Err(format!(
                        "audio decoder drain failed for {}: FFmpeg error {send_ret}",
                        path.display()
                    ));
                }
                // One call, not a loop. `receive_frames` already drains the decoder
                // internally until it wants input, and every `ReceiveState` variant ends
                // this drain step - `NeedInput` included, because after the flush packet
                // there is no more input to give. The `loop` that used to wrap this ran
                // exactly one iteration; the call and its `?` are what matter.
                receive_frames(&mut samples_decoded)?;
            }

            // Ends the closure's `&mut` borrows (the resampler, `timeline_range`, the
            // clip's scratch buffers) so the flush below can take them again. The
            // closure has no `Drop` impl, which is what `clippy::drop_non_drop` sees;
            // ending the borrow is the entire point, and the alternative the lint
            // implies - letting it reach the end of the block - does not compile.
            #[allow(clippy::drop_non_drop)]
            drop(receive_frames);

            // Flush swr delay for this clip into the remaining timeline range.
            unsafe {
                while samples_decoded < max_audio_samples {
                    let delay = swr_get_delay(swr, 48_000);
                    if delay <= 0 {
                        break;
                    }
                    let out_max = (delay + 16) as usize;
                    if swr_left.len() < out_max {
                        swr_left.resize(out_max, 0.0);
                        swr_right.resize(out_max, 0.0);
                    }
                    let mut out_planes: [*mut u8; 2] = [
                        swr_left.as_mut_ptr() as *mut u8,
                        swr_right.as_mut_ptr() as *mut u8,
                    ];
                    let converted = swr_convert(
                        swr,
                        out_planes.as_mut_ptr(),
                        out_max as i32,
                        std::ptr::null(),
                        0,
                    );
                    if converted <= 0 {
                        break;
                    }
                    let remaining = clip_sample_count.saturating_sub(samples_decoded as usize);
                    let mix_count = (converted as usize).min(remaining);
                    crate::audio::audio_mixer::AudioMixer::mix_clip_chunk(
                        &mut accum_left,
                        &mut accum_right,
                        &swr_left[..mix_count],
                        &swr_right[..mix_count],
                        clip_offset + samples_decoded as usize,
                        dsp.clip_t_in,
                        dsp.clip_t_out,
                        dsp.fade_in_pts,
                        dsp.fade_out_pts,
                        dsp.volume,
                        dsp.pan,
                        false,
                        1.0,
                        0.0,
                        true,
                        job.pts_in,
                    );
                    samples_decoded += mix_count as u64;
                }

                drop(resources);
            }
        }

        // Stream the completed timeline program through the master chain and
        // directly into consecutive AAC frames. Only the final partial frame
        // is padded; PTS stays in 48 kHz samples.
        let mut frame_left = vec![0.0f32; frame_size];
        let mut frame_right = vec![0.0f32; frame_size];
        let mut frame_count = 0usize;
        let mut frame_pts = 0usize;
        let mut stream_error = None;
        process_master_audio_effects_stream(
            &master_audio_effects,
            &accum_left,
            &accum_right,
            &mut |left, right| {
                if stream_error.is_some() || prog_tx.control().is_cancelled() {
                    return;
                }
                let mut offset = 0;
                while offset < left.len() {
                    let count = (left.len() - offset).min(frame_size - frame_count);
                    frame_left[frame_count..frame_count + count]
                        .copy_from_slice(&left[offset..offset + count]);
                    frame_right[frame_count..frame_count + count]
                        .copy_from_slice(&right[offset..offset + count]);
                    frame_count += count;
                    offset += count;
                    if frame_count == frame_size {
                        if let Err(error) = audio_enc.encode_pcm_chunk(
                            &frame_left,
                            &frame_right,
                            frame_pts as i64,
                            &mut mux_sink,
                        ) {
                            stream_error = Some(format!("audio encode failed: {error:?}"));
                            return;
                        }
                        frame_pts += frame_size;
                        frame_count = 0;
                    }
                }
            },
        )
        .map_err(|e| format!("master audio effects failed: {e}"))?;
        if let Some(error) = stream_error {
            return Err(error);
        }
        if prog_tx.control().is_cancelled() {
            return Ok(());
        }
        if frame_count > 0 {
            frame_left[frame_count..].fill(0.0);
            frame_right[frame_count..].fill(0.0);
            audio_enc
                .encode_pcm_chunk(&frame_left, &frame_right, frame_pts as i64, &mut mux_sink)
                .map_err(|e| format!("audio encode failed: {e:?}"))?;
        }

        audio_enc
            .encode_all(&job, &mut mux_sink)
            .map_err(|e| format!("audio encoder flush failed: {e:?}"))?;
        // As above: the sink borrows `mux_error`, and reading the collected error below
        // needs that borrow released first.
        #[allow(clippy::drop_non_drop)]
        drop(mux_sink);
        if let Some(e) = mux_error {
            return Err(e);
        }
        Ok(())
    }
}

/// Processes export audio using the same fixed-format chain as preview.
///
/// The chain is fed in legal bounded blocks, then zero input is supplied for
/// its reported tail. Initial latency is discarded exactly once so encoded
/// sample PTS starts at zero for the audible program.
fn process_master_audio_effects_stream(
    config: &AudioEffectChainConfig,
    input_left: &[f32],
    input_right: &[f32],
    output: &mut dyn FnMut(&[f32], &[f32]),
) -> Result<(), String> {
    if input_left.len() != input_right.len() {
        return Err("stereo channel lengths must match".to_string());
    }

    let mut chain =
        AudioEffectChain::prepare(config, ProcessSpec::internal()).map_err(|e| e.to_string())?;
    let latency = chain.latency_frames();
    let tail = chain.tail_frames();
    let mut block_left = vec![0.0; ProcessSpec::internal().max_block_frames];
    let mut block_right = vec![0.0; ProcessSpec::internal().max_block_frames];
    let mut discard = latency;

    let mut feed = |left: &mut [f32], right: &mut [f32]| {
        chain.process(left, right);
        let skip = discard.min(left.len());
        discard -= skip;
        output(&left[skip..], &right[skip..]);
    };

    for start in (0..input_left.len()).step_by(block_left.len()) {
        let count = (input_left.len() - start).min(block_left.len());
        block_left[..count].copy_from_slice(&input_left[start..start + count]);
        block_right[..count].copy_from_slice(&input_right[start..start + count]);
        feed(&mut block_left[..count], &mut block_right[..count]);
    }

    let mut remaining_tail = tail;
    while remaining_tail > 0 {
        let count = remaining_tail.min(block_left.len());
        block_left[..count].fill(0.0);
        block_right[..count].fill(0.0);
        feed(&mut block_left[..count], &mut block_right[..count]);
        remaining_tail -= count;
    }

    Ok(())
}

/// Buffered convenience wrapper over `process_master_audio_effects_stream`.
///
/// Test-only: export itself always calls the streaming form. Compiled out of
/// non-test builds so it does not read as dead code.
#[cfg(test)]
fn process_master_audio_effects(
    config: &AudioEffectChainConfig,
    input_left: &[f32],
    input_right: &[f32],
) -> Result<(Vec<f32>, Vec<f32>), String> {
    let mut output_left = Vec::new();
    let mut output_right = Vec::new();
    process_master_audio_effects_stream(config, input_left, input_right, &mut |left, right| {
        output_left.extend_from_slice(left);
        output_right.extend_from_slice(right);
    })?;
    Ok((output_left, output_right))
}

#[derive(Debug)]
pub enum ExportError {
    JobInvalid(crate::export::job::JobError),
    EncoderOpen(crate::export::video_encoder::EncodeError),
    MuxerOpen(crate::export::muxer::MuxError),
    ThreadSpawn(std::io::Error),
    /// A worker detached from an earlier cancelled export is still running, so starting
    /// another one would collide with whatever it may still hold. Carries the sentence for
    /// the user; see [`crate::export::detached`].
    WorkerDetached(String),
}

/// One line a UI can show as-is.
///
/// `Exporter::start` returns this before a single frame is rendered, so the
/// encoder's own message — "H.264 export needs a hardware encoder …" — is the
/// whole of what the user sees. The other variants keep their structured
/// detail through `Debug`.
impl std::fmt::Display for ExportError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::JobInvalid(error) => write!(f, "invalid export settings: {error:?}"),
            Self::EncoderOpen(error) => write!(f, "{error}"),
            Self::MuxerOpen(error) => write!(f, "could not open the output file: {error:?}"),
            Self::ThreadSpawn(error) => write!(f, "could not start the export worker: {error}"),
            Self::WorkerDetached(reason) => write!(f, "{reason}"),
        }
    }
}

impl std::error::Error for ExportError {}

/// Say what a lost GPU during export actually means, in terms the user can act on.
///
/// Without this the status line reads "dispatch thread panicked: Validation Error,
/// Parent device is lost", which looks like something wrong with the project rather
/// than with the driver. The original text is kept after the sentence because it is
/// the only record of which submission died.
fn describe_failure(error: String) -> String {
    if is_device_lost_text(&error) {
        format!(
            "The graphics device was lost during the export (the driver reset it). This is not \
             a problem with the project or these settings; wait for the driver to come back and \
             start the export again. Original error: {error}"
        )
    } else {
        error
    }
}

/// Write the container's trailer at the end of an export, or say why the staged file has to
/// stay staged.
///
/// The rule this holds is one sentence: nothing may be written to the container, and nothing
/// may be promised to the user, while another thread could still write to it. A detached
/// worker is exactly that thread - it may be inside [`Muxer::write_packet`] on the same
/// `Arc<Muxer>`, or about to enter it - so on that branch `close` is not called: no packets are
/// counted, no trailer is written, nothing is closed. The worker's own `Arc` clones keep the
/// refcount above zero, so nothing it could touch is freed, the container stays open at the
/// staging name, and `MuxerInner::drop` waits for the owner that is still using it.
///
/// `close` is a parameter rather than a call to [`finalise_container`] so that the rule above is
/// testable on its own: a test hands in a closure that says whether it ran, which is the only
/// way to show the trailer was not written because a worker was still out there, rather than
/// because the write failed.
///
/// `Err(reason)` is meant for `first_error`, which is what keeps [`commit_output`] from running:
/// the file stays at `<stem>.incomplete<ext>` and the path the user asked for is left alone. The
/// worker names in the detached case are for the log; the user already has the worker's own
/// message, which `get_or_insert_with` at the caller preserves.
fn close_container(
    detached: &[WorkerRole],
    close: impl FnOnce() -> Result<(), String>,
) -> Result<(), String> {
    if detached.is_empty() {
        return close();
    }
    let names = detached
        .iter()
        .map(|role| role.label())
        .collect::<Vec<_>>()
        .join(", ");
    log::error!(
        "[export] leaving the muxer alone: {names} still running; the staged file stays where \
         it is and is not committed"
    );
    Err(format!("the export is still waiting on {names}"))
}

/// The muxer's half of [`close_container`]: read the packet counts and write the trailer.
///
/// Both reads go through the bounded, poison-tolerant lock in [`crate::export::muxer`], so a
/// lock nobody can release becomes a failed export here rather than a parked dispatch thread or
/// a panic on the thread whose job is to report endings. A count that cannot be read fails
/// before the trailer is attempted: the two together are what says whether this file is a
/// finished export, and neither half of that is knowable without the lock.
fn finalise_container(muxer: &Muxer) -> Result<(), String> {
    let (video_packets, audio_packets) = muxer
        .packet_stats()
        .map_err(|error| format!("cannot read the muxer's packet count: {error:?}"))?;
    log::info!("[export] encoded packets: video={video_packets}, audio={audio_packets}");
    muxer
        .finalise_sync()
        .map_err(|error| format!("muxer finalise failed: {error:?}"))
}

/// The name an export is written to until it is known to be complete.
///
/// FFmpeg creates the container the moment the muxer opens, long before the
/// trailer, so whatever happens next - a driver reset, a panic in a worker, the
/// window being closed, the process being killed - leaves a partial file behind.
/// Truncated H.264 inside an `.mp4` plays, so by eye it looks like it worked.
/// Writing at `<stem>.incomplete<ext>` and renaming only on success is what makes
/// "a file exists at the path I asked for" mean "that export finished".
///
/// A path with no file name has nowhere to be staged and is returned unchanged.
fn incomplete_path(output: &Path) -> PathBuf {
    let Some(file_name) = output
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
    else {
        return output.to_path_buf();
    };

    let split = file_name.rfind('.');
    match split {
        Some(index) if index > 0 => {
            let (stem, extension) = file_name.split_at(index);
            output.with_file_name(format!("{stem}.incomplete{extension}"))
        }
        _ => output.with_file_name(format!("{file_name}.incomplete")),
    }
}

/// Move a finished export from its staging name onto the path the user asked for.
///
/// One `rename`, which on Windows replaces an existing file (measured: renaming
/// onto an existing destination succeeds and the destination ends up holding the
/// source's bytes). That single step is the point - a previous export is never
/// unlinked before the new one is in place, so a rename that fails leaves the old
/// file readable and the new one at the staging name.
fn commit_output(staging: &Path, output: &Path) -> Result<(), String> {
    if !staging.is_file() {
        return Err(format!(
            "the export reached the end without an error, but no file was written at \
             {staging:?}; nothing to move to {output:?}"
        ));
    }

    match std::fs::rename(staging, output) {
        Ok(()) => {
            log::info!("[export] {staging:?} -> {output:?}");
            Ok(())
        }
        Err(e) => Err(format!(
            "Every frame was encoded, but the finished file could not be moved to {output:?}: \
             {e}. It is at {staging:?}; close whatever is holding that file open and export \
             again."
        )),
    }
}

/// Append where the unfinished file is, when one exists.
fn staged_note(mut message: String, staging: &Path) -> String {
    if staging.is_file() {
        message.push_str(&format!(" The unfinished file is at {staging:?}."));
    }
    message
}

/// Decide what a finished export reports, and commit the file if it earned the name.
///
/// Four terminal cases, and only the last may leave a file at `output`: an error
/// from the renderer, a worker, the encoder flush or the muxer; a cancellation; a
/// device loss this thread could not see (see the note at the call site); or
/// success, which renames `staging` onto `output`. A failed rename is reported as
/// a failure, never as `Done`.
///
/// Split out from the dispatch thread so all four are testable without a GPU, an
/// encoder, or a driver. Returns the frame count and the phase to report.
fn terminal_phase(
    error: Option<String>,
    cancelled: bool,
    device_loss: Option<String>,
    frames_done: usize,
    total_frames: usize,
    staging: &Path,
    output: &Path,
) -> (usize, ExportPhase) {
    if let Some(error) = error {
        // `finalise_sync` has already closed the muxer, so the staged file plays -
        // which is precisely why it must not sit at the requested path.
        return (
            0,
            ExportPhase::Failed(staged_note(describe_failure(error), staging)),
        );
    }
    if cancelled {
        // The staged path travels with the phase: the staging name is derived here, so a
        // caller that only holds the phase could not otherwise say where the partial is.
        // It is not deleted - the same rule a failure follows - because the frames that
        // were encoded are the user's work until they say otherwise.
        log::warn!("[export] cancelled; the unfinished file stays at {staging:?}");
        return (
            frames_done,
            ExportPhase::Cancelled(staging.display().to_string()),
        );
    }
    if let Some(reason) = device_loss {
        let message = format!(
            "The graphics device was lost during the export ({reason}). This is not a problem \
             with the project or these settings; wait for the driver to come back and start the \
             export again."
        );
        return (0, ExportPhase::Failed(staged_note(message, staging)));
    }
    match commit_output(staging, output) {
        Ok(()) => (total_frames, ExportPhase::Done),
        Err(error) => (0, ExportPhase::Failed(error)),
    }
}

#[cfg(test)]
mod tests {
    use super::process_master_audio_effects;
    use super::{
        close_container, commit_output, describe_failure, incomplete_path, terminal_phase,
        ExportPhase, WorkerRole,
    };
    use crate::audio::effects::{AudioEffectChain, AudioEffectChainConfig, ProcessSpec};

    /// A scratch directory with a test-specific name, so the export tests that run
    /// in parallel in one process cannot collide over one file.
    fn scratch_dir(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("nexir_export_{name}"));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// Keeps `commit_output` reachable without a thread: the phases above are the
    /// only callers, and a helper nobody calls is a helper that rots.
    #[test]
    fn commit_output_replaces_an_existing_file_in_one_step() {
        let dir = scratch_dir("commit_replaces");
        let output = dir.join("movie.mp4");
        let staging = dir.join("movie.incomplete.mp4");
        std::fs::write(&output, b"old").unwrap();
        std::fs::write(&staging, b"new").unwrap();

        commit_output(&staging, &output).expect("the move should succeed");

        assert_eq!(std::fs::read(&output).unwrap(), b"new");
        assert!(!staging.exists());

        std::fs::remove_dir_all(&dir).ok();
    }

    /// What the user sees today when the driver resets mid-export reads like a bug
    /// in their project.
    #[test]
    fn a_lost_device_during_export_is_named_as_a_lost_device() {
        let described = describe_failure(
            "dispatch thread panicked: Error in Queue::submit: Parent device is lost".to_string(),
        );
        assert!(
            described.contains("graphics device was lost"),
            "the failure should name the cause: {described}"
        );
        assert!(
            described.contains("Parent device is lost"),
            "the original text is the only record of which submission died: {described}"
        );
    }

    #[test]
    fn an_unrelated_export_failure_is_left_exactly_as_written() {
        let text = "failed to open audio source \"gone.wav\"".to_string();
        assert_eq!(describe_failure(text.clone()), text);
    }

    /// The staging name has to keep the extension: a container's demuxer is chosen
    /// from it, and `movie.incomplete.mp4` still opens while `movie.mp4.incomplete`
    /// would not. Same rule the old post-hoc quarantine used.
    #[test]
    fn the_staging_name_keeps_the_extension() {
        let dir = std::path::Path::new("/tmp");
        assert_eq!(
            incomplete_path(&dir.join("movie.mp4")),
            dir.join("movie.incomplete.mp4")
        );
        assert_eq!(
            incomplete_path(&dir.join("my.movie.mkv")),
            dir.join("my.movie.incomplete.mkv")
        );
        assert_eq!(
            incomplete_path(&dir.join("movie")),
            dir.join("movie.incomplete")
        );
    }

    /// The one case that is allowed to put a file at the requested path.
    #[test]
    fn a_successful_export_is_the_only_phase_that_reaches_the_requested_path() {
        let dir = scratch_dir("commit");
        let output = dir.join("movie.mp4");
        let staging = incomplete_path(&output);
        std::fs::write(&staging, b"complete export").unwrap();

        let (frames, phase) = terminal_phase(None, false, None, 7, 120, &staging, &output);

        assert_eq!(
            frames, 120,
            "Done reports the whole job, not the last frame"
        );
        assert_eq!(phase, ExportPhase::Done);
        assert_eq!(
            std::fs::read(&output).unwrap(),
            b"complete export",
            "the finished file must arrive byte for byte"
        );
        assert!(
            !staging.exists(),
            "a rename moves the file, it does not copy it and leave the staging name behind"
        );

        std::fs::remove_dir_all(&dir).ok();
    }

    /// A re-export that fails must not damage the good file from last time. This is
    /// the case the old quarantine could not express: it renamed onto the requested
    /// path's neighbour only after the muxer had already overwritten the user's file.
    #[test]
    fn a_failed_export_leaves_a_previous_file_at_the_requested_path_untouched() {
        let dir = scratch_dir("failure_keeps_previous");
        let output = dir.join("movie.mp4");
        let staging = incomplete_path(&output);
        std::fs::write(&output, b"yesterday's good export").unwrap();
        std::fs::write(&staging, b"truncated today").unwrap();

        let (frames, phase) = terminal_phase(
            Some("dispatch thread panicked: Error in Queue::submit: Parent device is lost".into()),
            false,
            None,
            41,
            120,
            &staging,
            &output,
        );

        assert_eq!(frames, 0);
        let ExportPhase::Failed(message) = phase else {
            panic!("an error must fail the export, got {phase:?}");
        };
        assert!(
            message.contains("graphics device was lost"),
            "the failure should still name the cause: {message}"
        );
        assert!(
            message.contains(&format!("{staging:?}")),
            "the failure must say where the unfinished file is: {message}"
        );
        assert_eq!(
            std::fs::read(&output).unwrap(),
            b"yesterday's good export",
            "a failed export must not damage the file already at the requested path"
        );
        assert_eq!(std::fs::read(&staging).unwrap(), b"truncated today");

        std::fs::remove_dir_all(&dir).ok();
    }

    /// Cancellation used to leave the partial file at the requested path, because
    /// only the failed branch moved it.
    #[test]
    fn a_cancelled_export_keeps_the_partial_off_the_requested_path() {
        let dir = scratch_dir("cancel");
        let output = dir.join("movie.mp4");
        let staging = incomplete_path(&output);
        std::fs::write(&staging, b"stopped halfway").unwrap();

        let (frames, phase) = terminal_phase(None, true, None, 33, 120, &staging, &output);

        let ExportPhase::Cancelled(staged) = &phase else {
            panic!("a cancelled export must report `Cancelled`, not {phase:?}");
        };
        assert_eq!(
            staged,
            &staging.display().to_string(),
            "`Cancelled` is the only place the staging name reaches a caller"
        );
        assert!(
            staged.contains(".incomplete"),
            "the path it carries must be the staged one, not the requested one: {staged}"
        );
        assert_eq!(frames, 33, "a cancel reports the frames actually rendered");
        assert!(
            !output.exists(),
            "a cancelled export must not leave a file at the requested path"
        );
        assert!(
            staging.is_file(),
            "the partial is still evidence, and it is already at the staging name"
        );

        std::fs::remove_dir_all(&dir).ok();
    }

    /// A device loss is recorded on the shared `GpuDevice` by the uncaptured-error
    /// handler and nothing on the export thread sees it, so the encoder can be
    /// through every frame while the device underneath it is dead. Reporting `Done`
    /// there would send the user to a file that stops short.
    #[test]
    fn a_device_loss_is_a_failure_even_after_every_frame_encoded() {
        let dir = scratch_dir("loss");
        let output = dir.join("movie.mp4");
        let staging = incomplete_path(&output);
        std::fs::write(&staging, b"most of it").unwrap();

        let (frames, phase) = terminal_phase(
            None,
            false,
            Some("wgpu error: Validation Error\nCaused by: Parent device is lost".into()),
            120,
            120,
            &staging,
            &output,
        );

        let ExportPhase::Failed(message) = phase else {
            panic!("a lost device must not report Done, got {phase:?}");
        };
        assert_eq!(frames, 0);
        assert!(
            message.contains("Parent device is lost"),
            "the recorded reason is the only record of what died: {message}"
        );
        assert!(
            message.contains("graphics device was lost"),
            "and it must read as a driver problem, not a project one: {message}"
        );
        assert!(
            !output.exists(),
            "a lost export must not be committed to the requested path"
        );

        std::fs::remove_dir_all(&dir).ok();
    }

    /// "It said Done and there is no file" is worse than an honest failure, so a
    /// rename that fails has to be the failure it looks like. The destination being
    /// a directory is a stand-in for anything that makes the move impossible.
    #[test]
    fn a_finished_export_that_cannot_be_moved_is_reported_as_a_failure() {
        let dir = scratch_dir("rename_fails");
        let output = dir.join("movie.mp4");
        std::fs::create_dir(dir.join("movie.mp4")).unwrap();
        let staging = incomplete_path(&output);
        std::fs::write(&staging, b"complete but stuck").unwrap();

        let (frames, phase) = terminal_phase(None, false, None, 120, 120, &staging, &output);

        let ExportPhase::Failed(message) = phase else {
            panic!("a failed rename must not report Done, got {phase:?}");
        };
        assert_eq!(frames, 0);
        assert!(
            message.contains("could not be moved"),
            "the message must say what failed: {message}"
        );
        assert!(
            staging.is_file(),
            "the encoded file survives a failed rename; say where it is"
        );
        assert!(message.contains(&format!("{staging:?}")));

        std::fs::remove_dir_all(&dir).ok();
    }

    /// Reaching the end with no file at all is a failure too, and must not point at
    /// a partial file that does not exist.
    #[test]
    fn an_export_that_wrote_no_file_does_not_claim_one() {
        let dir = scratch_dir("no_file");
        let output = dir.join("movie.mp4");
        let staging = incomplete_path(&output);

        let (frames, phase) = terminal_phase(None, false, None, 120, 120, &staging, &output);

        let ExportPhase::Failed(message) = phase else {
            panic!("no output file must not report Done, got {phase:?}");
        };
        assert_eq!(frames, 0);
        assert!(
            !message.contains("The unfinished file is at"),
            "nothing was written, so nothing may be pointed at: {message}"
        );

        let (_, phase) = terminal_phase(
            Some("encoder died".into()),
            false,
            None,
            3,
            9,
            &staging,
            &output,
        );
        let ExportPhase::Failed(message) = phase else {
            panic!("expected a failure, got {phase:?}");
        };
        assert!(
            !message.contains("The unfinished file is at"),
            "the same rule on the error path: {message}"
        );

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn master_export_processing_preserves_length_for_legacy_chain() {
        let input_left: Vec<f32> = (0..4097).map(|i| i as f32 * 0.0001).collect();
        let input_right: Vec<f32> = input_left.iter().map(|sample| -*sample).collect();

        let (left, right) = process_master_audio_effects(
            &AudioEffectChainConfig::legacy_default_master(),
            &input_left,
            &input_right,
        )
        .unwrap();

        assert_eq!(left.len(), input_left.len());
        assert_eq!(right.len(), input_right.len());
        assert!(left.iter().all(|sample| sample.is_finite()));
        assert!(right.iter().all(|sample| sample.is_finite()));
    }

    #[test]
    fn master_export_processing_rejects_mismatched_stereo_lengths() {
        let result =
            process_master_audio_effects(&AudioEffectChainConfig::default(), &[0.0, 1.0], &[0.0]);

        assert!(result.is_err());
    }

    #[test]
    fn master_export_stream_matches_direct_chain_across_legal_partitions() {
        let mut config = AudioEffectChainConfig::default();
        config
            .add(crate::audio::effects::AudioEffectKind::Delay)
            .unwrap();
        let input_left: Vec<f32> = (0..5000)
            .map(|index| ((index as f32) * 0.013).sin() * 0.2)
            .collect();
        let input_right: Vec<f32> = input_left.iter().rev().copied().collect();

        let (export_left, export_right) =
            process_master_audio_effects(&config, &input_left, &input_right).unwrap();

        let mut direct = AudioEffectChain::prepare(&config, ProcessSpec::internal()).unwrap();
        let mut expected_left = Vec::new();
        let mut expected_right = Vec::new();
        let mut discard = direct.latency_frames();
        let mut offset = 0;
        for block_size in [1, 257, 1024, 2048, 511, 89] {
            if offset >= input_left.len() {
                break;
            }
            let count = (input_left.len() - offset).min(block_size);
            let mut left = input_left[offset..offset + count].to_vec();
            let mut right = input_right[offset..offset + count].to_vec();
            direct.process(&mut left, &mut right);
            let skip = discard.min(count);
            discard -= skip;
            expected_left.extend_from_slice(&left[skip..]);
            expected_right.extend_from_slice(&right[skip..]);
            offset += count;
        }
        while offset < input_left.len() {
            let count = (input_left.len() - offset).min(2048);
            let mut left = input_left[offset..offset + count].to_vec();
            let mut right = input_right[offset..offset + count].to_vec();
            direct.process(&mut left, &mut right);
            let skip = discard.min(count);
            discard -= skip;
            expected_left.extend_from_slice(&left[skip..]);
            expected_right.extend_from_slice(&right[skip..]);
            offset += count;
        }
        let mut remaining_tail = direct.tail_frames();
        while remaining_tail > 0 {
            let count = remaining_tail.min(2048);
            let mut left = vec![0.0; count];
            let mut right = vec![0.0; count];
            direct.process(&mut left, &mut right);
            let skip = discard.min(count);
            discard -= skip;
            expected_left.extend_from_slice(&left[skip..]);
            expected_right.extend_from_slice(&right[skip..]);
            remaining_tail -= count;
        }

        assert_eq!(export_left.len(), expected_left.len());
        assert_eq!(export_right.len(), expected_right.len());
        for (actual, expected) in export_left.iter().zip(&expected_left) {
            assert!((actual - expected).abs() <= 1e-6);
        }
        for (actual, expected) in export_right.iter().zip(&expected_right) {
            assert!((actual - expected).abs() <= 1e-6);
        }
    }

    /// The rule that decides whether a file that looks finished may be handed to the user: while
    /// a worker is still out there, the container is not touched at all.
    ///
    /// The closure stands in for the muxer and records whether it was called, which is the only
    /// way to show the trailer was skipped because a thread might still write - as opposed to the
    /// write having been attempted and having failed. The two produce the same outcome for the
    /// user and very different files on disk.
    #[test]
    fn a_detached_worker_means_the_container_is_not_written_to() {
        let mut closed = false;
        let reason = close_container(&[WorkerRole::Video, WorkerRole::Audio], || {
            closed = true;
            Ok(())
        })
        .expect_err("a worker that is still running is not a finished export");

        assert!(
            !closed,
            "the container was not counted, finalised or closed; a trailer written here would be \
             the end of a file another thread may still append to"
        );
        assert!(
            reason.contains("video encoder") && reason.contains("audio encoder"),
            "the reason the user gets should name who is still out there: {reason}"
        );
    }

    /// The control for the test above: with every worker accounted for, the decision is the
    /// container's, its success is the export's success, and its failure is reported unchanged.
    #[test]
    fn a_teardown_with_nothing_detached_leaves_the_decision_to_the_container() {
        let mut calls = 0;
        let outcome = close_container(&[], || {
            calls += 1;
            Ok(())
        });
        assert!(
            outcome.is_ok(),
            "a container that closed is a closed export: {outcome:?}"
        );
        assert_eq!(calls, 1, "and it is asked exactly once");

        let reason = close_container(&[], || Err("muxer finalise failed: Trailer(-54)".into()))
            .expect_err("a trailer that failed is a failed export");
        assert!(
            reason.contains("Trailer(-54)"),
            "the container's own reason must survive to the user: {reason}"
        );
    }

    /// A cancelled export with a worker that never returns (issue #25).
    ///
    /// The workers are fakes: a real encoder cannot be made to park inside a driver call on
    /// demand, and the production code has no fault hook for it. What is under test is the
    /// coordinator's teardown - the bounded stop signal, the bounded waits, the detach, and the
    /// terminal failure built from it - and that is exactly what `stop_workers` is. The grace is
    /// a parameter so these tests can use a few dozen milliseconds instead of the production
    /// ten seconds; every wait is also bounded by a hard ceiling so a regression that parks the
    /// teardown fails the test instead of hanging the suite.
    mod cancelled_workers {
        use super::super::{
            detached_worker_message, incomplete_path, stop_workers, terminal_phase,
            DetachedRegistry, ExportPhase, StoppedWorker, Worker, WorkerOutcome, WorkerRole,
            CANCELLED_WORKER_GRACE,
        };
        use crate::export::progress::ExportControl;
        use crate::export::queue::{EncoderQueue, QueueItem, QUEUE_DEPTH};
        use crate::export::renderer::RawFrame;
        use std::path::Path;
        use std::sync::mpsc;
        use std::sync::Arc;
        use std::time::{Duration, Instant};

        const STAGING: &str = "C:/out/movie.incomplete.mp4";

        /// How long a test waits before declaring that the code under test never came back.
        /// The grace these tests pass in is much shorter, so hitting this means the teardown
        /// blocked rather than giving up.
        const BOUND: Duration = Duration::from_secs(2);

        /// Stands in for `CANCELLED_WORKER_GRACE`; that value is a policy choice, not a
        /// measurement, and it is too long to spend per test.
        const TEST_GRACE: Duration = Duration::from_millis(80);

        fn staging() -> &'static Path {
            Path::new(STAGING)
        }

        /// A worker that stays inside its closure until the test drops or signals the returned
        /// sender - a worker parked in a driver call, as far as the coordinator can tell.
        fn parked_worker(role: WorkerRole) -> (Worker, mpsc::Sender<()>) {
            let (release_tx, release_rx) = mpsc::channel::<()>();
            let worker = Worker::spawn(role, staging(), move || {
                let _ = release_rx.recv();
                Ok(())
            })
            .expect("spawn the fake worker");
            (worker, release_tx)
        }

        /// A worker that comes back normally after `delay`: a slow frame or a flush in flight.
        fn slow_worker(role: WorkerRole, delay: Duration) -> Worker {
            Worker::spawn(role, staging(), move || {
                std::thread::sleep(delay);
                Ok(())
            })
            .expect("spawn the fake worker")
        }

        /// A queue no worker is draining: the stop signal cannot be delivered into it.
        fn full_queue() -> Arc<EncoderQueue> {
            let queue = Arc::new(EncoderQueue::new());
            let control = ExportControl::new();
            for index in 0..QUEUE_DEPTH {
                queue
                    .push(
                        QueueItem::Frame(RawFrame {
                            frame_index: index,
                            pts: 0,
                            data: vec![0u8; 8],
                        }),
                        &control,
                    )
                    .expect("the queue has room until its depth is reached");
            }
            queue
        }

        fn wait_until_clear(registry: &DetachedRegistry) -> bool {
            let started = Instant::now();
            while registry.reason().is_some() && started.elapsed() < BOUND {
                std::thread::sleep(Duration::from_millis(5));
            }
            registry.reason().is_none()
        }

        /// Run `stop_workers` on a helper thread and hand back its result, or fail after `BOUND`.
        ///
        /// This is the call that used to park forever - a blocking `queue.finish()` on a full
        /// queue, then a `join` on a worker inside a driver call - so running it on the test
        /// thread would turn a regression in the teardown into a hung suite instead of a failed
        /// test.
        ///
        /// On the timeout path everything the parked call could be waiting on is released before
        /// the panic: the fake workers, and the queue, whose `close` drops the receiver and so
        /// wakes a `finish` blocked on a slot that will never free. Otherwise the failure would
        /// inherit the very hang it is reporting.
        ///
        /// `release` is handed back so a test can still decide when a parked worker returns.
        fn stop_workers_under_test(
            queue: Arc<EncoderQueue>,
            workers: Vec<Worker>,
            control: ExportControl,
            grace: Duration,
            registry: Arc<DetachedRegistry>,
            release: Vec<mpsc::Sender<()>>,
        ) -> (Vec<StoppedWorker>, Vec<mpsc::Sender<()>>) {
            let (result_tx, result_rx) = mpsc::channel();
            let releasable_queue = Arc::clone(&queue);
            let helper = std::thread::Builder::new()
                .name("teardown-under-test".into())
                .spawn(move || {
                    let stopped = stop_workers(&queue, workers, &control, grace, &registry);
                    let _ = result_tx.send(stopped);
                })
                .expect("spawn the teardown helper thread");
            match result_rx.recv_timeout(BOUND) {
                Ok(stopped) => (stopped, release),
                Err(error) => {
                    drop(release);
                    releasable_queue.close();
                    // Give the released workers, the queue and the helper the same bound to
                    // unwind, so a failure here leaves no thread behind to confuse the next test.
                    let _ = result_rx.recv_timeout(BOUND);
                    let _ = helper.join();
                    panic!(
                        "`stop_workers` did not return within {BOUND:?} ({error}) - the \
                         teardown is blocking instead of giving up on a worker that never \
                         stopped, which is the bug these tests exist to catch"
                    );
                }
            }
        }

        /// A control that has already been pressed, which is the case the grace was written for.
        fn cancelled() -> ExportControl {
            let control = ExportControl::new();
            control.cancel();
            control
        }

        /// The symptom this exists to end: with a worker parked inside a driver call, Cancel
        /// used to leave the window on "Cancelling..." forever, because dispatch stopped at the
        /// joins and never reported an ending. The teardown must come back inside the grace and
        /// name the worker it left running, so dispatch can report a terminal phase.
        #[test]
        fn a_cancelled_teardown_gives_up_on_parked_workers_and_names_them() {
            let registry = Arc::new(DetachedRegistry::new());
            let queue = Arc::new(EncoderQueue::new());
            let (video, video_release) = parked_worker(WorkerRole::Video);
            let (audio, audio_release) = parked_worker(WorkerRole::Audio);

            let started = Instant::now();
            let (stopped, release) = stop_workers_under_test(
                queue,
                vec![video, audio],
                cancelled(),
                TEST_GRACE,
                Arc::clone(&registry),
                vec![video_release, audio_release],
            );
            let elapsed = started.elapsed();

            assert!(
                elapsed >= TEST_GRACE,
                "the workers are parked, so the wait must last the grace: {elapsed:?}"
            );
            assert_eq!(stopped.len(), 2);
            for worker in &stopped {
                assert!(
                    matches!(worker.outcome, WorkerOutcome::Detached),
                    "{:?} should have been detached, not reported as finished",
                    worker.role.label()
                );
            }
            let reason = registry
                .reason()
                .expect("detaching must block a new export until the workers exit");
            assert!(
                reason.contains("video encoder") && reason.contains("audio encoder"),
                "the refusal must name both parked workers: {reason}"
            );
            assert!(
                reason.contains("movie.incomplete.mp4"),
                "and the file they may still hold: {reason}"
            );

            // Let the fake workers finish: the block has to clear on its own when their
            // closures return, which is the only proof that nothing else keeps it alive.
            drop(release);
            assert!(
                wait_until_clear(&registry),
                "the refusal did not clear after the workers returned"
            );
        }

        /// A worker that never returns, plus a Cancel pressed after the teardown had already
        /// started (issue #25, the half of it that outlived the first fix).
        ///
        /// The first fix read the cancel flag once, before the first wait. That covers a user who
        /// presses Cancel while frames are still moving, and misses a user who presses it while
        /// the last frames are being flushed - which is where a wedged encoder actually sits,
        /// because the end of an H.264 stream is a driver call. From the press onward the window
        /// was back to "Cancelling..." with no ending, exactly the symptom #25 was filed for.
        ///
        /// The control is in the same test rather than a second one: until the press, nothing may
        /// have been detached and nothing may have returned. A change that simply bounded the
        /// wait whether or not the user cancelled would pass everything after the press and fail
        /// that, which is the difference #28 exists to keep: a slow finalisation is not a hung one.
        #[test]
        fn a_cancel_that_arrives_while_the_teardown_is_waiting_ends_the_export() {
            let registry = Arc::new(DetachedRegistry::new());
            let queue = Arc::new(EncoderQueue::new());
            let (video, video_release) = parked_worker(WorkerRole::Video);
            let (audio, audio_release) = parked_worker(WorkerRole::Audio);
            let release = vec![video_release, audio_release];
            let control = ExportControl::new();

            let (result_tx, result_rx) = mpsc::channel();
            let queue_for_helper = Arc::clone(&queue);
            let registry_for_helper = Arc::clone(&registry);
            let control_for_helper = control.clone();
            let helper = std::thread::Builder::new()
                .name("late-cancel-under-test".into())
                .spawn(move || {
                    let stopped = stop_workers(
                        &queue_for_helper,
                        vec![video, audio],
                        &control_for_helper,
                        TEST_GRACE,
                        &registry_for_helper,
                    );
                    let _ = result_tx.send(stopped);
                })
                .expect("spawn the teardown helper thread");

            // Long enough that the teardown is inside its wait for certain - the steps are
            // `TEARDOWN_POLL`, far shorter than this - and short enough to be unmistakably before
            // the grace the press is supposed to start.
            std::thread::sleep(TEST_GRACE);
            assert!(
                result_rx.recv_timeout(Duration::from_millis(1)).is_err(),
                "the teardown finished without being cancelled, so nothing here can show that a \
                 cancel is what ends it"
            );
            assert!(
                registry.reason().is_none(),
                "nothing had been cancelled, so nothing may have been detached yet"
            );

            let pressed = Instant::now();
            control.cancel();
            let stopped = match result_rx.recv_timeout(BOUND) {
                Ok(stopped) => stopped,
                Err(error) => {
                    drop(release);
                    queue.close();
                    let _ = result_rx.recv_timeout(BOUND);
                    let _ = helper.join();
                    panic!(
                        "the teardown did not end after the cancel ({error}) - the cancel flag \
                         is still only read before the first wait, so a press during the \
                         end-of-stream flush leaves the export with no ending"
                    )
                }
            };
            let since_press = pressed.elapsed();

            assert!(
                since_press >= TEST_GRACE,
                "the grace runs from the press, so it cannot have ended sooner: {since_press:?}"
            );
            assert!(
                since_press < BOUND / 2,
                "one grace from the press, not a wait per step: {since_press:?}"
            );
            assert!(
                stopped
                    .iter()
                    .all(|worker| matches!(worker.outcome, WorkerOutcome::Detached)),
                "both workers are parked, so both must be reported as left running"
            );
            assert!(
                registry.reason().is_some(),
                "two workers are still running, so a new export must be refused"
            );

            drop(release);
            assert!(
                wait_until_clear(&registry),
                "the refusal did not clear after the workers returned"
            );
        }

        /// A full queue and workers that never read must not turn one grace into several. The
        /// stop signal and both joins share one deadline, so a deadline that has already passed
        /// detaches at once rather than waiting a grace per step.
        ///
        /// The full queue is the half that used to park first: the stop signal was a blocking
        /// `send`, so with every slot taken and nobody reading, the dispatch thread never even
        /// reached the joins.
        #[test]
        fn a_full_queue_and_parked_workers_share_one_deadline() {
            let registry = Arc::new(DetachedRegistry::new());
            let queue = full_queue();
            let (video, video_release) = parked_worker(WorkerRole::Video);
            let (audio, audio_release) = parked_worker(WorkerRole::Audio);

            let started = Instant::now();
            let (stopped, release) = stop_workers_under_test(
                queue,
                vec![video, audio],
                cancelled(),
                Duration::ZERO,
                Arc::clone(&registry),
                vec![video_release, audio_release],
            );
            let elapsed = started.elapsed();

            assert!(
                elapsed < BOUND,
                "a zero grace means no waiting at any step: {elapsed:?}"
            );
            assert!(
                stopped
                    .iter()
                    .all(|worker| matches!(worker.outcome, WorkerOutcome::Detached)),
                "an unfillable queue must not turn the workers into false successes"
            );
            assert!(
                registry.reason().is_some(),
                "both workers are still running, so a new export must be refused"
            );
            drop(release);
        }

        /// The limit applies only after Cancel. An export that ran to the end waits for a slow
        /// worker however long it takes, so a slow flush is never reported as a hung one.
        #[test]
        fn an_uncancelled_teardown_waits_for_a_slow_worker_past_the_grace() {
            let registry = Arc::new(DetachedRegistry::new());
            let queue = Arc::new(EncoderQueue::new());
            // Longer than the grace passed in: if the deadline were applied without a cancel,
            // this worker would be detached instead of joined.
            let delay = TEST_GRACE * 4;
            let video = slow_worker(WorkerRole::Video, delay);
            let audio = slow_worker(WorkerRole::Audio, Duration::ZERO);

            let started = Instant::now();
            let (stopped, _nothing_to_release) = stop_workers_under_test(
                queue,
                vec![video, audio],
                ExportControl::new(),
                TEST_GRACE,
                Arc::clone(&registry),
                vec![],
            );

            assert!(
                started.elapsed() >= delay,
                "the slow worker must have been waited for: {:?} < {delay:?}",
                started.elapsed()
            );
            for worker in &stopped {
                assert!(
                    matches!(worker.outcome, WorkerOutcome::Clean),
                    "{:?} returned on its own, so it must be joined and not detached",
                    worker.role.label()
                );
            }
            assert!(
                registry.reason().is_none(),
                "nothing was detached, so nothing may block a new export"
            );
        }

        /// A worker that fails, or panics, is still joined: it dropped its completion sender, so
        /// its own reason reaches the coordinator and it does not consume the grace. Detaching
        /// is only for a worker that is genuinely still running.
        #[test]
        fn a_failed_or_panicking_worker_is_joined_and_keeps_its_reason() {
            let registry = Arc::new(DetachedRegistry::new());
            let queue = Arc::new(EncoderQueue::new());
            let failing = Worker::spawn(WorkerRole::Video, staging(), || {
                Err("encoder said no".to_string())
            })
            .expect("spawn the failing fake worker");
            let panicking = Worker::spawn(WorkerRole::Audio, staging(), || {
                panic!("boom");
            })
            .expect("spawn the panicking fake worker");

            let grace = TEST_GRACE * 4;
            let (stopped, _nothing_to_release) = stop_workers_under_test(
                queue,
                vec![failing, panicking],
                cancelled(),
                grace,
                Arc::clone(&registry),
                vec![],
            );

            match &stopped[0].outcome {
                WorkerOutcome::Failed(message) => assert_eq!(
                    message, "encoder said no",
                    "the worker's own reason must be what the coordinator reports"
                ),
                other => panic!("a failed worker must be joined, got {other:?}"),
            }
            match &stopped[1].outcome {
                WorkerOutcome::Failed(message) => assert!(
                    message.contains("audio encoder worker panicked") && message.contains("boom"),
                    "the panic message must survive: {message}"
                ),
                other => panic!("a panicking worker must be joined, got {other:?}"),
            }
            assert!(
                registry.reason().is_none(),
                "neither worker is still running, so neither may block a new export"
            );
        }

        /// The ending the dispatch thread reports on its own when it detached a worker: a
        /// terminal failure naming the worker, with the partial left at the staging name and
        /// never committed to the path the user asked for.
        #[test]
        fn a_detached_worker_ends_the_export_as_a_failure_and_never_commits_the_file() {
            let dir = std::env::temp_dir().join("nexir_export_detached_terminal");
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            let output = dir.join("movie.mp4");
            let staging = incomplete_path(&output);
            std::fs::write(&staging, b"partial").unwrap();

            let message = detached_worker_message(WorkerRole::Video, CANCELLED_WORKER_GRACE);
            // Cancel was requested too: the error has to win over the plain cancel, or the user
            // would be told the export was cancelled while a worker is still running.
            let (frames, phase) =
                terminal_phase(Some(message), true, None, 4, 100, &staging, &output);

            let ExportPhase::Failed(reported) = &phase else {
                panic!("a detached worker must end as Failed, got {phase:?}");
            };
            assert!(
                reported.contains("video encoder did not respond"),
                "the failure must name the worker that did not respond: {reported}"
            );
            assert!(
                reported.contains("10s"),
                "it must say how long the user actually waited: {reported}"
            );
            assert!(
                reported.contains("cannot be played"),
                "nothing wrote the trailer, so the partial must not be implied to be usable: \
                 {reported}"
            );
            assert!(
                reported.to_lowercase().contains("restart nexir"),
                "and it must say how the user gets out of it: {reported}"
            );
            assert!(
                reported.contains("movie.incomplete.mp4"),
                "and where the partial file is: {reported}"
            );
            assert_eq!(
                frames, 0,
                "no frame count is claimed for an unfinished export"
            );
            assert!(
                !output.exists(),
                "the partial must never be committed to the requested path"
            );
            assert!(
                staging.is_file(),
                "the partial stays at its staging name: {staging:?}"
            );

            std::fs::remove_dir_all(&dir).ok();
        }
    }
}
