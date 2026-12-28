use crate::audio::effects::{AudioEffectChain, AudioEffectChainConfig, ProcessSpec};
use crate::audio::ffi::avresample::{swr_free, SwrContext};
use crate::export::audio_encoder::AudioMuxEncoder;
use crate::export::job::ExportJob;
use crate::export::muxer::Muxer;
use crate::export::partitioner::SegmentPartitioner;
use crate::export::progress::{
    progress_channel, ExportDispatch, ExportPhase, ProgressReceiver, ProgressSender,
};
use crate::export::queue::{EncoderQueue, QueueItem};
use crate::export::renderer::{ExportRenderer, RenderError};
use crate::export::video_encoder::{VideoEncoder, VideoEncoderBackend};
use crate::interop::capability::InteropCapability;
use crate::interop::cuda_context::CudaContext;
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
use std::sync::Arc;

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
            crate::export::renderer::ExportBackend::GpuNvenc {
                video_enc: video_enc_opt.take().unwrap(),
                muxer: Arc::clone(&muxer),
                nv12,
            }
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

        // Spawn encoder thread (video) if FfmpegEncoder is active. The dispatch
        // coordinator joins this worker before finalising the shared muxer.
        let video_handle = if !is_gpu {
            let video_enc = video_enc_opt.take().unwrap();
            let muxer_for_video = Arc::clone(&muxer);
            let prog_tx_video = prog_tx.clone();
            Some(
                std::thread::Builder::new()
                    .name("ve-encoder".into())
                    .spawn(move || {
                        Self::encoder_thread(queue_clone, video_enc, muxer_for_video, prog_tx_video)
                    })
                    .map_err(ExportError::ThreadSpawn)?,
            )
        } else {
            None
        };

        // Spawn audio encode thread — decodes audio from source clips and muxes it.
        let job_clone2 = Arc::clone(&self.job);
        let muxer_for_audio = Arc::clone(&muxer);
        let timeline_audio = Arc::clone(&self.timeline);
        let tracks_audio = Arc::clone(&self.tracks);
        let sources_audio = Arc::clone(&self.sources);
        let prog_tx_audio = prog_tx.clone();
        let master_audio_effects = self.master_audio_effects.clone();
        let audio_handle = std::thread::Builder::new()
            .name("ve-audio-enc".into())
            .spawn(move || {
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

                // The CPU encoder must always be released, including render errors,
                // cancellation, and panics. A failed worker may already be gone.
                queue.finish();

                let mut first_error = None;
                // Set when the render stopped only because the encoder worker had gone. See
                // the join below, which prefers the worker's own reason over this message.
                let mut render_stopped_at_dead_worker = false;
                let mut renderer = match render_result {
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

                if is_gpu {
                    if let Some(renderer) = renderer.as_mut() {
                        if let crate::export::renderer::ExportBackend::GpuNvenc {
                            ref mut video_enc,
                            ..
                        } = renderer.backend
                        {
                            let mut mux_error = None;
                            let mut sink = |pkt: *mut crate::io::ffi::avutil::AVPacket| {
                                if mux_error.is_none() {
                                    if let Err(e) = muxer_for_dispatch.write_packet(pkt, true) {
                                        mux_error =
                                            Some(format!("NVENC flush mux write failed: {e:?}"));
                                    }
                                }
                            };
                            if let Err(e) = video_enc.flush(&mut sink) {
                                first_error
                                    .get_or_insert_with(|| format!("NVENC flush failed: {e:?}"));
                            }
                            if let Some(e) = mux_error {
                                first_error.get_or_insert(e);
                            }
                        }
                    }
                } else if let Some(handle) = video_handle {
                    let video_result = match handle.join() {
                        Ok(result) => result,
                        Err(payload) => Err(format!(
                            "video worker panicked: {}",
                            Self::panic_message(payload)
                        )),
                    };
                    if let Err(e) = video_result {
                        if render_stopped_at_dead_worker {
                            // The render could only say the worker had gone; this is the
                            // reason the worker gave for going, and it is the one worth
                            // reporting. It replaces rather than joins the list because
                            // `first_error` is exactly that render message here, and the two
                            // describe one failure seen from either end of the queue.
                            first_error = Some(e);
                        } else {
                            first_error.get_or_insert(e);
                        }
                    }
                } else {
                    first_error.get_or_insert_with(|| "missing CPU video worker".to_string());
                }

                let audio_result = match audio_handle.join() {
                    Ok(result) => result,
                    Err(payload) => Err(format!(
                        "audio worker panicked: {}",
                        Self::panic_message(payload)
                    )),
                };
                if let Err(e) = audio_result {
                    first_error.get_or_insert(e);
                }

                let (video_packets, audio_packets) = muxer_for_dispatch.packet_stats();
                log::info!(
                    "[export] encoded packets: video={video_packets}, audio={audio_packets}"
                );
                if let Err(e) = muxer_for_dispatch.finalise_sync() {
                    first_error.get_or_insert_with(|| format!("muxer finalise failed: {e:?}"));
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
    use super::{commit_output, describe_failure, incomplete_path, terminal_phase, ExportPhase};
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
}
