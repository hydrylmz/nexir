// src/export/renderer.rs

use crate::export::job::ExportJob;
use crate::export::partitioner::ExportSegment;
use crate::export::progress::{ExportControl, ExportPhase, ProgressSender};
use crate::export::queue::{EncoderQueue, PushFailed, QueueItem, SlotGate, SlotWaitFailed};
use crate::export::readback::FrameReadback;
use crate::interop::encode_interop::Nv12SlotViews;
use crate::interop::nv12_encode::Nv12EncodeNode;
use crate::render::compute::ComputePipelineCache;
use crate::render::device::GpuDevice;
use crate::render::frame_state::FrameState;
use crate::render::graph::{CompiledGraph, RenderGraphCompiler};
use crate::render::nodes::chroma_key::{ChromaKeyNode, ChromaKeyParams};
use crate::render::nodes::color_correction::{ColorCorrectionNode, ColorCorrectionParams};
use crate::render::nodes::composite::CompositeNode;
use crate::render::nodes::gaussian_blur::{BlurParams, BlurPassNode};
use crate::render::nodes::sharpen::{SharpenNode, SharpenParams};
use crate::render::nodes::tonemap::{
    GamutConversion, InputTransferFn, ToneMapMode, ToneMapNode, ToneMapPushConstants,
};
use crate::render::nodes::vignette::{VignetteNode, VignetteParams};
use crate::render::nodes::yuv_to_rgb::YuvToRgbNode;
use crate::render::nodes::yuv_upload::YuvUploadNode;
use crate::render::resource::ResourceId;
use crate::render::shader::registry::ShaderRegistry;
use crate::render::still_image::StillImageCache;
use crate::render::text_cache::{self, TextCache, TextKey};
use crate::scheduler::frame_scheduler::FrameScheduler;
use crate::timeline::ids::SourceId;
use crate::timeline::source::{is_still_image_path, DecodedFrameMeta, SourceRegistry};
use crate::timeline::store::TimelineStore;
use crate::timeline::track::TrackList;
use std::sync::Arc;

pub enum ExportBackend {
    Cpu {
        readback: FrameReadback,
    },
    /// Zero-copy NVENC: this thread writes NV12 into buffers the encoder worker owns.
    ///
    /// There is no encoder handle here, on purpose. `EncodeInterop` — the session, the
    /// registered resources, the bitstream buffers, the completion events — lives on the
    /// worker thread, which is what puts a hung `nvEncEncodePicture` under the same cancel
    /// deadline and detach rules as the CPU encoder worker
    /// ([`crate::export::engine`]). What is left for this thread is the two things that
    /// are not driver state: where to write, and when it is allowed to.
    GpuNvenc {
        /// Where to write: the NV12 destination buffer per pipeline slot, plus the pitch
        /// the NVENC registration declared.
        slots: Nv12SlotViews,
        /// When it is allowed to: a slot may be written again only once the encoder worker
        /// has said NVENC finished reading it. See [`crate::export::queue::slot_gate`].
        gate: SlotGate,
        /// RGB → NV12 conversion, writing straight into the NVENC input buffer.
        ///
        /// Replaced `Abgr10RepackNode` in P1.9 step 3: converting here rather than
        /// handing NVENC packed RGB is what removes the driver's BT.601-only
        /// RGB→YUV step, and therefore what lets a BT.709 job use zero-copy at all
        /// (see `ExportJob::nvenc_zero_copy_is_colour_safe`).
        nv12: Nv12EncodeNode,
    },
}

/// Minimum binding-array size passed to CompositeNode — avoids creating
/// a zero-slot layout when the frame has no clips.
const MIN_COMPOSITE_SLOTS: u32 = 1;

/// Describes the set of active clips for a frame.  When this changes between
/// frames the render graph must be recompiled (different clip dimensions →
/// different texture sizes → different pipeline bind groups).
#[derive(Clone, PartialEq, Debug)]
struct ClipSignature {
    source_id: SourceId,
    clip_width: u32,
    clip_height: u32,
    /// Pixel layout and colour of the frame currently in this clip's slot.
    ///
    /// P1.6 — the signature keys off the DECODED metadata, not the container's,
    /// and includes it in full.  Both halves matter: a clip whose colour or bit
    /// depth changes mid-timeline (a source with per-frame metadata, or a decoder
    /// that switched to a swscale fallback) needs a recompile, because
    /// `YuvToRgbNode` bakes the conversion in at construction time.
    frame_meta: DecodedFrameMeta,
    /// True when this clip is a still image (PNG/JPEG/etc).  Still images use
    /// `StillImageUploadNode` instead of `YuvUploadNode → YuvToRgbNode`, so a
    /// change in this flag must trigger graph recompilation.
    is_still_image: bool,
    /// The text clip's raster identity, or `None` when the clip is not text.
    ///
    /// In the signature for the same reason `is_still_image` is: the graph
    /// shape differs (a `TextUploadNode` instead of `YuvUploadNode →
    /// YuvToRgbNode`), and the raster itself is baked into the upload node's
    /// staging buffer at graph-compile time. Editing the words, colour, stroke
    /// or padding without changing the pixel size would otherwise keep serving
    /// the cached graph and render the OLD glyphs for the rest of the clip.
    text: Option<TextKey>,
    /// True when this clip's frame arrived already in GPU textures (G2c/G2d).
    ///
    /// **In the signature because the graph SHAPE differs**: an interop clip has no
    /// `YuvUploadNode` at all and its `YuvToRgbNode` reads two imported resources
    /// rather than two pooled ones. A source that falls back to the CPU path
    /// mid-timeline — one failed `cuMemcpy2DAsync`, or a mid-stream switch to a
    /// 10-bit segment — therefore needs a recompile, and without this the cached
    /// graph would keep importing planes the frame no longer binds, which
    /// `resolve_resources` turns into a panic naming the resource.
    is_interop: bool,
    effects: crate::timeline::transform::ClipEffects,
}

pub struct ExportRenderer {
    device: Arc<GpuDevice>,
    scheduler: Arc<FrameScheduler>,
    pub backend: ExportBackend,
    job: Arc<ExportJob>,
    timeline: Arc<std::sync::RwLock<TimelineStore>>,
    tracks: Arc<std::sync::RwLock<TrackList>>,
    sources: Arc<std::sync::RwLock<SourceRegistry>>,
    shaders: Arc<ShaderRegistry>,
    compute_cache: Arc<ComputePipelineCache>,

    /// Cache for still-image CPU decoding + GPU staging buffers.
    still_image_cache: StillImageCache,

    /// Cache for rasterized text + GPU staging buffers, shared with the preview
    /// through [`text_cache::add_text_source_node`].
    text_cache: TextCache,

    /// Current compiled render graph (None before first frame).
    cached_graph: Option<CompiledGraph>,
    /// Clip signatures that the current cached graph was built for.
    cached_sig: Vec<ClipSignature>,
    /// Indices of the YuvUploadNodes inside the cached graph (one per YUV clip).
    /// Still-image and text clips do not have an entry here — their upload node
    /// writes its staging buffer at load time and is a no-op during
    /// `upload_frame_data`.
    upload_indices: Vec<Option<usize>>,

    pub frames_done: usize,
}

impl ExportRenderer {
    pub fn new(
        device: Arc<GpuDevice>,
        scheduler: Arc<FrameScheduler>,
        job: Arc<ExportJob>,
        timeline: Arc<std::sync::RwLock<TimelineStore>>,
        tracks: Arc<std::sync::RwLock<TrackList>>,
        sources: Arc<std::sync::RwLock<SourceRegistry>>,
        shaders: Arc<ShaderRegistry>,
        compute_cache: Arc<ComputePipelineCache>,
        backend: ExportBackend,
    ) -> Self {
        log::info!(
            "[export] ExportRenderer::new — canvas {}x{}, {} total frames",
            job.width,
            job.height,
            job.total_frames()
        );

        Self {
            device,
            scheduler,
            backend,
            job,
            timeline,
            tracks,
            sources,
            shaders,
            compute_cache,
            still_image_cache: StillImageCache::default(),
            text_cache: TextCache::default(),
            cached_graph: None,
            cached_sig: Vec::new(),
            upload_indices: Vec::new(),
            frames_done: 0,
        }
    }

    /// Compute the clip signature for `frame`, consulting the source registry
    /// to detect still images.
    fn signature(frame: &FrameState, sources: &SourceRegistry) -> Vec<ClipSignature> {
        frame
            .clips
            .iter()
            .map(|c| {
                let is_still = sources
                    .path(c.source_id)
                    .map(|p| is_still_image_path(p.as_ref()))
                    .unwrap_or(false);
                ClipSignature {
                    source_id: c.source_id,
                    clip_width: c.clip_width,
                    clip_height: c.clip_height,
                    // Straight from the decoder — see the field's comment for why
                    // this is not read from `sources.video_info()`.
                    frame_meta: c.frame_meta,
                    is_still_image: is_still,
                    // Keyed from the clip kind, not the source path: a text
                    // clip's source is the shared `nexir://internal/text`
                    // pseudo-path like every other text clip, so the path alone
                    // says nothing about what the raster looks like.
                    text: TextKey::from_kind(&c.kind),
                    is_interop: c.is_interop(),
                    effects: c.effects,
                }
            })
            .collect()
    }

    /// Compile (or reuse the cached) render graph for the active clips in `frame`.
    ///
    /// Recompilation happens when the active clips, their dimensions, their
    /// still-image flags, or their effect settings change. Within a stable
    /// clip span the graph is reused every frame.
    ///
    /// Still-image clips (PNG, JPEG, etc.) bypass the YUV pipeline entirely:
    /// a `StillImageUploadNode` copies the pre-decoded Rgba16Float staging
    /// buffer directly into the composite input texture, avoiding the green-box
    /// artefact that the YUV path produces for non-YUV pixel data.
    ///
    /// Text clips bypass it the same way, through
    /// [`text_cache::add_text_source_node`] — the call the preview makes — and
    /// their raster identity is part of the signature so an edit to the words or
    /// style recompiles the graph even when the pixel size is unchanged.
    fn ensure_graph(&mut self, frame: &FrameState) -> Result<(), RenderError> {
        let sig = {
            let sources = self.sources.read().unwrap();
            Self::signature(frame, &sources)
        };

        if self.cached_graph.is_some() && self.cached_sig == sig {
            return Ok(()); // cache hit — nothing to do
        }

        log::info!(
            "[export] (re)compiling graph for {} clip(s) (was {})",
            sig.len(),
            self.cached_sig.len()
        );

        let mut compiler = RenderGraphCompiler::new();
        // G2c/G2d — the first id a builder may allocate for itself. Two ids per
        // clip are reserved below it for interop planes, whether or not a given
        // clip uses them: `FrameScheduler::interop_y_id` chooses the same numbers
        // when it binds the frame's imports, and a counter that only skipped the
        // clips actually on the interop path would shift every later clip's ids the
        // moment one source fell back.
        let mut id_counter = FrameScheduler::interop_id_counter_start(sig.len());

        // Use the exact clip count so the binding-array layout is tight.
        // ensure_graph recompiles whenever sig changes, so this is always correct.
        let clip_count = (sig.len() as u32).max(MIN_COMPOSITE_SLOTS);
        let mut comp_node = CompositeNode::new(
            &self.device,
            &self.shaders,
            ResourceId::FINAL_COLOR,
            clip_count,
            wgpu::TextureFormat::Rgba16Float,
        );

        // `upload_indices` maps clip slot → YuvUploadNode index in the graph.
        // Still-image and text clips are stored as `None` — they have no
        // YuvUploadNode; their own upload node writes the texture every frame.
        // So are interop clips, and for a stronger reason: their pixels are already
        // in the textures the graph imports, so there is nothing to upload and
        // `upload_frame_data` must not try (G2d).
        let mut upload_indices: Vec<Option<usize>> = Vec::with_capacity(sig.len());

        for (slot, (clip, clip_sig)) in frame.clips.iter().zip(sig.iter()).enumerate() {
            let rgba_id = ResourceId::next(&mut id_counter);

            // ── Text path ─────────────────────────────────────────────────────
            //
            // Text clips have no decoder, no slot and no file: their pixels are
            // a CPU raster produced from `clip.kind` by `rasterize_text`, and
            // the preview uploads that raster with `TextUploadNode`. Before
            // v0.1.4 this branch did not exist here, so a text clip fell
            // through to the YUV path below, uploaded whatever the slot pool
            // held for slot 0 (zero-filled, because the scheduler never decodes
            // a text clip) and `YuvToRgbNode` turned the zeros into a solid
            // green box — the exported frame showed a rectangle where the
            // preview showed glyphs.
            //
            // The branch is `add_text_source_node`, the same call the preview
            // graph in `ui/src/app.rs` makes, so preview and export share one
            // raster, one cache key and one upload node rather than two copies
            // of this logic that can drift.
            if let Some((text_w, text_h)) = text_cache::add_text_source_node(
                &mut self.text_cache,
                &self.device,
                &mut compiler,
                &clip.kind,
                rgba_id,
            ) {
                // The raster is 8-bit sRGB bytes, exactly like a still image,
                // so it takes the same colour path: identity for an SDR job,
                // 709→2020 + PQ for an HDR one (or it would be read as PQ code
                // values and come out near-black).
                let transformed_id = self.add_color_transform(
                    &mut compiler,
                    rgba_id,
                    &crate::timeline::source::ColorInfo::srgb(),
                    text_w,
                    text_h,
                    &mut id_counter,
                );
                let final_id = self.add_effect_chain(
                    &mut compiler,
                    transformed_id,
                    clip.effects,
                    text_w,
                    text_h,
                    &mut id_counter,
                );
                comp_node.input_textures.push(final_id);
                // Nothing to upload per frame: `TextUploadNode::record` copies
                // its staging buffer into the texture itself, like a still.
                upload_indices.push(None);
                continue;
            }

            if clip_sig.is_still_image {
                // ── Still-image path ──────────────────────────────────────────
                // Load the PNG/JPEG once; subsequent frames reuse the cache.
                let path = {
                    let sources = self.sources.read().unwrap();
                    sources.path(clip.source_id).map(|p| p.to_path_buf())
                };

                if let Some(path) = path {
                    if let Some(cached) = self.still_image_cache.get_or_load(&self.device, &path) {
                        compiler.add_node(Box::new(
                            crate::render::still_image::StillImageUploadNode::new(cached, rgba_id),
                        ));
                        // A still image is sRGB full-range Rec.709.  For an SDR job
                        // that needs no transform at all; for an HDR job it needs
                        // the same 709→2020 + PQ encode any SDR clip gets, or it
                        // would be read as PQ code values and come out near-black.
                        let transformed_id = self.add_color_transform(
                            &mut compiler,
                            rgba_id,
                            &crate::timeline::source::ColorInfo::srgb(),
                            clip.clip_width,
                            clip.clip_height,
                            &mut id_counter,
                        );
                        let final_id = self.add_effect_chain(
                            &mut compiler,
                            transformed_id,
                            clip.effects,
                            clip.clip_width,
                            clip.clip_height,
                            &mut id_counter,
                        );
                        comp_node.input_textures.push(final_id);
                        upload_indices.push(None);
                        continue;
                    } else {
                        log::warn!(
                            "[export] slot {slot}: failed to load still image {:?}, skipping clip",
                            path
                        );
                    }
                } else {
                    log::warn!(
                        "[export] slot {slot}: still image has no registered path, skipping"
                    );
                }

                // If load failed, push a sentinel so the slot count stays in sync.
                upload_indices.push(None);
                continue;
            }

            // ── YUV video path ────────────────────────────────────────────────
            // P1.6 — layout and colour both come from the frame the decoder
            // actually produced.  Reading them off the source registry instead was
            // wrong whenever the decoder converted the frame (swscale fallback) or
            // the stream header disagreed with the frame's own metadata.
            let layout = clip_sig.frame_meta.layout;
            let color_info = clip_sig.frame_meta.color;

            // G2d — where the two paths diverge, and the ONE thing this branch must
            // get right: an interop clip's upload node is **absent, not fed**.
            //
            // `YuvUploadNode::declare_resources` calls `builder.creates` for both
            // planes, so leaving the node in the graph and skipping its upload does
            // not import anything — it allocates two pooled textures nobody writes,
            // hands them to `YuvToRgbNode`, and renders a black or stale clip while
            // NVDEC writes into textures the graph never looks at. There is no error
            // and no failing test in that state; the pool reports two ordinary
            // hits.
            //
            // The ids come from `FrameScheduler`, not from `id_counter`, because the
            // frame binds its imports to exactly those numbers.
            let (y_id, uv_id) = if clip.is_interop() {
                (
                    FrameScheduler::interop_y_id(slot),
                    FrameScheduler::interop_uv_id(slot),
                )
            } else {
                (
                    ResourceId::next(&mut id_counter),
                    ResourceId::next(&mut id_counter),
                )
            };

            if clip.is_interop() {
                // No upload node at all. `None` here is what keeps
                // `upload_frame_data` from reaching for a slot-pool buffer that was
                // never acquired for this clip.
                upload_indices.push(None);
            } else {
                // Create YuvUpload with the clip's ACTUAL dimensions so the GPU
                // textures are exactly the right size — no wasted rows, no green fill.
                let upload_node = YuvUploadNode::new_with_layout(
                    &self.device,
                    slot as u32,
                    clip.clip_width,
                    clip.clip_height,
                    y_id,
                    uv_id,
                    layout,
                );

                let node_idx = compiler.add_node(Box::new(upload_node));
                upload_indices.push(Some(node_idx));
            }

            compiler.add_node(Box::new(
                YuvToRgbNode::new_with_layout(
                    &self.device,
                    &self.shaders,
                    &self.compute_cache,
                    y_id,
                    uv_id,
                    rgba_id,
                    clip.clip_width,
                    clip.clip_height,
                    color_info,
                    layout.semi_planar,
                )
                .with_imported_planes(clip.is_interop()),
            ));

            // ── Colour transform into the output's space ──────────────────────
            //
            // P1.7 — this used to be an unconditional HDR->SDR tone-map, applied
            // only to HDR clips.  It is now driven by the JOB's target colour
            // space, which is what makes a real HDR export possible:
            //
            //   * SDR job, HDR clip  → decode PQ/HLG, BT.2020→709, ACES tone-map,
            //                          re-encode sRGB.  (What it always did, minus
            //                          the bug of writing linear light out.)
            //   * HDR job, HDR clip  → line the transfer function and primaries up
            //                          with the output's, highlights intact.
            //   * HDR job, SDR clip  → decode sRGB, BT.709→2020, re-encode PQ, so
            //                          the clip sits at its correct diffuse
            //                          brightness in the HDR file rather than
            //                          being stretched to peak white.
            //   * SDR job, SDR clip  → no node at all.
            let final_rgba_id = self.add_color_transform(
                &mut compiler,
                rgba_id,
                &color_info,
                clip.clip_width,
                clip.clip_height,
                &mut id_counter,
            );

            let final_rgba_id = self.add_effect_chain(
                &mut compiler,
                final_rgba_id,
                clip.effects,
                clip.clip_width,
                clip.clip_height,
                &mut id_counter,
            );
            comp_node.input_textures.push(final_rgba_id);
        }

        compiler.add_node(Box::new(comp_node));

        let graph = compiler
            .compile(self.job.width, self.job.height)
            .map_err(|_| RenderError::GraphOutput)?;

        log::info!(
            "[export] render graph compiled successfully ({} clip(s))",
            sig.len()
        );

        self.cached_graph = Some(graph);
        self.cached_sig = sig;
        self.upload_indices = upload_indices;

        Ok(())
    }

    /// Insert whatever colour-space conversion this clip needs to land in the
    /// job's output colour space, returning the resource holding the result.
    ///
    /// Returns `input` unchanged when nothing is needed — an SDR clip in an SDR
    /// job, which is the overwhelmingly common case, adds no node and costs no
    /// pass.
    ///
    /// P1.7 — the previous logic here only ever went one direction (HDR clip →
    /// SDR output) and was keyed off the clip alone, so the job's own target
    /// colour space had no influence on the pixels at all. That is what made an
    /// `output_color = bt2020(true, 10)` export a file with HDR tags over SDR
    /// pixels. Both the source and the destination are now consulted.
    fn add_color_transform(
        &self,
        compiler: &mut RenderGraphCompiler,
        input: ResourceId,
        clip_color: &crate::timeline::source::ColorInfo,
        width: u32,
        height: u32,
        id_counter: &mut u32,
    ) -> ResourceId {
        use crate::timeline::source::TransferFunction;

        let job_is_hdr = self.job.is_hdr();
        let clip_is_hdr = matches!(
            clip_color.transfer_fn,
            TransferFunction::Pq | TransferFunction::Hlg
        );

        let src_primaries = clip_color.effective_primaries(width, height);
        let dst_primaries = self
            .job
            .output_color
            .effective_primaries(self.job.width, self.job.height);
        let gamut = GamutConversion::between(src_primaries, dst_primaries);
        let src_trc = InputTransferFn::from_color_info(clip_color);

        // Nothing to do: SDR in, SDR out, same primaries.  Skip the pass entirely
        // rather than running an identity decode/encode round trip, which would
        // cost a full-frame dispatch and lose a little precision to the two
        // transfer-function conversions.
        if !job_is_hdr && !clip_is_hdr && gamut == GamutConversion::None {
            return input;
        }

        let output_id = ResourceId::next(id_counter);

        let params = if job_is_hdr {
            // HDR target: match the output's curve and keep the highlights.
            let dst_trc = match self.job.output_color.transfer_fn {
                TransferFunction::Hlg => InputTransferFn::Hlg,
                // Everything else on an HDR job is PQ — `ExportJob::is_hdr` only
                // returns true for PQ or HLG.
                _ => InputTransferFn::Pq,
            };
            let peak = self
                .job
                .hdr10
                .as_ref()
                .map(|h| h.peak_nits())
                .unwrap_or(1000.0);
            log::info!(
                "[export] colour transform: {src_trc:?}/{src_primaries:?} → \
                 {dst_trc:?}/{dst_primaries:?} (HDR passthrough, peak {peak} nits)"
            );
            ToneMapPushConstants::for_hdr_output(src_trc, gamut, dst_trc, peak, width, height)
        } else {
            // SDR target: tone-map down to display-referred sRGB.
            log::info!(
                "[export] colour transform: {src_trc:?}/{src_primaries:?} → \
                 SDR sRGB/{dst_primaries:?} (ACES tone-map)"
            );
            ToneMapPushConstants::for_sdr_preview(
                src_trc,
                gamut,
                ToneMapMode::AcesFilmic,
                1000.0,
                width,
                height,
            )
        };

        compiler.add_node(Box::new(ToneMapNode::new(
            &self.device,
            &self.shaders,
            &self.compute_cache,
            input,
            output_id,
            params,
        )));
        output_id
    }

    /// Insert the clip's effect chain, returning the resource holding the result.
    ///
    /// `width`/`height` are the dimensions of `input` — the raster's own size
    /// for a text clip, the clip's for everything else. The preview passes the
    /// same numbers (`clip_w`/`clip_h` from the text branch in `ui/src/app.rs`)
    /// so the passes that take a size bake identical parameters on both paths.
    fn add_effect_chain(
        &self,
        compiler: &mut RenderGraphCompiler,
        input: ResourceId,
        effects: crate::timeline::transform::ClipEffects,
        width: u32,
        height: u32,
        id_counter: &mut u32,
    ) -> ResourceId {
        let mut current = input;

        if effects.color_enabled {
            let output = ResourceId::next(id_counter);
            compiler.add_node(Box::new(ColorCorrectionNode::new(
                &self.device,
                &self.shaders,
                &self.compute_cache,
                current,
                output,
                ColorCorrectionParams {
                    lift: [0.0; 4],
                    gamma: [1.0; 4],
                    gain: [1.0; 4],
                    saturation: effects.saturation,
                    brightness: effects.brightness,
                    contrast: effects.contrast,
                    hue_shift: effects.hue.to_radians(),
                    width,
                    height,
                    _pad0: 0.0,
                    _pad1: 0.0,
                },
            )));
            current = output;
        }

        if effects.blur_enabled {
            let horizontal = ResourceId::next(id_counter);
            compiler.add_node(Box::new(BlurPassNode::new(
                &self.device,
                &self.shaders,
                &self.compute_cache,
                current,
                horizontal,
                BlurParams::horizontal(effects.blur_radius, effects.blur_sigma, width, height),
                "ExportBlurH",
            )));
            let vertical = ResourceId::next(id_counter);
            compiler.add_node(Box::new(BlurPassNode::new(
                &self.device,
                &self.shaders,
                &self.compute_cache,
                horizontal,
                vertical,
                BlurParams::vertical(effects.blur_radius, effects.blur_sigma, width, height),
                "ExportBlurV",
            )));
            current = vertical;
        }

        if effects.sharpen_enabled {
            let output = ResourceId::next(id_counter);
            compiler.add_node(Box::new(SharpenNode::new(
                &self.device,
                &self.shaders,
                &self.compute_cache,
                current,
                output,
                SharpenParams::new(effects.sharpen_amount, width, height),
            )));
            current = output;
        }

        if effects.vignette_enabled {
            let output = ResourceId::next(id_counter);
            compiler.add_node(Box::new(VignetteNode::new(
                &self.device,
                &self.shaders,
                &self.compute_cache,
                current,
                output,
                VignetteParams {
                    intensity: effects.vignette_intensity,
                    radius: effects.vignette_radius,
                    softness: effects.vignette_softness,
                    roundness: effects.vignette_roundness,
                    center_x: 0.5,
                    center_y: 0.5,
                    width,
                    height,
                },
            )));
            current = output;
        }

        if effects.chroma_key_enabled {
            let output = ResourceId::next(id_counter);
            let [red, green, blue] = effects.chroma_key_color;
            let max = red.max(green).max(blue);
            let min = red.min(green).min(blue);
            let delta = max - min;
            let hue = if delta <= f32::EPSILON {
                0.0
            } else if (max - red).abs() <= f32::EPSILON {
                60.0 * ((green - blue) / delta).rem_euclid(6.0)
            } else if (max - green).abs() <= f32::EPSILON {
                60.0 * ((blue - red) / delta + 2.0)
            } else {
                60.0 * ((red - green) / delta + 4.0)
            };
            compiler.add_node(Box::new(ChromaKeyNode::new(
                &self.device,
                &self.shaders,
                &self.compute_cache,
                current,
                output,
                ChromaKeyParams {
                    key_hue: hue,
                    tolerance: (effects.chroma_key_tolerance * 180.0).max(1.0),
                    softness: (effects.chroma_key_softness * 180.0)
                        .min(effects.chroma_key_tolerance * 180.0 - 0.1)
                        .max(0.01),
                    min_saturation: effects.chroma_key_min_saturation,
                    min_value: 0.05,
                    spill_suppress: effects.chroma_key_spill_suppress,
                    width,
                    height,
                },
            )));
            current = output;
        }

        current
    }

    /// Upload YUV data for every active *video* clip into the staging buffers
    /// of the corresponding `YuvUploadNode`s in the compiled graph.
    ///
    /// Still-image clips are skipped — their staging buffer is written once at
    /// load time by `StillImageCache::get_or_load` and never needs refreshing.
    /// So are interop clips (G2d): NVDEC already wrote their pixels into the
    /// textures the graph imports, `upload_indices` holds `None` for them, and
    /// there is no slot-pool buffer to read — `texture_slot` is 0 on that path and
    /// reading tier 0 slot 0 would upload an unrelated source's frame.
    ///
    /// The graph must have been compiled by `ensure_graph` before calling this.
    fn upload_frame_data(&mut self, frame: &FrameState) {
        let io = self.scheduler.io_layer();
        let graph = self.cached_graph.as_mut().expect("graph not compiled");
        let nodes = graph.nodes_mut();

        for (slot_idx, clip) in frame.clips.iter().enumerate() {
            if slot_idx >= self.upload_indices.len() {
                log::warn!("[export] slot_idx={slot_idx} out of upload_indices range");
                break;
            }

            // None means this slot needs no YUV upload: a still image, or an
            // interop clip whose pixels are already in the imported textures.
            let node_idx = match self.upload_indices[slot_idx] {
                Some(idx) => idx,
                None => continue,
            };

            let node = &mut nodes[node_idx];

            if let Some(upload) = node
                .as_any_mut()
                .and_then(|n| n.downcast_mut::<YuvUploadNode>())
            {
                let tier = (clip.texture_slot >> 16) as u8;
                let index = (clip.texture_slot & 0xFFFF) as u16;
                let slot_id = crate::io::slot_pool::FrameSlotId { tier, index };

                io.pool.with_buffer_read(slot_id, |data| {
                    upload.upload_frame(
                        data,
                        clip.frame_meta.layout.semi_planar,
                        clip.clip_width,
                        clip.clip_height,
                    );
                });
            } else {
                log::warn!("[export] slot {slot_idx}: failed to downcast YuvUploadNode");
            }
        }
    }

    /// Get `slot` back from the encoder worker so its NV12 buffer may be written again.
    ///
    /// Must be called before recording GPU work that overwrites that buffer — that is the
    /// resource-lifetime guarantee of the async pipeline, and the reason this thread cannot
    /// also own the encoder session. It used to be `EncodeInterop::reclaim_slot` called
    /// right here, which blocked inside the driver: with the encoder on a worker of its own,
    /// the driver wait happens there and what is left here is a wait this code owns, so a
    /// cancel ends it.
    ///
    /// Two things it deliberately does not do on every frame:
    ///
    /// * *Ask for a slot that is already free.* Nothing is outstanding for a slot no picture has
    ///   been queued into, and the worker has no answer for such a request, so waiting on it
    ///   would hang the export on frame 0. [`SlotGate::needs_release`] is the same question the
    ///   inline `reclaim_slot` used to answer by doing nothing, and it is also what stops an
    ///   encoder that is keeping up from costing a queue round trip per frame.
    /// * *Wait without asking.* A token only comes from the worker draining NVENC, and a worker
    ///   with an empty queue is parked in `pop`. The request goes through the queue before this
    ///   thread parks, so the worker is always awake and working on it.
    ///
    /// Returns `Ok(false)` when the user cancelled while the slot was still held, or while
    /// the request waited for queue space: nothing was written, and the caller stops the
    /// segment the same way the per-frame cancel check does.
    fn acquire_nvenc_slot(
        &mut self,
        queue: &EncoderQueue,
        control: &ExportControl,
        slot: usize,
        frame_index: usize,
    ) -> Result<bool, RenderError> {
        let request_needed = match &mut self.backend {
            ExportBackend::GpuNvenc { gate, .. } => gate.needs_release(slot),
            _ => false,
        };
        if !request_needed {
            return Ok(true);
        }
        match queue.push(QueueItem::NeedSlot { slot }, control) {
            Ok(()) => {}
            Err(PushFailed::Cancelled) => {
                log::info!(
                    "[export] cancelled by user while asking for NVENC slot {slot} for \
                     frame {frame_index}"
                );
                return Ok(false);
            }
            Err(failed @ PushFailed::WorkerFinished) => {
                return Err(Self::encoder_gone(frame_index, &format!("{failed:?}")))
            }
        }
        let ExportBackend::GpuNvenc { gate, .. } = &mut self.backend else {
            return Ok(true);
        };
        Self::slot_release_outcome(gate.wait_until_free(slot, control), slot, frame_index)
    }

    /// Turns the result of a slot release wait into what the render loop does next.
    ///
    /// The two failures look identical from here — the slot did not come free — and mean opposite
    /// things. A cancel is the user stopping the export, so the segment ends the way the per-frame
    /// cancel check ends it and the export is reported as cancelled. A worker that has finished is
    /// an encoder that died mid-export, and the export has to report *its* error, which is what
    /// joining it gives the dispatch thread. Collapsing the two would either turn a dead encoder
    /// into a silent "user cancelled" or hand the user's cancel to the coordinator as a failure.
    fn slot_release_outcome(
        waited: Result<(), SlotWaitFailed>,
        slot: usize,
        frame_index: usize,
    ) -> Result<bool, RenderError> {
        match waited {
            Ok(()) => Ok(true),
            Err(SlotWaitFailed::Cancelled) => {
                log::info!(
                    "[export] cancelled by user while waiting for NVENC to release slot \
                     {slot} for frame {frame_index}"
                );
                Ok(false)
            }
            Err(SlotWaitFailed::WorkerFinished) => Err(Self::encoder_gone(
                frame_index,
                "waiting for a slot release",
            )),
        }
    }

    /// Hand one rendered frame to the encoder worker.
    ///
    /// The pixels do not travel: they are already in the encoder's own NV12 buffer for
    /// `slot`, which is the whole point of zero-copy, so the queue carries the timestamp
    /// and the slot index. This is the same hand-off [`Self::push_frame`] is for the CPU
    /// path, including its outcomes.
    ///
    /// Marking the slot written here — at the moment the picture leaves this thread — is what
    /// makes [`Self::acquire_nvenc_slot`] ask the right question later. Marking it when the
    /// frame is *rendered* instead would be wrong in both directions: the slot is not yet
    /// NVENC's, and a release that arrives between the render and the queue would be spent on a
    /// picture nobody had counted.
    ///
    /// Returns `Ok(false)` when the user cancelled while the push waited for a queue slot.
    ///
    /// **PTS units:** `pts` must be in encoder timebase (1/frame_rate), i.e. one tick per
    /// frame. This matches `enc_video_tb = { fps.den, fps.num }` declared to the muxer in
    /// `engine.rs`. Do NOT pass `job.frame_pts(frame_idx)` here — that value is in the
    /// 90 kHz project timebase and would make every timestamp ~3 000 × too large,
    /// producing an hours-long output file.
    fn push_gpu_frame(
        &mut self,
        queue: &EncoderQueue,
        control: &ExportControl,
        frame_index: usize,
        slot: usize,
    ) -> Result<bool, RenderError> {
        if let ExportBackend::GpuNvenc { gate, .. } = &mut self.backend {
            gate.mark_written(slot);
        }
        match queue.push(
            // Encoder timebase is 1/frame_rate (one tick per frame), matching
            // enc_video_tb declared to the muxer. frame_index is already in those units.
            QueueItem::GpuFrame {
                pts: frame_index as i64,
                slot,
            },
            control,
        ) {
            Ok(()) => Ok(true),
            Err(PushFailed::Cancelled) => {
                log::info!(
                    "[export] cancelled by user while waiting to queue frame {frame_index} \
                     for the NVENC worker"
                );
                Ok(false)
            }
            Err(failed @ PushFailed::WorkerFinished) => {
                Err(Self::encoder_gone(frame_index, &format!("{failed:?}")))
            }
        }
    }

    /// Reports a frame the encoder never received, in the form the coordinator expects.
    ///
    /// The queue's error can only say the worker was gone; the frame number is the part
    /// worth having in a log when an export dies halfway through, because it says how much
    /// of the timeline the encoder got through. `context` says which half of the hand-off it
    /// was: the frame push, or the wait for an encoder buffer.
    fn encoder_gone(frame_index: usize, context: &str) -> RenderError {
        let reason = format!(
            "the video encoder worker had already finished while frame {frame_index} was being \
             handed over ({context})"
        );
        log::error!("[export] {reason}");
        RenderError::EncoderGone(reason)
    }

    /// Queue one rendered CPU frame, translating the queue's outcome for the segment loop.
    ///
    /// Returns `Ok(false)` when the user cancelled while the push waited for a slot: the
    /// frame was not queued and the caller stops the segment the same way the per-frame
    /// cancel check does, as a normal cancelled export. A dead worker is still the
    /// `EncoderGone` error, because the coordinator joins that worker for the real reason.
    fn push_frame(
        queue: &EncoderQueue,
        control: &ExportControl,
        frame: RawFrame,
        frame_index: usize,
    ) -> Result<bool, RenderError> {
        match queue.push(QueueItem::Frame(frame), control) {
            Ok(()) => Ok(true),
            Err(PushFailed::Cancelled) => {
                log::info!("[export] cancelled by user while waiting to queue frame {frame_index}");
                Ok(false)
            }
            Err(failed @ PushFailed::WorkerFinished) => {
                Err(Self::encoder_gone(frame_index, &format!("{failed:?}")))
            }
        }
    }

    /// A readback that did not deliver its frame, as the segment loop reports it.
    ///
    /// The reason is carried rather than flattened into a fixed message, because `engine.rs`
    /// formats this error with `{:?}` and runs it through `describe_failure`, which looks for
    /// device-loss text: a driver reset must still read as one here, and a wait that merely
    /// ran out must not. See [`crate::export::gpu_wait`].
    fn readback_failed(frame_index: usize, drain: bool, error: String) -> RenderError {
        let suffix = if drain { " (drain)" } else { "" };
        log::error!("[export] frame readback failed for frame {frame_index}{suffix}: {error}");
        RenderError::GpuTimeout(format!("frame {frame_index}{suffix}: {error}"))
    }

    pub fn render_segment(
        &mut self,
        segment: &ExportSegment,
        queue: &EncoderQueue,
        progress: &ProgressSender,
    ) -> Result<(), RenderError> {
        log::info!(
            "[export] render_segment {} — frames {}..{}",
            segment.index,
            segment.frame_start,
            segment.frame_end
        );

        let is_cpu = matches!(self.backend, ExportBackend::Cpu { .. });

        if is_cpu {
            let mut active_slot = 0usize;
            // The frame whose readback is still owed, one iteration behind the render.
            // No submission index travels with it: the readback waits on the map
            // callback of its own slot, which is the copy into that buffer rather than
            // a number for the submission that happened to carry it
            // (`src/export/readback.rs`).
            let mut pending: Option<usize> = None;

            for frame_idx in segment.frame_start..=segment.frame_end {
                // ── Check cancellation & pause ───────────────────────────────
                if progress.control().is_cancelled() {
                    log::info!("[export] cancelled by user during CPU render at frame {frame_idx}");
                    return Ok(());
                }
                while progress.control().is_paused() {
                    if progress.control().is_cancelled() {
                        return Ok(());
                    }
                    progress.report(self.frames_done, ExportPhase::Paused);
                    std::thread::sleep(std::time::Duration::from_millis(50));
                }

                // ── Render the current frame ──────────────────────────────────────
                if frame_idx < segment.frame_end {
                    let pts = self.job.frame_pts(frame_idx);

                    let frame_state = self.scheduler.schedule_frame(
                        pts,
                        &self.timeline.read().unwrap(),
                        &self.tracks.read().unwrap(),
                        &self.sources.read().unwrap(),
                    );

                    // Recompile graph if clip dimensions changed (or on first frame).
                    self.ensure_graph(&frame_state)?;

                    // Copy YUV data from slot-pool buffers into wgpu staging buffers.
                    // This is non-blocking (queue.write_buffer internally) — no GPU stall.
                    self.upload_frame_data(&frame_state);

                    let mut encoder = self.device.begin_frame();
                    let rtt_id = ResourceId::FINAL_COLOR;

                    let graph = self.cached_graph.as_mut().unwrap();

                    if let ExportBackend::Cpu { readback } = &mut self.backend {
                        graph.execute_with_callback(
                            &mut encoder,
                            &self.device,
                            &frame_state,
                            |enc, ctx| {
                                if ctx.contains(rtt_id) {
                                    readback.record_copy(enc, ctx.get(rtt_id).texture, active_slot);
                                } else {
                                    log::error!("[export] frame {frame_idx}: FINAL_COLOR missing from RenderContext!");
                                }
                            },
                        );
                    }

                    // Submit — non-blocking, and the submission index is not kept: the
                    // readback below waits on its own slot, not on this number.
                    self.device.submit(encoder);

                    // Non-blocking poll — lets the GPU start without blocking this thread.
                    self.device.device.poll(wgpu::Maintain::Poll);

                    // ── Read back the frame rendered two iterations ago ───────────
                    if let Some(prev_idx) = pending.take() {
                        let prev_slot = 1 - active_slot;

                        if let ExportBackend::Cpu { readback } = &mut self.backend {
                            let bytes = readback
                                .map_strip_unmap(prev_slot, &self.device)
                                .map_err(|e| Self::readback_failed(prev_idx, false, e))?;

                            let queued = Self::push_frame(
                                queue,
                                progress.control(),
                                RawFrame {
                                    frame_index: prev_idx,
                                    pts: self.job.frame_pts(prev_idx),
                                    data: bytes,
                                },
                                prev_idx,
                            )?;
                            if !queued {
                                return Ok(());
                            }
                        }

                        self.frames_done += 1;
                        progress.report(self.frames_done, ExportPhase::Rendering);
                    }

                    // Store this frame as the next pending readback.
                    pending = Some(frame_idx);
                    active_slot = 1 - active_slot;
                } else {
                    // ── Final drain: read back the last rendered frame ────────────
                    if let Some(prev_idx) = pending.take() {
                        let prev_slot = 1 - active_slot;

                        if let ExportBackend::Cpu { readback } = &mut self.backend {
                            let bytes = readback
                                .map_strip_unmap(prev_slot, &self.device)
                                .map_err(|e| Self::readback_failed(prev_idx, true, e))?;

                            let queued = Self::push_frame(
                                queue,
                                progress.control(),
                                RawFrame {
                                    frame_index: prev_idx,
                                    pts: self.job.frame_pts(prev_idx),
                                    data: bytes,
                                },
                                prev_idx,
                            )?;
                            if !queued {
                                return Ok(());
                            }
                        }

                        self.frames_done += 1;
                        progress.report(self.frames_done, ExportPhase::Rendering);
                    }
                }
            }

            log::info!("[export] render_segment {} done", segment.index);
            // Losing this one is not an error: the segment is rendered, the dispatch thread
            // owns the export's outcome, and a worker that has already finished has nothing
            // to be told. A frame push would have failed long before this point anyway,
            // because the queue holds eight frames and a finished worker drains none.
            let _ = queue.push(
                QueueItem::SegmentDone {
                    segment_index: segment.index,
                },
                progress.control(),
            );
        } else {
            // ── GPU / NVENC async pipelined path (P1.1) ─────────────────────────
            //
            // Three stages run concurrently, each on its own resources:
            //
            //   GPU:      F0 ── F1 ── F2 ── F3 ── F4 …   (renders into slot N % S)
            //   NVENC:             F0 ── F1 ── F2 ── F3 … (its own worker thread)
            //   Muxer:                P0 ── P1 ── P2 …    (packets, decode order)
            //
            // What used to serialise this was `encode_frame` waiting on the frame's
            // own completion event before returning, so the CPU could never get
            // ahead of the encoder.  Now submission is non-blocking and the only
            // waits are the two that correctness actually requires:
            //
            //   * the frame's submitted-work token before handing it to the encoder
            //     worker — the GPU must have finished writing that NV12 buffer.
            //   * the slot's release token before rendering into a slot again — NVENC
            //     must have finished reading it.  This is the backpressure: it
            //     blocks only when the encoder has fallen `S` frames behind.
            //
            // Both waits are this thread's to make, and both are bounded. The slot wait is
            // bounded by Cancel, which is the whole point of issue #25: a driver call that
            // never returns can no longer park the thread that renders, muxes and reports
            // the export, because every NVENC call — `nvEncEncodePicture`, its completion
            // events, the EOS flush — now happens on the worker. The GPU wait is bounded by
            // `crate::export::gpu_wait::GPU_WAIT` and fails the export when it expires; it
            // replaced a `poll(WaitForSubmissionIndex)`, which `wgpu-core` answered after
            // 5 s whether or not the GPU had run the work, so a GPU that fell behind by
            // more than that fed NVENC a texture still being written and reported success.
            // See `src/export/gpu_wait.rs` for why the token is a signal that can be
            // trusted and the submission index could not.
            //
            // `S` = the session's slot count.  Each slot owns its own interop buffer,
            // registered resource, bitstream buffer and completion event, so nothing is
            // shared between frames in flight, and the worker owns all of them.
            let slot_count = match &self.backend {
                ExportBackend::GpuNvenc { slots, .. } => slots.count(),
                _ => 1,
            };

            // How many GPU submissions may be outstanding without having been
            // handed to NVENC yet.  Keeping this strictly below `slot_count`
            // guarantees the slot about to be rendered into is never one still
            // waiting in `inflight` — those are always the 1..=GPU_LOOKAHEAD most
            // recent frames, i.e. different slots modulo `slot_count`.
            let gpu_lookahead = slot_count.saturating_sub(2).max(1);

            // (frame_idx, completion of that frame's submission, slot) for frames the
            // GPU is rendering or has rendered but that have not been submitted to NVENC
            // yet. Oldest first. The token is the proof the frame is finished — a
            // submission index was not one, see `src/export/gpu_wait.rs`.
            let mut inflight: std::collections::VecDeque<(
                usize,
                crate::export::gpu_wait::WorkToken,
                usize,
            )> = std::collections::VecDeque::with_capacity(gpu_lookahead + 1);

            for frame_idx in segment.frame_start..segment.frame_end {
                // ── Check cancellation & pause ───────────────────────────────
                if progress.control().is_cancelled() {
                    log::info!("[export] cancelled by user during GPU render at frame {frame_idx}");
                    return Ok(());
                }
                while progress.control().is_paused() {
                    if progress.control().is_cancelled() {
                        return Ok(());
                    }
                    progress.report(self.frames_done, ExportPhase::Paused);
                    std::thread::sleep(std::time::Duration::from_millis(50));
                }

                let slot = frame_idx % slot_count;

                // ── Backpressure: make sure NVENC is done with this slot ───────
                // No-op until the pipeline is full; after that it waits for the encoder
                // worker to hand the slot back. The worker can only do that once it has
                // drained the picture that owned the slot, which is the oldest one in
                // flight — the same picture `reclaim_slot` used to block on here.
                if !self.acquire_nvenc_slot(queue, progress.control(), slot, frame_idx)? {
                    return Ok(());
                }

                // ── Render: record and submit GPU work for this frame ──────────
                let pts = self.job.frame_pts(frame_idx);

                let frame_state = self.scheduler.schedule_frame(
                    pts,
                    &self.timeline.read().unwrap(),
                    &self.tracks.read().unwrap(),
                    &self.sources.read().unwrap(),
                );

                self.ensure_graph(&frame_state)?;
                self.upload_frame_data(&frame_state);

                let mut encoder = self.device.begin_frame();
                let rtt_id = ResourceId::FINAL_COLOR;
                let device_ref = &self.device;

                let graph = self.cached_graph.as_mut().unwrap();

                if let ExportBackend::GpuNvenc { slots, nv12, .. } = &mut self.backend {
                    // The pitch comes from the encoder's registration, not from a second
                    // computation here: the shader must write at exactly the stride NVENC
                    // was told about, or the chroma plane lands where the driver does not
                    // read it.
                    let pitch = slots.pitch();
                    let nv12_buffer = slots.buffer(slot);

                    graph.execute_with_callback(
                        &mut encoder,
                        device_ref,
                        &frame_state,
                        |enc, ctx| {
                            if ctx.contains(rtt_id) {
                                let in_view = ctx.get(rtt_id).texture.create_view(
                                    &wgpu::TextureViewDescriptor::default(),
                                );
                                nv12.record(enc, device_ref, &in_view, nv12_buffer, pitch);
                            } else {
                                log::error!(
                                    "[export] frame {frame_idx}: FINAL_COLOR missing from RenderContext!"
                                );
                            }
                        },
                    );
                }

                // Submit — non-blocking.  The GPU starts executing immediately and
                // this thread moves on. Registering the completion callback is the
                // second half of the submit: the token is what says this frame is
                // finished, not the index `submit` hands back.
                self.device.submit(encoder);
                let ready = crate::export::gpu_wait::record_submitted_work(&self.device);

                // Non-blocking poll: lets the driver queue the work without a CPU stall.
                self.device.device.poll(wgpu::Maintain::Poll);

                inflight.push_back((frame_idx, ready, slot));

                // ── Submit finished renders to NVENC ──────────────────────────
                // Only once more than `gpu_lookahead` are outstanding, so the GPU
                // stays ahead of the encoder rather than being paced by it.
                while inflight.len() > gpu_lookahead {
                    let (done_idx, ready, done_slot) = inflight
                        .pop_front()
                        .expect("inflight is non-empty: len > gpu_lookahead >= 1");
                    // The one unavoidable GPU wait: NVENC must not read a texture
                    // the GPU is still writing.  It is the OLDEST frame, so the poll
                    // above has usually delivered its token already and this costs one
                    // more poll and no sleep. Bounded, and it fails the export instead
                    // of handing the encoder a frame that is still being written.
                    crate::export::gpu_wait::wait_for_submitted_work(
                        &ready,
                        &self.device,
                        crate::export::gpu_wait::GPU_WAIT,
                    )
                    .map_err(|e| {
                        log::error!("[export] GPU frame {done_idx} never completed: {e}");
                        RenderError::GpuTimeout(format!("frame {done_idx}: {e}"))
                    })?;
                    let queued =
                        self.push_gpu_frame(queue, progress.control(), done_idx, done_slot)?;
                    if !queued {
                        return Ok(());
                    }

                    self.frames_done += 1;
                    progress.report(self.frames_done, ExportPhase::Rendering);
                }
            }

            // ── Drain: hand every remaining rendered frame to the worker ───────
            // Their bitstreams are written by the worker, and whatever NVENC is still
            // holding after the last one by the worker's EOS flush, after the last
            // segment has been handed over.
            while let Some((done_idx, ready, done_slot)) = inflight.pop_front() {
                crate::export::gpu_wait::wait_for_submitted_work(
                    &ready,
                    &self.device,
                    crate::export::gpu_wait::GPU_WAIT,
                )
                .map_err(|e| {
                    log::error!("[export] GPU frame {done_idx} never completed (drain): {e}");
                    RenderError::GpuTimeout(format!("frame {done_idx} (drain): {e}"))
                })?;
                let queued = self.push_gpu_frame(queue, progress.control(), done_idx, done_slot)?;
                if !queued {
                    return Ok(());
                }

                self.frames_done += 1;
                progress.report(self.frames_done, ExportPhase::Rendering);
            }

            log::info!(
                "[export] render_segment {} done (NVENC async pipeline, {} slot(s), \
                 {} GPU frame(s) of lookahead)",
                segment.index,
                slot_count,
                gpu_lookahead
            );
        }

        Ok(())
    }
}

pub struct RawFrame {
    pub frame_index: usize,
    pub pts: i64,
    pub data: Vec<u8>,
}

#[derive(Debug)]
pub enum RenderError {
    GraphOutput,
    ReadbackInit(String),
    ScheduleFailure,
    /// The GPU did not hand back a frame the export needed, or the device went while
    /// the readback was waiting for one. The text is the reason - a wait that reached
    /// [`crate::export::gpu_wait::GPU_WAIT`], a failed map, a recorded device loss -
    /// and it is carried because `engine.rs`'s `describe_failure` reads device-loss
    /// wording out of the message it is given.
    GpuTimeout(String),
    /// The encoder worker was already gone when a rendered frame was handed over. The
    /// dispatch thread joins that worker, so this error does not replace the encoder's own
    /// failure - it is what lets the render stop early enough for that failure to be
    /// reported at all, instead of parking on a full queue.
    EncoderGone(String),
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::frame_state::ClipRenderEntry;
    use crate::timeline::transform::{
        BlendMode, ClipEffects, ClipTransform, CornerPin, CropRect, MatteMode,
    };

    fn text_entry(kind: crate::timeline::store::ClipKind) -> ClipRenderEntry {
        ClipRenderEntry {
            source_id: SourceId(0),
            texture_slot: 0,
            layer_order: 0,
            clip_width: 158,
            clip_height: 90,
            transform: ClipTransform::identity(),
            opacity: 1.0,
            blend_mode: BlendMode::Normal,
            crop: CropRect::default(),
            corner_pin: CornerPin::default(),
            matte_mode: MatteMode::None,
            effects: ClipEffects::default(),
            // A text clip is never decoded, so the scheduler hands it
            // `still_image_frame_meta()`; the values are irrelevant to what this
            // test measures (the text identity in the signature) as long as the
            // variants share them.
            frame_meta: DecodedFrameMeta::default(),
            kind,
            interop_planes: None,
        }
    }

    fn frame_with(kind: crate::timeline::store::ClipKind) -> FrameState {
        let mut frame = FrameState::test_empty(640, 360);
        frame.clips.push(text_entry(kind));
        frame
    }

    fn sig_of(kind: crate::timeline::store::ClipKind) -> Vec<ClipSignature> {
        let mut sources = SourceRegistry::new();
        // A text clip points at the media pool's shared pseudo-path, exactly
        // like the UI's "Basic Text" clip — so the path says nothing about the
        // raster and the signature has to carry the text identity itself.
        sources.register(
            std::path::PathBuf::from("nexir://internal/text"),
            None,
            None,
        );
        ExportRenderer::signature(&frame_with(kind), &sources)
    }

    fn text_kind(color: [f32; 4], stroke_color: [f32; 4]) -> crate::timeline::store::ClipKind {
        crate::timeline::store::ClipKind::Text {
            text: "Nexir".to_string(),
            font_size: 72.0,
            color,
            stroke_color: Some(stroke_color),
            stroke_width: 6.0,
            background_color: Some([0.0, 0.0, 0.0, 1.0]),
            bg_padding: 10.0,
        }
    }

    /// A text edit that keeps the raster's pixel size must still recompile the
    /// export graph.
    ///
    /// `ensure_graph` bakes the raster into the `TextUploadNode`'s staging buffer
    /// when it compiles, so without the text identity in `ClipSignature` an edit
    /// to the colour (or to the stroke colour) of a clip whose box stays the same
    /// size would hit the graph cache and keep exporting the OLD pixels for the
    /// rest of the clip — the preview would show the new colour and the file the
    /// old one.
    #[test]
    fn clip_signature_carries_text_identity_even_when_size_is_unchanged() {
        use crate::timeline::store::ClipKind;

        let base = text_kind([1.0, 1.0, 1.0, 1.0], [1.0, 0.0, 1.0, 1.0]);
        let recolored = text_kind([0.2, 0.8, 0.4, 1.0], [1.0, 0.0, 1.0, 1.0]);
        let restroked = text_kind([1.0, 1.0, 1.0, 1.0], [0.0, 1.0, 0.0, 1.0]);

        // Same kind → identical signature, or the graph would never cache.
        assert_eq!(sig_of(base.clone()), sig_of(base.clone()));

        // The colour and the stroke colour do not change the raster's size
        // (stroke WIDTH would; the colour does not), so the dimension fields
        // `ClipSignature` already had cannot tell these apart. Only `text` can.
        let measured = |k: &ClipKind| match k {
            ClipKind::Text {
                text,
                font_size,
                stroke_width,
                stroke_color,
                background_color,
                bg_padding,
                ..
            } => crate::render::text_renderer::measure_text(
                text,
                *font_size,
                *stroke_width,
                stroke_color.is_some(),
                background_color.is_some(),
                *bg_padding,
            ),
            _ => unreachable!("test builds text clips only"),
        };
        assert_eq!(measured(&base), measured(&recolored));
        assert_eq!(measured(&base), measured(&restroked));

        for (label, variant) in [("glyph colour", recolored), ("stroke colour", restroked)] {
            let sig = sig_of(variant.clone());
            let base_sig = sig_of(base.clone());
            assert!(
                sig[0].text.is_some(),
                "{label}: signature dropped the text key"
            );
            assert_ne!(
                sig, base_sig,
                "{label}: a text edit that keeps the box size produced the same \
                 ClipSignature, so the export would keep the stale raster"
            );
            assert_ne!(
                sig[0].text, base_sig[0].text,
                "{label}: the text key did not change, so something OTHER than \
                 the text identity triggered the recompile"
            );
        }
    }

    /// The cancel contract of the zero-copy pipeline, as the render loop sees it.
    ///
    /// A slot hand-off is the only place the GPU path can be stopped by the user, so its outcomes
    /// decide what a cancelled export looks like. A real encoder cannot be hung from a test
    /// without a fault hook in production code, so this covers the decision the render loop makes
    /// from a wait result; `export::queue`'s tests cover the waits that produce those results,
    /// including the encoder that never releases a slot.
    #[test]
    fn a_cancelled_slot_release_wait_stops_the_segment_without_failing_the_export() {
        let cancelled =
            ExportRenderer::slot_release_outcome(Err(SlotWaitFailed::Cancelled), 2, 137);
        assert!(
            matches!(cancelled, Ok(false)),
            "a cancel must end the segment the way the per-frame cancel check ends it, not by \
             failing an export the user stopped on purpose ({cancelled:?})"
        );
        let released = ExportRenderer::slot_release_outcome(Ok(()), 2, 137);
        assert!(
            matches!(released, Ok(true)),
            "a slot that came back means render on ({released:?})"
        );
    }

    /// The negative control above needs its counterpart: the *other* way this wait fails is not a
    /// cancel, and must not be allowed to look like one.
    ///
    /// `SlotWaitFailed::WorkerFinished` and `Cancelled` both mean "the slot did not come back". If
    /// they mapped to the same thing, an encoder that died mid-export would end the export as
    /// user-cancelled: no error, a partial file under the staging name, and the driver's actual
    /// failure thrown away unread.
    #[test]
    fn a_slot_release_wait_that_lost_its_encoder_reports_the_encoder() {
        let gone =
            ExportRenderer::slot_release_outcome(Err(SlotWaitFailed::WorkerFinished), 2, 137);
        assert!(
            matches!(gone, Err(RenderError::EncoderGone(_))),
            "an encoder that went away during the wait has to surface as EncoderGone so the \
             coordinator reports its error ({gone:?})"
        );
    }
}
