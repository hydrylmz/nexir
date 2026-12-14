// src/interop/decode_interop.rs
// Replaces Phase 4's av_hwframe_transfer_data CPU round-trip for CUDA/NVDEC frames.
// Copies NVDEC CUdeviceptr output directly into wgpu textures, staying on-GPU the whole way.

use crate::interop::cuda_context::{CudaContext, CudaError};
use crate::interop::external_texture::SharedTexture;
use crate::interop::ffi::cuda_driver::{
    cuCtxSynchronize, cuStreamSynchronize, CUdeviceptr, CUDA_SUCCESS,
};
use crate::interop::ffi::cuda_gl_vk_interop::{cuMemcpy2DAsync_v2, CudaMemcpy2D};
use crate::io::ffi::avutil::{av_frame_get_data, av_frame_get_linesize, AVFrame};
use crate::render::device::GpuDevice;
use crate::render::resource::ImportedTexture;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

/// Where one device→array copy's time went, accumulated over every copy this
/// target has performed.
///
/// **Three separate counters because the three waits have three different causes
/// and only one of them is this crate's to remove.** `bench --interop` found
/// `grain_1080p60` — the class whose decode costs 2.5× the same geometry —
/// measuring *slower* on the interop path, and a single "decode cost" figure cannot
/// say whether that is the barrier ahead of the copy, the copy itself, or the sync
/// after it.
///
/// Nanoseconds in `AtomicU64` rather than a `Mutex<Duration>`: this is on the
/// per-frame path, the target is shared behind `&self`, and a lock here would
/// serialise the copy against the registry's own reporting.
#[derive(Default)]
pub struct CopyTiming {
    calls: AtomicU64,
    barrier_ns: AtomicU64,
    issue_ns: AtomicU64,
    sync_ns: AtomicU64,
}

/// A readable snapshot of [`CopyTiming`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CopyTimingSnapshot {
    /// Copies performed.
    pub calls: u64,
    /// Time in the pre-copy barrier that orders this copy after the decode.
    pub barrier: Duration,
    /// Time issuing the two `cuMemcpy2DAsync` calls (asynchronous, so this is the
    /// enqueue cost rather than the transfer).
    pub issue: Duration,
    /// Time in the post-copy `cuStreamSynchronize`, i.e. waiting for the transfer
    /// itself to land before the render graph may sample the textures.
    pub sync: Duration,
}

impl CopyTiming {
    fn record(&self, barrier: Duration, issue: Duration, sync: Duration) {
        self.calls.fetch_add(1, Ordering::Relaxed);
        self.barrier_ns
            .fetch_add(barrier.as_nanos() as u64, Ordering::Relaxed);
        self.issue_ns
            .fetch_add(issue.as_nanos() as u64, Ordering::Relaxed);
        self.sync_ns
            .fetch_add(sync.as_nanos() as u64, Ordering::Relaxed);
    }

    fn snapshot(&self) -> CopyTimingSnapshot {
        CopyTimingSnapshot {
            calls: self.calls.load(Ordering::Relaxed),
            barrier: Duration::from_nanos(self.barrier_ns.load(Ordering::Relaxed)),
            issue: Duration::from_nanos(self.issue_ns.load(Ordering::Relaxed)),
            sync: Duration::from_nanos(self.sync_ns.load(Ordering::Relaxed)),
        }
    }
}

/// A wgpu texture pair (Y plane, UV plane) whose memory is also CUDA-accessible,
/// ready to receive an NVDEC frame directly without any CPU involvement.
///
/// **One of these per SOURCE, allocated once and reused for every frame from it**
/// — not one per frame. Two things depend on that and neither tolerates a
/// per-frame allocation:
///
/// * The [`ImportedTexture`]s below mint their [`crate::render::resource::ViewId`]
///   in [`Self::new`], and eleven nodes key their bind-group cache on the ids they
///   were handed (AGENTS.md gotchas 16 and 18). A fresh target per frame is a
///   fresh id per frame, which rebuilds every one of those caches every frame.
/// * A `SharedTexture` is a `CreateCommittedResource` + `CreateSharedHandle` +
///   `cuImportExternalMemory` per plane. That is not per-frame work.
///
/// The consequence, stated because it is a real limitation and not an oversight:
/// a target holds exactly ONE frame at a time, so the interop path has no frame
/// cache. [`crate::io::interop_decode::InteropDecodeTargets`] records which pts
/// each target currently holds and re-decodes when a different one is asked for.
pub struct DecodeInteropTarget {
    y_slot: SharedTexture,
    uv_slot: SharedTexture,
    /// The graph-side handle for the luma plane, with the one stable `ViewId`.
    y_import: ImportedTexture,
    /// The graph-side handle for the interleaved chroma plane.
    uv_import: ImportedTexture,
    /// Luma dimensions this target was allocated for. Load-bearing: see
    /// [`Self::copy_from_nvdec_frame`], which refuses a frame that does not fit
    /// rather than letting `cuMemcpy2DAsync` write past the array.
    width: u32,
    height: u32,
    /// Where each copy's time went — see [`CopyTiming`].
    timing: CopyTiming,
}

impl DecodeInteropTarget {
    /// Allocate an export-compatible Y/UV texture pair and import both into CUDA.
    ///
    /// The allocations are created as shared D3D12 resources by
    /// [`SharedTexture::new`] — an ordinary `device.create_texture` cannot be
    /// imported by CUDA at all, since the export flag has to be set at allocation
    /// time.
    ///
    /// Takes the context by `Arc` because each `SharedTexture` keeps a share of
    /// it: a CUDA import must not outlive the context it was made against.
    ///
    /// **8-bit NV12 only.** The plane formats below are `R8Unorm`/`Rg8Unorm`, so a
    /// 10-bit source (which `Decoder::emit_frame` reports as `FrameLayout::P010`,
    /// two bytes per sample) would have twice the bytes copied into half the
    /// array. `InteropDecodeTargets::target_for` is the gate that keeps those on
    /// the CPU path; this constructor cannot check it, because the AVFrame that
    /// would say so does not exist yet.
    pub fn new(
        cuda_ctx: std::sync::Arc<CudaContext>,
        device: &GpuDevice,
        transport: crate::interop::capability::InteropTransport,
        width: u32,
        height: u32,
    ) -> Result<Self, CudaError> {
        // Y plane: R8Unorm, full resolution.  UV plane: Rg8Unorm, half resolution
        // (NV12 layout).  These match Phase 2/3's YuvUploadNode formats exactly,
        // so no shader changes are needed.
        //
        // `COPY_SRC` is for verification, and it is not free-of-charge reasoning:
        // `d3d12_shared::resource_flags` maps only `RENDER_ATTACHMENT` and
        // `STORAGE_BINDING` to D3D12 resource flags, so `COPY_SRC` adds no flag to
        // the committed resource and cannot change what CUDA imports. What it buys
        // is the ability to read a plane back and prove the device→array copy
        // actually landed — `cuMemcpy2DAsync` reports success having copied NOTHING
        // whenever the calls run against the wrong context (gotcha 4), and an
        // all-zero Y plane is indistinguishable from a colour bug without a readback.
        // `src/tests/interop_correctness.rs` already does exactly this copy and
        // would have failed wgpu validation the moment `VE_TEST_FILE` was set.
        const PLANE_USAGE: wgpu::TextureUsages = wgpu::TextureUsages::TEXTURE_BINDING
            .union(wgpu::TextureUsages::COPY_DST)
            .union(wgpu::TextureUsages::COPY_SRC)
            .union(wgpu::TextureUsages::STORAGE_BINDING);

        let y_slot = SharedTexture::new(
            std::sync::Arc::clone(&cuda_ctx),
            device,
            transport,
            "DecodeInterop Y Plane",
            width,
            height,
            wgpu::TextureFormat::R8Unorm,
            PLANE_USAGE,
        )?;
        let uv_slot = SharedTexture::new(
            std::sync::Arc::clone(&cuda_ctx),
            device,
            transport,
            "DecodeInterop UV Plane",
            width / 2,
            height / 2,
            wgpu::TextureFormat::Rg8Unorm,
            PLANE_USAGE,
        )?;

        // Minted HERE, once, and cloned per frame from then on — the whole reason
        // this type is per-source rather than per-frame. `PLANE_USAGE` carries
        // `TEXTURE_BINDING`, which is what the reading node needs: the compiler
        // aggregates usages only for resources it CREATES, so an import's flags
        // are set at allocation or not at all.
        let y_import = ImportedTexture::new(std::sync::Arc::clone(&y_slot.texture));
        let uv_import = ImportedTexture::new(std::sync::Arc::clone(&uv_slot.texture));

        Ok(Self {
            y_slot,
            uv_slot,
            y_import,
            uv_import,
            width,
            height,
            timing: CopyTiming::default(),
        })
    }

    /// The wgpu view of the luma plane, for binding in the render graph.
    pub fn y_texture(&self) -> &wgpu::Texture {
        &self.y_slot.texture
    }

    /// The wgpu view of the interleaved chroma plane.
    pub fn uv_texture(&self) -> &wgpu::Texture {
        &self.uv_slot.texture
    }

    /// The luma plane as the graph binds it. Clone it into
    /// [`crate::render::resource::ImportedResources`]; the `ViewId` is the same
    /// across every clone and therefore across every frame.
    pub fn y_import(&self) -> &ImportedTexture {
        &self.y_import
    }

    /// The chroma plane as the graph binds it.
    pub fn uv_import(&self) -> &ImportedTexture {
        &self.uv_import
    }

    /// Luma dimensions this target was allocated for.
    pub fn dimensions(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    /// Copy an NVDEC-decoded frame directly into this target's Y/UV textures.
    /// Called instead of Decoder::decode_into's CPU-copy path whenever
    /// InteropCapability::is_available() is true and the source hw_type is Cuda.
    #[allow(clippy::not_unsafe_ptr_arg_deref)]
    pub fn copy_from_nvdec_frame(
        &self,
        cuda_ctx: &CudaContext,
        frame: *const AVFrame,
        width: u32,
        height: u32,
    ) -> Result<(), CudaError> {
        // Step 0 — the frame must fit the allocation.
        //
        // `cuMemcpy2DAsync` is given `width_in_bytes`/`height` from the CALLER and
        // a destination array with no length attached, so a frame larger than the
        // target is a write past the end of the imported memory: an access
        // violation at best and a silent corruption of whatever D3D12 placed after
        // it at worst. The dimensions come from the AVFrame while the allocation
        // came from the container's `VideoStreamInfo`, and the two are allowed to
        // disagree (a mid-stream resolution change, or a container that lies), so
        // this is a runtime condition rather than an invariant.
        if width > self.width || height > self.height {
            return Err(CudaError::Import(format!(
                "the decoder produced a {width}x{height} frame for a target \
                 allocated at {}x{}; copying it would write past the imported \
                 array, so this source must fall back to the CPU upload path",
                self.width, self.height
            )));
        }

        // SAFETY: `frame` is supplied by the decoder while the decoded AVFrame
        // is still alive; we only read FFmpeg's data and linesize arrays.
        // Step 1 — Extract NVDEC's output device pointers and pitch from the AVFrame.
        let (y_devptr, uv_devptr, pitch) = unsafe {
            let data = av_frame_get_data(frame);
            let linesize = av_frame_get_linesize(frame);
            let y_ptr = *data.add(0) as u64;
            let uv_ptr = *data.add(1) as u64;
            let pitch = *linesize.add(0) as usize;
            (y_ptr as CUdeviceptr, uv_ptr as CUdeviceptr, pitch)
        };

        let y_array = self.y_slot.external.cuda_array();
        let uv_array = self.uv_slot.external.cuda_array();

        // Step 1.5 — WAIT FOR THE DECODER, and this is not the same wait as step 3.
        //
        // NVDEC writes its output surface on **FFmpeg's** CUDA stream
        // (`AVCUDADeviceContext::stream`); the copies below run on the stream
        // `CudaContext` created. Two streams in one context are unordered, so the
        // copy can read the surface while the decode is still writing it. There is
        // no error and no counter for that: the copy succeeds and returns a frame
        // that is part this picture and part the last one.
        //
        // MEASURED, on `bench --interop` before this barrier existed: 15-22% of the
        // pixels that move between consecutive frames came back holding the PREVIOUS
        // frame's content, concentrated on moving edges, and the interop arm's output
        // varied run to run while the CPU arm was bit-identical across runs. That
        // run-to-run variation is the signature — a colour or layout bug is
        // deterministic; a race is not.
        //
        // **This barrier is only correct because both sides share one `CUcontext`.**
        // `cuCtxSynchronize` waits for the *current* context, so with FFmpeg in a
        // context of its own (which is what `av_hwdevice_ctx_create(flags = 0)` gives)
        // it waits for our own idle stream and orders nothing — the pixel error only
        // halved, 162 → 91, when this was added without
        // `AV_CUDA_USE_PRIMARY_CONTEXT`. See `HwDeviceType::create_flags`.
        //
        // `cuCtxSynchronize` rather than `cuStreamSynchronize(ffmpeg_stream)` because
        // reading FFmpeg's stream handle means a hard-coded offset into
        // `AVCUDADeviceContext`, which AGENTS.md requires a `nvchk/` probe to
        // justify and which changes between FFmpeg versions. Its cost is COUNTED
        // rather than assumed — `Self::timing()` reports it per copy, which is how
        // the "it usually finds nothing to wait for" claim stays falsifiable.
        let t_barrier = Instant::now();
        let ret = cuda_ctx.with_context(|_| unsafe { cuCtxSynchronize() });
        let barrier = t_barrier.elapsed();
        if ret != CUDA_SUCCESS {
            return Err(CudaError::Import(format!(
                "cuCtxSynchronize before the NVDEC copy failed: {}",
                crate::interop::ffi::cuda_driver::cu_err_to_string(ret)
            )));
        }

        // Step 2 — Issue device-to-array copies for each plane via cuMemcpy2DAsync.
        // This is a GPU-side copy (device memory → CUDA array), with zero CPU/PCIe involvement.
        let t_issue = Instant::now();
        let ret = cuda_ctx.with_context(|stream| unsafe {
            // Y plane — full resolution
            let y_copy = CudaMemcpy2D {
                src_x_in_bytes: 0,
                src_y: 0,
                src_member_type: 2, // CU_MEMORYTYPE_DEVICE
                src_host: std::ptr::null(),
                src_device: y_devptr,
                src_array: std::ptr::null_mut(),
                src_pitch: pitch,
                dst_x_in_bytes: 0,
                dst_y: 0,
                dst_member_type: 3, // CU_MEMORYTYPE_ARRAY
                dst_host: std::ptr::null_mut(),
                dst_device: 0,
                dst_array: y_array,
                dst_pitch: 0,
                width_in_bytes: width as usize,
                height: height as usize,
            };
            let r = cuMemcpy2DAsync_v2(&y_copy, stream);
            if r != CUDA_SUCCESS {
                return r;
            }

            // UV plane — half resolution (NV12: interleaved U and V)
            let uv_copy = CudaMemcpy2D {
                src_x_in_bytes: 0,
                src_y: 0,
                src_member_type: 2,
                src_host: std::ptr::null(),
                src_device: uv_devptr,
                src_array: std::ptr::null_mut(),
                src_pitch: pitch, // NV12 UV pitch is same as Y pitch
                dst_x_in_bytes: 0,
                dst_y: 0,
                dst_member_type: 3,
                dst_host: std::ptr::null_mut(),
                dst_device: 0,
                dst_array: uv_array,
                dst_pitch: 0,
                width_in_bytes: (width as usize), // UV interleaved: same row width in bytes
                height: (height / 2) as usize,
            };
            cuMemcpy2DAsync_v2(&uv_copy, stream)
        });
        let issue = t_issue.elapsed();

        if ret != CUDA_SUCCESS {
            return Err(CudaError::Import(
                crate::interop::ffi::cuda_driver::cu_err_to_string(ret),
            ));
        }

        // Step 3 — Synchronize before the texture is used by the render graph.
        // wgpu has no visibility into CUDA stream completion, so we must sync explicitly.
        // A future optimization would use exported CUDA semaphores for timeline sync.
        //
        // Timed separately from the barrier above: this one waits for OUR transfer,
        // the other for the DECODER, and a class where the interop path loses is a
        // class where one of the two is expensive — a single figure cannot say which.
        let t_sync = Instant::now();
        cuda_ctx.with_context(|stream| unsafe {
            cuStreamSynchronize(stream);
        });
        self.timing.record(barrier, issue, t_sync.elapsed());

        Ok(())
    }

    /// Where this target's copies spent their time — see [`CopyTiming`].
    pub fn timing(&self) -> CopyTimingSnapshot {
        self.timing.snapshot()
    }
}
