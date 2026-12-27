// src/io/ffi/hw_accel.rs
// Hardware acceleration probe and device initialisation.

#[allow(unused_imports)]
use super::avcodec::AVCodecContext;
use super::avutil::AVBufferRef;

#[repr(C)]
pub struct AVHWDeviceContext {
    _opaque: [u8; 0],
}

/// Hardware device types we support, in preference order.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum HwDeviceType {
    Cuda,         // NVIDIA — AV_HWDEVICE_TYPE_CUDA = 2
    D3D11Va,      // Windows — AV_HWDEVICE_TYPE_D3D11VA = 11
    D3D12Va,      // Windows — AV_HWDEVICE_TYPE_D3D12VA = 13
    VideoToolbox, // macOS — AV_HWDEVICE_TYPE_VIDEOTOOLBOX = 9
    Vaapi,        // Linux — AV_HWDEVICE_TYPE_VAAPI = 6
    None,         // software fallback (no hardware)
}

impl HwDeviceType {
    /// FFmpeg `AV_HWDEVICE_TYPE_*` integer value for this type, resolved by name.
    ///
    /// The enum is not a stable ABI and these names used to be hardcoded wrong:
    /// `D3D11Va` was 11 (which is `VULKAN`) and `D3D12Va` was 13 (which is
    /// `AMF`), while the real values are 7 and 12.  It went unnoticed because
    /// CUDA was always first in the preference list on Windows; the moment a
    /// codec could not use CUDA, "D3D11VA" created a Vulkan device and FFmpeg
    /// failed with `Device type d3d11va expected for hardware decoding, but got
    /// vulkan`.  Look the name up in the linked libavutil instead of guessing.
    pub fn ffi_value(self) -> i32 {
        let name: &[u8] = match self {
            HwDeviceType::Cuda => b"cuda\0",
            HwDeviceType::D3D11Va => b"d3d11va\0",
            HwDeviceType::D3D12Va => b"d3d12va\0",
            HwDeviceType::VideoToolbox => b"videotoolbox\0",
            HwDeviceType::Vaapi => b"vaapi\0",
            HwDeviceType::None => return 0,
        };
        let ty = unsafe { av_hwdevice_find_type_by_name(name.as_ptr() as *const std::ffi::c_char) };
        if ty < 0 {
            0
        } else {
            ty
        }
    }

    /// `av_hwdevice_ctx_create` flags for this type.
    ///
    /// **`AV_CUDA_USE_PRIMARY_CONTEXT` for CUDA, and it is load-bearing for the
    /// interop decode path.** With `flags = 0` FFmpeg calls `cuCtxCreate` and gets a
    /// context of its own, while [`crate::interop::cuda_context::CudaContext`]
    /// retains the device's *primary* context — two `CUcontext`s on one device. The
    /// copy in `DecodeInteropTarget::copy_from_nvdec_frame` still succeeds, because
    /// unified addressing makes a device pointer valid process-wide, but **no
    /// synchronisation in our context can order against work in FFmpeg's**:
    /// `cuCtxSynchronize` waits for the current context only, and
    /// `cuStreamSynchronize` waits for one stream in it.
    ///
    /// Measured symptom, on `bench --interop` with the two contexts: 15-22% of the
    /// pixels that move between consecutive frames came back holding the previous
    /// frame's content, concentrated on moving edges, and the interop arm's output
    /// varied run to run while the CPU arm was bit-identical across runs. No error,
    /// no counter, no failing test — the same shape as gotchas 14, 16 and 18.
    ///
    /// The flag is what makes `cuda_context.rs`'s claim ("shares the same context as
    /// FFmpeg's hwcontext_cuda") true rather than aspirational. `1 << 0` from
    /// `libavutil/hwcontext_cuda.h`; the value is stable API, and passing it to a
    /// non-CUDA device type would be meaningless, so every other arm passes 0.
    pub fn create_flags(self) -> std::ffi::c_int {
        match self {
            // AV_CUDA_USE_PRIMARY_CONTEXT
            HwDeviceType::Cuda => 1,
            _ => 0,
        }
    }
}

#[link(name = "avutil")]
unsafe extern "C" {
    /// Create a hardware device context of the given type.
    /// On success: `*device_ctx` points to a ref-counted `AVBufferRef`, returns 0.
    /// On failure: `*device_ctx = NULL`, returns negative AVERROR.
    pub fn av_hwdevice_ctx_create(
        device_ctx: *mut *mut AVBufferRef,
        device_type: std::ffi::c_int,
        device: *const std::ffi::c_char,
        opts: *mut super::avutil::AVDictionary,
        flags: std::ffi::c_int,
    ) -> std::ffi::c_int;

    /// Look up an `AVHWDeviceType` by its FFmpeg name ("cuda", "d3d11va", ...).
    /// Returns the enum value or a negative AVERROR.
    pub fn av_hwdevice_find_type_by_name(name: *const std::ffi::c_char) -> std::ffi::c_int;

    /// Canonical FFmpeg name for an `AVHWDeviceType`, or NULL if it is invalid.
    pub fn av_hwdevice_get_type_name(device_type: std::ffi::c_int) -> *const std::ffi::c_char;

    /// Transfer a hardware frame to a software frame.
    /// `dst` must be a pre-allocated software `AVFrame`.
    pub fn av_hwframe_transfer_data(
        dst: *mut super::avutil::AVFrame,
        src: *const super::avutil::AVFrame,
        flags: std::ffi::c_int,
    ) -> std::ffi::c_int;

    /// Unref a buffer reference (decrement ref count; may free the buffer).
    pub fn av_buffer_unref(buf: *mut *mut AVBufferRef);
}

/// Probe hardware device types in preference order and return the first that
/// both works on this host and is advertised by `codec`.
///
/// Returns `Ok(Some((type, ctx)))` if a hardware device was successfully created,
/// `Ok(None)` if all types failed or none is supported by the codec (software
/// fallback), or `Err` on a hard failure.
///
/// The codec filter is not optional: creating a CUDA device succeeds on any
/// NVIDIA host, but the native H.264 decoder in the LGPL FFmpeg build has no
/// CUDA hw_config (cuvid is GPL).  Attaching it anyway makes FFmpeg decode in
/// software while the caller believes hardware is active; `emit_frame` then
/// calls `av_hwframe_transfer_data` on a system-memory frame, gets EINVAL and
/// drops every frame.
///
/// # Safety
///
/// `codec` must point at a live, initialised `AVCodec` - the kind `avcodec_find_decoder`
/// returns - for as long as the call runs. The first step below hands it to
/// `avcodec_supports_hw_device`, which walks the codec's `hw_config` list, so a null or
/// dangling pointer is undefined behaviour before this function can decide anything about
/// it. Being `unsafe fn` is what makes that a stated precondition instead of a hope: as a
/// safe function it would have been callable with `std::ptr::null()`, a value any caller can
/// produce, and no check inside could have caught a dangling pointer.
pub unsafe fn probe_hardware_device(
    codec: *const super::avcodec::AVCodec,
) -> Result<Option<(HwDeviceType, *mut AVBufferRef)>, HwAccelError> {
    use super::avcodec::avcodec_supports_hw_device;

    // Step 1 — Build platform-specific preference list
    //
    // Only CUDA, on purpose. The rest of the pipeline is built for it: the interop
    // decode path imports CUDA device memory, and `HwDeviceType::Cuda` is the only
    // value `InteropDecode` accepts. D3D11VA/D3D12VA sit behind their own enum
    // values and would need a hardware-frame bridge before they can feed the graph;
    // they are handled as a separate, measured change, not as a fallback here.
    #[cfg(target_os = "windows")]
    let preferred: &[HwDeviceType] = &[HwDeviceType::Cuda];
    #[cfg(target_os = "macos")]
    let preferred: &[HwDeviceType] = &[HwDeviceType::VideoToolbox];
    #[cfg(target_os = "linux")]
    let preferred: &[HwDeviceType] = &[HwDeviceType::Cuda, HwDeviceType::Vaapi];
    #[cfg(not(any(target_os = "windows", target_os = "macos", target_os = "linux")))]
    let preferred: &[HwDeviceType] = &[];

    // Step 2 — Try each type in order, skipping types the codec cannot use
    for &hw_type in preferred {
        if unsafe { avcodec_supports_hw_device(codec, hw_type.ffi_value()) } == 0 {
            continue;
        }
        let mut ctx: *mut AVBufferRef = std::ptr::null_mut();
        let ret = unsafe {
            av_hwdevice_ctx_create(
                &mut ctx,
                hw_type.ffi_value(),
                std::ptr::null(),
                std::ptr::null_mut(),
                // CUDA gets AV_CUDA_USE_PRIMARY_CONTEXT — see `create_flags`. Without
                // it FFmpeg makes its own context and nothing in ours can synchronise
                // against the decode.
                hw_type.create_flags(),
            )
        };
        if ret == 0 {
            return Ok(Some((hw_type, ctx)));
        }
        eprintln!(
            "[hw_accel] {:?} unavailable: {}",
            hw_type,
            super::avutil::av_err_to_string(ret)
        );
    }

    // Step 3 — All failed → software fallback
    Ok(None)
}

#[derive(Debug)]
pub enum HwAccelError {
    #[allow(dead_code)]
    AllDevicesFailed,
}
