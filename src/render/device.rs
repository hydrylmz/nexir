// src/render/device.rs

use std::sync::{Arc, Mutex};

/// Owns the wgpu instance, adapter, device, and queue.
/// Clone-safe via Arc internals. Pass `&GpuDevice` everywhere — never clone the device.
pub struct GpuDevice {
    pub instance: wgpu::Instance,
    pub adapter: wgpu::Adapter,
    pub device: Arc<wgpu::Device>,
    pub queue: Arc<wgpu::Queue>,
    /// Best texture format supported by the adapter for RGBA16Float rendering.
    pub hdr_format: wgpu::TextureFormat,
    /// Surface format (the swapchain's pixel format, always SDR).
    /// Uses Mutex for interior mutability so GpuDevice can be shared behind Arc across threads.
    pub surface_format: Mutex<wgpu::TextureFormat>,
    /// Whether the device supports TEXTURE_BINDING_ARRAY and SAMPLED_TEXTURE_AND_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING
    pub has_binding_arrays: bool,
    /// Whether the device was created with `TIMESTAMP_QUERY`, i.e. whether
    /// `CommandEncoder::write_timestamp` may be called at all.
    ///
    /// Requested opportunistically: it is a profiling feature, so a device that
    /// lacks it must still work — every GPU-time column then prints `n/a`
    /// rather than a CPU-side number wearing a GPU label.
    pub has_timestamp_queries: bool,
    /// Set when the graphics device stops working under us — a driver reset (TDR),
    /// a removed GPU, or the display driver crashing.
    ///
    /// Nothing in the API can tell: `Queue::submit` returns `()`, so there is no
    /// `Result` to inspect, and a loss that arrives there arrives as a panic this
    /// flag never sees. See [`DeviceLoss`].
    pub loss: DeviceLoss,
}

impl GpuDevice {
    fn select_best_adapter(
        instance: &wgpu::Instance,
        compatible_surface: Option<&wgpu::Surface<'_>>,
    ) -> Option<wgpu::Adapter> {
        let adapters = instance.enumerate_adapters(wgpu::Backends::all());
        for adapter in &adapters {
            let info = adapter.get_info();
            log::info!(
                "Found GPU Adapter: {} (Vendor: 0x{:X}, Backend: {:?})",
                info.name,
                info.vendor,
                info.backend
            );
        }

        let mut chosen_idx = None;

        // Pass 1: NVIDIA + Preferred backend (Dx12 on Windows, Vulkan on Linux)
        for (i, adapter) in adapters.iter().enumerate() {
            let info = adapter.get_info();
            if info.vendor == 0x10DE {
                let is_preferred = if cfg!(target_os = "windows") {
                    info.backend == wgpu::Backend::Dx12
                } else if cfg!(target_os = "linux") {
                    info.backend == wgpu::Backend::Vulkan
                } else {
                    true
                };
                if is_preferred {
                    if let Some(surf) = compatible_surface {
                        if adapter.is_surface_supported(surf) {
                            chosen_idx = Some(i);
                            break;
                        }
                    } else {
                        chosen_idx = Some(i);
                        break;
                    }
                }
            }
        }

        // Pass 2: NVIDIA + Any backend
        if chosen_idx.is_none() {
            for (i, adapter) in adapters.iter().enumerate() {
                let info = adapter.get_info();
                if info.vendor == 0x10DE {
                    if let Some(surf) = compatible_surface {
                        if adapter.is_surface_supported(surf) {
                            chosen_idx = Some(i);
                            break;
                        }
                    } else {
                        chosen_idx = Some(i);
                        break;
                    }
                }
            }
        }

        if let Some(idx) = chosen_idx {
            let mut adapters_mut = adapters;
            return Some(adapters_mut.remove(idx));
        }

        None
    }

    /// The preferred wgpu backend for this OS.
    /// On Windows we force DX12 because CUDA/NVENC interop uses D3D12Win32Handle —
    /// a Vulkan surface cannot be shared with a DX12 CUDA interop context.
    /// On Linux Vulkan is preferred for the same reason (VkExternalMemoryFd).
    fn preferred_backends() -> wgpu::Backends {
        if cfg!(target_os = "windows") {
            wgpu::Backends::DX12
        } else if cfg!(target_os = "linux") {
            wgpu::Backends::VULKAN
        } else {
            wgpu::Backends::all()
        }
    }

    /// Create a GpuDevice without any window (for headless/test use).
    pub async fn new_headless() -> Result<Self, DeviceError> {
        // Step 1: Create wgpu instance — use the OS-preferred backend so that
        // CUDA/NVENC interop works (DX12 on Windows, Vulkan on Linux).
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: Self::preferred_backends(),
            ..Default::default()
        });

        // Step 2: Request adapter
        let chosen_adapter = Self::select_best_adapter(&instance, None);

        let adapter = match chosen_adapter {
            Some(a) => a,
            None => instance
                .request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::HighPerformance,
                    compatible_surface: None,
                    force_fallback_adapter: false,
                })
                .await
                .ok_or(DeviceError::NoAdapter)?,
        };

        log::info!(
            "Selected GPU Adapter: {} (Vendor: 0x{:X}, Backend: {:?})",
            adapter.get_info().name,
            adapter.get_info().vendor,
            adapter.get_info().backend
        );

        let adapter_features = adapter.features();
        let has_binding_arrays = adapter_features.contains(wgpu::Features::TEXTURE_BINDING_ARRAY)
            && adapter_features.contains(
                wgpu::Features::SAMPLED_TEXTURE_AND_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING,
            );

        let mut required_features = wgpu::Features::PUSH_CONSTANTS;
        if has_binding_arrays {
            required_features |= wgpu::Features::TEXTURE_BINDING_ARRAY
                | wgpu::Features::SAMPLED_TEXTURE_AND_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING;
        }
        if adapter_features.contains(wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES) {
            required_features |= wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES;
        }

        // Profiling only, so it is requested when offered and never required:
        // `GpuTimer` degrades to reporting nothing when this is false.
        let has_timestamp_queries = adapter_features.contains(wgpu::Features::TIMESTAMP_QUERY);
        if has_timestamp_queries {
            required_features |= wgpu::Features::TIMESTAMP_QUERY;
        }

        // Step 3: Request device and queue
        let (device, queue) = adapter
            .request_device(
                &wgpu::DeviceDescriptor {
                    label: Some("video_engine_device"),
                    required_features,
                    required_limits: wgpu::Limits {
                        max_push_constant_size: 128,
                        ..wgpu::Limits::default()
                    },
                },
                None,
            )
            .await
            .map_err(DeviceError::NoDevice)?;

        // Step 4: Detect hdr_format
        let format_features = adapter.get_texture_format_features(wgpu::TextureFormat::Rgba16Float);
        let hdr_format = if format_features
            .allowed_usages
            .contains(wgpu::TextureUsages::STORAGE_BINDING)
        {
            wgpu::TextureFormat::Rgba16Float
        } else {
            wgpu::TextureFormat::Rgba8Unorm
        };

        // Step 5: surface_format placeholder
        let surface_format = wgpu::TextureFormat::Bgra8UnormSrgb;

        Ok(Self {
            instance,
            adapter,
            device: Arc::new(device),
            queue: Arc::new(queue),
            hdr_format,
            surface_format: Mutex::new(surface_format),
            has_binding_arrays,
            has_timestamp_queries,
            // Headless devices keep wgpu's default panic-on-error handler: in a
            // test binary a GPU error MUST fail the test. Only the windowed
            // device records loss instead of panicking.
            loss: DeviceLoss::new(),
        })
    }

    /// Create a GpuDevice with an OS window surface.
    pub async fn new_with_surface<'window>(
        target: wgpu::SurfaceTarget<'window>,
        window_width: u32,
        window_height: u32,
    ) -> Result<(Self, wgpu::Surface<'window>), DeviceError> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            // Use OS-preferred backend so the surface and adapter share the same
            // backend, enabling CUDA/NVENC interop (DX12 on Windows).
            backends: Self::preferred_backends(),
            ..Default::default()
        });

        // The surface needs to be created before we request the adapter,
        // so we can request an adapter compatible with this surface.
        let surface = instance
            .create_surface(target)
            .map_err(|_| DeviceError::SurfaceIncompatible)?;

        let chosen_adapter = Self::select_best_adapter(&instance, Some(&surface));

        let adapter = match chosen_adapter {
            Some(a) => a,
            None => instance
                .request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::HighPerformance,
                    compatible_surface: Some(&surface),
                    force_fallback_adapter: false,
                })
                .await
                .ok_or(DeviceError::NoAdapter)?,
        };

        log::info!(
            "Selected GPU Adapter: {} (Vendor: 0x{:X}, Backend: {:?})",
            adapter.get_info().name,
            adapter.get_info().vendor,
            adapter.get_info().backend
        );

        let adapter_features = adapter.features();
        let has_binding_arrays = adapter_features.contains(wgpu::Features::TEXTURE_BINDING_ARRAY)
            && adapter_features.contains(
                wgpu::Features::SAMPLED_TEXTURE_AND_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING,
            );

        let mut required_features = wgpu::Features::PUSH_CONSTANTS;
        if has_binding_arrays {
            required_features |= wgpu::Features::TEXTURE_BINDING_ARRAY
                | wgpu::Features::SAMPLED_TEXTURE_AND_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING;
        }
        if adapter_features.contains(wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES) {
            required_features |= wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES;
        }

        // Same opportunistic request as `new_headless` — the two constructors
        // build `required_features` independently, so a feature added to one and
        // not the other is a bug that only shows up in the UI or only in the
        // bench.
        let has_timestamp_queries = adapter_features.contains(wgpu::Features::TIMESTAMP_QUERY);
        if has_timestamp_queries {
            required_features |= wgpu::Features::TIMESTAMP_QUERY;
        }

        let (device, queue) = adapter
            .request_device(
                &wgpu::DeviceDescriptor {
                    label: Some("video_engine_device"),
                    required_features,
                    required_limits: wgpu::Limits {
                        max_push_constant_size: 128,
                        ..wgpu::Limits::default()
                    },
                },
                None,
            )
            .await
            .map_err(DeviceError::NoDevice)?;

        // A driver reset must not kill the editor. Two things must be true for
        // that, and this handler only covers one of them.
        //
        // A failed resource creation reports through wgpu's error sink
        // (`handle_error`, `wgpu-0.19.4/src/backend/wgpu_core.rs:234`), whose
        // default handler PANICS (`:3005-3006`) — which is what killed the release
        // build on 2026-12-26. Installing this handler is what turns that shape
        // into a recorded loss the caller can save from.
        //
        // `Queue::submit` does not use the sink. `queue_submit` calls
        // `handle_error_fatal` (`:2225`), which is an unconditional
        // `panic!("Error in {operation}: {f}")` (`:278-282`) with no sink and
        // therefore no handler in the path — ours or the default — so a submit
        // loss still panics with this handler installed, and the removal probe
        // below never runs for it. Measured on 2026-12-27 with a forced removal:
        // the panic came from `:2225` reading "Error in Queue::submit: Validation
        // Error / Parent device is lost", directly after `wgpu_hal` logged
        // "Signal fence failed: 0x887A0005" (`DXGI_ERROR_DEVICE_REMOVED`), and the
        // editor survived only because `ui/src/frame_guard.rs` catches that panic
        // and recognises the wording. `Surface::get_current_texture_view`,
        // `Surface::present` and `Device::poll` bypass the sink the same way.
        //
        // Only this constructor does it. `new_headless` is what every test uses,
        // and a test must still fail loudly on a GPU error; this one is called
        // from exactly one place, `ui/src/main.rs`.
        let loss = DeviceLoss::new();
        {
            let loss = loss.clone();
            // Taken here, outside the handler, because the handler cannot take it:
            // it runs inside wgpu's own error reporting, see [`RemovalProbe`].
            let probe = RemovalProbe::from_wgpu(&device);
            device.on_uncaptured_error(Box::new(move |err| {
                let text = err.to_string();
                if is_device_lost_text(&text) {
                    loss.mark(text);
                } else if let Some(hr) = probe.removed_reason() {
                    // The wording is not a recognised loss, but that only means
                    // wgpu did not name it. A DX12 resource creation that fails
                    // because the device is gone never reaches the code that
                    // would translate the HRESULT into "Device is lost":
                    // `create_texture_resource` null-checks the resource it got
                    // back (`wgpu-hal-0.19.5/src/dx12/suballocation.rs:168`)
                    // before `into_device_result` can map it
                    // (`wgpu-hal-0.19.5/src/dx12/device.rs:439`), so the first
                    // texture after a reset arrives as
                    // "Creation of a resource failed for a reason other than
                    // running out of memory." D3D12 knows which of the two this
                    // was, so ask it instead of reading the wording. Measured on
                    // a live device: a healthy device answers `S_OK`, which is
                    // why a bad descriptor still panics below.
                    if is_device_removed_reason(hr) {
                        log::error!(
                            "[gpu] D3D12 reports the device as removed (HRESULT \
                             0x{:08X}): {text}",
                            hr as u32
                        );
                        loss.mark(format!(
                            "{text} (device removed, HRESULT 0x{:08X})",
                            hr as u32
                        ));
                    } else {
                        // D3D12 says the device is fine, so this is ours.
                        // Everything that is not a lost device keeps wgpu's own
                        // semantics: panic, so the panic hook writes
                        // nexir_crash.log. A bug in our render graph must stay
                        // loud, not become a log line nobody reads.
                        panic!("wgpu error: {text}");
                    }
                } else {
                    // Not D3D12: there is no driver question left to ask, so the
                    // wording is all there is and it stays a bug until proven
                    // otherwise.
                    panic!("wgpu error: {text}");
                }
            }));
        }

        let format_features = adapter.get_texture_format_features(wgpu::TextureFormat::Rgba16Float);
        let hdr_format = if format_features
            .allowed_usages
            .contains(wgpu::TextureUsages::STORAGE_BINDING)
        {
            wgpu::TextureFormat::Rgba16Float
        } else {
            wgpu::TextureFormat::Rgba8Unorm
        };

        // Initialize our struct with a dummy surface format, then call configure_surface to set it properly
        let gpu_device = Self {
            instance,
            adapter,
            device: Arc::new(device),
            queue: Arc::new(queue),
            hdr_format,
            surface_format: Mutex::new(wgpu::TextureFormat::Bgra8UnormSrgb),
            has_binding_arrays,
            has_timestamp_queries,
            loss,
        };

        gpu_device.configure_surface(&surface, window_width, window_height);

        Ok((gpu_device, surface))
    }

    /// Has this device been lost? A true here means every further submission is
    /// futile — the caller must stop rendering and preserve the user's work.
    pub fn is_lost(&self) -> bool {
        self.loss.is_lost()
    }

    /// The first message that reported the loss, for the log and for the user.
    pub fn loss_reason(&self) -> Option<String> {
        self.loss.reason()
    }

    /// Configure (or reconfigure) the swapchain for a given surface and size.
    pub fn configure_surface(&self, surface: &wgpu::Surface, width: u32, height: u32) {
        // Step 1: Get surface formats
        let capabilities = surface.get_capabilities(&self.adapter);
        let chosen_format = capabilities
            .formats
            .iter()
            .find(|f| f.is_srgb())
            .copied()
            .unwrap_or(capabilities.formats[0]);

        // Step 2: Configure surface
        surface.configure(
            &self.device,
            &wgpu::SurfaceConfiguration {
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                format: chosen_format,
                width,
                height,
                present_mode: wgpu::PresentMode::Mailbox,
                alpha_mode: wgpu::CompositeAlphaMode::Opaque,
                view_formats: vec![],
                desired_maximum_frame_latency: 2,
            },
        );

        // Step 3: Update format
        *self.surface_format.lock().unwrap() = chosen_format;
    }

    /// Begin a frame: create a CommandEncoder.
    pub fn begin_frame(&self) -> wgpu::CommandEncoder {
        self.device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("frame_encoder"),
            })
    }

    /// Submit a completed CommandEncoder to the GPU queue. Returns the
    /// submission index so callers can use `poll(WaitForSubmissionIndex(idx))`
    /// to wait only for this specific batch of work rather than all pending work.
    ///
    /// **The export must not use that wait.** `wgpu-core` reports the submission as done
    /// after its own 5 s fence timeout whether or not the GPU ran it, so the index is the
    /// wrong instrument for a wait whose answer becomes file contents; use
    /// [`crate::export::gpu_wait::record_submitted_work`] instead, which waits on the
    /// submission's completion callback and gives up on a bound of its own. The import
    /// decode path (`src/io/interop_decode.rs`) still uses the index for a
    /// read-after-write guard and is named as remaining scope there; besides that, the
    /// other users are profiling and benchmarks, where the blocking poll is the thing
    /// being measured.
    pub fn submit(&self, encoder: wgpu::CommandEncoder) -> wgpu::SubmissionIndex {
        self.queue.submit(std::iter::once(encoder.finish()))
    }

    /// Allocate a GPU texture with standard parameters for this engine.
    pub fn create_texture(
        &self,
        label: Option<&str>,
        width: u32,
        height: u32,
        format: wgpu::TextureFormat,
        usage: wgpu::TextureUsages,
    ) -> wgpu::Texture {
        self.device.create_texture(&wgpu::TextureDescriptor {
            label,
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage,
            view_formats: &[],
        })
    }
}

#[derive(Debug)]
pub enum DeviceError {
    NoAdapter,
    NoDevice(wgpu::RequestDeviceError),
    SurfaceIncompatible,
}

// ─────────────────────────────────────────────────────────────────────────────
// Device loss
// ─────────────────────────────────────────────────────────────────────────────

/// Shared, lock-light record of whether the device behind a [`GpuDevice`] has
/// been lost, and the first message that said so.
///
/// Why a flag at all: `Queue::submit` returns `()`, so a lost device has no
/// return value to check. Errors that reach wgpu's error sink — a failed resource
/// creation, for instance — have no other route back to the caller either, and the
/// sink's default handler PANICS
/// (`wgpu-0.19.4/src/backend/wgpu_core.rs:3005-3006`). For a test binary that is
/// the right behaviour — a validation bug must fail the test. For the editor it
/// means a driver reset (TDR) kills the process. The handler installed on the
/// windowed device writes here instead of panicking, so the app can save and tell
/// the user.
///
/// What it cannot cover, measured on 2026-12-27 with a forced removal: the
/// operations wgpu routes through `handle_error_fatal` rather than the sink —
/// `Queue::submit` (`:2225`, definition `:278-282`), `Device::poll`,
/// `Surface::get_current_texture_view` and `Surface::present` — panic whatever
/// handler is installed, so a loss that arrives there leaves this flag clear.
/// `is_lost() == false` therefore does not mean the device is healthy; the other
/// half of the survival path is `ui/src/frame_guard.rs` catching that panic and
/// recognising the wording.
///
/// Deliberately not using `Device::set_device_lost_callback`: in wgpu 0.19.4 that
/// closure only fires when the device is dropped, replaced or destroyed
/// (`wgpu-core-0.19.4/src/global.rs:2232-2234`, `:2266`,
/// `wgpu-core-0.19.4/src/resource.rs:386-390`), not when the driver resets the
/// GPU. It cannot detect a TDR at this version.
#[derive(Clone, Default)]
pub struct DeviceLoss {
    lost: std::sync::Arc<std::sync::atomic::AtomicBool>,
    reason: std::sync::Arc<Mutex<Option<String>>>,
}

impl DeviceLoss {
    pub fn new() -> Self {
        Self::default()
    }

    /// Record a loss. First writer wins: the first message is the cause, later
    /// ones are the cascade of every queued submission failing after it.
    pub fn mark(&self, message: impl Into<String>) {
        self.lost.store(true, std::sync::atomic::Ordering::Relaxed);
        let mut reason = self.reason.lock().unwrap_or_else(|e| e.into_inner());
        if reason.is_none() {
            *reason = Some(message.into());
        }
    }

    pub fn is_lost(&self) -> bool {
        self.lost.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// The first recorded message, for display and for the log.
    pub fn reason(&self) -> Option<String> {
        self.reason
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }
}

/// Is this `ID3D12Device::GetDeviceRemovedReason` result a device that is gone?
///
/// D3D12 answers `S_OK` while the device is usable and a removal code
/// (`DXGI_ERROR_DEVICE_REMOVED`, `_HUNG`, `_RESET`) once it is not. Anything else
/// counts as gone as well: a driver that returns some other failure to "is your
/// device still there?" is not in a state a frame can render in, and the code is
/// logged either way, so an unexpected answer is visible instead of quietly
/// reclassified. An answer of `S_OK` is what keeps a bad texture descriptor our
/// fault, which is the entire value of asking.
pub fn is_device_removed_reason(hr: i32) -> bool {
    /// `S_OK`, spelled locally rather than pulled in for one constant.
    const S_OK: i32 = 0;
    hr != S_OK
}

/// An `AddRef`'d handle on the same `ID3D12Device` wgpu drives, kept so the
/// uncaptured-error handler can ask D3D12 whether the device is gone.
///
/// Scope: it only sees errors that reach the sink. A loss that arrives through
/// `handle_error_fatal` — `Queue::submit` above all, which is how the 2026-12-27
/// forced removal actually arrived — panics past this probe and past the handler,
/// and is caught by `ui/src/frame_guard.rs` instead. See the comment in
/// [`GpuDevice::new_with_surface`].
///
/// Two measured constraints decide its shape:
///
/// - **It is taken at construction, never inside the handler.** The handler runs
///   while wgpu holds its error-sink mutex: `handle_error` locks
///   `Mutex<ErrorSinkRaw>` and only then calls the handler
///   (`wgpu-0.19.4/src/backend/wgpu_core.rs:248`), so a handler that makes a
///   second wgpu call that reports an error re-locks a non-reentrant mutex and
///   blocks forever (measured: a nested `create_texture` had still not returned
///   after 20 s). `as_hal` itself does not block — it only read-locks the
///   backend's device registry, and the reporting call site has already released
///   its own guard (`wgpu_core.rs:1245-1252`), which `tests/handler_as_hal_probe.rs`
///   verifies. Taking the handle here anyway means the handler holds no wgpu lock on
///   any call site, including the ones a probe could not cover.
/// - **`wgpu::Device` is not `Clone` in 0.19.4**, so a handler that wanted to
///   keep one would have to hold `Arc<wgpu::Device>` — owned by the error sink
///   inside the very device it points at, a cycle that keeps the D3D12 device
///   alive for the life of the process.
pub struct RemovalProbe(Option<d3d12::Device>);

// `d3d12`'s COM wrappers are `!Send`, but D3D12 objects are documented for
// multithreaded use, which is why wgpu puts this same type behind `unsafe impl
// Send` for its own `dx12::Device` (`wgpu-hal-0.19.5/src/dx12/mod.rs`). The
// handle is used for one state query that takes no device lock.
unsafe impl Send for RemovalProbe {}

impl RemovalProbe {
    /// The raw device behind `device`, or nothing on a backend that is not D3D12.
    ///
    /// This is wgpu's hal escape hatch, the same one
    /// [`crate::interop::external_texture`] uses to create shared textures.
    fn from_wgpu(device: &wgpu::Device) -> Self {
        let raw = unsafe {
            device
                .as_hal::<wgpu_hal::api::Dx12, _, _>(|hal| hal.map(|hal| hal.raw_device().clone()))
        };
        RemovalProbe(raw.flatten())
    }

    /// The HRESULT from `GetDeviceRemovedReason`, or `None` when there is no
    /// D3D12 device to ask.
    ///
    /// `GetDeviceRemovedReason` is a D3D12 state query: it reads the device's own
    /// removal status and takes no wgpu lock and no device lock, which is what
    /// makes it usable from inside the error handler.
    pub fn removed_reason(&self) -> Option<i32> {
        self.0
            .as_ref()
            .map(|device| unsafe { device.GetDeviceRemovedReason() })
    }
}

/// Does this error text mean the graphics device is gone, as opposed to a bug in
/// our own rendering code?
///
/// The strings are the ones this exact stack emits, not guesses:
/// `wgpu-core-0.19.4/src/device/mod.rs:426` "Parent device is lost",
/// `wgpu-hal-0.19.5/src/lib.rs:118` "Device is lost", and
/// `wgpu-core-0.19.4/src/instance.rs:423` for a loss during initialisation.
///
/// This is a wording match, so it only catches a loss that wgpu names. It does
/// **not** cover a failed resource creation: `into_device_result`
/// (`auxil/dxgi/result.rs:21-32`) would turn `DXGI_ERROR_DEVICE_REMOVED` into
/// "Device is lost", but the DX12 resource paths check the null resource pointer
/// first (`dx12/suballocation.rs:119`, `:168`, `:305`, `:343`) and return
/// `DeviceError::ResourceCreationFailed`, so the removal code is dropped before
/// it can reach this function. A loss that shows up as a failed texture or buffer
/// is caught by [`RemovalProbe`] asking D3D12 directly, not here.
pub fn is_device_lost_text(text: &str) -> bool {
    let lower = text.to_ascii_lowercase();
    lower.contains("parent device is lost")
        || lower.contains("device is lost")
        || lower.contains("connection to device was lost")
}

#[cfg(test)]
mod tests {
    use super::{
        is_device_lost_text, is_device_removed_reason, DeviceLoss, GpuDevice, RemovalProbe,
    };

    /// Verbatim shape of what actually happened when this flaked: the two lib
    /// tests that failed on 2026-12-24 (2026-12-24 checkpoint of
    /// `docs/plans/00-project-status.md`) panicked with wgpu's default
    /// uncaptured-error handler on exactly this text. Classified as loss because
    /// it is the real thing, not a validation bug of ours.
    #[test]
    fn the_observed_queue_submit_panic_text_is_a_lost_device() {
        let observed = "wgpu error: Validation Error\n\nCaused by:\n    \
                        In Queue::submit\n  \n    Error in Queue::submit\n  \n    \
                        Parent device is lost\n";
        assert!(is_device_lost_text(observed));
    }

    /// Verbatim payload of the panic that `guard_frame` caught during the forced
    /// removal on 2026-12-27 (`nexir_crash.prev.log`, built from `85fe6c1`). This
    /// is the OTHER arrival path: `queue_submit` reports through
    /// `handle_error_fatal` (`wgpu-0.19.4/src/backend/wgpu_core.rs:2225`), which
    /// formats `panic!("Error in {operation}: {f}")` (`:278-282`) and never touches
    /// the sink, so this text is produced with our handler installed and has to be
    /// recognised where it is caught instead of where it is raised. Narrowing
    /// `is_device_lost_text` would send a forced reset down the "our bug" path
    /// again, which is the failure this whole branch exists to fix.
    #[test]
    fn a_fatal_submit_panic_is_recognised_where_it_is_caught() {
        let observed = "Error in Queue::submit: Validation Error\n\nCaused by:\n    \
                        Parent device is lost\n";
        assert!(is_device_lost_text(observed));
    }

    #[test]
    fn every_loss_string_this_wgpu_stack_emits_is_classified() {
        for text in [
            "Parent device is lost",
            "Device is lost",
            "Connection to device was lost during initialization",
        ] {
            assert!(is_device_lost_text(text), "{text:?} must read as lost");
        }
    }

    /// The whole point of the classifier: an ordinary validation bug must NOT be
    /// reported as a lost device, or the app would tell the user to restart for
    /// what is a bug in our own render graph.
    #[test]
    fn an_ordinary_rendering_bug_is_not_reported_as_a_lost_device() {
        for text in [
            "Texture binding at index 0 is not visible in the fragment stage",
            "out of memory",
            "Validation Error: buffer is 64 bytes, binding requires 128",
        ] {
            assert!(!is_device_lost_text(text), "{text:?} is not a lost device");
        }
    }

    /// "Surface is lost" is `wgpu-hal-0.19.5/src/lib.rs:144` — the swapchain
    /// needing a reconfigure, which is what a resize does and which
    /// `configure_surface` already fixes. Treating it as device loss would make
    /// every window drag look fatal.
    #[test]
    fn a_lost_surface_is_not_a_lost_device() {
        assert!(!is_device_lost_text("Surface is lost"));
    }

    /// Verbatim shape of `target/release/nexir_crash.log` from 2026-12-26 23:34:47,
    /// one frame after a driver reset (`nvlddmkm` event 153 at 23:34:45, LiveKernelEvent
    /// 117 = VIDEO_TDR_FAILURE). It is a real lost device and no wording match can
    /// tell us that, which is the whole reason [`RemovalProbe`] asks the driver.
    /// Pinned here so nobody "fixes" this by adding its text to the matcher: the same
    /// message is what a bad descriptor produces, and matching it would hide our own
    /// render-graph bugs behind a device-loss message.
    #[test]
    fn a_reset_that_arrives_as_a_failed_texture_is_invisible_to_the_word_matcher() {
        let observed = "Validation Error\n\nCaused by:\n    \
                        In Device::create_texture\n      note: label = `transient_texture`\n    \
                        Creation of a resource failed for a reason other than running out of \
                        memory.\n";
        assert!(!is_device_lost_text(observed));
    }

    #[test]
    fn only_s_ok_means_the_device_is_still_usable() {
        assert!(!is_device_removed_reason(0));
    }

    /// DXGI's removal codes plus anything else a driver might answer: none of them
    /// describes a device a frame can be rendered on.
    #[test]
    fn every_other_removal_answer_is_a_lost_device() {
        for hr in [
            0x887A_0005u32 as i32, // DXGI_ERROR_DEVICE_REMOVED
            0x887A_0007u32 as i32, // DXGI_ERROR_DEVICE_HUNG
            0x887A_0008u32 as i32, // DXGI_ERROR_DEVICE_RESET
            0x887A_0004u32 as i32, // DXGI_ERROR_INVALID_CALL
            0x8000_4005u32 as i32, // E_FAIL
        ] {
            assert!(
                is_device_removed_reason(hr),
                "0x{:08X} must read as a lost device",
                hr as u32
            );
        }
    }

    /// The probe has to earn the right to swallow a panic by being right about a
    /// healthy device: if a working device answered "removed", every render-graph
    /// bug would become a "your graphics driver reset" message. Measured against a
    /// real device rather than assumed.
    #[test]
    fn a_working_device_answers_that_it_is_still_usable() {
        let Ok(gpu) = pollster::block_on(GpuDevice::new_headless()) else {
            return; // no graphics device on this machine
        };
        let probe = RemovalProbe::from_wgpu(&gpu.device);
        match probe.removed_reason() {
            Some(hr) => assert!(
                !is_device_removed_reason(hr),
                "a working device answered 0x{:08X}, which would hide every render-graph \
                 bug behind a device-loss message",
                hr as u32
            ),
            // No D3D12 device to ask, which the handler treats as "stay loud". On
            // Windows the headless device is DX12 by construction, so its absence
            // means the escape hatch stopped working. A panic rather than an
            // `assert!(!cfg!(windows))`: the condition is a compile-time constant, so
            // an assertion on it is a runtime check that can never fail, which is what
            // `clippy::assertions_on_constants` objects to. Reaching this arm on a
            // Windows build always fails, and saying so with `panic!` says it exactly.
            None => {
                if cfg!(windows) {
                    panic!("a Windows build must reach the D3D12 device behind wgpu");
                }
            }
        }
    }

    #[test]
    fn loss_is_sticky_and_keeps_the_first_reason() {
        let loss = DeviceLoss::new();
        assert!(!loss.is_lost());
        assert_eq!(loss.reason(), None);

        loss.mark("Parent device is lost");
        loss.mark("second submission failed");

        assert!(loss.is_lost(), "a lost device never becomes usable again");
        assert_eq!(loss.reason().as_deref(), Some("Parent device is lost"));
    }

    #[test]
    fn the_flag_is_visible_from_another_thread() {
        let loss = DeviceLoss::new();
        let remote = loss.clone();
        std::thread::spawn(move || remote.mark("Device is lost"))
            .join()
            .expect("marker thread");
        assert!(loss.is_lost());
        assert_eq!(loss.reason().as_deref(), Some("Device is lost"));
    }
}
