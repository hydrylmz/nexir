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
    /// Nothing else can tell: `Queue::submit` returns `()`, so there is no
    /// `Result` to inspect. See [`DeviceLoss`].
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

        // A driver reset must not kill the editor. `Queue::submit` returns `()`,
        // so a lost device reaches wgpu's error sink, whose default handler
        // PANICS (`wgpu-0.19.4/src/backend/wgpu_core.rs:3005-3006`) — which is
        // what took the process down on a TDR. Here the loss is recorded instead,
        // so the caller can save and say so.
        //
        // Only this constructor does it. `new_headless` is what every test uses,
        // and a test must still fail loudly on a GPU error; this one is called
        // from exactly one place, `ui/src/main.rs`.
        let loss = DeviceLoss::new();
        {
            let loss = loss.clone();
            device.on_uncaptured_error(Box::new(move |err| {
                let text = err.to_string();
                if is_device_lost_text(&text) {
                    loss.mark(text);
                } else {
                    // Everything that is not a lost device keeps wgpu's own
                    // semantics: panic, so the panic hook writes nexir_crash.log.
                    // A bug in our render graph must stay loud, not become a
                    // log line nobody reads.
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
/// return value to check. wgpu routes the error to its error sink, whose default
/// handler PANICS (`wgpu-0.19.4/src/backend/wgpu_core.rs:3005-3006`). For a test
/// binary that is the right behaviour — a validation bug must fail the test. For
/// the editor it means a driver reset (TDR) kills the process. The handler
/// installed on the windowed device writes here instead of panicking, so the app
/// can save and tell the user.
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

/// Does this error text mean the graphics device is gone, as opposed to a bug in
/// our own rendering code?
///
/// The strings are the ones this exact stack emits, not guesses:
/// `wgpu-core-0.19.4/src/device/mod.rs:426` "Parent device is lost",
/// `wgpu-hal-0.19.5/src/lib.rs:118` "Device is lost", and
/// `wgpu-core-0.19.4/src/instance.rs:423` for a loss during initialisation.
/// DXGI removal codes do not need matching: `wgpu-hal`'s `into_device_result`
/// (`auxil/dxgi/result.rs:23-31`) turns every failure except `E_OUTOFMEMORY`
/// into `DeviceError::Lost`, so `DXGI_ERROR_DEVICE_REMOVED` already arrives
/// here as "Device is lost".
pub fn is_device_lost_text(text: &str) -> bool {
    let lower = text.to_ascii_lowercase();
    lower.contains("parent device is lost")
        || lower.contains("device is lost")
        || lower.contains("connection to device was lost")
}

#[cfg(test)]
mod tests {
    use super::{is_device_lost_text, DeviceLoss};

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
