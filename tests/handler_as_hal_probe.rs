//! Pins the assumption behind `GpuDevice`'s removal probe: `wgpu::Device::as_hal`
//! reaches the raw D3D12 device, and `GetDeviceRemovedReason` answers, from inside
//! an uncaptured-error handler in wgpu 0.19.4.
//!
//! `RemovalProbe` takes the handle at construction rather than in the handler,
//! because the handler runs while wgpu holds its error-sink mutex
//! (`wgpu-0.19.4/src/backend/wgpu_core.rs:248`) and a second wgpu call that reports
//! an error there blocks forever — measured 2026-12-27: a nested `create_texture`
//! from the handler had still not returned after 20 s. This test keeps the other
//! half of that record true: the escape hatch itself does not block, so the design
//! choice above is a precaution and not a workaround for a broken `as_hal`.
//!
//! The failing wgpu call runs on a worker thread and this test only ever waits on
//! channels with a timeout, so a deadlock shows up as a named failure instead of
//! hanging the harness.

use std::sync::mpsc;
use std::sync::Arc;
use std::time::Duration;

/// Long enough to distinguish "blocked forever" from "slow driver".
const TIMEOUT: Duration = Duration::from_secs(30);

/// A descriptor `wgpu-core` rejects at `Device::create_texture`, which is what puts
/// a `Validation Error` through the uncaptured-error handler. Empty usage is the
/// first check in `Global::device_create_texture`, so nothing else can fire first.
fn invalid_texture() -> wgpu::TextureDescriptor<'static> {
    wgpu::TextureDescriptor {
        label: Some("as_hal_probe"),
        size: wgpu::Extent3d {
            width: 4,
            height: 4,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::empty(),
        view_formats: &[],
    }
}

#[test]
fn as_hal_called_from_inside_the_uncaptured_error_handler_returns() {
    let Ok(gpu) = pollster::block_on(nexir::render::device::GpuDevice::new_headless()) else {
        eprintln!("no graphics device: probe skipped");
        return;
    };
    let device: Arc<wgpu::Device> = gpu.device.clone();
    let (tx, rx) = mpsc::channel::<&'static str>();

    let entered = tx.clone();
    let probe_device = Arc::clone(&device);
    device.on_uncaptured_error(Box::new(move |_err| {
        let _ = entered.send("handler entered");
        // Exactly the call the proposed guard would make, from inside the handler.
        let is_d3d12 = unsafe {
            probe_device.as_hal::<wgpu_hal::api::Dx12, _, _>(|hal| {
                // A real COM call on the raw device, exactly as `RemovalProbe`
                // makes it. `GetDeviceRemovedReason` needs no second `unsafe`.
                let _removed = hal.map(|hal| hal.raw_device().GetDeviceRemovedReason());
                hal.is_some()
            })
        };
        eprintln!("as_hal returned, D3D12 backend = {is_d3d12:?}");
        let _ = tx.send("as_hal returned");
        // Deliberately does not panic: this probe measures blocking, not
        // classification, and a panic here would kill the worker thread.
    }));

    // The failing call must run on another thread: the handler runs synchronously
    // on the caller, so a block here would otherwise take the test runner with it.
    let caller_device = Arc::clone(&device);
    let (done_tx, done_rx) = mpsc::channel();
    std::thread::spawn(move || {
        let texture = caller_device.create_texture(&invalid_texture());
        drop(texture);
        let _ = done_tx.send(());
    });

    rx.recv_timeout(TIMEOUT)
        .expect("the handler never ran: this descriptor did not produce a wgpu error");
    rx.recv_timeout(TIMEOUT)
        .expect("BLOCKED: as_hal never returned when called inside the uncaptured-error handler");
    done_rx
        .recv_timeout(TIMEOUT)
        .expect("BLOCKED: create_texture never returned, so the error path holds the thread");
}
