use log::info;
use nexir::render::device::GpuDevice;
use std::sync::Arc;
use std::time::Duration;
use winit::event::{Event, WindowEvent};
use winit::event_loop::{ControlFlow, EventLoop};
use winit::window::WindowBuilder;

/// How long the ordinary exit path waits for a running export to close its file.
///
/// Long enough for a healthy export to reach its next frame boundary, stop, drain
/// the encoder and rename the staged file. Bounded because the point of waiting is
/// not to hang the app: a driver wedged mid-submission can leave a thread that
/// never returns, and that must not be able to prevent closing the window.
const EXPORT_EXIT_WAIT: Duration = Duration::from_secs(15);

/// The same wait after the graphics device has already gone.
///
/// Shorter on purpose. With a live device fifteen seconds costs nothing, because a
/// cancelled export answers at its next frame boundary; with a dead one the export
/// thread may be parked in a driver call that only completes when the process dies,
/// and fifteen seconds is then fifteen seconds of a frozen window the user cannot
/// close. A render loop that is not parked in the driver panics on its next
/// submission within a frame, so a few seconds covers the cases worth waiting for -
/// and a thread that is parked will not answer fifteen seconds either. This budget
/// is a judgement, not a measurement; no device loss has been forced during an
/// export yet.
const EXPORT_LOSS_EXIT_WAIT: Duration = Duration::from_secs(3);

mod app;
mod audio_mixer;
mod autosave;
mod frame_guard;
mod history;
#[cfg(test)]
mod history_tests;
mod image_still;
pub mod layout;
#[cfg(test)]
mod media_pool_tests;
mod self_update;
mod session_log;
mod waveform;

struct SimpleFileLogger {
    file: std::sync::Mutex<Option<std::fs::File>>,
}

impl log::Log for SimpleFileLogger {
    fn enabled(&self, metadata: &log::Metadata) -> bool {
        // Filter out spam from wgpu/naga
        let target = metadata.target();
        if target.starts_with("wgpu") || target.starts_with("naga") {
            return metadata.level() <= log::Level::Error;
        }
        metadata.level() <= log::Level::Info
    }

    fn log(&self, record: &log::Record) {
        if !self.enabled(record.metadata()) {
            return;
        }

        let msg = format!(
            "[{}] {} - {}\n",
            record.level(),
            record.target(),
            record.args()
        );

        // Print to stderr
        eprint!("{}", msg);

        // Write to file
        if let Ok(mut guard) = self.file.lock()
            && let Some(file) = guard.as_mut()
        {
            use std::io::Write;
            let _ = file.write_all(msg.as_bytes());
            let _ = file.flush();
        }
    }

    fn flush(&self) {}
}

fn main() {
    // Both log files are moved aside before this launch can write over them, so the
    // session before this one is still readable afterwards. Order matters: preserve,
    // then open with truncate. Why: ui/src/session_log.rs.
    let log_dir = session_log::log_dir();
    let preserved: Vec<session_log::Preserved> = match &log_dir {
        Some(dir) => [session_log::LOG_NAME, session_log::CRASH_LOG_NAME]
            .iter()
            .map(|name| session_log::preserve(&dir.join(name)))
            .collect(),
        None => Vec::new(),
    };

    // Setup crash logging and standard logging to a file
    let log_file = log_dir
        .as_ref()
        .map(|dir| dir.join(session_log::LOG_NAME))
        .and_then(|log_path| {
            std::fs::OpenOptions::new()
                .write(true)
                .create(true)
                .truncate(true)
                .open(log_path)
                .ok()
        });

    // Initialize the logger
    let logger = SimpleFileLogger {
        file: std::sync::Mutex::new(log_file),
    };
    log::set_boxed_logger(Box::new(logger)).unwrap();
    log::set_max_level(log::LevelFilter::Info);

    // Setup custom panic hook
    std::panic::set_hook(Box::new(|panic_info| {
        let mut message = String::new();
        if let Some(s) = panic_info.payload().downcast_ref::<&str>() {
            message.push_str(s);
        } else if let Some(s) = panic_info.payload().downcast_ref::<String>() {
            message.push_str(s);
        } else {
            message.push_str("Unknown panic");
        }

        let location = if let Some(loc) = panic_info.location() {
            format!("at {}:{}", loc.file(), loc.line())
        } else {
            "unknown location".to_string()
        };

        let backtrace = std::backtrace::Backtrace::capture();
        let log_content = format!(
            "==================================================\n\
             NEXIR CRASH REPORT\n\
             ==================================================\n\
             Panic: {}\n\
             Location: {}\n\
             Backtrace:\n\
             {:#?}\n",
            message, location, backtrace
        );

        eprint!("{}", log_content);

        if let Some(dir) = session_log::log_dir() {
            let log_path = dir.join(session_log::CRASH_LOG_NAME);
            let _ = std::fs::write(log_path, log_content);
        }
    }));

    info!("Starting Nexir UI");

    // Where the previous session went, said in the only log this session writes to.
    for line in preserved.iter().filter_map(session_log::Preserved::line) {
        info!("{line}");
    }

    let event_loop = EventLoop::new().unwrap();
    let window = Arc::new(
        WindowBuilder::new()
            .with_title("Nexir Video Editor")
            .with_inner_size(winit::dpi::LogicalSize::new(1280.0, 720.0))
            .build(&event_loop)
            .unwrap(),
    );

    let size = window.inner_size();

    // Initialize the engine and GPU device
    let (device, surface) = pollster::block_on(async {
        GpuDevice::new_with_surface(window.clone().into(), size.width, size.height)
            .await
            .expect("Failed to initialize GPU device")
    });

    device.configure_surface(&surface, size.width, size.height);
    let device = Arc::new(device);

    let mut app_state = app::NexirApp::new(Arc::clone(&device), &window);

    event_loop
        .run(move |event, elwt| {
            elwt.set_control_flow(ControlFlow::Poll);

            match event {
                Event::WindowEvent { event, window_id } if window_id == window.id() => {
                    let response = app_state.handle_event(&window, &event);
                    if response.consumed {
                        return;
                    }

                    match event {
                        WindowEvent::CloseRequested => {
                            // An export that is still running owns the file it is
                            // writing, so it gets asked to stop before the loop ends.
                            app_state.stop_export_for_exit(EXPORT_EXIT_WAIT);
                            elwt.exit();
                        }
                        WindowEvent::Resized(physical_size) => {
                            if physical_size.width > 0 && physical_size.height > 0 {
                                device.configure_surface(
                                    &surface,
                                    physical_size.width,
                                    physical_size.height,
                                );
                            }
                        }
                        WindowEvent::RedrawRequested => {
                            let viewport_size = app_state.update(&window);
                            // A frame that cannot be drawn ends the session, not
                            // the process: the work gets saved and the user is
                            // told, instead of the window vanishing.
                            // See ui/src/frame_guard.rs for why both shapes of a
                            // dead GPU have to be caught here.
                            let outcome = frame_guard::guard_frame(
                                device.is_lost(),
                                device.loss_reason(),
                                || app_state.render(&device, &surface, &window, viewport_size),
                            );
                            if outcome.is_fatal() {
                                app_state.on_gpu_fatal(&outcome);
                                // The export shares this device, so it is dying too.
                                // Give it a short, bounded chance to close its file
                                // before the process goes; see EXPORT_LOSS_EXIT_WAIT.
                                app_state.stop_export_for_exit(EXPORT_LOSS_EXIT_WAIT);
                                elwt.exit();
                            }
                        }
                        _ => {}
                    }
                }
                Event::AboutToWait => {
                    window.request_redraw();
                }
                _ => {}
            }
        })
        .unwrap();
}
