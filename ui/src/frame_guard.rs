// ui/src/frame_guard.rs
//
// The one place that decides what a failed frame means.
//
// Two facts shape this file:
//
// 1. `Queue::submit` returns `()`, so a lost device cannot be returned to the
//    caller, and wgpu 0.19.4 does not offer this path to a handler either:
//    `queue_submit` reports through `handle_error_fatal` and panics on the spot
//    (`wgpu-0.19.4/src/backend/wgpu_core.rs:2225`, definition `:278-282`). The
//    uncaptured-error handler installed by `GpuDevice::new_with_surface`
//    (src/render/device.rs) sees only the other route, errors that reach wgpu's
//    error sink, and records those in a flag between frames. Both shapes end here:
//    the flag is checked below, and the panic is caught below. Measured on
//    2026-12-27 with a forced driver removal, it was this `catch_unwind`, not the
//    flag, that kept the editor alive.
// 2. The preview and egui share that single device. Once it is gone the window
//    cannot draw a message about it, because drawing is the thing that no longer
//    works. Telling the user has to happen outside wgpu, which is what the native
//    `rfd` dialog in `NexirApp::on_gpu_fatal` is for.

use nexir::render::device::is_device_lost_text;

/// What one frame attempt produced.
#[derive(Debug)]
pub enum FrameOutcome {
    Rendered,
    DeviceLost(String),
    FramePanic(String),
}

impl FrameOutcome {
    /// A frame that failed this way ends the session: save first, then stop.
    pub fn is_fatal(&self) -> bool {
        match self {
            FrameOutcome::Rendered => false,
            FrameOutcome::DeviceLost(_) | FrameOutcome::FramePanic(_) => true,
        }
    }

    /// The message to show and to put in the log.
    pub fn message(&self) -> Option<&str> {
        match self {
            FrameOutcome::Rendered => None,
            FrameOutcome::DeviceLost(text) | FrameOutcome::FramePanic(text) => Some(text),
        }
    }
}

/// What to say when the flag is set and nothing recorded why.
const DEFAULT_LOSS: &str = "The graphics device was lost: the driver reset it, or the GPU changed.";

/// Draw one frame, turning both shapes of a dead GPU into a value instead of a
/// panic that ends the process.
///
/// `device_lost` and `loss_reason` come from `GpuDevice::is_lost` and
/// `GpuDevice::loss_reason` — the flag the error handler sets, and only errors that
/// reach wgpu's error sink can reach that handler. So the `catch_unwind` underneath
/// is not merely a backstop: `Queue::submit` panics without consulting any handler
/// (`wgpu-0.19.4/src/backend/wgpu_core.rs:2225`), which means a loss arriving there
/// — the shape a forced removal actually took on 2026-12-27 — is classified here or
/// nowhere. Our own `expect`s land here too; either way the caller gets to save
/// before the session ends.
pub fn guard_frame(
    device_lost: bool,
    loss_reason: Option<String>,
    render: impl FnOnce(),
) -> FrameOutcome {
    if device_lost {
        return FrameOutcome::DeviceLost(loss_reason.unwrap_or_else(|| DEFAULT_LOSS.to_string()));
    }

    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(render)) {
        Ok(()) => FrameOutcome::Rendered,
        Err(payload) => {
            let text = panic_text(payload.as_ref());
            if is_device_lost_text(&text) {
                FrameOutcome::DeviceLost(text)
            } else {
                FrameOutcome::FramePanic(text)
            }
        }
    }
}

/// A panic payload is either a formatted `String` or a `&str` literal.
fn panic_text(payload: &(dyn std::any::Any + Send)) -> String {
    if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else if let Some(s) = payload.downcast_ref::<&str>() {
        (*s).to_string()
    } else {
        "(unknown panic payload)".to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, Ordering};

    /// Asking a dead device for another frame is how a recoverable situation
    /// becomes a crash, so the flag has to short-circuit before `render` runs.
    #[test]
    fn a_device_already_known_to_be_lost_is_never_rendered_again() {
        let rendered = AtomicBool::new(false);
        let outcome = guard_frame(true, Some("Parent device is lost".into()), || {
            rendered.store(true, Ordering::SeqCst)
        });
        assert!(
            !rendered.load(Ordering::SeqCst),
            "a frame was attempted on a lost device"
        );
        assert!(matches!(outcome, FrameOutcome::DeviceLost(_)));
        assert!(outcome.is_fatal());
        assert_eq!(outcome.message(), Some("Parent device is lost"));
    }

    /// `Queue::submit` returns `()`, so wgpu's error handler panics for anything
    /// that is not a recorded loss. If that panic escapes, the process dies with
    /// it: the whole point of the guard is that it does not escape.
    #[test]
    fn a_panic_inside_a_frame_is_reported_instead_of_escaping() {
        let outcome = guard_frame(false, None, || panic!("wgpu error: Validation Error"));
        assert!(
            matches!(outcome, FrameOutcome::FramePanic(_)),
            "the panic escaped the guard: {outcome:?}"
        );
        assert!(outcome.is_fatal());
    }

    /// The second shape of a driver reset: the loss arrives as a panic before the
    /// error handler ever set the flag. It must be recognised as a device loss and
    /// not filed as an ordinary bug, because the message the user sees differs.
    #[test]
    fn a_panic_that_names_a_lost_device_is_classified_as_a_device_loss() {
        let outcome = guard_frame(false, None, || panic!("Parent device is lost"));
        assert!(
            matches!(outcome, FrameOutcome::DeviceLost(_)),
            "expected DeviceLost, got {outcome:?}"
        );
        assert!(
            outcome
                .message()
                .unwrap_or_default()
                .contains("Parent device is lost")
        );
    }

    /// A real bug in the render graph must stay recognisable as a bug. The session
    /// ends the same way — the work is saved and the reason is shown — but it must
    /// not be blamed on hardware the user has no reason to distrust.
    #[test]
    fn an_unrelated_panic_is_fatal_for_the_frame_but_named_as_a_bug() {
        let outcome = guard_frame(false, None, || panic!("index out of bounds: 9 >= 4"));
        assert!(
            matches!(outcome, FrameOutcome::FramePanic(_)),
            "expected FramePanic, got {outcome:?}"
        );
        assert!(outcome.is_fatal());
        assert!(
            outcome
                .message()
                .unwrap_or_default()
                .contains("index out of bounds")
        );
    }

    #[test]
    fn a_successful_frame_is_not_fatal() {
        let rendered = AtomicBool::new(false);
        let outcome = guard_frame(false, None, || rendered.store(true, Ordering::SeqCst));
        assert!(rendered.load(Ordering::SeqCst));
        assert!(matches!(outcome, FrameOutcome::Rendered));
        assert!(!outcome.is_fatal());
        assert_eq!(outcome.message(), None);
    }

    /// wgpu does not always give a message — the flag can be set by a path that
    /// had none. The dialog still needs a sentence.
    #[test]
    fn a_lost_device_without_a_reason_still_reads_as_a_sentence() {
        let outcome = guard_frame(true, None, || unreachable!("must not render"));
        let text = outcome.message().unwrap_or_default();
        assert!(
            text.to_ascii_lowercase().contains("graphics device"),
            "unhelpful message: {text:?}"
        );
    }
}
