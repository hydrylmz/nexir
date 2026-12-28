use crate::export::ffi::muxer_ffi::*;
use crate::export::job::ExportJob;
use crate::export::video_encoder::VideoEncoderBackend;
use crate::io::ffi::avformat::{avformat_get_stream, avstream_get_time_base, AVFormatContext};
use crate::io::ffi::avutil::{av_packet_set_stream_index, AVPacket, AVRational};
use std::ffi::CString;
use std::path::Path;
use std::sync::Mutex;

pub struct Muxer {
    inner: Mutex<MuxerInner>,
}

struct MuxerInner {
    ctx: *mut AVFormatContext,
    video_stream_idx: i32,
    audio_stream_idx: i32,
    video_tb: AVRational,
    audio_tb: AVRational,
    finalised: bool,
    video_packets_written: usize,
    audio_packets_written: usize,
}

unsafe impl Send for Muxer {}
unsafe impl Sync for Muxer {}

impl Muxer {
    /// Open the container for writing at `output`.
    ///
    /// The path is a parameter rather than `job.output_path` because an export is
    /// not written where the user asked for it until it is finished: the engine
    /// stages it at `<stem>.incomplete<ext>` and renames it only after the trailer
    /// was written, so a killed, crashed or device-lost process never leaves a new
    /// file at the requested path. See
    /// [`crate::export::engine::ExportEngine::start`].
    pub fn open(
        job: &ExportJob,
        output: &Path,
        video_encoder: &VideoEncoderBackend,
        audio_encoder: &crate::export::audio_encoder::AudioMuxEncoder,
        video_tb: AVRational,
        audio_tb: AVRational,
    ) -> Result<Self, MuxError> {
        unsafe {
            let mut ctx: *mut AVFormatContext = std::ptr::null_mut();
            let format_name = CString::new(job.container.format_name()).unwrap();
            let output_path = output_path_arg(output)?;

            let ret = avformat_alloc_output_context2(
                &mut ctx,
                std::ptr::null(),
                format_name.as_ptr(),
                output_path.as_ptr(),
            );
            if ret < 0 {
                return Err(MuxError::AllocContext);
            }

            let v_stream = avformat_new_stream(ctx, std::ptr::null());
            if v_stream.is_null() {
                return Err(MuxError::AddStream);
            }
            let v_par = avstream_get_codecpar_mut(v_stream);
            avcodec_parameters_from_context(v_par, video_encoder.codec_ctx());
            // P1.7 — restate the colour description on the stream itself.
            //
            // On the FFmpeg CPU path `avcodec_parameters_from_context` has already
            // copied these from the live encoder context, so this is a no-op. On the
            // NVENC path the context is `param_enc` — a parameter-only vendor
            // encoder context that never sees a frame — and the bitstream comes
            // from NVENC, so the container element is the only place the colour
            // description can land. Writing it unconditionally keeps the two
            // paths byte-identical in
            // the `colr` box / Matroska colour element.
            let color = &job.output_color;
            avcodecpar_set_color_space(v_par, color.av_color_space());
            avcodecpar_set_color_range(v_par, color.av_color_range());
            avcodecpar_set_color_trc(v_par, color.av_color_trc());
            avcodecpar_set_color_primaries(v_par, color.av_color_primaries());
            avcodecpar_set_chroma_location(v_par, 1); // AVCHROMA_LOC_LEFT

            // P1.7 — HDR10 static metadata on the stream, before write_header.
            //
            // This is what produces the mp4 `mdcv` / `clli` boxes (and the
            // Matroska colour elements).  Needed in ADDITION to the encoder-side
            // SEI: on the NVENC path the bitstream never passes through
            // libavcodec, so the container is the only place the grade can be
            // recorded, and container boxes also survive a stream copy that would
            // drop bitstream SEI.
            if let Some(hdr) = job.hdr10.as_ref() {
                let ret = avcodecpar_set_hdr10_metadata(
                    v_par,
                    hdr.primaries.as_ptr(),
                    hdr.white_point.as_ptr(),
                    hdr.min_luminance,
                    hdr.max_luminance,
                    hdr.max_cll,
                    hdr.max_fall,
                );
                if ret < 0 {
                    log::warn!(
                        "[muxer] failed to attach HDR10 static metadata to the video \
                         stream — the container will carry no mdcv/clli boxes"
                    );
                }
            }

            avstream_set_time_base(v_stream, video_tb);
            let video_stream_idx = av_stream_get_index(v_stream);

            let a_stream = avformat_new_stream(ctx, std::ptr::null());
            if a_stream.is_null() {
                return Err(MuxError::AddStream);
            }
            avcodec_parameters_from_context(
                avstream_get_codecpar_mut(a_stream),
                audio_encoder.codec_ctx(),
            );
            avstream_set_time_base(a_stream, audio_tb);
            let audio_stream_idx = av_stream_get_index(a_stream);

            let ret = avformat_open_output_pb(ctx, output_path.as_ptr(), AVIO_FLAG_WRITE);
            if ret < 0 {
                return Err(MuxError::OpenFile("Failed to open avio".into()));
            }

            let ret = crate::export::ffi::muxer_ffi::avformat_write_header_shim(
                ctx,
                std::ptr::null_mut(),
            );
            if ret < 0 {
                // Nothing will own `ctx` from here (the `Muxer` is never built, so
                // `MuxerInner::drop` never runs), and an unclosed handle would leave
                // a zero-byte file LOCKED at the path the user asked for.
                avformat_close_output_pb(ctx);
                return Err(MuxError::WriteHeader(format!(
                    "Failed to write header: error {}",
                    ret
                )));
            }

            if job.container == crate::export::job::Container::Mp4 {
                use crate::export::ffi::encoder_ffi::av_opt_set;
                let key = CString::new("movflags").unwrap();
                let val = CString::new("faststart").unwrap();
                av_opt_set(ctx as *mut std::ffi::c_void, key.as_ptr(), val.as_ptr(), 1);
            }

            Ok(Self {
                inner: Mutex::new(MuxerInner {
                    ctx,
                    video_stream_idx,
                    audio_stream_idx,
                    video_tb,
                    audio_tb,
                    finalised: false,
                    video_packets_written: 0,
                    audio_packets_written: 0,
                }),
            })
        }
    }

    #[allow(clippy::not_unsafe_ptr_arg_deref)]
    pub fn write_packet(&self, pkt: *mut AVPacket, is_video: bool) -> Result<(), MuxError> {
        // SAFETY: callers pass AVPacket pointers produced by the active encoder.
        // This wrapper only stamps stream/timebase metadata before handing the
        // packet back to FFmpeg's muxer.
        let mut inner = self.inner.lock().unwrap();
        if inner.finalised {
            return Err(MuxError::Write("Cannot write to finalized muxer".into()));
        }
        unsafe {
            let stream_idx = if is_video {
                inner.video_stream_idx
            } else {
                inner.audio_stream_idx
            };
            av_packet_set_stream_index(pkt, stream_idx);

            let src_tb = if is_video {
                inner.video_tb
            } else {
                inner.audio_tb
            };
            let stream = avformat_get_stream(inner.ctx, stream_idx as std::ffi::c_uint);
            let dst_tb = avstream_get_time_base(stream);
            av_packet_rescale_ts(pkt, src_tb, dst_tb);

            let ret = av_interleaved_write_frame(inner.ctx, pkt);
            if ret < 0 {
                return Err(MuxError::Write(format!("Write frame failed: {}", ret)));
            }

            if is_video {
                inner.video_packets_written += 1;
            } else {
                inner.audio_packets_written += 1;
            }
        }
        Ok(())
    }

    /// Thread-safe synchronous finalisation through shared Arc reference.
    pub fn finalise_sync(&self) -> Result<(), MuxError> {
        let mut inner = self.inner.lock().unwrap();
        if inner.finalised {
            return Ok(());
        }
        inner.finalised = true;
        unsafe {
            let ret = av_write_trailer(inner.ctx);
            // `avformat_free_context` frees the context and its streams but leaves
            // `pb` to the caller who opened it -- and that caller is `open` above.
            // Without this the file stays open for the life of the process, which
            // on Windows means ERROR_SHARING_VIOLATION for anything that tries to
            // rename or delete an export it just finished: an unfinished export
            // cannot be moved aside, and a leftover file cannot be cleaned up.
            avformat_close_output_pb(inner.ctx);
            avformat_free_context(inner.ctx);
            inner.ctx = std::ptr::null_mut();
            if ret < 0 {
                return Err(MuxError::Trailer(format!("Write trailer failed: {}", ret)));
            }
        }
        Ok(())
    }

    pub fn finalise(self) -> Result<(), MuxError> {
        self.finalise_sync()
    }

    /// Returns the count of (video_packets, audio_packets) written to the container.
    pub fn packet_stats(&self) -> (usize, usize) {
        let inner = self.inner.lock().unwrap();
        (inner.video_packets_written, inner.audio_packets_written)
    }
}

/// The output path in the one form FFmpeg's C API accepts.
///
/// FFmpeg takes `*const c_char`, so a path that is not valid UTF-8 or that carries an
/// interior NUL cannot be handed over at all, and this says so as an error. It used to
/// `unwrap` instead, and [`crate::export::engine::ExportEngine::start`] runs on the app's
/// own thread (`start_export` in `ui/src/app.rs`), so one bad path took the window down
/// instead of closing the Export window with a message like every other open failure.
fn output_path_arg(output: &Path) -> Result<CString, MuxError> {
    let text = output.to_str().ok_or_else(|| {
        MuxError::OpenFile(format!(
            "cannot write to {output:?}: the path is not valid UTF-8"
        ))
    })?;
    CString::new(text)
        .map_err(|_| MuxError::OpenFile(format!("cannot write to {output:?}: invalid path")))
}

impl Drop for MuxerInner {
    fn drop(&mut self) {
        if !self.finalised && !self.ctx.is_null() {
            unsafe {
                let _ = av_write_trailer(self.ctx);
                // Same reason as in `finalise_sync`: dropping the context does not
                // close the handle, and a dropped-but-still-locked file is worse
                // than no file at all.
                avformat_close_output_pb(self.ctx);
                avformat_free_context(self.ctx);
                self.ctx = std::ptr::null_mut();
            }
        }
    }
}

#[derive(Debug)]
pub enum MuxError {
    AllocContext,
    AddStream,
    OpenFile(String),
    WriteHeader(String),
    Write(String),
    Trailer(String),
}

#[cfg(test)]
mod tests {
    use super::output_path_arg;

    /// The path an export can actually be given.
    #[test]
    fn an_ordinary_path_becomes_one_nul_terminated_string() {
        let arg = output_path_arg(std::path::Path::new("out/export.mp4")).expect("a plain path");
        assert_eq!(
            arg.to_bytes(),
            b"out/export.mp4",
            "FFmpeg is handed the path itself, not a quoting of it"
        );
    }

    /// The case the `unwrap` used to panic on: a NUL is where the C string ends, so a
    /// path carrying one cannot be passed on, and `PathBuf` will happily hold it.
    #[test]
    fn a_path_carrying_a_nul_is_refused_rather_than_panicking() {
        let with_nul = std::path::PathBuf::from("out/ex\0rt.mp4");
        let error = output_path_arg(&with_nul)
            .expect_err("a path with an interior NUL cannot become a C string");
        assert!(
            format!("{error:?}").contains("invalid path"),
            "the export should say which path it refused: {error:?}"
        );
    }

    /// The other half, on the only platform that ships: a lone surrogate is a legal
    /// Windows file name and has no UTF-8 form, which is what `to_str` reports.
    #[cfg(windows)]
    #[test]
    fn a_path_that_is_not_valid_utf8_is_refused_rather_than_panicking() {
        use std::os::windows::ffi::OsStringExt;
        let name = std::ffi::OsString::from_wide(&[u16::from(b'a'), 0xD800, u16::from(b'b')]);
        let error = output_path_arg(std::path::Path::new(&name))
            .expect_err("a lone surrogate has no UTF-8 form");
        assert!(
            format!("{error:?}").contains("not valid UTF-8"),
            "the export should say what is wrong with the path: {error:?}"
        );
    }
}
