// src/tests/export_validation.rs
// P0/P1.4 — end-to-end export validation: does an exported file actually decode
// back to the pixels the timeline described?
//
// SCOPE: this drives the REAL `ExportEngine` (render graph → encoder → muxer)
// over a synthetic test pattern, then demuxes and decodes the resulting file
// with this crate's own `Demuxer`/`Decoder` and compares pixel values at the
// centre of each colour patch.
//
// It therefore covers: still-image upload, graph compilation, composite, the
// active video encoder backend, the muxer, and the container's own timestamps.
//
// It does NOT prove anything about the CUDA/NVENC zero-copy path unless that
// backend is actually selected — `EncodeInterop::open` is attempted first and
// the test reports which backend won.  See `nvenc_export_backend_availability`
// for how that is surfaced.
//
// Requires a working GPU (headless wgpu device) and the FFmpeg shared libraries,
// like the rest of src/tests/.

#[cfg(test)]
mod export_validation {
    use crate::audio::effects::{
        AudioEffectChain, AudioEffectChainConfig, AudioEffectKind, ProcessSpec,
    };
    use crate::export::engine::ExportEngine;
    use crate::export::job::{
        AudioCodec, Container, CpuPreset, ExportJob, VideoCodec, VideoQuality,
    };
    use crate::export::progress::ExportPhase;
    use crate::interop::capability::InteropCapability;
    use crate::io::frame_cache::FrameCache;
    use crate::io::io_layer::IoLayer;
    use crate::io::slot_pool::FrameSlotPool;
    use crate::render::compute::ComputePipelineCache;
    use crate::render::device::GpuDevice;
    use crate::render::shader::registry::ShaderRegistry;
    use crate::scheduler::frame_scheduler::FrameScheduler;
    use crate::timeline::mutation::{insert_clip, ClipInsertParams};
    use crate::timeline::rational::Rational;
    use crate::timeline::source::{
        AudioStreamInfo, ColorInfo, MatrixCoefficients, PixelFormat, SampleFormat, SourceRegistry,
        VideoRotation, VideoStreamInfo,
    };
    use crate::timeline::store::{ClipKind, TimelineStore};
    use crate::timeline::track::{Track, TrackList};
    use std::path::{Path, PathBuf};
    use std::sync::Arc;

    const TB: Rational = Rational {
        num: 1,
        den: 90_000,
    };
    const FPS: Rational = Rational { num: 30, den: 1 };

    /// Export canvas.  320x240 keeps the encode fast, and both dimensions are
    /// even as YUV420 chroma requires.
    ///
    /// The resolution no longer decides the matrix: since P1.7 the encoder pins
    /// swscale to `ExportJob::sws_colorspace()` (see
    /// `VideoEncoder::open`'s `sws_setColorspaceDetails` call), so an SDR job is
    /// converted with BT.709 coefficients regardless of frame size, matching the
    /// BT.709 tags it writes.  `yuv_to_rgb_bt709` below is the matching inverse.
    const W: u32 = 320;
    const H: u32 = 240;
    /// 6 patches of 40 rows each.
    const PATCH_H: u32 = H / 6;

    /// The test pattern, top band first.  These are the same six colours the
    /// ABGR10 repack test uses, so a channel swap anywhere in the chain shows up
    /// as a specific patch being wrong rather than as uniform noise.
    const PATCHES: [(&str, [u8; 3]); 6] = [
        ("black", [0, 0, 0]),
        ("white", [255, 255, 255]),
        ("red", [255, 0, 0]),
        ("green", [0, 255, 0]),
        ("blue", [0, 0, 255]),
        ("50% gray", [128, 128, 128]),
    ];

    /// Per-channel tolerance for the round trip, in 8-bit levels.
    ///
    /// The exported pixels travel RGBA16F → RGBA8 → (swscale) YUV420p 8-bit
    /// limited-range → H.264 at CRF 18 → decode → YUV→RGB here.  The lossy steps
    /// are the limited-range quantisation (~±1), 4:2:0 chroma subsampling (only
    /// relevant at patch edges, which are not sampled) and the encoder itself.
    ///
    /// 16 is deliberately tighter than the ~±16 DC offset a full-range/limited
    /// mismatch would introduce on black and white, so this assertion still fails
    /// if the range handling regresses.
    const TOLERANCE: i32 = 16;

    /// Height of one band for a frame of `height` rows.
    ///
    /// Split out of the `PATCH_H` constant so the resolution-matrix test can use
    /// the same pattern at 1080p/1440p/2160p without duplicating the geometry.
    fn patch_height(height: u32) -> u32 {
        height / PATCHES.len() as u32
    }

    /// Expected RGB at output row `y` of a frame `height` rows tall.
    fn expected_rgb_at_row_of(y: u32, height: u32) -> [u8; 3] {
        let idx = ((y / patch_height(height)) as usize).min(PATCHES.len() - 1);
        PATCHES[idx].1
    }

    /// Expected RGB at a given output row, from the pattern definition.
    #[allow(dead_code)]
    fn expected_rgb_at_row(y: u32) -> [u8; 3] {
        expected_rgb_at_row_of(y, H)
    }

    /// Write the test pattern to `path` as a PNG, at an arbitrary size.
    ///
    /// A still image is used as the source rather than a synthesised video file
    /// because it exercises the export path with a known, exact ground truth: the
    /// still-image upload node stores the PNG's 8-bit values as f16 in [0,1] with
    /// no colour conversion, so the RGB that reaches the encoder is bit-for-bit
    /// the PNG's own.
    fn write_test_pattern_sized(path: &Path, width: u32, height: u32) {
        let mut img = image::RgbaImage::new(width, height);
        for y in 0..height {
            let [r, g, b] = expected_rgb_at_row_of(y, height);
            for x in 0..width {
                img.put_pixel(x, y, image::Rgba([r, g, b, 255]));
            }
        }
        img.save(path).expect("failed to write test pattern PNG");
    }

    /// [`write_test_pattern_sized`] at the default `W`x`H`.
    fn write_test_pattern(path: &Path) {
        write_test_pattern_sized(path, W, H);
    }

    /// Write deterministic stereo 16-bit PCM so the export test has no codec or
    /// fixture dependency before the encoder under test sees the samples.
    fn write_test_tone(path: &Path, duration_pts: i64, frequency_hz: f32) {
        const SAMPLE_RATE: u32 = 48_000;
        const CHANNELS: u16 = 2;
        const BITS_PER_SAMPLE: u16 = 16;
        let samples = ((duration_pts as i128 * SAMPLE_RATE as i128) / TB.den as i128) as u32;
        let data_len = samples * CHANNELS as u32 * (BITS_PER_SAMPLE as u32 / 8);
        let byte_rate = SAMPLE_RATE * CHANNELS as u32 * (BITS_PER_SAMPLE as u32 / 8);
        let block_align = CHANNELS * (BITS_PER_SAMPLE / 8);
        let mut wav = Vec::with_capacity(44 + data_len as usize);
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&(36 + data_len).to_le_bytes());
        wav.extend_from_slice(b"WAVEfmt ");
        wav.extend_from_slice(&16u32.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes());
        wav.extend_from_slice(&CHANNELS.to_le_bytes());
        wav.extend_from_slice(&SAMPLE_RATE.to_le_bytes());
        wav.extend_from_slice(&byte_rate.to_le_bytes());
        wav.extend_from_slice(&block_align.to_le_bytes());
        wav.extend_from_slice(&BITS_PER_SAMPLE.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&data_len.to_le_bytes());
        for n in 0..samples {
            let phase = std::f32::consts::TAU * frequency_hz * n as f32 / SAMPLE_RATE as f32;
            let sample = (phase.sin() * 12_000.0).round() as i16;
            wav.extend_from_slice(&sample.to_le_bytes());
            wav.extend_from_slice(&sample.to_le_bytes());
        }
        std::fs::write(path, wav).expect("failed to write test tone WAV");
    }

    fn add_audio_clip(harness: &Harness, wav_path: &Path, pts_in: i64, pts_out: i64) {
        let duration_pts = pts_out - pts_in;
        let source_id = harness.sources.write().unwrap().register(
            wav_path.to_path_buf(),
            None,
            Some(AudioStreamInfo {
                sample_rate: 48_000,
                channels: 2,
                sample_fmt: SampleFormat::I16Interleaved,
                duration_pts,
            }),
        );
        let track_id = {
            let mut tracks = harness.tracks.write().unwrap();
            let id = crate::timeline::ids::TrackId(tracks.iter().count() as u8);
            tracks
                .push(Track::new_audio(id, "A1"))
                .expect("failed to add the audio track")
        };
        insert_clip(
            &mut harness.timeline.write().unwrap(),
            ClipInsertParams {
                track_id,
                source_id,
                kind: ClipKind::Audio,
                pts_in,
                pts_out,
                ..Default::default()
            },
        )
        .expect("failed to insert the test audio clip");
    }

    fn probe_audio_packets(path: &Path) -> Vec<(i64, i64)> {
        let mut demuxer = crate::io::demuxer::Demuxer::open(path)
            .expect("failed to open the export for audio verification");
        assert!(
            demuxer.audio_stream().is_some(),
            "exported file has no audio stream"
        );
        let mut packets = Vec::new();
        loop {
            match demuxer.next_audio_packet() {
                Ok(Some(packet)) => packets.push((packet.pts, packet.duration)),
                Ok(None) => break,
                Err(e) => panic!("demuxing exported audio failed: {e:?}"),
            }
        }
        packets
    }

    fn decode_audio_levels(path: &Path) -> (f32, f32, usize) {
        use crate::audio::ffi::avresample::{
            swr_alloc_set_opts, swr_convert, swr_free, swr_init, AV_CH_LAYOUT_STEREO,
            AV_SAMPLE_FMT_FLTP,
        };
        use crate::io::ffi::avcodec::{
            avcodec_ctx_get_channel_layout, avcodec_ctx_get_channels, avcodec_ctx_get_sample_fmt,
            avcodec_ctx_get_sample_rate, avcodec_receive_frame, avcodec_send_packet,
        };
        use crate::io::ffi::avutil::{
            av_frame_alloc, av_frame_free, av_frame_get_data, av_frame_get_nb_samples,
            AVERROR_EAGAIN, AVERROR_EOF,
        };

        let mut demuxer = crate::io::demuxer::Demuxer::open(path)
            .expect("failed to open export for audio decoding");
        let stream = demuxer
            .audio_stream()
            .cloned()
            .expect("exported file has no audio stream");
        let decoder = crate::io::decoder::Decoder::open(&stream, stream.codecpar, false)
            .expect("failed to open exported audio decoder");
        let (mut layout, channels, format, sample_rate) = unsafe {
            let ctx = decoder.ctx();
            (
                avcodec_ctx_get_channel_layout(ctx),
                avcodec_ctx_get_channels(ctx),
                avcodec_ctx_get_sample_fmt(ctx),
                avcodec_ctx_get_sample_rate(ctx),
            )
        };
        if layout == 0 {
            layout = if channels == 1 { 4 } else { 3 };
        }
        let swr = unsafe {
            swr_alloc_set_opts(
                std::ptr::null_mut(),
                AV_CH_LAYOUT_STEREO as i64,
                AV_SAMPLE_FMT_FLTP,
                48_000,
                layout as i64,
                format,
                sample_rate,
                0,
                std::ptr::null_mut(),
            )
        };
        assert!(
            !swr.is_null(),
            "failed to allocate exported audio resampler"
        );
        assert!(
            unsafe { swr_init(swr) } >= 0,
            "failed to initialize exported audio resampler"
        );
        let frame = unsafe { av_frame_alloc() };
        assert!(!frame.is_null(), "failed to allocate exported audio frame");
        let mut left = Vec::<f32>::new();
        let mut right = Vec::<f32>::new();
        let decode_error = std::cell::RefCell::new(None::<String>);

        let mut receive = |draining: bool| unsafe {
            loop {
                let ret = avcodec_receive_frame(decoder.ctx(), frame);
                if ret == AVERROR_EAGAIN || ret == AVERROR_EOF {
                    break;
                }
                if ret < 0 {
                    *decode_error.borrow_mut() = Some(format!("audio receive failed: {ret}"));
                    break;
                }
                let input_count = av_frame_get_nb_samples(frame).max(0) as usize;
                if input_count == 0 {
                    continue;
                }
                let output_count = input_count * 48_000 / sample_rate.max(1) as usize + 32;
                let base = left.len();
                left.resize(base + output_count, 0.0);
                right.resize(base + output_count, 0.0);
                let mut planes = [
                    left[base..].as_mut_ptr() as *mut u8,
                    right[base..].as_mut_ptr() as *mut u8,
                ];
                let converted = swr_convert(
                    swr,
                    planes.as_mut_ptr(),
                    output_count as i32,
                    av_frame_get_data(frame) as *const *const u8,
                    input_count as i32,
                );
                if converted < 0 {
                    *decode_error.borrow_mut() =
                        Some(format!("audio resample failed: {converted}"));
                    break;
                }
                left.truncate(base + converted as usize);
                right.truncate(base + converted as usize);
            }
            draining
        };

        loop {
            match demuxer.next_audio_packet() {
                Ok(Some(packet)) => unsafe {
                    let ret = avcodec_send_packet(decoder.ctx(), packet.as_ptr());
                    if ret < 0 && ret != AVERROR_EAGAIN {
                        *decode_error.borrow_mut() =
                            Some(format!("audio packet send failed: {ret}"));
                        break;
                    }
                    receive(false);
                },
                Ok(None) => break,
                Err(e) => {
                    *decode_error.borrow_mut() = Some(format!("audio demux failed: {e:?}"));
                    break;
                }
            }
        }
        unsafe {
            let ret = avcodec_send_packet(decoder.ctx(), std::ptr::null());
            if ret < 0 && ret != AVERROR_EOF {
                *decode_error.borrow_mut() = Some(format!("audio drain send failed: {ret}"));
            } else {
                receive(true);
            }
        }
        // Releases the closure's borrow of `decode_error`/`dst` before the teardown
        // below takes them; see the same idiom in `export::engine`.
        #[allow(clippy::drop_non_drop)]
        drop(receive);
        unsafe {
            let mut frame_ptr = frame;
            av_frame_free(&mut frame_ptr);
            let mut swr_ptr = swr;
            swr_free(&mut swr_ptr);
        }
        let decode_error = decode_error.into_inner();
        assert!(
            decode_error.is_none(),
            "{}",
            decode_error.unwrap_or_default()
        );
        assert!(!left.is_empty(), "exported audio decoded no PCM samples");
        let sample_count = left.len().min(right.len()) * 2;
        let mut peak = 0.0f32;
        let mut sum_squares = 0.0f64;
        for sample in left.iter().chain(right.iter()) {
            peak = peak.max(sample.abs());
            sum_squares += (*sample as f64) * (*sample as f64);
        }
        let rms = (sum_squares / sample_count as f64).sqrt() as f32;
        (peak, rms, sample_count)
    }

    fn assert_audio_program(path: &Path, duration_pts: i64, label: &str) {
        let packets = probe_audio_packets(path);
        assert!(
            !packets.is_empty(),
            "{label}: exported file has no audio packets"
        );
        let demuxer = crate::io::demuxer::Demuxer::open(path)
            .expect("failed to reopen export for audio duration");
        let stream = demuxer
            .audio_stream()
            .expect("exported file has no audio stream");
        let expected = TB.rescale_pts(duration_pts, stream.time_base);
        // AAC reports its priming packet before PTS zero. Exclude that codec delay
        // from the rendered program span, while retaining final-frame padding.
        let start = packets.iter().map(|p| p.0).min().unwrap().max(0);
        let end = packets.iter().map(|p| p.0 + p.1.max(0)).max().unwrap();
        let tolerance = TB
            .rescale_pts(TB.den * 1024 / 48_000, stream.time_base)
            .abs()
            + 1;
        assert!(
            (end - start - expected).abs() <= tolerance,
            "{label}: audio spans {} stream ticks, expected {expected} ± {tolerance}; packets={}",
            end - start,
            packets.len(),
        );
        let (peak, rms, sample_count) = decode_audio_levels(path);
        assert!(
            peak > 0.05,
            "{label}: decoded audio is silent or too quiet (peak={peak}, samples={sample_count})"
        );
        assert!(
            rms > 0.01,
            "{label}: decoded audio is silent or too quiet (rms={rms}, samples={sample_count})"
        );
    }

    /// Limited-range YUV → RGB for the matrix the file is tagged with.
    ///
    /// Both matrices are needed because the two encoder paths land on different
    /// ones and each is correct for its own file: `VideoEncoder::open` pins
    /// swscale to `job.sws_colorspace()` (BT.709 for a normal SDR export), while
    /// the zero-copy NVENC path has the driver convert RGB with BT.601. Inverting
    /// with the wrong one misreads red by ~22 levels — small enough to look like
    /// codec loss, which is exactly why the test picks the matrix from the job
    /// rather than assuming one.
    fn yuv_to_rgb(matrix: MatrixCoefficients, y: u8, u: u8, v: u8) -> [u8; 3] {
        let yf = (y as f32 - 16.0) / 219.0;
        let uf = (u as f32 - 128.0) / 224.0;
        let vf = (v as f32 - 128.0) / 224.0;

        // Inverses of the respective luma coefficients: BT.709 uses
        // Kr = 0.2126 / Kb = 0.0722, BT.601 uses Kr = 0.299 / Kb = 0.114.
        let (ar, bg, cg, db) = match matrix {
            MatrixCoefficients::Bt601 => (1.402, 0.344_136, 0.714_136, 1.772),
            _ => (1.5748, 0.187_324, 0.468_124, 1.8556),
        };

        let r = yf + ar * vf;
        let g = yf - bg * uf - cg * vf;
        let b = yf + db * uf;

        [
            (r * 255.0 + 0.5).clamp(0.0, 255.0) as u8,
            (g * 255.0 + 0.5).clamp(0.0, 255.0) as u8,
            (b * 255.0 + 0.5).clamp(0.0, 255.0) as u8,
        ]
    }

    /// A decoded frame's planes, copied out of the decoder's staging buffer.
    struct DecodedFrame {
        width: u32,
        height: u32,
        /// Matrix the file is tagged with, so `rgb_at` inverts the same conversion
        /// the encoder applied rather than a hardcoded guess.
        matrix: MatrixCoefficients,
        y: Vec<u8>,
        u: Vec<u8>,
        v: Vec<u8>,
    }

    impl DecodedFrame {
        /// RGB at (x, y), converted from the 4:2:0 planes.
        fn rgb_at(&self, x: u32, y: u32) -> [u8; 3] {
            assert!(
                x < self.width && y < self.height,
                "sample ({x},{y}) is outside the decoded {}x{} frame",
                self.width,
                self.height
            );
            let cw = self.width.div_ceil(2);
            let yi = (y * self.width + x) as usize;
            let ci = ((y / 2) * cw + (x / 2)) as usize;
            yuv_to_rgb(self.matrix, self.y[yi], self.u[ci], self.v[ci])
        }
    }

    /// Decode up to `max_frames` frames of `path` with this crate's own
    /// demuxer/decoder, software-only so the output is deterministic YUV420p.
    ///
    /// Returns the decoded frames plus the PTS values the container reported, so
    /// callers can assert on timestamps as well as pixels.
    ///
    /// Each frame carries the matrix the STREAM IS TAGGED WITH, read from the raw
    /// codecpar, so `rgb_at` inverts whatever conversion the encoder actually
    /// applied. This is what lets one helper verify both encoder paths: they pick
    /// different matrices, and each is right for its own file.
    fn decode_file(path: &Path, max_frames: usize) -> (Vec<DecodedFrame>, Vec<i64>) {
        let mut demuxer = crate::io::demuxer::Demuxer::open(path)
            .expect("failed to open the exported file for verification");
        let stream = demuxer
            .video_stream
            .clone()
            .expect("exported file has no video stream");

        let width = stream.width.expect("exported stream has no width");
        let height = stream.height.expect("exported stream has no height");

        // Raw codecpar, not `StreamInfo::color_info`: the latter fills unspecified
        // fields in with resolution heuristics, which would report BT.601 for this
        // SD frame regardless of what the file says.
        let tagged_matrix =
            match unsafe { crate::io::ffi::avcodec::avcodecpar_get_color_space(stream.codecpar) } {
                5 | 6 => MatrixCoefficients::Bt601, // BT470BG / SMPTE170M
                9 => MatrixCoefficients::Bt2020,
                _ => MatrixCoefficients::Bt709,
            };
        eprintln!("[export_validation] stream is tagged matrix {tagged_matrix:?}");

        // enable_hw = false: a hardware decoder would hand back NV12 (or a
        // hw-frame that needs a transfer), and this check wants one fixed layout.
        let mut decoder = crate::io::decoder::Decoder::open_sw(&stream, stream.codecpar)
            .expect("failed to open a software decoder for the exported file");

        // Big enough for YUV444 at this size, so a surprise pixel format cannot
        // overflow the buffer.
        let mut buf = vec![0u8; (width as usize * height as usize) * 3 + 64];

        let mut frames = Vec::new();
        let mut pts_list = Vec::new();
        let mut packets_read = 0usize;
        let mut decode_errors = 0usize;
        let mut empty_returns = 0usize;

        while frames.len() < max_frames {
            let pkt = match demuxer.next_video_packet() {
                Ok(Some(p)) => p,
                Ok(None) => break, // EOF
                Err(e) => panic!("demuxing the exported file failed: {e:?}"),
            };
            packets_read += 1;
            let decoded = decoder.decode_into(&pkt, &mut buf, None);
            let frame = match decoded {
                Ok(Some(v)) => v,
                // The decoder needs more input (B-frame reorder delay) — normal.
                Ok(None) => {
                    empty_returns += 1;
                    continue;
                }
                Err(e) => {
                    decode_errors += 1;
                    eprintln!("[export_validation] decode error on packet {packets_read}: {e:?}");
                    continue;
                }
            };
            let (pts, w, h) = (frame.pts, frame.width, frame.height);
            assert!(
                !frame.is_semi_planar(),
                "expected the software decoder to produce planar YUV420p, got semi-planar chroma"
            );
            assert_eq!(
                frame.meta.layout.bit_depth, 8,
                "expected an 8-bit decode, got {}-bit",
                frame.meta.layout.bit_depth
            );
            assert_eq!(
                (w, h),
                (width, height),
                "decoded frame size does not match the stream header"
            );

            let luma_len = (w * h) as usize;
            let cw = w.div_ceil(2) as usize;
            let ch = h.div_ceil(2) as usize;
            let chroma_len = cw * ch;

            frames.push(DecodedFrame {
                width: w,
                height: h,
                matrix: tagged_matrix,
                y: buf[..luma_len].to_vec(),
                u: buf[luma_len..luma_len + chroma_len].to_vec(),
                v: buf[luma_len + chroma_len..luma_len + 2 * chroma_len].to_vec(),
            });
            pts_list.push(pts);
        }

        // Drain the decoder.  This is not optional: with frame-level threading
        // (which `Decoder::open_sw` enables via thread_count = 0) FFmpeg holds back
        // roughly one frame per core, so a short file yields ZERO frames from the
        // send/receive loop above and only produces them here.
        let mut drained = 0usize;
        while frames.len() < max_frames {
            match decoder.drain_into(&mut buf) {
                Ok(Some(frame)) => {
                    let (pts, w, h) = (frame.pts, frame.width, frame.height);
                    assert!(
                        !frame.is_semi_planar(),
                        "drained frame has semi-planar chroma, expected planar YUV420p"
                    );
                    assert_eq!((w, h), (width, height), "drained frame has the wrong size");
                    let luma_len = (w * h) as usize;
                    let cw = w.div_ceil(2) as usize;
                    let ch = h.div_ceil(2) as usize;
                    let chroma_len = cw * ch;
                    frames.push(DecodedFrame {
                        width: w,
                        height: h,
                        matrix: tagged_matrix,
                        y: buf[..luma_len].to_vec(),
                        u: buf[luma_len..luma_len + chroma_len].to_vec(),
                        v: buf[luma_len + chroma_len..luma_len + 2 * chroma_len].to_vec(),
                    });
                    pts_list.push(pts);
                    drained += 1;
                }
                Ok(None) => break, // fully drained
                Err(e) => {
                    decode_errors += 1;
                    eprintln!("[export_validation] error while draining the decoder: {e:?}");
                    break;
                }
            }
        }

        eprintln!(
            "[export_validation] decoded {} frame(s) from {} packet(s) \
             ({} need-more-input, {} from the drain, {} error(s))",
            frames.len(),
            packets_read,
            empty_returns,
            drained,
            decode_errors
        );
        assert_eq!(
            decode_errors, 0,
            "the exported file produced {decode_errors} decode error(s)"
        );

        (frames, pts_list)
    }

    /// One demuxed packet's container timing, for the P1.5 timestamp assertions.
    #[derive(Debug, Clone, Copy)]
    struct PacketTiming {
        pts: i64,
        dts: i64,
        keyframe: bool,
    }

    /// Demux `path` without decoding and return every video packet's timing.
    ///
    /// Separate from [`decode_file`] on purpose. That helper reports the PTS of
    /// DECODED FRAMES, which the decoder hands back in presentation order — so it
    /// can never observe a non-monotonic DTS, which is a property of the packets
    /// in the container. This reads the packets themselves, in the order the
    /// muxer wrote them, which is the only place a reordering encoder's decode
    /// timestamps are visible.
    fn probe_packet_timing(path: &Path) -> Vec<PacketTiming> {
        let mut demuxer = crate::io::demuxer::Demuxer::open(path)
            .expect("failed to open the exported file for packet timing");
        assert!(
            demuxer.video_stream.is_some(),
            "exported file has no video stream"
        );

        let mut out = Vec::new();
        loop {
            match demuxer.next_video_packet() {
                Ok(Some(p)) => out.push(PacketTiming {
                    pts: p.pts,
                    dts: p.dts,
                    keyframe: p.is_keyframe(),
                }),
                Ok(None) => break,
                Err(e) => panic!("demuxing the exported file for timing failed: {e:?}"),
            }
        }
        out
    }

    /// The P1.5 timestamp contract, asserted against a real container.
    ///
    /// Four properties, each with its own failure mode:
    ///
    /// 1. **DTS is strictly increasing.** This is what mp4/matroska index on, and
    ///    what `dts = pts` breaks the moment the encoder reorders. `DtsQueue`
    ///    exists for it.
    /// 2. **DTS never exceeds its own PTS.** A packet cannot be decoded after it
    ///    is displayed. `DtsQueue::pop_output` guarantees this by popping
    ///    submission timestamps in output order.
    /// 3. **PTS is a complete, evenly spaced grid** — the sorted timestamps step
    ///    by one constant amount with no gap and no repeat, so no frame was
    ///    dropped, duplicated, or stamped off-grid. PTS ORDER is deliberately not
    ///    asserted: a reordering encoder writes packets out of presentation order
    ///    and that is correct.
    /// 4. **The first packet is a keyframe**, so the file is seekable from zero.
    ///
    /// The step is DERIVED from the packets rather than asserted against a
    /// constant: the muxer rescales into the container's own timebase (mp4 picks
    /// one from the stream's), so the numeric spacing is a property of the file,
    /// not of the job. What matters is that it is uniform.
    fn assert_packet_timing_is_sane(packets: &[PacketTiming], expected_frames: usize, label: &str) {
        assert_eq!(
            packets.len(),
            expected_frames,
            "{label}: the container holds {} video packet(s), expected {expected_frames}",
            packets.len()
        );

        // 1 + 2.
        let mut prev_dts: Option<i64> = None;
        for (i, p) in packets.iter().enumerate() {
            if let Some(prev) = prev_dts {
                assert!(
                    p.dts > prev,
                    "{label}: packet {i} has DTS {} after DTS {prev} — the decode \
                     timestamps are not strictly increasing, which is what \
                     `dts = pts` produces once the encoder reorders. Full \
                     sequence: {:?}",
                    p.dts,
                    packets.iter().map(|q| (q.pts, q.dts)).collect::<Vec<_>>()
                );
            }
            prev_dts = Some(p.dts);
            assert!(
                p.dts <= p.pts,
                "{label}: packet {i} has DTS {} > PTS {} — a frame cannot be \
                 decoded after it is presented",
                p.dts,
                p.pts
            );
        }

        // 3.
        let mut seen: Vec<i64> = packets.iter().map(|p| p.pts).collect();
        seen.sort_unstable();
        assert_eq!(
            seen[0], 0,
            "{label}: the earliest PTS is {} , expected 0",
            seen[0]
        );
        if expected_frames > 1 {
            let step = seen[1] - seen[0];
            assert!(
                step > 0,
                "{label}: two packets share PTS {} — a frame was duplicated",
                seen[0]
            );
            for (i, w) in seen.windows(2).enumerate() {
                assert_eq!(
                    w[1] - w[0],
                    step,
                    "{label}: the PTS grid steps by {} between frames {i} and {} \
                     but by {step} elsewhere — a frame was dropped, duplicated, or \
                     stamped off-grid. Sorted PTS: {seen:?}",
                    w[1] - w[0],
                    i + 1
                );
            }
        }

        // 4.
        assert!(
            packets[0].keyframe,
            "{label}: the first packet is not flagged AV_PKT_FLAG_KEY, so the mp4 \
             `stss` table has no entry at zero and the file cannot be seeked from \
             its start"
        );

        let reordered = packets.windows(2).any(|w| w[1].pts < w[0].pts);
        eprintln!(
            "[export_validation] {label}: {} packet(s), DTS strictly increasing, \
             reordering {}",
            packets.len(),
            if reordered {
                "PRESENT (B-frames)"
            } else {
                "absent"
            }
        );
    }

    /// Everything the export engine needs, built around one still-image clip
    /// holding the test pattern.
    struct Harness {
        device: Arc<GpuDevice>,
        scheduler: Arc<FrameScheduler>,
        timeline: Arc<std::sync::RwLock<TimelineStore>>,
        tracks: Arc<std::sync::RwLock<TrackList>>,
        sources: Arc<std::sync::RwLock<SourceRegistry>>,
        shaders: Arc<ShaderRegistry>,
        compute: Arc<ComputePipelineCache>,
        /// Kept alive so the prefetch worker's channel does not disconnect.
        _shutdown: Arc<std::sync::atomic::AtomicBool>,
        /// The harness's prefetch worker, stopped by [`Drop`].
        prefetch: Option<std::thread::JoinHandle<()>>,
    }

    /// Stops the prefetch worker this harness spawned.
    ///
    /// Not tidiness, and the same reason `bench.rs` already does it for `ClipHarness`:
    /// the worker owns `Arc<IoLayer>` and `IoLayer` owns the request channel's only
    /// sender (`io_layer.rs:29`), so that channel can never disconnect and the flag is
    /// the only way out of `PrefetchWorker::run`. A worker nobody stops therefore pins
    /// its harness's `IoLayer` for the life of the process — the 387 MB `FrameSlotPool`,
    /// its decoders, and the `wgpu::Device` with every heap it ever made. Measured on an
    /// 8 GiB GPU: this module's 14 tests, run one after another in one process, take
    /// device memory from 858 MiB to 7,812 MiB and never give any of it back, until the
    /// driver answers `CreateHeap`/`CreateCommandList` with `DXGI_ERROR_DEVICE_REMOVED`
    /// (0x887A0005) and wgpu panics `Validation Error / Parent device is lost`.
    ///
    /// Joins rather than only setting the flag so the memory is really back before the
    /// next test allocates. `run` re-checks the flag in its `while` condition and sleeps
    /// 500 us when idle, so this returns promptly instead of blocking on an empty channel.
    impl Drop for Harness {
        fn drop(&mut self) {
            if let Some(worker) = self.prefetch.take() {
                self._shutdown
                    .store(true, std::sync::atomic::Ordering::Relaxed);
                let _ = worker.join();
            }
        }
    }

    fn build_harness(pattern_path: &Path, duration_pts: i64) -> Harness {
        build_harness_sized(pattern_path, duration_pts, W, H)
    }

    /// [`build_harness`] for an arbitrary canvas size.
    ///
    /// The source is registered at the same size as the canvas, so the still
    /// image maps 1:1 onto the output and a patch centre is a patch centre in
    /// both — no resampling between the ground truth and the encoded pixels.
    fn build_harness_sized(
        pattern_path: &Path,
        duration_pts: i64,
        width: u32,
        height: u32,
    ) -> Harness {
        let sources = Arc::new(std::sync::RwLock::new(SourceRegistry::new()));
        let source_id = {
            let mut reg = sources.write().unwrap();
            reg.register(
                pattern_path.to_path_buf(),
                Some(VideoStreamInfo {
                    width,
                    height,
                    frame_rate: FPS,
                    pixel_fmt: PixelFormat::Rgba8,
                    color_info: ColorInfo::srgb(),
                    duration_pts,
                    is_vfr: false,
                    time_base: TB,
                    rotation: VideoRotation::None,
                }),
                None, // no audio stream
            )
        };

        let mut track_list = TrackList::new();
        let track_id = track_list
            .push(Track::new_video(crate::timeline::ids::TrackId(0), "V1"))
            .expect("failed to add a video track");
        let tracks = Arc::new(std::sync::RwLock::new(track_list));

        let mut store = TimelineStore::new();
        insert_clip(
            &mut store,
            ClipInsertParams {
                track_id,
                source_id,
                kind: ClipKind::Image,
                pts_in: 0,
                pts_out: duration_pts,
                ..Default::default()
            },
        )
        .expect("failed to insert the test-pattern clip");
        let timeline = Arc::new(std::sync::RwLock::new(store));

        build_harness_from_parts(width, height, sources, tracks, timeline)
    }

    /// Build the GPU side of a harness around an already-populated timeline.
    ///
    /// Split out of [`build_harness_sized`] so the text-clip tests can register
    /// their own sources (a real video + the UI's `nexir://internal/text`
    /// pseudo-source) and insert their own clips without copying this setup.
    fn build_harness_from_parts(
        width: u32,
        height: u32,
        sources: Arc<std::sync::RwLock<SourceRegistry>>,
        tracks: Arc<std::sync::RwLock<TrackList>>,
        timeline: Arc<std::sync::RwLock<TimelineStore>>,
    ) -> Harness {
        let device =
            Arc::new(pollster::block_on(GpuDevice::new_headless()).expect("headless GpuDevice"));

        // IoLayer + prefetch worker.  A still-image clip never asks the slot
        // pool for a frame, but the scheduler holds an IoLayer regardless.
        let pool = Arc::new(FrameSlotPool::new(&device));
        let cache = Arc::new(FrameCache::new(Arc::clone(&pool), 32));
        let (prefetch_tx, prefetch_rx) = std::sync::mpsc::sync_channel(16);
        let io_layer = Arc::new(IoLayer::new(
            Arc::clone(&device.device),
            Arc::clone(&pool),
            Arc::clone(&cache),
            Arc::clone(&sources),
            prefetch_tx,
            TB,
            // These tests exercise the CPU upload path and the NVENC encode path;
            // the interop DECODE path has its own tests in `tests::interop_graph`.
            Arc::new(crate::io::interop_decode::InteropDecodeTargets::disabled(
                Arc::clone(&device),
            )),
        ));
        let shutdown = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let worker = crate::io::prefetch::PrefetchWorker::new(
            prefetch_rx,
            Arc::clone(&io_layer),
            Arc::clone(&cache),
            Arc::clone(&shutdown),
        );
        let prefetch = crate::io::prefetch::spawn_prefetch_worker(worker);

        let scheduler = Arc::new(FrameScheduler::new(io_layer, width, height));

        let shaders =
            Arc::new(ShaderRegistry::compile_all(&device).expect("shader compilation failed"));
        let compute = Arc::new(ComputePipelineCache::new());

        Harness {
            device,
            scheduler,
            timeline,
            tracks,
            sources,
            shaders,
            compute,
            _shutdown: shutdown,
            prefetch: Some(prefetch),
        }
    }

    fn make_job(output: PathBuf, duration_pts: i64) -> ExportJob {
        make_job_sized(output, duration_pts, W, H)
    }

    /// [`make_job`] at an arbitrary output resolution.
    fn make_job_sized(output: PathBuf, duration_pts: i64, width: u32, height: u32) -> ExportJob {
        ExportJob {
            output_path: output,
            container: Container::Mp4,
            video_codec: VideoCodec::H264,
            audio_codec: AudioCodec::Aac,
            // CRF 18 keeps flat patches close to lossless without making the
            // encode slow enough to matter here.
            quality: VideoQuality::Crf(18),
            audio_bitrate: 128_000,
            pts_in: 0,
            pts_out: duration_pts,
            width,
            height,
            frame_rate: FPS,
            project_tb: TB,
            // One segment: keeps frame order and the encoder's GOP simple.
            render_threads: 1,
            cpu_preset: CpuPreset::Medium,
            output_color: crate::timeline::source::ColorInfo::bt709(),
            // SDR by default; the HDR test calls `set_hdr10` on the returned job
            // so the colour tags and the static metadata can never disagree.
            hdr10: None,
        }
    }

    /// The process-wide CUDA primary context.
    ///
    /// `CudaContext::new` retains the device's primary context and `Drop` releases
    /// it.  With two export tests running concurrently under `cargo test`, one
    /// test's release can race the other's retain and `cuStreamCreate` then fails
    /// with "invalid device context" — which made `nvenc_export_matches_pattern`
    /// fall back to FFmpeg for reasons that had nothing to do with the code under
    /// test.  Retaining exactly once, and never releasing, removes the race.
    ///
    /// Delegates to [`crate::tests::shared_cuda_ctx`] so this module,
    /// `tests::shared_buffer` and `io::interop_decode` share ONE owner: a second
    /// private `OnceLock` here would be a second retain/release pair on one
    /// `CUcontext`, which is the same class of bug as a second mutex guarding one
    /// resource. G2c added the third caller and re-broke exactly these three tests
    /// by giving it its own — see that function's doc comment.
    fn shared_cuda_ctx(
        capability: &InteropCapability,
    ) -> Option<Arc<crate::interop::cuda_context::CudaContext>> {
        crate::tests::shared_cuda_ctx(capability)
    }

    /// Serialises the exports against each other AND against every other test
    /// that makes the CUDA context current.
    ///
    /// Two concurrent NVENC sessions plus two headless wgpu devices on one GPU is
    /// a resource fight, not a test — and beyond that, `CudaContext::with_context`
    /// pushes the shared primary context, which the driver only allows one thread
    /// at a time.  Delegates to `super::cuda_lock` so this module and
    /// `tests::shared_buffer` share ONE lock; a second private mutex here would
    /// serialise these tests against each other while still racing that module.
    fn export_lock() -> std::sync::MutexGuard<'static, ()> {
        // `super` here is `tests::export_validation` (the file), not `tests` — the
        // tests in this tree live one module deeper than the file they are in.
        crate::tests::cuda_lock()
    }

    /// Run an export to completion and return the terminal phase.
    ///
    /// Blocks on the progress channel rather than sleeping, and gives up after
    /// `timeout` so a wedged encoder fails the test instead of hanging the suite.
    ///
    /// Returns `(phase, backend_was_nvenc)`.  The second value is what makes the
    /// GPU test honest: `ExportEngine` falls back to FFmpeg silently, so the test
    /// has to be told which encoder actually ran rather than inferring it.
    fn run_export(
        harness: &Harness,
        job: ExportJob,
        force_cpu: bool,
        timeout: std::time::Duration,
    ) -> (ExportPhase, bool) {
        run_export_with_master_audio_effects(
            harness,
            job,
            force_cpu,
            AudioEffectChainConfig::legacy_default_master(),
            timeout,
        )
    }

    fn run_export_with_master_audio_effects(
        harness: &Harness,
        job: ExportJob,
        force_cpu: bool,
        master_audio_effects: AudioEffectChainConfig,
        timeout: std::time::Duration,
    ) -> (ExportPhase, bool) {
        let capability = InteropCapability::probe(&harness.device);
        // No CUDA context at all on the forced-CPU path: it is unused there, and
        // creating one only adds contention with the GPU test.
        let cuda_ctx = if force_cpu {
            None
        } else {
            shared_cuda_ctx(&capability)
        };

        // Ask which backend `select` picks BEFORE starting the export, using the
        // same inputs the engine will use.  Probing afterwards is not possible:
        // the engine consumes the backend on its dispatch thread.
        let backend_is_nvenc = if force_cpu {
            false
        } else {
            match crate::export::video_encoder::VideoEncoderBackend::select(
                &job,
                &capability,
                cuda_ctx.as_ref(),
                &harness.device,
            ) {
                Ok(b) => {
                    let is_gpu = matches!(
                        b,
                        crate::export::video_encoder::VideoEncoderBackend::CudaNvenc { .. }
                    );
                    // Release the probe's NVENC session before the engine opens
                    // its own: NVENC allows only a few concurrent sessions.
                    drop(b);
                    is_gpu
                }
                Err(e) => {
                    eprintln!("[export_validation] backend probe failed: {e:?}");
                    false
                }
            }
        };

        let engine = ExportEngine::new(
            Arc::clone(&harness.device),
            job,
            Arc::clone(&harness.scheduler),
            Arc::clone(&harness.timeline),
            Arc::clone(&harness.tracks),
            Arc::clone(&harness.sources),
            capability,
            cuda_ctx,
            force_cpu,
        )
        .with_master_audio_effects(master_audio_effects);

        let rx = engine
            .start(Arc::clone(&harness.shaders), Arc::clone(&harness.compute))
            .expect("ExportEngine::start failed");

        let deadline = std::time::Instant::now() + timeout;
        let mut last = ExportPhase::Rendering;
        while std::time::Instant::now() < deadline {
            match rx.try_recv() {
                Some(update) => {
                    last = update.phase.clone();
                    match update.phase {
                        ExportPhase::Done | ExportPhase::Cancelled(_) | ExportPhase::Failed(_) => {
                            return (last, backend_is_nvenc);
                        }
                        _ => {}
                    }
                }
                None => std::thread::sleep(std::time::Duration::from_millis(20)),
            }
        }
        panic!("export did not reach a terminal phase within {timeout:?} (last phase: {last:?})");
    }

    fn start_cpu_export(
        harness: &Harness,
        job: ExportJob,
    ) -> crate::export::progress::ProgressReceiver {
        let capability = InteropCapability::probe(&harness.device);
        ExportEngine::new(
            Arc::clone(&harness.device),
            job,
            Arc::clone(&harness.scheduler),
            Arc::clone(&harness.timeline),
            Arc::clone(&harness.tracks),
            Arc::clone(&harness.sources),
            capability,
            None,
            true,
        )
        .start(Arc::clone(&harness.shaders), Arc::clone(&harness.compute))
        .expect("ExportEngine::start failed")
    }

    fn terminal_updates(
        rx: &crate::export::progress::ProgressReceiver,
        timeout: std::time::Duration,
    ) -> Vec<ExportPhase> {
        let deadline = std::time::Instant::now() + timeout;
        let mut terminal = Vec::new();
        let mut terminal_seen_at = None;
        while std::time::Instant::now() < deadline {
            if let Some(update) = rx.try_recv() {
                if matches!(
                    update.phase,
                    ExportPhase::Done | ExportPhase::Cancelled(_) | ExportPhase::Failed(_)
                ) {
                    terminal.push(update.phase);
                    terminal_seen_at.get_or_insert_with(std::time::Instant::now);
                }
                continue;
            }
            if terminal_seen_at
                .is_some_and(|seen| seen.elapsed() >= std::time::Duration::from_millis(100))
            {
                return terminal;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        panic!("export did not complete within {timeout:?}; terminal updates: {terminal:?}");
    }

    /// Drains updates until one reports `Paused`, so a test knows the render loop really is
    /// parked before it asks for anything else. `false` means something else happened first -
    /// the export finished, or it never saw the pause - either of which would leave the test
    /// proving nothing, so callers assert on it.
    fn wait_for_pause(
        rx: &crate::export::progress::ProgressReceiver,
        timeout: std::time::Duration,
    ) -> bool {
        let deadline = std::time::Instant::now() + timeout;
        while std::time::Instant::now() < deadline {
            if let Some(update) = rx.try_recv() {
                if update.phase == ExportPhase::Paused {
                    return true;
                }
                if matches!(
                    update.phase,
                    ExportPhase::Done | ExportPhase::Cancelled(_) | ExportPhase::Failed(_)
                ) {
                    return false;
                }
                continue;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        false
    }

    /// Assert that the exported container describes the colour the job asked for.
    ///
    /// Reads the RAW `AVCodecParameters` codes rather than `StreamInfo::color_info`
    /// on purpose: `ColorInfo::from_ffmpeg` fills unspecified fields in with
    /// resolution heuristics, so going through it would report Rec.709 for a file
    /// that carries no colour description at all — which is the exact failure this
    /// is meant to catch.
    fn assert_container_color(
        path: &Path,
        expected: &crate::timeline::source::ColorInfo,
        label: &str,
    ) {
        use crate::io::ffi::avcodec::{
            avcodecpar_get_color_primaries, avcodecpar_get_color_range, avcodecpar_get_color_space,
            avcodecpar_get_color_trc,
        };

        let demuxer = crate::io::demuxer::Demuxer::open(path)
            .expect("failed to reopen the exported file for colour verification");
        let stream = demuxer
            .video_stream
            .clone()
            .expect("exported file has no video stream");

        let (space, range, trc, primaries) = unsafe {
            (
                avcodecpar_get_color_space(stream.codecpar),
                avcodecpar_get_color_range(stream.codecpar),
                avcodecpar_get_color_trc(stream.codecpar),
                avcodecpar_get_color_primaries(stream.codecpar),
            )
        };

        assert_eq!(
            space,
            expected.av_color_space(),
            "{label}: container colour space is {space}, expected {} — \
             the encoder's VUI / the mp4 `colr` box was not written",
            expected.av_color_space()
        );
        assert_eq!(
            trc,
            expected.av_color_trc(),
            "{label}: container transfer characteristic is {trc}, expected {}",
            expected.av_color_trc()
        );
        assert_eq!(
            primaries,
            expected.av_color_primaries(),
            "{label}: container colour primaries are {primaries}, expected {}",
            expected.av_color_primaries()
        );
        assert_eq!(
            range,
            expected.av_color_range(),
            "{label}: container colour range is {range}, expected {} — \
             a wrong range flag shifts every level by 16/235 on playback",
            expected.av_color_range()
        );
    }

    /// Assert that every patch centre in `frame` matches the pattern.
    ///
    /// Geometry is taken from the DECODED frame rather than the module constants,
    /// so the same assertion covers the 320x240 round-trip tests and the
    /// 1080p/1440p/2160p resolution matrix.
    fn assert_frame_matches_pattern(frame: &DecodedFrame, label: &str) {
        // Sample the horizontal centre of each band, which is half a band away
        // from any colour boundary — far outside the reach of 4:2:0 chroma
        // subsampling, so this measures the codec and not the resampler.
        let x = frame.width / 2;
        let ph = patch_height(frame.height);
        let mut worst = 0i32;

        for (i, (name, expected)) in PATCHES.iter().enumerate() {
            let y = i as u32 * ph + ph / 2;
            let got = frame.rgb_at(x, y);
            for c in 0..3 {
                let delta = (got[c] as i32 - expected[c] as i32).abs();
                worst = worst.max(delta);
                assert!(
                    delta <= TOLERANCE,
                    "{label}: patch '{name}' at ({x},{y}) channel {c}: \
                     decoded {got:?}, expected {expected:?} (delta {delta} > {TOLERANCE})"
                );
            }
        }

        // Channel-order check independent of the tolerance above: a red patch
        // must be dominated by red, and so on.  A swapped R/B anywhere in the
        // chain passes no tolerance test but would be caught here too.
        let red = frame.rgb_at(x, 2 * ph + ph / 2);
        assert!(
            red[0] > red[1] + 60 && red[0] > red[2] + 60,
            "{label}: the red patch is not red-dominant: {red:?} — channels are swapped"
        );
        let green = frame.rgb_at(x, 3 * ph + ph / 2);
        assert!(
            green[1] > green[0] + 60 && green[1] > green[2] + 60,
            "{label}: the green patch is not green-dominant: {green:?}"
        );
        let blue = frame.rgb_at(x, 4 * ph + ph / 2);
        assert!(
            blue[2] > blue[0] + 60 && blue[2] > blue[1] + 60,
            "{label}: the blue patch is not blue-dominant: {blue:?} — channels are swapped"
        );

        eprintln!("[export_validation] {label}: worst channel delta {worst}/255");
    }

    /// Route the engine's `log::info!` lines to stderr so `--nocapture` runs show
    /// which encoder backend `ExportEngine` actually selected.
    ///
    /// This matters for `nvenc_export_matches_pattern`: the engine falls back to
    /// FFmpeg silently, so without the log there is no way to tell a real GPU
    /// export from a CPU one wearing a GPU test name.  Safe to call from every
    /// test — `try_init` ignores the second and later calls.
    fn init_logging() {
        let _ = env_logger::builder().is_test(false).try_init();
    }

    /// Unique scratch paths so concurrently running tests never collide.
    fn scratch(name: &str) -> PathBuf {
        let mut p = std::env::temp_dir();
        p.push(format!(
            "nexir_export_validation_{}_{}_{}",
            name,
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        p
    }

    /// The headline check: export a known pattern, decode the file back, and
    /// verify the pixels, the frame count and the timestamps.
    ///
    /// `force_cpu = true` pins the FFmpeg encoder path so this test asserts on
    /// one deterministic backend; `nvenc_export_matches_pattern` covers the other.
    #[test]
    fn cpu_export_decodes_to_the_source_pattern() {
        // "CPU" here is the render path, not the encoder: the job is H.264, and H.264 is
        // hardware-only by policy (see `VideoCodec::requires_hardware_encoder`), so this
        // test needs a vendor encoder like every other export test.
        init_logging();
        // Serialised against the NVENC test: see `export_lock`.
        let _guard = export_lock();
        // "CPU" here is the render path, not the encoder: the job is H.264, and H.264 is
        // hardware-only by policy (see `VideoCodec::requires_hardware_encoder`), so this
        // test needs a vendor encoder like every other export test.
        if !encoder_or_skip(VideoCodec::H264, "cpu_export_decodes_to_the_source_pattern") {
            return;
        }
        let png = scratch("cpu").with_extension("png");
        let mp4 = scratch("cpu").with_extension("mp4");
        write_test_pattern(&png);

        // 10 frames at 30 fps.
        let duration_pts = 10 * (TB.den / FPS.num);
        let harness = build_harness(&png, duration_pts);
        let expected_frames = make_job(mp4.clone(), duration_pts).total_frames();
        assert_eq!(expected_frames, 10, "test bug: expected a 10-frame job");

        let (phase, _was_nvenc) = run_export(
            &harness,
            make_job(mp4.clone(), duration_pts),
            true,
            std::time::Duration::from_secs(120),
        );
        assert_eq!(
            phase,
            ExportPhase::Done,
            "CPU export did not finish cleanly: {phase:?}"
        );

        assert!(mp4.exists(), "export reported Done but produced no file");
        let size = std::fs::metadata(&mp4).unwrap().len();
        assert!(
            size > 1024,
            "exported file is implausibly small ({size} bytes)"
        );

        let (frames, pts_list) = decode_file(&mp4, expected_frames + 4);

        assert_eq!(
            frames.len(),
            expected_frames,
            "decoded {} frame(s) from the export, expected {} — the muxer or the \
             encoder flush is dropping frames",
            frames.len(),
            expected_frames
        );

        // Decoded frames arrive in presentation order, so this only says the
        // decoder produced a sane sequence.  The container's own DTS ordering is
        // a different property and is asserted below from the raw packets.
        for w in pts_list.windows(2) {
            assert!(
                w[1] > w[0],
                "decoded PTS sequence is not strictly increasing: {pts_list:?}"
            );
        }

        // P1.5 — the packet-level timestamp contract: monotonic DTS, DTS <= PTS,
        // a complete PTS grid, and a keyframe first.  `decode_file` above cannot
        // see any of that, because the decoder reorders before handing frames
        // back.
        assert_packet_timing_is_sane(&probe_packet_timing(&mp4), expected_frames, "cpu export");

        // Every frame shows the same static pattern, so check the first, a middle
        // one and the last: that also catches a pipeline that only gets the first
        // frame right (stale staging buffer) or loses the tail (missing flush).
        assert_frame_matches_pattern(&frames[0], "cpu frame 0");
        assert_frame_matches_pattern(&frames[frames.len() / 2], "cpu middle frame");
        assert_frame_matches_pattern(&frames[frames.len() - 1], "cpu last frame");

        // P1.7 — the colour description the job asked for must survive to the
        // container.  On this path it travels encoder context → codecpar.
        assert_container_color(
            &mp4,
            &make_job(mp4.clone(), duration_pts).output_color,
            "cpu export",
        );

        let _ = std::fs::remove_file(&png);
        if std::env::var("NEXIR_KEEP_EXPORT").is_ok() {
            eprintln!("[export_validation] kept export at {}", mp4.display());
        } else {
            let _ = std::fs::remove_file(&mp4);
        }
    }

    /// The top-level box order of an ISO-BMFF file, read from its own bytes.
    ///
    /// Box headers only: each `size` is trusted to cover its payload, which is what makes
    /// this a walk rather than a parser, and the panic on a size that runs past the end of
    /// the file is the check that the walk was valid at all. A 32-bit size of 1 means the
    /// real 64-bit size follows the type; a 0 means the box runs to end of file.
    fn top_level_mp4_boxes(path: &Path) -> Vec<String> {
        let bytes = std::fs::read(path)
            .unwrap_or_else(|e| panic!("reading {} failed: {e}", path.display()));
        let mut names = Vec::new();
        let mut off = 0usize;
        while off + 8 <= bytes.len() {
            let size32 =
                u32::from_be_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]);
            let name = String::from_utf8_lossy(&bytes[off + 4..off + 8]).to_string();
            let (size, header) = if size32 == 1 {
                assert!(
                    off + 16 <= bytes.len(),
                    "{}: box `{name}` at {off} claims a 64-bit size but the file ends inside \
                     its header",
                    path.display()
                );
                let large = u64::from_be_bytes(bytes[off + 8..off + 16].try_into().unwrap());
                (large, 16usize)
            } else if size32 == 0 {
                ((bytes.len() - off) as u64, 8usize)
            } else {
                (u64::from(size32), 8usize)
            };
            assert!(
                size >= header as u64 && off + size as usize <= bytes.len(),
                "{}: box `{name}` at {off} claims {size} bytes, which does not fit in the \
                 {} bytes that are left, so the box walk is meaningless and this file is not \
                 a well-formed mp4",
                path.display(),
                bytes.len() - off
            );
            names.push(name);
            off += size as usize;
        }
        names
    }

    /// An Mp4 export has to be "faststart": `moov` before `mdat`, so a player can start
    /// playing before the file has finished downloading.
    ///
    /// The container's bytes are the only place this can be checked: nothing in the encoder
    /// or muxer API reports where the index ended up, and `av_opt_set(.., "movflags",
    /// "faststart", ..)` returns success whether or not the muxer still has time to act on
    /// it. On the pinned FFmpeg build the move happens during the trailer write (FFmpeg
    /// logs "Starting second pass: moving the moov atom to the beginning of the file"
    /// there), so the deadline the call site has to meet is
    /// [`crate::export::muxer::Muxer::finalise_sync`], not `avformat_write_header`.
    ///
    /// Which was measured here rather than assumed. The ported branch moved the call above
    /// the header write on the theory the existing placement was too late, and moving it to
    /// either side of `avformat_write_header` in `Muxer::open` changed nothing about the
    /// box order, so that theory was wrong and `muxer.rs` is untouched by this change.
    /// Deleting the option entirely does turn this red, to
    /// `["ftyp", "free", "mdat", "moov"]`, which is what makes this a guard for the request
    /// being made at all rather than for where the line sits.
    ///
    /// VP9 rather than H.264 so the test needs no GPU: `requires_hardware_encoder` declines
    /// a software H.264 encode on purpose, while ProRes and VP9 are native FFmpeg (see
    /// [`crate::export::job::VideoCodec::requires_hardware_encoder`]).
    #[test]
    fn cpu_mp4_export_is_faststart() {
        init_logging();
        let _guard = export_lock();
        let png = scratch("faststart").with_extension("png");
        let mp4 = scratch("faststart").with_extension("mp4");
        write_test_pattern(&png);

        // Five frames: the box order is decided by the header and the trailer, not by how
        // much payload sits between them.
        let duration_pts = 5 * (TB.den / FPS.num);
        let harness = build_harness(&png, duration_pts);
        let mut job = make_job(mp4.clone(), duration_pts);
        job.video_codec = VideoCodec::Vp9;
        // `Crf` is only offered for H.264/H.265; `validate` rejects it for anything else.
        job.quality = VideoQuality::TargetBitrate(2_000_000);

        let (phase, was_nvenc) =
            run_export(&harness, job, true, std::time::Duration::from_secs(180));
        assert_eq!(phase, ExportPhase::Done, "export did not finish: {phase:?}");
        assert!(
            !was_nvenc,
            "force_cpu was set and VP9 cannot reach NVENC, so a GPU backend here means the \
             probe lied and the test is no longer about the CPU path"
        );

        let names = top_level_mp4_boxes(&mp4);
        let moov = names.iter().position(|n| n == "moov");
        let mdat = names.iter().position(|n| n == "mdat");
        assert!(
            moov.is_some() && mdat.is_some(),
            "no `moov`/`mdat` pair among the top-level boxes {names:?}, so this file cannot \
             say anything about faststart"
        );
        let (moov, mdat) = (moov.unwrap(), mdat.unwrap());
        assert!(
            moov < mdat,
            "the exported .mp4 puts `moov` at {moov} and `mdat` at {mdat}: {names:?}. The \
             muxer only moves the index when `Muxer::open` asks it to with \
             `movflags=faststart` before the trailer is written, so a request that is gone, \
             or one that arrives after the trailer, looks exactly like this."
        );

        let _ = std::fs::remove_file(&png);
        if std::env::var("NEXIR_KEEP_EXPORT").is_ok() {
            eprintln!(
                "[export_validation] kept faststart export at {}",
                mp4.display()
            );
        } else {
            let _ = std::fs::remove_file(&mp4);
        }
    }

    #[test]
    fn external_audio_is_muxed_at_its_timeline_duration() {
        init_logging();
        let _guard = export_lock();
        if !encoder_or_skip(
            VideoCodec::H264,
            "external_audio_is_muxed_at_its_timeline_duration",
        ) {
            return;
        }
        let png = scratch("external_audio").with_extension("png");
        let wav = scratch("external_audio").with_extension("wav");
        let mp4 = scratch("external_audio").with_extension("mp4");
        write_test_pattern(&png);

        let duration_pts = 12 * (TB.den / FPS.num);
        write_test_tone(&wav, duration_pts, 440.0);
        let harness = build_harness(&png, duration_pts);
        add_audio_clip(&harness, &wav, 0, duration_pts);

        let (phase, _) = run_export(
            &harness,
            make_job(mp4.clone(), duration_pts),
            true,
            std::time::Duration::from_secs(120),
        );
        assert_eq!(phase, ExportPhase::Done, "audio export failed: {phase:?}");
        assert_audio_program(&mp4, duration_pts, "external audio");

        let _ = std::fs::remove_file(&png);
        let _ = std::fs::remove_file(&wav);
        let _ = std::fs::remove_file(&mp4);
    }

    #[test]
    fn ffmpeg_audio_export_matches_direct_master_chain() {
        init_logging();
        let _guard = export_lock();
        if !encoder_or_skip(
            VideoCodec::H264,
            "ffmpeg_audio_export_matches_direct_master_chain",
        ) {
            return;
        }
        let png = scratch("audio_equivalence").with_extension("png");
        let wav = scratch("audio_equivalence").with_extension("wav");
        let mp4 = scratch("audio_equivalence").with_extension("mp4");
        write_test_pattern(&png);

        let duration_pts = 24 * (TB.den / FPS.num);
        let frequency_hz = 440.0;
        write_test_tone(&wav, duration_pts, frequency_hz);
        let harness = build_harness(&png, duration_pts);
        add_audio_clip(&harness, &wav, 0, duration_pts);

        let mut chain_config = AudioEffectChainConfig::default();
        chain_config.add(AudioEffectKind::Delay).unwrap();
        let (phase, _) = run_export_with_master_audio_effects(
            &harness,
            make_job(mp4.clone(), duration_pts),
            true,
            chain_config.clone(),
            std::time::Duration::from_secs(120),
        );
        assert_eq!(
            phase,
            ExportPhase::Done,
            "audio equivalence export failed: {phase:?}"
        );

        let samples = ((duration_pts as i128 * 48_000) / TB.den as i128) as usize;
        let input: Vec<f32> = (0..samples)
            .map(|n| {
                (std::f32::consts::TAU * frequency_hz * n as f32 / 48_000.0).sin()
                    * (12_000.0 / 32_768.0)
            })
            .collect();
        let (left_gain, right_gain) = crate::audio::audio_mixer::constant_power_pan(0.0);
        let mut direct = AudioEffectChain::prepare(&chain_config, ProcessSpec::internal()).unwrap();
        let mut expected_left = Vec::new();
        let mut expected_right = Vec::new();
        let mut discard = direct.latency_frames();
        let mut offset = 0;
        while offset < input.len() {
            let count = (input.len() - offset).min(ProcessSpec::internal().max_block_frames);
            let mut left: Vec<f32> = input[offset..offset + count]
                .iter()
                .map(|sample| sample * left_gain)
                .collect();
            let mut right: Vec<f32> = input[offset..offset + count]
                .iter()
                .map(|sample| sample * right_gain)
                .collect();
            direct.process(&mut left, &mut right);
            let skip = discard.min(count);
            discard -= skip;
            expected_left.extend_from_slice(&left[skip..]);
            expected_right.extend_from_slice(&right[skip..]);
            offset += count;
        }
        let mut tail = direct.tail_frames();
        while tail > 0 {
            let count = tail.min(ProcessSpec::internal().max_block_frames);
            let mut left = vec![0.0; count];
            let mut right = vec![0.0; count];
            direct.process(&mut left, &mut right);
            let skip = discard.min(count);
            discard -= skip;
            expected_left.extend_from_slice(&left[skip..]);
            expected_right.extend_from_slice(&right[skip..]);
            tail -= count;
        }
        let expected_sum = expected_left
            .iter()
            .chain(expected_right.iter())
            .map(|sample| (*sample as f64) * (*sample as f64))
            .sum::<f64>();
        let expected_rms =
            (expected_sum / (expected_left.len() + expected_right.len()) as f64).sqrt() as f32;

        let (_, actual_rms, _) = decode_audio_levels(&mp4);
        assert!(
            (actual_rms - expected_rms).abs() < 0.03,
            "FFmpeg export RMS {actual_rms} differs from direct master-chain RMS {expected_rms}"
        );

        let _ = std::fs::remove_file(&png);
        let _ = std::fs::remove_file(&wav);
        let _ = std::fs::remove_file(&mp4);
    }

    #[test]
    fn overlapping_audio_clips_share_one_timeline_program() {
        init_logging();
        let _guard = export_lock();
        if !encoder_or_skip(
            VideoCodec::H264,
            "overlapping_audio_clips_share_one_timeline_program",
        ) {
            return;
        }
        let png = scratch("overlap_audio").with_extension("png");
        let wav_a = scratch("overlap_audio_a").with_extension("wav");
        let wav_b = scratch("overlap_audio_b").with_extension("wav");
        let mp4 = scratch("overlap_audio").with_extension("mp4");
        write_test_pattern(&png);

        let duration_pts = 12 * (TB.den / FPS.num);
        write_test_tone(&wav_a, duration_pts, 440.0);
        write_test_tone(&wav_b, duration_pts, 660.0);
        let harness = build_harness(&png, duration_pts);
        add_audio_clip(&harness, &wav_a, 0, duration_pts);
        add_audio_clip(&harness, &wav_b, 0, duration_pts);

        let (phase, _) = run_export(
            &harness,
            make_job(mp4.clone(), duration_pts),
            true,
            std::time::Duration::from_secs(120),
        );
        assert_eq!(phase, ExportPhase::Done, "overlap export failed: {phase:?}");
        assert_audio_program(&mp4, duration_pts, "overlapping audio");

        let _ = std::fs::remove_file(&png);
        let _ = std::fs::remove_file(&wav_a);
        let _ = std::fs::remove_file(&wav_b);
        let _ = std::fs::remove_file(&mp4);
    }

    #[test]
    fn cancelling_external_audio_export_emits_one_terminal_phase() {
        init_logging();
        let _guard = export_lock();
        if !encoder_or_skip(
            VideoCodec::H264,
            "cancelling_external_audio_export_emits_one_terminal_phase",
        ) {
            return;
        }
        let png = scratch("cancel_audio").with_extension("png");
        let wav = scratch("cancel_audio").with_extension("wav");
        let mp4 = scratch("cancel_audio").with_extension("mp4");
        write_test_pattern(&png);

        let duration_pts = 120 * (TB.den / FPS.num);
        write_test_tone(&wav, duration_pts, 440.0);
        let harness = build_harness(&png, duration_pts);
        add_audio_clip(&harness, &wav, 0, duration_pts);

        let rx = start_cpu_export(&harness, make_job(mp4.clone(), duration_pts));
        rx.cancel();
        let terminal = terminal_updates(&rx, std::time::Duration::from_secs(120));
        let [ExportPhase::Cancelled(staged)] = terminal.as_slice() else {
            panic!("cancellation must emit exactly one `Cancelled`, got {terminal:?}");
        };

        // And what cancellation does on disk. The container was opened at the staging
        // name and only a success renames it, so the partial stays there: the path the
        // user asked for is left alone, which used to be true only of a failed export.
        let stem = mp4.file_stem().unwrap().to_string_lossy().into_owned();
        let partial = mp4.with_file_name(format!("{stem}.incomplete.mp4"));
        assert_eq!(
            staged,
            &partial.display().to_string(),
            "the phase must name the file it actually left, which is the only way a \
             caller can tell the user where it is"
        );
        assert!(
            !mp4.exists(),
            "a cancelled export left a file at the requested path: {mp4:?}"
        );
        assert!(
            partial.is_file(),
            "the unfinished file of a cancelled export belongs at {partial:?}"
        );

        let _ = std::fs::remove_file(&png);
        let _ = std::fs::remove_file(&wav);
        let _ = std::fs::remove_file(&mp4);
        let _ = std::fs::remove_file(&partial);
    }

    /// The render loop parks on a pause and re-checks cancel inside the park, so a cancel
    /// asked for while the bar is frozen is not lost waiting for a resume that may never
    /// come. Nothing in the app could pause an export before this ran, so this is the only
    /// proof the pause loop answers a cancel at all - and it is the shape the Cancel button
    /// takes when the export happens to be parked.
    ///
    /// The export is never resumed, so the only way the cancel can be observed is through
    /// the pause loop itself.
    #[test]
    fn cancelling_a_paused_export_reports_cancelled_and_names_the_staged_file() {
        init_logging();
        let _guard = export_lock();
        if !encoder_or_skip(
            VideoCodec::H264,
            "cancelling_a_paused_export_reports_cancelled_and_names_the_staged_file",
        ) {
            return;
        }
        let png = scratch("pause_cancel").with_extension("png");
        let wav = scratch("pause_cancel").with_extension("wav");
        let mp4 = scratch("pause_cancel").with_extension("mp4");
        write_test_pattern(&png);

        // Long enough that the export cannot finish before the pause takes hold. The loop
        // checks the flags at every frame boundary, so it parks at the first one it reaches.
        let duration_pts = 240 * (TB.den / FPS.num);
        write_test_tone(&wav, duration_pts, 440.0);
        let harness = build_harness(&png, duration_pts);
        add_audio_clip(&harness, &wav, 0, duration_pts);

        let rx = start_cpu_export(&harness, make_job(mp4.clone(), duration_pts));
        rx.pause();
        assert!(
            wait_for_pause(&rx, std::time::Duration::from_secs(60)),
            "the export never reported `Paused`, so this would have tested nothing"
        );

        rx.cancel();
        let terminal = terminal_updates(&rx, std::time::Duration::from_secs(120));
        let [ExportPhase::Cancelled(staged)] = terminal.as_slice() else {
            panic!(
                "a cancel asked for while paused must end the export with `Cancelled`, \
                 got {terminal:?}"
            );
        };

        let stem = mp4.file_stem().unwrap().to_string_lossy().into_owned();
        let partial = mp4.with_file_name(format!("{stem}.incomplete.mp4"));
        assert_eq!(staged, &partial.display().to_string());
        assert!(
            !mp4.exists(),
            "a cancelled export left a file at the requested path: {mp4:?}"
        );
        assert!(
            partial.is_file(),
            "a pause that is cancelled still leaves its partial, at {partial:?}"
        );

        let _ = std::fs::remove_file(&png);
        let _ = std::fs::remove_file(&wav);
        let _ = std::fs::remove_file(&mp4);
        let _ = std::fs::remove_file(&partial);
    }

    #[test]
    fn missing_audio_source_fails_once_after_video_worker_stops() {
        init_logging();
        let _guard = export_lock();
        // Without an encoder the export fails too, but with `HardwareEncoderRequired`
        // rather than the audio error this test looks for, so the assertion would pass on
        // the wrong sentence.
        if !encoder_or_skip(
            VideoCodec::H264,
            "missing_audio_source_fails_once_after_video_worker_stops",
        ) {
            return;
        }
        let png = scratch("audio_failure").with_extension("png");
        let wav = scratch("audio_failure").with_extension("wav");
        let mp4 = scratch("audio_failure").with_extension("mp4");
        write_test_pattern(&png);

        let duration_pts = 12 * (TB.den / FPS.num);
        write_test_tone(&wav, duration_pts, 440.0);
        let harness = build_harness(&png, duration_pts);
        add_audio_clip(&harness, &wav, 0, duration_pts);
        std::fs::remove_file(&wav).expect("failed to remove audio failure fixture");

        let rx = start_cpu_export(&harness, make_job(mp4.clone(), duration_pts));
        let terminal = terminal_updates(&rx, std::time::Duration::from_secs(120));
        assert_eq!(
            terminal.len(),
            1,
            "worker failure emitted multiple terminal phases"
        );
        match &terminal[0] {
            ExportPhase::Failed(message) => assert!(
                message.contains("failed to open audio source"),
                "unexpected worker failure: {message}"
            ),
            phase => panic!("missing audio source should fail export, got {phase:?}"),
        }

        // The muxer is finalised even for a failed export, so the only reason this
        // is safe to assert is that an export is written at `<name>.incomplete.mp4`
        // in the first place and renamed onto the requested path only on success. A
        // truncated H.264 file plays, so by eye it looks like it worked.
        let stem = mp4
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_default();
        let partial = mp4.with_file_name(format!("{stem}.incomplete.mp4"));
        assert!(
            !mp4.exists(),
            "a failed export left a truncated file at the requested path"
        );
        assert!(
            partial.exists(),
            "the truncated export should have been moved to {partial:?}"
        );
        let _ = std::fs::remove_file(&png);
        let _ = std::fs::remove_file(&mp4);
        let _ = std::fs::remove_file(mp4.with_file_name(format!("{stem}.incomplete.mp4")));
    }

    /// The colour description reaches the ENCODER context, for an HDR profile that
    /// is nothing like the default.
    ///
    /// The two round-trip tests above both export SDR Rec.709, and Rec.709 is also
    /// what libavcodec/libx264 will guess on its own — so on their own they cannot
    /// distinguish "the plumbing works" from "nobody set anything and the guess
    /// happened to match". This one asks for BT.2020 + PQ and reads the codes back
    /// off the opened `AVCodecContext`, where only `open_codec_context` could have
    /// put them.
    ///
    /// Scope: the TAGGING path only, and deliberately so.  It sets
    /// `output_color` by hand and leaves `hdr10` at `None`, so no static metadata
    /// is attached and no file is written — `VideoEncoder::open` is the only thing
    /// exercised.  Whether the *pixels* are really 10-bit PQ is a different
    /// question, answered end-to-end by `hdr10_export_carries_10bit_pq_pixels`
    /// below.
    ///
    /// H.265 is used because `ExportJob::encode_bit_depth` floors an HDR job at 10
    /// bits and `VideoCodec::supports_hdr` rejects H.264 for exactly that reason;
    /// asking for BT.2020/PQ on the H264 job `make_job` returns would be an
    /// invalid job rather than a tagging test.
    #[test]
    fn encoder_context_carries_requested_color_description() {
        init_logging();
        // This test never runs an export, but it does open a hardware encoder directly,
        // and the driver's encoder-session limit is process-wide: unserialised, it fails
        // `avcodec_open2` while another test holds a session, and the failure lands here
        // as "opening the FFmpeg video encoder failed". Every encoder open in this suite
        // is under this lock for exactly that reason.
        let _guard = export_lock();
        if !encoder_or_skip(
            VideoCodec::H265,
            "encoder_context_carries_requested_color_description",
        ) {
            return;
        }
        let mp4 = scratch("colortag").with_extension("mp4");
        let mut job = make_job(mp4, 10 * (TB.den / FPS.num));
        job.video_codec = VideoCodec::H265;
        job.output_color = crate::timeline::source::ColorInfo::bt2020(true, 10);

        let encoder = crate::export::video_encoder::VideoEncoder::open(&job)
            .expect("opening the FFmpeg video encoder failed");

        use crate::export::ffi::encoder_ffi::{
            avcodec_ctx_get_color_primaries, avcodec_ctx_get_color_range,
            avcodec_ctx_get_color_space, avcodec_ctx_get_color_trc,
        };
        let ctx = encoder.codec_ctx();
        let (space, range, trc, primaries) = unsafe {
            (
                avcodec_ctx_get_color_space(ctx),
                avcodec_ctx_get_color_range(ctx),
                avcodec_ctx_get_color_trc(ctx),
                avcodec_ctx_get_color_primaries(ctx),
            )
        };

        assert_eq!(
            space, 9,
            "encoder colorspace is {space}, expected 9 (BT2020_NCL)"
        );
        assert_eq!(
            trc, 16,
            "encoder color_trc is {trc}, expected 16 (SMPTE ST 2084 / PQ)"
        );
        assert_eq!(
            primaries, 9,
            "encoder color_primaries is {primaries}, expected 9 (BT.2020)"
        );
        assert_eq!(
            range, 1,
            "encoder color_range is {range}, expected 1 (limited/MPEG)"
        );

        // Nothing was written: `open` only opens a codec context.  No file to clean.
    }

    /// The same round trip with the GPU backend left enabled.
    ///
    /// Honesty rules, and they are the point of this test:
    ///
    /// * It **hard-skips** only when the machine has no CUDA interop at all — the
    ///   one case where "NVENC could not be tested" is a property of the host and
    ///   not of this code.  The reason is printed.
    /// * Past that gate it **fails**.  If `ExportEngine` selected the FFmpeg
    ///   backend, the assertion below fires instead of the test quietly passing
    ///   while measuring libx264 under a GPU test name.
    ///
    /// This replaces the old skip logic, which called `EncodeInterop::open`
    /// itself and returned early whenever that probe failed.  Under `cargo test`
    /// the probe fails routinely — a sibling test holds the CUDA primary context —
    /// so the test reported `ok` without ever touching the GPU encoder, and
    /// "130 passed" said nothing about the NVENC path.  Run alone it took the real
    /// path and crashed.  A test whose coverage depends on parallel scheduling is
    /// worse than no test.
    ///
    /// Set `NEXIR_REQUIRE_NVENC=1` to turn the remaining skip into a failure too
    /// (for CI on a machine that is supposed to have the hardware).
    ///
    /// ## The job is BT.709, and that is the assertion
    ///
    /// This test used to tag the job **BT.601** — not as a colour preference but
    /// because it had no choice: the zero-copy path handed NVENC packed RGB, the
    /// driver converted it with BT.601, and
    /// `ExportJob::nvenc_zero_copy_is_colour_safe` therefore routed every
    /// non-BT.601 job to the FFmpeg encoder. A BT.601 job was the only one that
    /// reached the GPU encoder at all.
    ///
    /// Since P1.9 step 3 `Nv12EncodeNode` performs the conversion in our own
    /// shader, so BT.709 is both allowed and the interesting case — it is the
    /// **negative control for the whole step**. BT.601 would have passed either
    /// way: it is what the driver does unprompted, so a green BT.601 test cannot
    /// distinguish "our shader applied the requested matrix" from "the driver
    /// guessed and the guess happened to match". BT.709 can only pass if our
    /// shader ran. If this code regressed to letting the driver convert, red
    /// (which the stream now declares BT.709) would decode as `[255, 24, 0]`
    /// instead of `[255, 0, 0]` — a delta of 24, outside `TOLERANCE`, so
    /// `assert_frame_matches_pattern` fails with the patch named.
    #[test]
    fn nvenc_export_matches_pattern() {
        init_logging();
        // Serialised against the CPU test: two concurrent exports on one GPU used
        // to make this test's CUDA context creation fail and silently fall back to
        // FFmpeg, which is precisely the dishonesty this test now refuses.
        let _guard = export_lock();
        // The CUDA guard below asks the wrong question first: a machine with CUDA but no
        // encoder that opens (AMD interop present, NVENC absent) would reach the export
        // and fail there.
        if !encoder_or_skip(VideoCodec::H264, "nvenc_export_matches_pattern") {
            return;
        }
        let png = scratch("gpu").with_extension("png");
        let mp4 = scratch("gpu").with_extension("mp4");
        write_test_pattern(&png);

        let duration_pts = 10 * (TB.den / FPS.num);
        let harness = build_harness(&png, duration_pts);
        // BT.709 limited, 8-bit — `make_job`'s default, and deliberately the
        // matrix the driver would NOT have applied on its own.
        let job = make_job(mp4.clone(), duration_pts);
        assert_eq!(
            job.output_color.matrix,
            crate::timeline::source::MatrixCoefficients::Bt709,
            "this test's whole point is a matrix the NVENC driver would not pick \
             for itself; a BT.601 job here would prove nothing"
        );
        assert!(
            job.nvenc_zero_copy_is_colour_safe(),
            "this test only means something if the job is eligible for the \
             zero-copy path"
        );

        let require_nvenc = std::env::var("NEXIR_REQUIRE_NVENC")
            .map(|v| v != "0" && !v.is_empty())
            .unwrap_or(false);

        let capability = InteropCapability::probe(&harness.device);
        if !capability.is_available() {
            let reason = format!(
                "CUDA interop is unavailable on this machine (transport={:?})",
                capability.transport
            );
            assert!(!require_nvenc, "NEXIR_REQUIRE_NVENC is set but {reason}");
            eprintln!(
                "[export_validation] SKIP nvenc_export_matches_pattern: {reason}. \
                 The GPU export path was NOT exercised."
            );
            let _ = std::fs::remove_file(&png);
            return;
        }

        // No `EncodeInterop::open` probe here on purpose: opening a second NVENC
        // session against the same context is exactly what made this test flaky,
        // and `run_export` already reports which backend the engine chose.
        let (phase, was_nvenc) = run_export(
            &harness,
            job.clone(),
            false,
            std::time::Duration::from_secs(120),
        );

        // Assert the backend BEFORE the pixel assertions: if FFmpeg ran, every
        // check below would pass and prove nothing about NVENC.
        assert!(
            was_nvenc,
            "the export engine selected the FFmpeg backend, so this test did not \
             exercise NVENC at all — CUDA interop reported available \
             (transport={:?}), so this is a real failure of the GPU path, not an \
             absent-hardware skip.  The [export] log lines above say why \
             EncodeInterop::open was rejected.",
            capability.transport
        );

        assert_eq!(
            phase,
            ExportPhase::Done,
            "GPU export did not finish cleanly: {phase:?}"
        );
        assert!(
            mp4.exists(),
            "GPU export reported Done but produced no file"
        );

        let expected_frames = job.total_frames();
        let (frames, pts_list) = decode_file(&mp4, expected_frames + 4);
        assert_eq!(
            frames.len(),
            expected_frames,
            "GPU export decoded {} frame(s), expected {} — NVENC's EOS flush is \
             dropping the tail of the stream",
            frames.len(),
            expected_frames
        );
        for w in pts_list.windows(2) {
            assert!(
                w[1] > w[0],
                "GPU export PTS sequence is not strictly increasing: {pts_list:?}"
            );
        }

        // P1.5 — the packet-level contract, and it means more here than on the
        // CPU path: libavcodec stamps its own DTS, whereas these packets were
        // built by hand in `write_nvenc_packet` from `DtsQueue`.  A regression to
        // `dts = pts` shows up here and nowhere else.
        assert_packet_timing_is_sane(&probe_packet_timing(&mp4), expected_frames, "gpu export");

        assert_frame_matches_pattern(&frames[0], "gpu frame 0");
        assert_frame_matches_pattern(&frames[frames.len() - 1], "gpu last frame");

        // P1.7 — the NVENC path's bitstream comes from the driver, not libavcodec,
        // so `Muxer::open` writing the description onto the stream's codecpar is
        // the ONLY thing that puts it in the file.  This assertion is what proves
        // that, and it fails if the muxer ever regresses to relying on
        // `avcodec_parameters_from_context` alone.
        assert_container_color(&mp4, &job.output_color, "gpu export");

        let _ = std::fs::remove_file(&png);
        if std::env::var("NEXIR_KEEP_EXPORT").is_ok() {
            eprintln!("[export_validation] kept export at {}", mp4.display());
        } else {
            let _ = std::fs::remove_file(&mp4);
        }
    }

    /// Cancelling a zero-copy export must still end it, with the real driver mid-flight.
    ///
    /// Issue #25 moved `encode_frame`, `reclaim_slot` and the end-of-stream flush onto a worker of
    /// their own. What the render thread kept is `SlotGate::wait_until_free` — a wait this code
    /// owns, which is the only reason a cancelled GPU export can end at all now that the driver
    /// calls are elsewhere. `export::queue`'s unit tests cover that wait against a simulated
    /// encoder that never releases a slot; this one runs the real pipeline — NVENC session, four
    /// registered buffers, worker encoding — and cancels while both threads are busy. It pins the
    /// two things the user would notice:
    ///
    /// * the export ends, once, as `Cancelled`, and
    /// * the dispatch thread finishes. `wait_for_dispatch` is the assertion that can see the #25
    ///   symptom: a dispatch thread parked inside a driver call leaves the Export window saying
    ///   "Cancelling…" forever, and no phase ever arrives.
    ///
    /// Both waits are bounded here, so a regression that hands the render thread back a wait
    /// Cancel cannot reach fails this test instead of hanging the suite.
    ///
    /// **What this does not prove**: that a *wedged* driver recovers. NVENC cannot be made to hang
    /// on demand — that reproduction is still nobody's, which `docs/plans` records. When this
    /// cancels, the encoder is busy, not hung.
    #[test]
    fn cancelling_a_zero_copy_nvenc_export_ends_it_and_frees_the_dispatch_thread() {
        init_logging();
        let _guard = export_lock();
        // This test exports H.264 through the zero-copy backend and asserts the export was
        // cancelled, so `nvenc_available_or_skip` below is not enough: a host with CUDA
        // interop but no encoder that opens would reach `run_export`, fail there with
        // `HardwareEncoderRequired`, and the cancel assertion would then be about an export
        // that never started.
        if !encoder_or_skip(
            VideoCodec::H264,
            "cancelling_a_zero_copy_nvenc_export_ends_it_and_frees_the_dispatch_thread",
        ) {
            return;
        }
        let png = scratch("cancel_nvenc").with_extension("png");
        let mp4 = scratch("cancel_nvenc").with_extension("mp4");
        write_test_pattern(&png);

        // 600 frames: several seconds of GPU work even on the fastest machine this suite runs on,
        // so the cancel is asking for a stop in the middle of an export rather than after it.
        let duration_pts = 600 * (TB.den / FPS.num);
        let harness = build_harness(&png, duration_pts);
        if !nvenc_available_or_skip(&harness.device, "cancelling_a_zero_copy_nvenc_export") {
            let _ = std::fs::remove_file(&png);
            return;
        }
        let job = make_job(mp4.clone(), duration_pts);
        assert!(
            job.nvenc_zero_copy_is_colour_safe(),
            "a job that is not zero-copy eligible would cancel the FFmpeg path under a GPU name"
        );

        // Which backend the engine is about to pick, asked the same way `run_export` asks: NVENC
        // allows only a few concurrent sessions, so the probe's session is dropped first.
        let capability = InteropCapability::probe(&harness.device);
        let cuda_ctx = shared_cuda_ctx(&capability);
        let backend_is_nvenc = match crate::export::video_encoder::VideoEncoderBackend::select(
            &job,
            &capability,
            cuda_ctx.as_ref(),
            &harness.device,
        ) {
            Ok(backend) => {
                let is_gpu = matches!(
                    backend,
                    crate::export::video_encoder::VideoEncoderBackend::CudaNvenc { .. }
                );
                drop(backend);
                is_gpu
            }
            Err(e) => panic!("the backend probe failed, so nothing could be cancelled: {e:?}"),
        };
        assert!(
            backend_is_nvenc,
            "the engine would pick the FFmpeg backend here, so this test would cancel the CPU \
             path while claiming to cancel the GPU path"
        );

        let engine = ExportEngine::new(
            Arc::clone(&harness.device),
            job,
            Arc::clone(&harness.scheduler),
            Arc::clone(&harness.timeline),
            Arc::clone(&harness.tracks),
            Arc::clone(&harness.sources),
            capability,
            cuda_ctx,
            false,
        );
        let mut rx = engine
            .start(Arc::clone(&harness.shaders), Arc::clone(&harness.compute))
            .expect("ExportEngine::start failed");

        // Past the slot ring (4) and the queue depth (8): the worker is inside NVENC and the
        // render thread is paced by the slot gate rather than by an empty queue.
        const IN_FLIGHT: usize = 16;
        let started = std::time::Instant::now();
        let mut queued = 0usize;
        while queued < IN_FLIGHT {
            assert!(
                started.elapsed() < std::time::Duration::from_secs(60),
                "only {queued}/{IN_FLIGHT} frame(s) were handed over in 60 s, so the pipeline \
                 never got going and there was nothing in flight to cancel"
            );
            let (update, disconnected) = rx.poll();
            if let Some(update) = update {
                match update.phase {
                    ExportPhase::Rendering | ExportPhase::Encoding => {
                        queued = queued.max(update.frames_done);
                    }
                    ExportPhase::Done | ExportPhase::Cancelled(_) | ExportPhase::Failed(_) => {
                        panic!(
                        "the export ended by itself ({:?}) after {queued} frame(s), before the \
                         cancel was asked for",
                        update.phase
                    )
                    }
                    ExportPhase::Paused | ExportPhase::Muxing => {}
                }
            } else if disconnected {
                panic!("the progress channel closed after {queued} frame(s) with no terminal phase")
            } else {
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
        }

        let cancelled_at = std::time::Instant::now();
        rx.cancel();
        // Generous on purpose: an export whose worker really is stuck is meant to be DETACHED
        // after `CANCELLED_WORKER_GRACE`, and a test that fired before that could not tell
        // "cancelled" from "abandoned". It is still a bound, not a wait.
        const BOUND: std::time::Duration = std::time::Duration::from_secs(60);
        let terminal = loop {
            let (update, disconnected) = rx.poll();
            if let Some(update) = update {
                if matches!(
                    update.phase,
                    ExportPhase::Done | ExportPhase::Cancelled(_) | ExportPhase::Failed(_)
                ) {
                    break (update.phase, cancelled_at.elapsed());
                }
            } else if disconnected {
                break (
                    ExportPhase::Failed(
                        "the progress channel closed with no terminal phase".into(),
                    ),
                    cancelled_at.elapsed(),
                );
            }
            assert!(
                cancelled_at.elapsed() < BOUND,
                "no terminal phase within {BOUND:?} of Cancel, which is the #25 symptom: the \
                 dispatch thread is parked somewhere Cancel cannot reach"
            );
            std::thread::sleep(std::time::Duration::from_millis(10));
        };
        assert!(
            matches!(terminal.0, ExportPhase::Cancelled(_)),
            "a cancelled zero-copy export ended as {:?} after {:?}",
            terminal.0,
            terminal.1
        );
        assert!(
            rx.wait_for_dispatch(BOUND),
            "the export reported a terminal phase but its dispatch thread was still running \
             after {BOUND:?} — the user would still be looking at \"Cancelling…\""
        );
        assert!(
            !mp4.exists(),
            "a cancelled export left a file at the requested path: {mp4:?}"
        );

        let _ = std::fs::remove_file(&png);
        let _ = std::fs::remove_file(&mp4);
    }

    /// Whether this machine can run the zero-copy NVENC path at all.
    ///
    /// Returns `false` (and explains why on stderr) when CUDA interop is absent —
    /// the one condition that is a property of the host rather than of this code.
    /// `NEXIR_REQUIRE_NVENC=1` turns that skip into a failure, for a CI machine
    /// that is supposed to have the hardware.
    /// A test whose subject is an encoded file cannot run without an encoder that will
    /// open. Thin wrapper over [`crate::tests::hardware_encoder_or_skip`], which owns the
    /// skip message and the reason a codec name lookup is not an acceptable answer.
    ///
    /// **Call it while holding `export_lock()`.** The probe opens an encoder, the driver's
    /// session cap is process-wide, and an open refused because another test holds a
    /// session looks exactly like an absent encoder: measured here, two tests failed with
    /// `HardwareEncoderRequired` under parallel load once the probe joined the suite, and
    /// both were tests that opened encoders without holding the lock.
    fn encoder_or_skip(codec: VideoCodec, test: &str) -> bool {
        crate::tests::hardware_encoder_or_skip("export_validation", codec, test)
    }

    /// The guard that lets a suite pass without an encoder must not be the reason the
    /// next export fails.
    ///
    /// `hardware_encoder_or_skip` answers by opening an encoder, so a probe that leaked a
    /// codec context or an NVENC session would surface as the *following* export failing -
    /// somewhere else in the suite, attributed to whatever it was testing. This runs both
    /// codec probes and then requires a real export to finish, so the leak fails here, by
    /// name. Both codecs are probed on purpose: an H.265 probe that held a session would
    /// steal one from an H.264 export just as surely as an H.264 probe would.
    ///
    /// It uses the forced-CPU path rather than zero-copy so that the only thing it depends
    /// on is an encoder that opens - a machine with AMF and no CUDA must pass this.
    #[test]
    fn the_encoder_probe_leaves_the_encoder_usable() {
        init_logging();
        let _guard = export_lock();
        if !encoder_or_skip(
            VideoCodec::H264,
            "the_encoder_probe_leaves_the_encoder_usable",
        ) {
            return;
        }
        assert!(
            encoder_or_skip(
                VideoCodec::H265,
                "the_encoder_probe_leaves_the_encoder_usable"
            ),
            "H.264 opened but H.265 did not, on the same machine"
        );

        let png = scratch("probe_then_export").with_extension("png");
        let mp4 = scratch("probe_then_export").with_extension("mp4");
        write_test_pattern(&png);
        let duration_pts = 2 * (TB.den / FPS.num);
        let harness = build_harness(&png, duration_pts);
        let (phase, _) = run_export(
            &harness,
            make_job(mp4.clone(), duration_pts),
            true,
            std::time::Duration::from_secs(120),
        );

        let exists = mp4.exists();
        let _ = std::fs::remove_file(&png);
        let _ = std::fs::remove_file(&mp4);
        assert_eq!(
            phase,
            ExportPhase::Done,
            "both codec probes answered 'available' and the export that followed them did \
             not finish: {phase:?}. The probes open and drop an encoder each; if one of them \
             holds a session, this is where it shows."
        );
        assert!(exists, "the export reported Done but wrote no file");
    }

    fn nvenc_available_or_skip(device: &GpuDevice, test: &str) -> bool {
        let capability = InteropCapability::probe(device);
        if capability.is_available() {
            return true;
        }
        let reason = format!(
            "CUDA interop is unavailable on this machine (transport={:?})",
            capability.transport
        );
        let require = std::env::var("NEXIR_REQUIRE_NVENC")
            .map(|v| v != "0" && !v.is_empty())
            .unwrap_or(false);
        assert!(!require, "NEXIR_REQUIRE_NVENC is set but {reason}");
        eprintln!(
            "[export_validation] SKIP {test}: {reason}. The GPU export path was \
             NOT exercised."
        );
        false
    }

    /// Run one zero-copy NVENC export at `width`x`height` with `codec` and verify
    /// the decoded pixels, the frame count, the packet timing and the colour tags.
    ///
    /// Shared by the resolution/codec matrix below so every case asserts exactly
    /// the same properties. Returns `false` when the case was skipped because the
    /// engine did not select NVENC for reasons the caller decides how to treat.
    fn run_nvenc_case(
        label: &str,
        width: u32,
        height: u32,
        codec: VideoCodec,
        frames_wanted: usize,
    ) -> bool {
        // First, before the fixture is written: every case here encodes, and the case
        // that "passed" by encoding nothing would be the worst line in the log.
        if !encoder_or_skip(codec, label) {
            return false;
        }
        let tag = format!("{label}_{width}x{height}");
        let png = scratch(&tag).with_extension("png");
        let out = scratch(&tag).with_extension("mp4");
        write_test_pattern_sized(&png, width, height);

        let duration_pts = frames_wanted as i64 * (TB.den / FPS.num);
        let harness = build_harness_sized(&png, duration_pts, width, height);

        if !nvenc_available_or_skip(&harness.device, label) {
            let _ = std::fs::remove_file(&png);
            return false;
        }

        let mut job = make_job_sized(out.clone(), duration_pts, width, height);
        job.video_codec = codec;
        assert!(
            job.nvenc_zero_copy_is_colour_safe(),
            "{tag}: the job must be eligible for zero-copy or this case tests \
             the FFmpeg path under a GPU name"
        );

        let (phase, was_nvenc) = run_export(
            &harness,
            job.clone(),
            false,
            std::time::Duration::from_secs(300),
        );

        assert!(
            was_nvenc,
            "{tag}: the export engine selected the FFmpeg backend even though CUDA \
             interop is available — the zero-copy path was not exercised for this \
             resolution/codec. The [export] log lines above say why \
             EncodeInterop::open was rejected."
        );
        assert_eq!(
            phase,
            ExportPhase::Done,
            "{tag}: export did not finish cleanly: {phase:?}"
        );
        assert!(
            out.exists(),
            "{tag}: export reported Done but produced no file"
        );

        let expected_frames = job.total_frames();
        let (decoded, _) = decode_file(&out, expected_frames + 4);
        assert_eq!(
            decoded.len(),
            expected_frames,
            "{tag}: decoded {} frame(s), expected {expected_frames} — a frame was \
             lost between the encoder and the container",
            decoded.len()
        );
        assert_eq!(
            (decoded[0].width, decoded[0].height),
            (width, height),
            "{tag}: the decoded frame is {}x{}, not the requested size — the \
             encoder or the registration used the wrong dimensions",
            decoded[0].width,
            decoded[0].height
        );

        // First and last: the first catches a wrong pitch or matrix, the last
        // catches a dropped tail.
        assert_frame_matches_pattern(&decoded[0], &format!("{tag} frame 0"));
        assert_frame_matches_pattern(&decoded[decoded.len() - 1], &format!("{tag} last frame"));
        assert_packet_timing_is_sane(&probe_packet_timing(&out), expected_frames, &tag);
        assert_container_color(&out, &job.output_color, &tag);

        let _ = std::fs::remove_file(&png);
        if std::env::var("NEXIR_KEEP_EXPORT").is_ok() {
            eprintln!("[export_validation] kept {tag} export at {}", out.display());
        } else {
            let _ = std::fs::remove_file(&out);
        }
        true
    }

    /// P1.2 / P1.3 — the zero-copy NVENC path at production resolutions, on both
    /// codecs, including widths the pitch alignment cannot leave alone.
    ///
    /// WHY THIS EXISTS SEPARATELY from `nvenc_export_matches_pattern`. That test
    /// runs one 320x240 H.264 export. 320 is a multiple of 4 but not of 256, and
    /// `Nv12EncodeNode::aligned_pitch` rounds to 256 — so it happens to exercise
    /// `pitch != width`, but only at one size, and it says nothing about H.265 or
    /// about a frame large enough for the encoder's own tiling to matter.
    ///
    /// The cases here are chosen so each can fail on its own:
    ///
    /// * **1920x1080 H.264** — `aligned_pitch(1920) == 1920`, so `pitch * height`
    ///   and `width * height` are the same number. A chroma plane sited off the
    ///   wrong one is INVISIBLE here, which is exactly why the unaligned cases
    ///   below are also needed rather than this alone.
    /// * **2560x1440 H.265** — `aligned_pitch(2560) == 2560`, again equal, but a
    ///   different codec: HEVC takes a different `NV_ENC_CONFIG` union and a
    ///   different preset GUID inside `EncodeInterop::open`.
    /// * **3840x2160 H.264** — `aligned_pitch(3840) == 3840`. The largest buffer,
    ///   so a size or offset computed in 32-bit arithmetic that overflows at 4K
    ///   fails here and passes everywhere else.
    /// * **1918x1080** and **1282x722** — `aligned_pitch` rounds these UP (to 2048
    ///   and 1536), so `pitch > width` and the chroma plane no longer starts at
    ///   `width * height`. A shader or a registration that used `width` as the
    ///   stride shears the image or reads chroma out of the luma plane. These are
    ///   the cases the audit's "widths not aligned to common GPU pitch boundaries"
    ///   asks for.
    ///
    /// Six frames per case rather than ten: the pixel content is identical in
    /// every frame, and six is still more than the encoder's reorder depth, so the
    /// tail assertion keeps its meaning while 4K stays quick.
    ///
    /// Skips as a whole when CUDA interop is absent; `NEXIR_REQUIRE_NVENC=1` makes
    /// that a failure.
    #[test]
    fn nvenc_export_is_correct_across_resolutions_and_codecs() {
        init_logging();
        let _guard = export_lock();

        // (label, width, height, codec).  Widths chosen for the pitch reasoning in
        // the doc comment above; heights are all multiples of 6 so the six bands
        // divide evenly, and even so 4:2:0 chroma is legal.
        let cases: [(&str, u32, u32, VideoCodec); 5] = [
            ("res_1080p_h264", 1920, 1080, VideoCodec::H264),
            ("res_1440p_h265", 2560, 1440, VideoCodec::H265),
            ("res_2160p_h264", 3840, 2160, VideoCodec::H264),
            ("res_unaligned_hd", 1918, 1080, VideoCodec::H264),
            ("res_unaligned_sd", 1282, 722, VideoCodec::H264),
        ];

        let mut ran = 0usize;
        for (label, w, h, codec) in cases {
            eprintln!("[export_validation] === {label}: {w}x{h} {codec:?} ===");
            if run_nvenc_case(label, w, h, codec, 6) {
                ran += 1;
            } else {
                // Interop is absent for the whole process, so the remaining cases
                // would skip identically.
                break;
            }
        }
        eprintln!(
            "[export_validation] resolution matrix: {ran}/{} case(s) ran",
            cases.len()
        );
    }

    /// P1.4 — the NVENC EOS flush, at the lengths that can lose a frame.
    ///
    /// The property under test is narrow and specific: **every frame handed to the
    /// encoder must reach the container.** NVENC buffers pictures internally, so
    /// the last one is only emitted after the EOS picture is submitted and the
    /// output queue drained (`EncodeInterop::flush`, called from
    /// `ExportEngine`'s dispatch thread after the final segment).
    ///
    /// Short exports are where a missing or truncated flush actually shows:
    ///
    /// * **One frame.** Nothing has been emitted before the flush, so if the flush
    ///   is skipped the file has ZERO video packets — a total failure rather than a
    ///   subtle one, and the case a longer test cannot produce.
    /// * **Two frames**, and **`NVENC_INFLIGHT_SLOTS` frames** — exactly the
    ///   pipeline depth, so the render loop's drain and the EOS flush meet at the
    ///   boundary rather than in the middle.
    /// * **`NVENC_INFLIGHT_SLOTS + 1`** — one past the depth, so the slot-reclaim
    ///   path has run at least once before the flush and the two have to agree
    ///   about what is still outstanding.
    ///
    /// Each case asserts the decoded frame count, that the LAST decoded frame
    /// still carries the pattern (a truncated final packet decodes to garbage or
    /// vanishes), and the packet timing — a flush that emits a packet with a stale
    /// DTS breaks monotonicity even when the count is right.
    #[test]
    fn nvenc_flush_emits_every_frame_for_short_exports() {
        use crate::interop::encode_interop::NVENC_INFLIGHT_SLOTS;

        init_logging();
        let _guard = export_lock();

        // 1 and 2 are the degenerate lengths; the slot count and one past it are
        // where the pipeline's own drain and the EOS flush meet.
        let lengths = [1usize, 2, NVENC_INFLIGHT_SLOTS, NVENC_INFLIGHT_SLOTS + 1];

        let mut ran = 0usize;
        for n in lengths {
            eprintln!("[export_validation] === EOS flush: {n} frame(s) ===");
            if run_nvenc_case("flush", W, H, VideoCodec::H264, n) {
                ran += 1;
            } else {
                break;
            }
        }
        eprintln!(
            "[export_validation] EOS flush: {ran}/{} length(s) ran",
            lengths.len()
        );
    }

    /// Decode a 10-bit export and return each frame's LUMA plane as 10-bit codes.
    ///
    /// Separate from [`decode_file`] rather than a flag on it: that helper asserts
    /// an 8-bit planar decode and unpacks three `u8` planes, and an HDR file is
    /// `yuv420p10le` — two bytes per sample.  Asserting the decoded depth here is
    /// half of what makes the HDR test meaningful: a file that was tagged HDR but
    /// encoded 8-bit fails on this assertion before any pixel is examined.
    ///
    /// Only luma is returned because the pixel assertions below sample neutral
    /// patches (black / white / grey), where chroma carries no information.
    fn decode_10bit_luma(path: &Path, max_frames: usize) -> Vec<Vec<u16>> {
        let mut demuxer = crate::io::demuxer::Demuxer::open(path)
            .expect("failed to open the exported HDR file for verification");
        let stream = demuxer
            .video_stream
            .clone()
            .expect("exported HDR file has no video stream");
        let width = stream.width.expect("exported HDR stream has no width");
        let height = stream.height.expect("exported HDR stream has no height");

        let mut decoder = crate::io::decoder::Decoder::open_sw(&stream, stream.codecpar)
            .expect("failed to open a software decoder for the exported HDR file");

        // yuv420p10le is 3 * w * h bytes (2 bytes/sample, 1.5 samples/pixel).
        let mut buf = vec![0u8; width as usize * height as usize * 4 + 64];
        let mut frames: Vec<Vec<u16>> = Vec::new();

        let take = |frame: &crate::io::decoder::DecodedFrame, buf: &[u8]| -> Vec<u16> {
            assert_eq!(
                frame.meta.layout.bit_depth, 10,
                "the exported file decoded back at {}-bit — it is tagged HDR10 but \
                 carries {}-bit samples, which is precisely the tagged-SDR failure \
                 this test exists to catch",
                frame.meta.layout.bit_depth, frame.meta.layout.bit_depth
            );
            assert!(
                !frame.is_semi_planar(),
                "expected planar yuv420p10le from the software decoder, got semi-planar"
            );
            assert!(
                !frame.meta.layout.msb_aligned,
                "expected LSB-aligned 10-bit codes from a planar decode"
            );
            let luma_len = (frame.width * frame.height) as usize;
            buf[..luma_len * 2]
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect()
        };

        while frames.len() < max_frames {
            let pkt = match demuxer.next_video_packet() {
                Ok(Some(p)) => p,
                Ok(None) => break,
                Err(e) => panic!("demuxing the exported HDR file failed: {e:?}"),
            };
            match decoder.decode_into(&pkt, &mut buf, None) {
                Ok(Some(frame)) => {
                    let plane = take(&frame, &buf);
                    frames.push(plane);
                }
                Ok(None) => continue,
                Err(e) => panic!("decoding the exported HDR file failed: {e:?}"),
            }
        }
        // Frame-threaded decoding holds back roughly one frame per core, so a
        // short file yields most of its frames here.
        while frames.len() < max_frames {
            match decoder.drain_into(&mut buf) {
                Ok(Some(frame)) => {
                    let plane = take(&frame, &buf);
                    frames.push(plane);
                }
                Ok(None) => break,
                Err(e) => panic!("draining the HDR decoder failed: {e:?}"),
            }
        }

        assert!(
            !frames.is_empty(),
            "the exported HDR file produced no decodable frames"
        );
        frames
    }

    /// SMPTE ST 2084 OETF: linear luminance in nits -> PQ code value in [0,1].
    ///
    /// Written out here rather than reused from the shader so the expectation is
    /// derived independently of the code under test — the whole point is to check
    /// the GPU actually applied this curve.
    fn pq_code_for_nits(nits: f32) -> f32 {
        let l = (nits / 10_000.0).clamp(0.0, 1.0);
        if l <= 0.0 {
            return 0.0;
        }
        const M1: f32 = 0.159_301_76;
        const M2: f32 = 78.843_75;
        const C1: f32 = 0.835_937_5;
        const C2: f32 = 18.851_562;
        const C3: f32 = 18.687_5;
        let v = l.powf(M1);
        ((C1 + C2 * v) / (1.0 + C3 * v)).powf(M2)
    }

    /// A full HDR10 export, checked all the way down to the sample values.
    ///
    /// This is the assertion the rest of P1.7 was building towards, and the one
    /// that distinguishes a REAL HDR file from an SDR file wearing HDR tags. Four
    /// independent things have to hold, and each has its own failure mode:
    ///
    /// 1. **10-bit decode** — `decode_10bit_luma` refuses anything else. An 8-bit
    ///    encode with BT.2020/PQ tags dies here.
    /// 2. **Colour description in the container** — `trc == 16` (ST 2084) and
    ///    `primaries == 9` (BT.2020), read off the raw codecpar.
    /// 3. **Static metadata present** — MDCV + CLL, via
    ///    `avcodecpar_get_hdr10_metadata`. Tags alone leave a display guessing.
    /// 4. **The pixels changed** — the luma of each neutral patch matches the PQ
    ///    code for that patch's diffuse luminance, NOT its SDR code. sRGB white is
    ///    100 nits, whose PQ code is ~0.515, so a correct HDR encode puts white at
    ///    roughly half scale. A tone-mapped or passed-through SDR frame would put
    ///    it near 1.0 — a ~370-code gap at 10-bit, far outside the tolerance.
    ///
    /// Point 4 is what none of the other tests can see: 1-3 all pass for a file
    /// whose renderer never applied the PQ transform.
    ///
    /// H.265 is the codec because `VideoCodec::supports_hdr` allows only H265,
    /// ProRes and VP9, and H.265 is the one of those with a CRF-controlled encoder
    /// and a fast 10-bit decode.
    #[test]
    fn hdr10_export_carries_10bit_pq_pixels() {
        init_logging();
        let _guard = export_lock();
        if !encoder_or_skip(VideoCodec::H265, "hdr10_export_carries_10bit_pq_pixels") {
            return;
        }
        let png = scratch("hdr").with_extension("png");
        let mp4 = scratch("hdr").with_extension("mp4");
        write_test_pattern(&png);

        let duration_pts = 10 * (TB.den / FPS.num);
        let harness = build_harness(&png, duration_pts);

        let mut job = make_job(mp4.clone(), duration_pts);
        job.video_codec = VideoCodec::H265;
        job.set_hdr10(crate::export::job::Hdr10Metadata::bt2020_1000_nits())
            .expect("H.265 must accept an HDR10 configuration");
        assert!(
            job.is_hdr(),
            "set_hdr10 did not put the job on the HDR path"
        );
        assert_eq!(
            job.encode_bit_depth(),
            10,
            "an HDR job must encode at least 10-bit"
        );
        job.validate().expect("the HDR job must validate");

        // force_cpu = true: `VideoEncoderBackend::select` already refuses the
        // zero-copy NVENC path for an HDR job (it cannot be configured for
        // Main10), so this only skips creating a CUDA context that would go
        // unused.  `VideoEncoder::open` still resolves hevc_nvenc first if it is
        // present, so the encode itself may well run on the GPU.
        let (phase, _) = run_export(
            &harness,
            job.clone(),
            true,
            std::time::Duration::from_secs(180),
        );
        assert_eq!(
            phase,
            ExportPhase::Done,
            "HDR export did not finish cleanly: {phase:?}"
        );
        assert!(
            mp4.exists(),
            "HDR export reported Done but produced no file"
        );

        // ── 2. Colour description ────────────────────────────────────────────
        assert_container_color(&mp4, &job.output_color, "hdr export");
        {
            use crate::io::ffi::avcodec::{
                avcodecpar_get_color_primaries, avcodecpar_get_color_trc,
            };
            let demuxer =
                crate::io::demuxer::Demuxer::open(&mp4).expect("failed to reopen the HDR export");
            let stream = demuxer.video_stream.clone().expect("no video stream");
            let (trc, primaries) = unsafe {
                (
                    avcodecpar_get_color_trc(stream.codecpar),
                    avcodecpar_get_color_primaries(stream.codecpar),
                )
            };
            assert_eq!(
                trc, 16,
                "container transfer characteristic is {trc}, expected 16 \
                 (SMPTE ST 2084 / PQ)"
            );
            assert_eq!(
                primaries, 9,
                "container colour primaries are {primaries}, expected 9 (BT.2020)"
            );

            // ── 3. Static metadata ───────────────────────────────────────────
            let mut out = [0i64; 8];
            let mask = unsafe {
                crate::export::ffi::muxer_ffi::avcodecpar_get_hdr10_metadata(
                    stream.codecpar,
                    out.as_mut_ptr(),
                )
            };
            assert_ne!(
                mask & 1,
                0,
                "the container carries no mastering-display metadata (mdcv box) — \
                 an HDR10 file without it is an unmastered grade"
            );
            assert_ne!(
                mask & 2,
                0,
                "the container carries no content-light-level metadata (clli box)"
            );
            assert_eq!(out[0], 1, "mastering display has no primaries");
            assert_eq!(out[1], 1, "mastering display has no luminance");
            let expected = crate::export::job::Hdr10Metadata::bt2020_1000_nits();
            // max_luminance is stored as a rational; compare in nits so a
            // different-but-equivalent denominator does not fail the test.
            let max_nits = out[4] as f64 / out[5].max(1) as f64;
            assert!(
                (max_nits - expected.peak_nits() as f64).abs() < 1.0,
                "mastering display peak is {max_nits} cd/m², expected {}",
                expected.peak_nits()
            );
            assert_eq!(
                out[6] as u32, expected.max_cll,
                "MaxCLL in the container does not match the job"
            );
            assert_eq!(
                out[7] as u32, expected.max_fall,
                "MaxFALL in the container does not match the job"
            );
        }

        // ── 1. + 4. Depth and pixels ─────────────────────────────────────────
        let frames = decode_10bit_luma(&mp4, job.total_frames());
        let plane = &frames[0];

        // 10-bit limited range: code = 64 + value * (940 - 64).
        let to_code = |y: u16| (y as f32 - 64.0) / 876.0;
        // ±0.035 of full scale (~31 codes at 10-bit) absorbs CRF 18 on a flat
        // patch plus the RGBA64 round trip.  The SDR-vs-PQ gap this has to
        // separate is ~0.48 of full scale, an order of magnitude larger.
        const PQ_TOL: f32 = 0.035;

        // Neutral patches only: the 709->2020 gamut rotation leaves saturated
        // colours with a luma that depends on the matrix as well as the curve,
        // which would test two things at once.  Indices are into `PATCHES`.
        for &(idx, name, srgb) in &[
            (0usize, "black", 0.0f32),
            (1usize, "white", 1.0f32),
            (5usize, "50% gray", 128.0 / 255.0),
        ] {
            let y = idx as u32 * PATCH_H + PATCH_H / 2;
            let sample = plane[(y * W + W / 2) as usize];
            let got = to_code(sample);

            // sRGB EOTF -> linear, where 1.0 = 100 nits diffuse white, then PQ.
            let linear = if srgb <= 0.04045 {
                srgb / 12.92
            } else {
                ((srgb + 0.055) / 1.055).powf(2.4)
            };
            let want = pq_code_for_nits(linear * 100.0);

            assert!(
                (got - want).abs() <= PQ_TOL,
                "patch '{name}': decoded 10-bit luma {sample} = code {got:.4}, \
                 expected PQ code {want:.4} for {:.1} nits (tolerance {PQ_TOL}). \
                 An SDR-encoded frame would read {srgb:.4} here — if `got` is close \
                 to that instead, the renderer never applied the PQ transform and \
                 the file is tagged HDR over SDR pixels.",
                linear * 100.0
            );
        }

        // White is the discriminating sample, so state it separately: PQ puts
        // 100-nit diffuse white at roughly half scale, and nothing that skipped
        // the transform can land there.
        let white = to_code(plane[((PATCH_H + PATCH_H / 2) * W + W / 2) as usize]);
        assert!(
            white < 0.75,
            "white decoded to code {white:.4}; a PQ-encoded 100-nit white sits near \
             {:.4}, so a value this high means the frame is display-referred SDR \
             wearing HDR tags",
            pq_code_for_nits(100.0)
        );

        let _ = std::fs::remove_file(&png);
        if std::env::var("NEXIR_KEEP_EXPORT").is_ok() {
            eprintln!("[export_validation] kept HDR export at {}", mp4.display());
        } else {
            let _ = std::fs::remove_file(&mp4);
        }
    }

    // ── Text clips in export (v0.1.4) ─────────────────────────────────────────
    //
    // THE BUG THESE PIN. `ExportRenderer::ensure_graph` branched on still images
    // and interop clips but never on `ClipKind::Text`, so a text clip fell through
    // to the YUV video path: `YuvUploadNode` copied whatever the slot pool happened
    // to hold for slot 0 (zero-filled for a clip that is never decoded) and
    // `YuvToRgbNode` converted those zeros. Zeroed YUV decodes to green, which is
    // exactly the reported symptom — a solid (0,82,0) rectangle in the exported
    // file where the preview showed glyphs, because the preview graph
    // (`ui/src/app.rs`) DOES branch on `ClipKind::Text` and uploads a raster.
    //
    // WHAT "MATCHES THE PREVIEW" MEANS HERE. The preview's text pixels come from
    // `render::text_renderer::rasterize_text` → `TextCache` → `TextUploadNode`, and
    // that raster is CPU-computed, deterministic and independent of the GPU, so it
    // is the ground truth these tests compare the decoded export against: every
    // glyph, stroke and background-box pixel the raster says is present must be
    // present in the exported frame, at the position the clip's transform (and its
    // position keyframes) put it.
    //
    // The colours are chosen so the classes cannot be confused after a lossy
    // round trip: white glyphs, a magenta stroke and a black box over a mid-grey
    // video. Adjacent classes differ by 255 in at least one channel, so the
    // tolerances below still separate them.

    /// Text-case canvas: 640x360 keeps every encode quick. The 72 px glyph is
    /// deliberately bigger than the UI's 48 px default: at 48 px the white cores
    /// of the strokes are ~2 px wide (measured: 0 pixels survive a 5x5 all-white
    /// test, 36 survive a 3x3 one), so 4:2:0 chroma subsampling blends them into
    /// the stroke and the measurement says more about the codec than about the
    /// renderer. At 72 px every class has a real interior to sample.
    const TEXT_W: u32 = 640;
    const TEXT_H: u32 = 360;
    const TEXT_CONTENT: &str = "Nexir";
    const TEXT_FONT_SIZE: f32 = 72.0;
    const TEXT_COLOR: [f32; 4] = [1.0, 1.0, 1.0, 1.0];
    const TEXT_STROKE_COLOR: [f32; 4] = [1.0, 0.0, 1.0, 1.0];
    const TEXT_STROKE_WIDTH: f32 = 6.0;
    const TEXT_BG_COLOR: [f32; 4] = [0.0, 0.0, 0.0, 1.0];
    const TEXT_BG_PADDING: f32 = 10.0;
    /// Flat grey the background video is encoded from, so the composite has to put
    /// the glyphs there rather than the frame showing through.
    const TEXT_GRAY: u8 = 128;
    /// Per-channel tolerance for glyph and stroke pixels, in 8-bit levels.
    ///
    /// The three classes are white, magenta and black, and the background is mid
    /// grey: adjacent classes differ by 255 in at least one channel, so this
    /// tolerance cannot let one class pass as another. It is looser than the
    /// 16 levels the flat-patch tests use because a 6 px stroke and a thin glyph
    /// core are chroma-transition pixels as well as luma ones.
    const TEXT_TOLERANCE: i32 = 48;
    /// Per-channel tolerance on the flat box interior, which has no edges in it
    /// and so should come back much closer to the raster.
    const TEXT_BOX_TOLERANCE: i32 = 32;
    /// Per-channel tolerance on the bare video outside the text box.
    const TEXT_BG_TOLERANCE: i32 = 24;
    /// Half-width of the alignment search, in pixels. See
    /// [`assert_text_frame_matches_preview`]: the composite rasterises a quad
    /// whose edge can land on a half-pixel, so the box's top-left is a rounding
    /// decision rather than an exact integer.
    const TEXT_ALIGN_SEARCH: i32 = 3;
    /// Fraction of each class that has to land inside its tolerance.
    const TEXT_MATCH_RATIO: f32 = 0.85;
    /// Canvas-space X of the position keyframes: the text box is animated across
    /// the frame so a stale transform or a graph that never re-ran the text branch
    /// cannot pass on the first frame alone.
    const TEXT_KEY_START_X: f32 = -180.0;
    const TEXT_KEY_END_X: f32 = 180.0;

    /// The text clip under test: every `ClipKind::Text` property set to something
    /// other than its default.
    fn text_clip_kind() -> ClipKind {
        ClipKind::Text {
            text: TEXT_CONTENT.to_string(),
            font_size: TEXT_FONT_SIZE,
            color: TEXT_COLOR,
            stroke_color: Some(TEXT_STROKE_COLOR),
            stroke_width: TEXT_STROKE_WIDTH,
            background_color: Some(TEXT_BG_COLOR),
            bg_padding: TEXT_BG_PADDING,
        }
    }

    /// Encode a flat-grey clip with this crate's own export path.
    ///
    /// The text tests need a REAL video source (the report is text over a video,
    /// and the video clip is what puts a second, YUV-uploaded clip in the same
    /// frame as the text). Generating it through `ExportEngine` keeps the fixture
    /// free of a checked-in blob and of a dependency on the `ffmpeg` CLI: the
    /// shared libraries the crate already links are enough.
    fn write_background_video(path: &Path, width: u32, height: u32, frames: usize) {
        let png = path.with_extension("bg.png");
        let mut img = image::RgbaImage::new(width, height);
        for px in img.pixels_mut() {
            *px = image::Rgba([TEXT_GRAY, TEXT_GRAY, TEXT_GRAY, 255]);
        }
        img.save(&png).expect("failed to write the background PNG");

        let duration_pts = frames as i64 * (TB.den / FPS.num);
        let harness = build_harness_sized(&png, duration_pts, width, height);
        let job = make_job_sized(path.to_path_buf(), duration_pts, width, height);
        let (phase, _) = run_export(&harness, job, true, std::time::Duration::from_secs(180));
        assert_eq!(
            phase,
            ExportPhase::Done,
            "the background video fixture export failed: {phase:?}"
        );
        assert!(
            path.exists(),
            "the background video fixture reported Done but wrote no file"
        );
        let _ = std::fs::remove_file(&png);
    }

    /// One frame of the raster the preview uploads for the text clip.
    ///
    /// `class` is `0` (do not sample: transparent, anti-aliased, or on a class
    /// boundary) or the class id below. Boundary pixels are excluded on purpose:
    /// 4:2:0 subsampling moves a colour edge by a chroma sample, and this test is
    /// about whether the glyphs landed where the preview puts them, not about
    /// codec ringing on an edge. The interior margin is one pixel, not more: the
    /// glyph cores at 72 px are 4-6 px wide, so a 5x5 all-same-class test leaves
    /// only 17 white pixels to judge (measured), while a 3x3 test leaves 446.
    struct TextRaster {
        width: u32,
        height: u32,
        class: Vec<u8>,
    }

    const CLASS_GLYPH: u8 = 1;
    const CLASS_STROKE: u8 = 2;
    const CLASS_BOX: u8 = 3;

    impl TextRaster {
        fn rgb_of(class: u8) -> [u8; 3] {
            match class {
                CLASS_GLYPH => [255, 255, 255],
                CLASS_STROKE => [255, 0, 255],
                _ => [0, 0, 0],
            }
        }
    }

    /// Rasterize the test text exactly the way the preview does.
    fn preview_text_raster() -> TextRaster {
        let (width, height, rgba) = crate::render::text_renderer::rasterize_text(
            TEXT_CONTENT,
            TEXT_FONT_SIZE,
            TEXT_COLOR,
            Some(TEXT_STROKE_COLOR),
            TEXT_STROKE_WIDTH,
            Some(TEXT_BG_COLOR),
            TEXT_BG_PADDING,
        );
        assert!(
            width > 40 && height > 30,
            "test bug: the preview raster is {width}x{height}, too small to sample"
        );

        let class_at = |x: i32, y: i32| -> u8 {
            let i = ((y * width as i32 + x) as usize) * 4;
            if rgba[i + 3] < 250 {
                return 0;
            }
            let rgb = [rgba[i], rgba[i + 1], rgba[i + 2]];
            let near = |want: [u8; 3]| {
                rgb.iter()
                    .zip(want.iter())
                    .all(|(got, w)| (*got as i32 - *w as i32).abs() <= 6)
            };
            if near([255, 255, 255]) {
                CLASS_GLYPH
            } else if near([255, 0, 255]) {
                CLASS_STROKE
            } else if near([0, 0, 0]) {
                CLASS_BOX
            } else {
                0
            }
        };

        let mut class = vec![0u8; (width * height) as usize];
        for y in 1..height as i32 - 1 {
            for x in 1..width as i32 - 1 {
                let c = class_at(x, y);
                if c == 0 {
                    continue;
                }
                let interior = (-1..=1).all(|dy| (-1..=1).all(|dx| class_at(x + dx, y + dy) == c));
                if interior {
                    class[(y * width as i32 + x) as usize] = c;
                }
            }
        }

        TextRaster {
            width,
            height,
            class,
        }
    }

    /// Canvas-space top-left of the text box for a clip at `position`, given the
    /// identity scale/rotation and centre anchor the text harness inserts.
    fn text_box_origin(raster: &TextRaster, position: (f32, f32)) -> (i32, i32) {
        (
            (TEXT_W as f32 * 0.5 + position.0 - raster.width as f32 * 0.5).round() as i32,
            (TEXT_H as f32 * 0.5 + position.1 - raster.height as f32 * 0.5).round() as i32,
        )
    }

    /// Class-by-class agreement between one placement of the raster and the frame.
    ///
    /// Returns `(sampled, matched, worst)` indexed by class id.
    fn class_stats(
        frame: &DecodedFrame,
        raster: &TextRaster,
        ox: i32,
        oy: i32,
    ) -> ([usize; 4], [usize; 4], [i32; 4]) {
        let tolerance_of = |class: usize| {
            if class == CLASS_BOX as usize {
                TEXT_BOX_TOLERANCE
            } else {
                TEXT_TOLERANCE
            }
        };

        let mut sampled = [0usize; 4];
        let mut matched = [0usize; 4];
        let mut worst = [0i32; 4];
        for y in 0..raster.height {
            for x in 0..raster.width {
                let class = raster.class[(y * raster.width + x) as usize] as usize;
                if class == 0 {
                    continue;
                }
                let cx = ox + x as i32;
                let cy = oy + y as i32;
                if cx < 0 || cy < 0 || cx >= frame.width as i32 || cy >= frame.height as i32 {
                    continue;
                }
                let got = frame.rgb_at(cx as u32, cy as u32);
                let want = TextRaster::rgb_of(class as u8);
                let delta = (0..3)
                    .map(|c| (got[c] as i32 - want[c] as i32).abs())
                    .max()
                    .unwrap_or(0);
                sampled[class] += 1;
                worst[class] = worst[class].max(delta);
                if delta <= tolerance_of(class) {
                    matched[class] += 1;
                }
            }
        }
        (sampled, matched, worst)
    }

    /// Assert one decoded frame carries the preview's text pixels at `position`.
    ///
    /// The expected top-left comes from the clip's transform, so this is a real
    /// position check: the text has to be where the transform (and, in the
    /// animated case, the keyframe interpolation) puts it. It is allowed a
    /// [`TEXT_ALIGN_SEARCH`]-pixel offset because the composite places the clip
    /// with a float matrix — a 63-px-tall box on a 360-px canvas centres its top
    /// edge at y = 148.5, and whether the first covered row is 148 or 149 is a
    /// rasterisation detail, not something this test should pin. The window is
    /// ±3 px out of a canvas the text travels 360 px across, so it cannot hide a
    /// transform or keyframe that is simply wrong.
    fn assert_text_frame_matches_preview(
        frame: &DecodedFrame,
        raster: &TextRaster,
        position: (f32, f32),
        label: &str,
    ) {
        let (bx, by) = text_box_origin(raster, position);

        // Best placement inside the alignment window, scored by total matches.
        // Scoring rather than short-circuiting means the numbers reported below
        // describe the closest placement, so a failure says "the pixels are
        // wrong" rather than "the arithmetic here is off by one".
        let mut best = (bx, by);
        let mut best_score = 0usize;
        for dy in -TEXT_ALIGN_SEARCH..=TEXT_ALIGN_SEARCH {
            for dx in -TEXT_ALIGN_SEARCH..=TEXT_ALIGN_SEARCH {
                let (_, matched, _) = class_stats(frame, raster, bx + dx, by + dy);
                let score: usize = matched.iter().sum();
                if score > best_score {
                    best_score = score;
                    best = (bx + dx, by + dy);
                }
            }
        }
        let (ox, oy) = best;
        let (sampled, matched, worst) = class_stats(frame, raster, ox, oy);

        let mut zero_fill_green = 0usize;
        for y in 0..raster.height {
            for x in 0..raster.width {
                if raster.class[(y * raster.width + x) as usize] == 0 {
                    continue;
                }
                let cx = ox + x as i32;
                let cy = oy + y as i32;
                if cx < 0 || cy < 0 || cx >= frame.width as i32 || cy >= frame.height as i32 {
                    continue;
                }
                let got = frame.rgb_at(cx as u32, cy as u32);
                // The reported failure verbatim: YUV zeros converted to RGB.
                if got
                    .iter()
                    .zip([0u8, 82, 0].iter())
                    .all(|(g, w)| (*g as i32 - *w as i32).abs() <= 20)
                {
                    zero_fill_green += 1;
                }
            }
        }

        eprintln!(
            "[export_validation] {label}: box at ({ox},{oy}) expected ({bx},{by}); \
             glyph {}/{}, stroke {}/{}, box {}/{} matched; worst channel deltas \
             glyph {}, stroke {}, box {}; zero-fill green pixels {zero_fill_green}",
            matched[CLASS_GLYPH as usize],
            sampled[CLASS_GLYPH as usize],
            matched[CLASS_STROKE as usize],
            sampled[CLASS_STROKE as usize],
            matched[CLASS_BOX as usize],
            sampled[CLASS_BOX as usize],
            worst[CLASS_GLYPH as usize],
            worst[CLASS_STROKE as usize],
            worst[CLASS_BOX as usize],
        );

        // Each class has to be present in a meaningful quantity before a match
        // rate means anything: an empty box matches nothing.
        let minimums = [0usize, 200, 800, 4000];
        for class in CLASS_GLYPH as usize..=CLASS_BOX as usize {
            let name = ["", "glyph", "stroke", "box"][class];
            assert!(
                sampled[class] >= minimums[class],
                "{label}: only {}/{} sampled pixels are class '{name}' at the position \
                 the preview puts them ({ox},{oy}) — the raster the preview uploads is \
                 {}x{}, so the text clip is not reaching the composite the way the \
                 preview draws it",
                sampled[class],
                minimums[class],
                raster.width,
                raster.height,
            );
            let ratio = matched[class] as f32 / sampled[class] as f32;
            assert!(
                ratio >= TEXT_MATCH_RATIO,
                "{label}: only {:.1}% of class '{name}' pixels match the preview raster \
                 ({}/{} within the tolerance, worst channel delta {}) — the exported \
                 frame does not carry the text the preview drew",
                ratio * 100.0,
                matched[class],
                sampled[class],
                worst[class],
            );
        }

        assert_eq!(
            zero_fill_green, 0,
            "{label}: {zero_fill_green} text-box pixels decode to the green that \
             zero-filled YUV converts to — the text clip is being uploaded through \
             the YUV path instead of the text raster"
        );

        // Outside the box the video must still be there. Without this a renderer
        // that painted the whole frame with the box colour would pass the checks
        // above, and it is the assertion that says the text clip and the video
        // clip coexist in one composite.
        let outside = [
            (10u32, 10u32),
            (TEXT_W - 11, 10),
            (10, TEXT_H - 11),
            (TEXT_W - 11, TEXT_H - 11),
        ];
        for (x, y) in outside {
            let got = frame.rgb_at(x, y);
            let delta = (got[0] as i32 - TEXT_GRAY as i32)
                .abs()
                .max((got[1] as i32 - TEXT_GRAY as i32).abs())
                .max((got[2] as i32 - TEXT_GRAY as i32).abs());
            assert!(
                delta <= TEXT_BG_TOLERANCE,
                "{label}: the background video at ({x},{y}) decoded to {got:?}, \
                 expected {TEXT_GRAY} ± {TEXT_BG_TOLERANCE} — the text clip is \
                 covering (or replacing) the picture behind it",
            );
        }
    }

    /// A timeline with a real video clip on V1 and a text clip on V2.
    fn build_text_harness(
        video_path: &Path,
        frames: usize,
        kind: ClipKind,
        position_keyframes: Option<(f32, f32)>,
    ) -> Harness {
        let duration_pts = frames as i64 * (TB.den / FPS.num);

        let sources = Arc::new(std::sync::RwLock::new(SourceRegistry::new()));
        // Registered the way the UI registers an imported file: probed from the
        // container, not asserted from the job that produced it.
        let video_source_id = {
            let demuxer = crate::io::demuxer::Demuxer::open(video_path)
                .expect("failed to open the generated background video");
            let stream = demuxer
                .video_stream
                .as_ref()
                .expect("the generated background video has no video stream");
            let info = VideoStreamInfo {
                width: stream.width.unwrap_or(TEXT_W),
                height: stream.height.unwrap_or(TEXT_H),
                frame_rate: stream.frame_rate.unwrap_or(FPS),
                pixel_fmt: PixelFormat::Yuv420p,
                color_info: stream.color_info,
                duration_pts: TB.from_pts(stream.duration, stream.time_base),
                is_vfr: stream.is_vfr,
                time_base: stream.time_base,
                rotation: VideoRotation::None,
            };
            sources
                .write()
                .unwrap()
                .register(video_path.to_path_buf(), Some(info), None)
        };
        // The media pool's "Basic Text" entry uses this pseudo-path, and the text
        // clip's source carries no video info at all.
        let text_source_id =
            sources
                .write()
                .unwrap()
                .register(PathBuf::from("nexir://internal/text"), None, None);

        let mut track_list = TrackList::new();
        let v1 = track_list
            .push(Track::new_video(crate::timeline::ids::TrackId(0), "V1"))
            .expect("failed to add V1");
        let v2 = track_list
            .push(Track::new_video(crate::timeline::ids::TrackId(1), "V2"))
            .expect("failed to add V2");
        let tracks = Arc::new(std::sync::RwLock::new(track_list));

        let mut store = TimelineStore::new();
        insert_clip(
            &mut store,
            ClipInsertParams {
                track_id: v1,
                source_id: video_source_id,
                kind: ClipKind::Video,
                pts_in: 0,
                pts_out: duration_pts,
                layer_order: 0,
                ..Default::default()
            },
        )
        .expect("failed to insert the background video clip");
        let text_clip_id = insert_clip(
            &mut store,
            ClipInsertParams {
                track_id: v2,
                source_id: text_source_id,
                kind,
                pts_in: 0,
                pts_out: duration_pts,
                layer_order: 1,
                ..Default::default()
            },
        )
        .expect("failed to insert the text clip");

        if let Some((start_x, end_x)) = position_keyframes {
            let last_pts = (frames as i64 - 1) * (TB.den / FPS.num);
            let keys = store.keyframes_mut();
            keys.set_keyframe(
                text_clip_id,
                crate::timeline::keyframe::AnimParam::PositionX,
                0,
                start_x,
                crate::timeline::keyframe::InterpMode::Linear,
            );
            keys.set_keyframe(
                text_clip_id,
                crate::timeline::keyframe::AnimParam::PositionX,
                last_pts,
                end_x,
                crate::timeline::keyframe::InterpMode::Linear,
            );
        }

        build_harness_from_parts(
            TEXT_W,
            TEXT_H,
            sources,
            tracks,
            Arc::new(std::sync::RwLock::new(store)),
        )
    }

    /// X position the PositionX keyframes put the text clip at on frame `f`.
    fn text_position_at_frame(f: usize, frames: usize) -> (f32, f32) {
        let last = frames as i64 - 1;
        let t = if last <= 0 {
            0.0
        } else {
            (f as i64) as f32 / last as f32
        };
        (
            TEXT_KEY_START_X + (TEXT_KEY_END_X - TEXT_KEY_START_X) * t,
            0.0,
        )
    }

    /// One text-over-video export, decoded and compared against the preview raster.
    ///
    /// `force_cpu` selects the libavcodec (`FfmpegEncoder`) path; `false` asks for
    /// the zero-copy `CudaNvenc` path and asserts that it is the one the engine
    /// actually picked, for the same reason `run_nvenc_case` does: the engine falls
    /// back silently, and a GPU test that ran on the CPU proves nothing.
    ///
    /// Returns `false` when the NVENC case was skipped because this host has no
    /// CUDA interop.
    fn run_text_export_case(label: &str, codec: VideoCodec, force_cpu: bool) -> bool {
        // Before the background fixture, which is itself an H.264 encode: with no encoder
        // that opens, the case has to be retired before anything is written.
        if !encoder_or_skip(codec, label) {
            return false;
        }
        let frames = 8usize;
        let duration_pts = frames as i64 * (TB.den / FPS.num);

        let bg = scratch(label).with_extension("bg.mp4");
        write_background_video(&bg, TEXT_W, TEXT_H, frames);
        let harness = build_text_harness(
            &bg,
            frames,
            text_clip_kind(),
            Some((TEXT_KEY_START_X, TEXT_KEY_END_X)),
        );

        if !force_cpu && !nvenc_available_or_skip(&harness.device, label) {
            let _ = std::fs::remove_file(&bg);
            return false;
        }

        let out = scratch(label).with_extension("mp4");
        let mut job = make_job_sized(out.clone(), duration_pts, TEXT_W, TEXT_H);
        job.video_codec = codec;

        let (phase, was_nvenc) = run_export(
            &harness,
            job.clone(),
            force_cpu,
            std::time::Duration::from_secs(300),
        );
        if force_cpu {
            assert!(
                !was_nvenc,
                "{label}: force_cpu was set but the backend probe reported zero-copy NVENC"
            );
        } else {
            assert!(
                was_nvenc,
                "{label}: CUDA interop is available but the engine picked the FFmpeg \
                 backend, so the zero-copy path was not exercised for this codec"
            );
        }
        assert_eq!(
            phase,
            ExportPhase::Done,
            "{label}: export failed: {phase:?}"
        );

        let expected_frames = job.total_frames();
        let (decoded, _) = decode_file(&out, expected_frames + 4);
        assert_eq!(
            decoded.len(),
            expected_frames,
            "{label}: decoded {} frame(s), expected {expected_frames}",
            decoded.len()
        );

        let raster = preview_text_raster();
        for f in [0usize, frames / 2, frames - 1] {
            assert_text_frame_matches_preview(
                &decoded[f],
                &raster,
                text_position_at_frame(f, frames),
                &format!("{label} frame {f}"),
            );
        }

        let _ = std::fs::remove_file(&bg);
        if std::env::var("NEXIR_KEEP_EXPORT").is_ok() {
            eprintln!(
                "[export_validation] kept {label} export at {}",
                out.display()
            );
        } else {
            let _ = std::fs::remove_file(&out);
        }
        true
    }

    /// The headline regression: a text clip over a video, H.264, FFmpeg encoder.
    #[test]
    fn text_over_video_export_renders_glyphs_h264_ffmpeg_encoder() {
        init_logging();
        let _guard = export_lock();
        // Asked here rather than left to the helper, because the assertion below requires
        // the case to have run: a skip returning `false` would fail the test instead of
        // reporting a skip.
        if !encoder_or_skip(
            VideoCodec::H264,
            "text_over_video_export_renders_glyphs_h264_ffmpeg_encoder",
        ) {
            return;
        }
        assert!(run_text_export_case(
            "text_h264_ffmpeg",
            VideoCodec::H264,
            true
        ));
    }

    /// Same edit on HEVC: the text branch runs before the encoder is chosen, but
    /// the codec round trip is different enough (its own deblocking, its own
    /// chroma siting) that the pixels have to be re-checked rather than assumed.
    #[test]
    fn text_over_video_export_renders_glyphs_hevc_ffmpeg_encoder() {
        init_logging();
        let _guard = export_lock();
        // See the H.264 case: the assertion requires the case to have run, so the skip is
        // decided before it.
        if !encoder_or_skip(
            VideoCodec::H265,
            "text_over_video_export_renders_glyphs_hevc_ffmpeg_encoder",
        ) {
            return;
        }
        assert!(run_text_export_case(
            "text_hevc_ffmpeg",
            VideoCodec::H265,
            true
        ));
    }

    /// The zero-copy path, which takes a different back half of the pipeline
    /// entirely (no CPU readback, `Nv12EncodeNode` straight into NVENC's buffer),
    /// on both codecs. Skips with a printed reason when CUDA interop is absent;
    /// `NEXIR_REQUIRE_NVENC=1` turns that skip into a failure.
    #[test]
    fn text_over_video_export_renders_glyphs_nvenc_zero_copy() {
        init_logging();
        let _guard = export_lock();

        let cases: [(&str, VideoCodec); 2] = [
            ("text_h264_nvenc", VideoCodec::H264),
            ("text_hevc_nvenc", VideoCodec::H265),
        ];
        let mut ran = 0usize;
        for (label, codec) in cases {
            eprintln!("[export_validation] === {label}: {codec:?} ===");
            if run_text_export_case(label, codec, false) {
                ran += 1;
            } else {
                break;
            }
        }
        eprintln!(
            "[export_validation] NVENC text matrix: {ran}/{} case(s) ran",
            cases.len()
        );
    }

    /// A worker left running from an earlier cancelled export refuses the next one at `start`,
    /// before a single frame is rendered: it still owns its encoder session and the abandoned
    /// `<stem>.incomplete<ext>` container (issue #25).
    ///
    /// The detached worker here is a fake one - a real encoder cannot be parked inside a driver
    /// call on demand - registered in the same process-wide registry the engine consults. The
    /// test holds `export_lock`, which every test that calls `ExportEngine::start` holds, so the
    /// few milliseconds a live detached lease is registered cannot refuse an unrelated export.
    #[test]
    fn a_detached_worker_refuses_a_new_export_until_it_exits() {
        use crate::export::detached::{DetachedRegistry, WorkerLease};
        use crate::export::engine::ExportError;

        init_logging();
        let _guard = export_lock();
        let png = scratch("detached_refusal").with_extension("png");
        let mp4 = scratch("detached_refusal").with_extension("mp4");
        write_test_pattern(&png);
        let duration_pts = 30 * (TB.den / FPS.num);
        let harness = build_harness(&png, duration_pts);

        let staging = mp4.with_file_name("detached_refusal.incomplete.mp4");
        let lease = WorkerLease::new("video encoder", &staging);
        let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
        let (finished_tx, finished_rx) = std::sync::mpsc::channel::<()>();
        let worker_lease = Arc::clone(&lease);
        std::thread::Builder::new()
            .name("detached-refusal-test".into())
            .spawn(move || {
                let lease = worker_lease;
                let _ = release_rx.recv();
                // Dropped before the signal, so the test cannot observe a refusal that is only
                // waiting for this thread to unwind.
                drop(lease);
                let _ = finished_tx.send(());
            })
            .expect("spawn the fake detached worker");
        // Dispatch registers the lease and drops its own clone, as it does on detach.
        DetachedRegistry::global().register(&lease);
        drop(lease);

        let capability = InteropCapability::probe(&harness.device);
        let job = make_job(mp4.clone(), duration_pts);
        // `start` is called with a live detached worker in the registry: it must refuse before
        // it opens an encoder or touches the output, so this cannot block on anything.
        let error = ExportEngine::new(
            Arc::clone(&harness.device),
            job,
            Arc::clone(&harness.scheduler),
            Arc::clone(&harness.timeline),
            Arc::clone(&harness.tracks),
            Arc::clone(&harness.sources),
            capability,
            None,
            true,
        )
        .start(Arc::clone(&harness.shaders), Arc::clone(&harness.compute))
        .err()
        .expect("a live detached worker must refuse a new export");

        assert!(
            matches!(error, ExportError::WorkerDetached(_)),
            "the refusal must be its own error, got {error:?}"
        );
        let text = error.to_string();
        assert!(
            text.contains("video encoder") && text.contains("detached_refusal.incomplete.mp4"),
            "the refusal must name the stuck worker and the file it may hold: {text}"
        );
        assert!(
            text.to_lowercase().contains("restart nexir"),
            "the refusal must tell the user how to get out of it: {text}"
        );

        // Once the detached worker returns, the refusal has to clear on its own. Bounded by a
        // timeout rather than a `join`, so a lease that outlived its worker fails forward.
        //
        // The worker drops its own lease clone before signalling: the production worker sends
        // its completion and only then unwinds, so a detached worker's lease can outlive that
        // signal by an instant, and asserting after the signal would race the unwinding thread.
        release_tx.send(()).expect("release the fake worker");
        finished_rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("the fake detached worker must exit once it is released");
        assert!(
            DetachedRegistry::global().reason().is_none(),
            "the refusal must end when the detached worker exits"
        );

        let _ = std::fs::remove_file(&png);
    }
}
