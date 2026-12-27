// src/tests/hw_decode_negotiation.rs
//
// Regression tests for the LGPL-switch playback failure: imported video showed a
// grey frame and stuttered while audio was fine.
//
// Root cause: `probe_hardware_device()` created a CUDA device on any NVIDIA host
// and `Decoder::open` attached it without asking whether the codec could use it.
// The LGPL FFmpeg build has no cuvid (GPL), so the native H.264 decoder has no
// CUDA hw_config: it decoded in software, `hw_type` still said `Cuda`, and
// `emit_frame` then called `av_hwframe_transfer_data` on a system-memory frame —
// EINVAL on every frame, which `IoLayer::decode_blocking` swallowed with `.ok()`.
// No frame reached the cache (grey preview) and `thread_count = 0` was never set
// (single-threaded software decode, stutter).
//
// A second defect sat directly behind the first: `HwDeviceType::ffi_value()`
// hardcoded `D3D11Va = 11`, which in FFmpeg is `VULKAN`, and `D3D12Va = 13`,
// which is `AMF`.  It never mattered while CUDA was always first and always
// "succeeded"; the moment the codec filter skipped CUDA, "d3d11va" created a
// Vulkan device and FFmpeg failed with "expected d3d11va, got vulkan".
#[cfg(test)]
mod hw_decode_negotiation {
    use crate::export::job::VideoCodec;
    use crate::io::decoder::Decoder;
    use crate::io::demuxer::Demuxer;
    use crate::io::ffi::avcodec::{
        avcodec_ctx_get_thread_count, avcodec_find_decoder, avcodec_supports_hw_device,
    };
    use crate::io::ffi::hw_accel::{
        av_buffer_unref, av_hwdevice_get_type_name, probe_hardware_device, HwDeviceType,
    };
    use std::ffi::CStr;
    use std::path::Path;
    use std::process::Command;

    /// Whatever `probe_hardware_device` offers must be a `HW_DEVICE_CTX` device the
    /// codec actually advertises.  On the shipped LGPL build this failed for H.264
    /// before the fix: a CUDA device was returned although the decoder has no CUDA
    /// hw_config.  Runs without ffmpeg and without a GPU: a host with no device
    /// returns `None`, which trivially satisfies the invariant.
    #[test]
    fn probed_device_is_always_one_the_codec_advertises() {
        for codec in [
            VideoCodec::H264,
            VideoCodec::H265,
            VideoCodec::ProRes,
            VideoCodec::Vp9,
        ] {
            let decoder = unsafe { avcodec_find_decoder(codec.ffmpeg_id()) };
            if decoder.is_null() {
                eprintln!(
                    "[hw_decode_negotiation] {} decoder not in this FFmpeg build — skipped",
                    codec.display_name()
                );
                continue;
            }
            // SAFETY: `decoder` comes from `avcodec_find_decoder` and the null case skipped
            // the iteration above, so it is a live `AVCodec`.
            let probed = unsafe { probe_hardware_device(decoder) };
            if let Some((hw, mut ctx)) = probed.expect("probe_hardware_device must not fail") {
                assert_ne!(
                    hw,
                    HwDeviceType::None,
                    "{}: probe returned Some(None)",
                    codec.display_name()
                );
                let supported = unsafe { avcodec_supports_hw_device(decoder, hw.ffi_value()) };
                assert_eq!(
                    supported,
                    1,
                    "{}: probe chose {hw:?}, but the codec does not advertise a \
                     HW_DEVICE_CTX config for it — attaching it makes FFmpeg decode \
                     in software while hw_type claims hardware",
                    codec.display_name()
                );
                unsafe { av_buffer_unref(&mut ctx) };
            }
        }
    }

    /// Each `HwDeviceType` must resolve to the FFmpeg device type with the same
    /// name.  Before the fix `D3D11Va` resolved to 11 — `VULKAN` — so the test
    /// catches both the historical wrong constants and any future enum drift.
    #[test]
    fn hw_device_type_values_round_trip_through_libavutil() {
        for (hw, expected_name) in [
            (HwDeviceType::Cuda, "cuda"),
            (HwDeviceType::D3D11Va, "d3d11va"),
            (HwDeviceType::D3D12Va, "d3d12va"),
            (HwDeviceType::VideoToolbox, "videotoolbox"),
            (HwDeviceType::Vaapi, "vaapi"),
        ] {
            let value = hw.ffi_value();
            if value == 0 {
                // Not compiled into this libavutil build (e.g. videotoolbox on
                // Windows).  Nothing to resolve; ffi_value must not hand a bogus
                // type to av_hwdevice_ctx_create.
                continue;
            }
            let ptr = unsafe { av_hwdevice_get_type_name(value) };
            assert!(
                !ptr.is_null(),
                "{hw:?} resolved to {value}, which libavutil does not name"
            );
            let actual_name = unsafe { CStr::from_ptr(ptr) }.to_str().unwrap();
            assert_eq!(
                actual_name, expected_name,
                "{hw:?} resolved to FFmpeg type {value}, which is '{actual_name}', \
                 not '{expected_name}'"
            );
        }
    }

    /// The user-facing regression: a decoder opened with `enable_hw = true` must
    /// deliver frames through the same `decode_into(.., None)` CPU path `IoLayer`
    /// uses, even when the codec has no usable hwaccel.  Before the fix every call
    /// returned `Err(HwTransfer("Invalid argument"))`, no frame reached the cache,
    /// and the preview stayed grey.  When no hardware is attached the software
    /// decoder must also be threaded, or playback stutters.
    #[test]
    fn decoder_without_a_usable_hwaccel_still_decodes_frames_with_threads() {
        let Some(ffmpeg) = crate::bench_media::ffmpeg_binary() else {
            if crate::bench_media::require() {
                panic!("NEXIR_REQUIRE_MEDIA is set but there is no ffmpeg binary");
            }
            eprintln!("[hw_decode_negotiation] SKIP: no ffmpeg binary to encode a fixture");
            return;
        };
        let dir = std::env::temp_dir().join(format!(
            "nexir_hw_decode_negotiation_{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).expect("create fixture dir");
        let out = dir.join("h264.mp4");

        // The pinned LGPL build has libopenh264 but not libx264; mpeg4 is a second
        // LGPL-native codec with the same no-hwaccel shape on this host.
        let encoded = ["libopenh264", "mpeg4"].into_iter().any(|encoder| {
            let _ = std::fs::remove_file(&out);
            let ok = Command::new(&ffmpeg)
                .args([
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-y",
                    "-f",
                    "lavfi",
                    "-i",
                    "testsrc2=size=160x120:rate=30:duration=1",
                    "-c:v",
                    encoder,
                    "-pix_fmt",
                    "yuv420p",
                ])
                .arg(&out)
                .output()
                .map(|o| o.status.success())
                .unwrap_or(false);
            ok && std::fs::metadata(&out)
                .map(|m| m.len() > 1024)
                .unwrap_or(false)
        });
        if !encoded {
            if crate::bench_media::require() {
                panic!("NEXIR_REQUIRE_MEDIA is set but ffmpeg could not encode the fixture");
            }
            eprintln!(
                "[hw_decode_negotiation] SKIP: this ffmpeg has neither libopenh264 nor mpeg4"
            );
            let _ = std::fs::remove_dir_all(&dir);
            return;
        }

        let result = decode_with_hw_enabled(&out);
        let _ = std::fs::remove_dir_all(&dir);
        let (frames, dst, hw, threads) = result;

        assert!(
            frames > 0,
            "Decoder::open(.., enable_hw = true) decoded 0 frames from an H.264/MPEG-4 \
             fixture — the hw path dropped every frame (grey preview)"
        );
        let w = 160usize;
        let h = 120usize;
        assert!(
            dst[..w * h].iter().any(|&b| b != 0),
            "decoded frames were written but the luma plane is all zero"
        );
        if hw == HwDeviceType::None {
            assert!(
                threads > 1,
                "no hardware decoder was attached, yet the software decoder runs on \
                 {threads} thread(s) — single-threaded software decode is the stutter"
            );
        }
    }

    /// Decode the whole fixture through the production CPU path and return
    /// `(frames, buffer, hw_type, thread_count)`.
    fn decode_with_hw_enabled(path: &Path) -> (usize, Vec<u8>, HwDeviceType, i32) {
        let mut demuxer = Demuxer::open(path).expect("Demuxer::open failed");
        let stream = demuxer
            .video_stream
            .clone()
            .expect("fixture has no video stream");
        let w = stream.width.unwrap_or(160) as usize;
        let h = stream.height.unwrap_or(120) as usize;
        let mut decoder =
            Decoder::open(&stream, stream.codecpar, true).expect("Decoder::open failed");
        let hw = decoder.hw_type();
        let mut dst = vec![0u8; w * h * 6 + 256];
        let mut frames = 0usize;

        loop {
            match demuxer
                .next_video_packet()
                .expect("next_video_packet failed")
            {
                Some(pkt) => match decoder.decode_into(&pkt, &mut dst, None) {
                    Ok(Some(_)) => frames += 1,
                    Ok(None) => {}
                    Err(e) => panic!("decode_into failed with hw_type={hw:?}: {e:?}"),
                },
                None => break,
            }
        }
        while frames < 30 {
            match decoder.drain_into(&mut dst) {
                Ok(Some(_)) => frames += 1,
                Ok(None) => break,
                Err(e) => panic!("drain_into failed with hw_type={hw:?}: {e:?}"),
            }
        }
        let threads = unsafe { avcodec_ctx_get_thread_count(decoder.ctx()) };
        (frames, dst, hw, threads)
    }
}
