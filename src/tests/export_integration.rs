// src/tests/export_integration.rs
//
// The arithmetic an [`ExportJob`] promises before a single frame is rendered: how
// many frames a range is, where each of them sits on the timeline, which jobs are
// impossible, and how the whole range is cut into segments.
//
// ## Why this file was dead, and why it is back rather than deleted
//
// It was never compiled. `src/tests/mod.rs` declares every other file in this
// directory and this one was missing, so none of these tests had run in CI or
// locally since the day they were written, and the file had rotted accordingly:
// `encoder_queue_backpressure` referred to a `qc` that did not exist, so the first
// thing wiring the module in produced was a compile error rather than a test
// result.
//
// What survived is the only test of the three things it covered. `export::job` and
// `export::partitioner` have no unit tests of their own, and a search of every
// other module here says the same:
//
// * `ExportJob::validate` — the only rejection test anywhere. The engine calls it
//   as its first act (`ExportEngine::start`), so an unrecognised job is a user-facing
//   error, and until now nothing but the HDR happy path
//   (`hdr10_export_carries_10bit_pq_pixels`) had ever called it in a test.
// * `SegmentPartitioner::partition` — segment *shape*.
//   `av_sync::export_timestamp_grid_is_uniform_at_every_frame_rate` also partitions,
//   and it is the better test of the timestamps a partition is cut on (every frame
//   rate, uniform step, complete span). What it cannot see is the shape itself: it
//   asserts the segments cover `total_frames` and join up, at four threads, which is
//   true whether the split is 75/75/75/75 or 1/1/…/298. The remainder, the
//   threads-exceed-frames clamp, the empty job and the `pts_out` end of the last
//   segment are asserted only here.
// * `ProgressUpdate::compute_eta` — the `None` cases.
//   `export::progress::tests::test_eta_computation` covers the `Some` branch only.
//
// One test was deleted instead of fixed: `encoder_queue_backpressure` filled a queue
// of eight slots with five frames and then asserted it had blocked for 50 ms. That
// has not been true since `QUEUE_DEPTH` became 8 — the pushes never block, so the
// assertion would have failed on its first run — and its surviving relatives cover
// the same property deterministically:
// `queue::tests::a_push_waiting_on_a_full_queue_lands_once_and_in_order_when_it_drains`
// and `queue::tests::cancel_releases_a_push_parked_on_a_full_queue`, both of which
// fill the queue to capacity instead of guessing at it, and neither of which sleeps.
//
// The ETA `Some` case went the same way, as a duplicate of the one in
// `export::progress`.
//
// ## No GPU, no FFmpeg, no files
//
// Every test here is pure arithmetic on a job description. That is what makes it
// worth having in a suite whose GPU and encoder tests have to skip on a runner with
// neither: these run everywhere.
#[cfg(test)]
mod export_integration {
    use crate::export::job::{ExportJob, Hdr10Metadata, JobError, VideoCodec, VideoQuality};
    use crate::export::partitioner::SegmentPartitioner;
    use crate::export::progress::ProgressUpdate;
    use crate::timeline::rational::Rational;
    use crate::timeline::source::ColorInfo;
    use std::path::PathBuf;
    use std::time::Duration;

    const TB: Rational = Rational {
        num: 1,
        den: 90_000,
    };
    const FPS: Rational = Rational { num: 30, den: 1 };
    /// One frame at 30 fps in the 90 kHz project timebase.
    const FRAME_TICKS: i64 = 3_000;
    /// Ten seconds.
    const TEN_SECONDS: i64 = 10 * 90_000;

    /// A job whose output path is legal on every host, because `validate` checks
    /// that its parent directory exists.
    ///
    /// This is not paranoia: `PathBuf::from("out.mp4").parent()` is `Some("")`, and
    /// `Path::new("").exists()` is false, so a bare filename makes every job an
    /// invalid one for a reason that has nothing to do with what is being tested. The
    /// `/tmp/test.mp4` this file used to use happens to resolve on Windows, but only
    /// because it means "the root of the current drive".
    fn out(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!("nexir-job-test-{name}.mp4"))
    }

    /// A 10-second 1920x1080 30 fps job, the shape the Export panel produces.
    fn job(name: &str) -> ExportJob {
        ExportJob::preset_web_h264(out(name), 0, TEN_SECONDS, 1920, 1080, FPS, TB)
    }

    #[test]
    fn total_frames_is_exact_and_rounds_up() {
        // The count is `duration * frame_rate.num / (project_tb.den * frame_rate.den)`
        // with `div_ceil`, so an exact ten seconds at 30 fps is 300 frames and one
        // tick more than that is 301 — a truncated 300.0000… would be a missing frame
        // at the end of the export, which is the failure mode the rounding prevents.
        assert_eq!(job("count").total_frames(), 300);

        let mut one_tick_more = job("count_ceil");
        one_tick_more.pts_out = TEN_SECONDS + 1;
        assert_eq!(one_tick_more.total_frames(), 301);

        // An NTSC rate, where `frame_rate.den` has to be in the denominator: 10 s at
        // 30000/1001 is 299.7 frames, so 300.
        let ntsc = ExportJob::preset_web_h264(
            out("count_ntsc"),
            0,
            TEN_SECONDS,
            1920,
            1080,
            Rational {
                num: 30_000,
                den: 1_001,
            },
            TB,
        );
        assert_eq!(ntsc.total_frames(), 300);
    }

    /// The exact grid, at integer and at fractional rates, from a non-zero start.
    ///
    /// `av_sync::export_timestamp_grid_is_uniform_at_every_frame_rate` proves the grid
    /// is uniform and complete for every rate the UI offers; what it deliberately does
    /// not do is hard-code values, because it derives the expected step from the rate
    /// under test. These are the pins that say the derivation and the implementation
    /// agree on 3_000 ticks and not, say, on 3_001 every time.
    ///
    /// The second half is the part nothing else covers: a job that starts at 45_000
    /// rather than 0, i.e. a range selection in the middle of a timeline. `frame_pts`
    /// is documented as `pts_in +` the grid position, and a dropped `pts_in` is exactly
    /// the class of error that makes every frame of an in/out export sample the wrong
    /// part of the timeline.
    #[test]
    fn frame_pts_is_the_grid_offset_by_the_jobs_start() {
        let j = job("grid");
        assert_eq!(j.frame_pts(0), 0);
        assert_eq!(j.frame_pts(1), FRAME_TICKS);
        assert_eq!(j.frame_pts(299), 299 * FRAME_TICKS);

        let mut offset = job("grid_offset");
        offset.pts_in = 45_000;
        assert_eq!(offset.frame_pts(0), 45_000);
        assert_eq!(offset.frame_pts(1), 45_000 + FRAME_TICKS);
        // 285, not 300: `total_frames` is the *duration*, so moving `pts_in` forward
        // shortens the range as it must. Worth stating because a job that counted from
        // `pts_out` alone would export 300 frames of a 285-frame range — five seconds of
        // the timeline that was never selected.
        assert_eq!(offset.total_frames(), 285);

        // At 23.976 one frame is 3753.75 ticks, which rounds to 3754. A grid computed
        // as `project_tb.den / frame_rate.num` — the formula this file's P1.8 note
        // records — would put 90000/24000 = 3 ticks here.
        let ntsc = ExportJob::preset_web_h264(
            out("grid_ntsc"),
            0,
            TEN_SECONDS,
            1920,
            1080,
            Rational {
                num: 24_000,
                den: 1_001,
            },
            TB,
        );
        assert_eq!(ntsc.frame_pts(1), 3_754);
        assert!(
            ntsc.frame_pts(2) - ntsc.frame_pts(1) >= 3_753,
            "the NTSC grid must advance by about a frame, not by an integer division"
        );
    }

    /// Every rejection `validate` makes, asserted as itself.
    ///
    /// `assert!(job.validate().is_err())` on one case, which is what this file had,
    /// cannot tell an intentional rejection from a job that became invalid for an
    /// unrelated reason — and `validate` is the last check before the engine commits to
    /// writing a file, and the thing that turns a bad Export panel configuration into
    /// a sentence instead of a half-written MP4. So each case names the variant it must
    /// produce.
    #[test]
    fn validate_rejects_each_impossible_job_with_its_own_reason() {
        let mut empty_range = job("validate_range");
        empty_range.pts_in = 100;
        empty_range.pts_out = 100;
        assert_eq!(
            empty_range.validate(),
            Err(JobError::NegativeDuration),
            "an in/out range with no frames in it must be refused"
        );

        // Inverted, which the UI can produce if `pts_out` is edited below `pts_in`.
        let mut inverted = job("validate_inverted");
        inverted.pts_out = inverted.pts_in - 1;
        assert_eq!(inverted.validate(), Err(JobError::NegativeDuration));

        let mut no_width = job("validate_width");
        no_width.width = 0;
        assert_eq!(no_width.validate(), Err(JobError::ZeroDimension));

        let mut no_height = job("validate_height");
        no_height.height = 0;
        assert_eq!(no_height.validate(), Err(JobError::ZeroDimension));

        let mut no_rate = job("validate_rate");
        no_rate.frame_rate = Rational { num: 0, den: 1 };
        assert_eq!(no_rate.validate(), Err(JobError::ZeroFrameRate));

        // `den == 0` is the one that would otherwise divide by zero downstream, and it
        // is reachable: `Rational` is a plain struct.
        let mut zero_den = job("validate_rate_den");
        zero_den.frame_rate = Rational { num: 30, den: 0 };
        assert_eq!(zero_den.validate(), Err(JobError::ZeroFrameRate));

        let mut no_threads = job("validate_threads");
        no_threads.render_threads = 0;
        assert_eq!(no_threads.validate(), Err(JobError::ZeroThreads));

        // CRF is a quality-based rate control the hardware encoders expose for H.264
        // and H.265 only; a ProRes export asked for CRF would silently ignore it and
        // write whatever the default bitrate is.
        let mut prores_crf = ExportJob::preset_prores_master(
            out("validate_prores"),
            0,
            TEN_SECONDS,
            1920,
            1080,
            FPS,
            TB,
        );
        prores_crf.quality = VideoQuality::Crf(20);
        assert_eq!(
            prores_crf.validate(),
            Err(JobError::CrfNotSupported(VideoCodec::ProRes))
        );

        // HDR tags on an 8-bit codec: the file would describe PQ samples that were
        // encoded as 8-bit SDR. `set_hdr10` refuses this too; `validate` is the check
        // for a job assembled field by field instead, which is how the panel's
        // colour-space control can leave it.
        let mut hdr_h264 = job("validate_hdr_codec");
        hdr_h264.output_color = ColorInfo::bt2020(true, 10);
        assert!(hdr_h264.is_hdr(), "the job must be on the HDR path");
        assert_eq!(
            hdr_h264.validate(),
            Err(JobError::HdrNotSupported(VideoCodec::H264))
        );

        // The same configuration on a codec that carries 10-bit must be accepted, or
        // the check above is just a broken predicate.
        let mut hdr_h265 = job("validate_hdr_ok");
        hdr_h265.video_codec = VideoCodec::H265;
        hdr_h265
            .set_hdr10(Hdr10Metadata::bt2020_1000_nits())
            .expect("H.265 accepts HDR10");
        assert_eq!(hdr_h265.validate(), Ok(()));

        let missing_dir = std::env::temp_dir()
            .join("nexir-does-not-exist-at-all")
            .join("a.mp4");
        let mut bad_path = job("validate_path");
        bad_path.output_path = missing_dir.clone();
        assert_eq!(
            bad_path.validate(),
            Err(JobError::BadOutputPath(missing_dir)),
            "an output path in a directory that does not exist has to be refused before \
             the export writes anything"
        );

        // And the shape all of the above were mutated from is valid.
        assert_eq!(job("validate_baseline").validate(), Ok(()));
    }

    /// Four threads over 300 frames: 75 each, and the seams agree.
    ///
    /// The seam is the part worth asserting. `are_contiguous` compares both
    /// `frame_end == frame_start` and `pts_end == pts_start`, and the PTS half is what
    /// catches a partition that slices frame indices correctly but hands two segments
    /// the same timeline range — which is what the pre-P1.8 `frame_pts` did, and what
    /// made every thread render the same few frames.
    #[test]
    fn partition_divides_evenly_and_the_segments_share_their_seams() {
        let mut j = job("part_even");
        j.render_threads = 4;
        let segs = SegmentPartitioner::partition(&j);

        assert_eq!(segs.len(), 4);
        for (i, seg) in segs.iter().enumerate() {
            assert_eq!(seg.index, i);
            assert_eq!(seg.frame_count(), 75, "segment {i}");
            assert_eq!(seg.frame_start, i * 75);
            assert_eq!(seg.frame_end, (i + 1) * 75);
            // Every boundary is a real frame boundary in the job's own grid.
            assert_eq!(seg.pts_start, j.frame_pts(seg.frame_start));
        }
        for pair in segs.windows(2) {
            assert!(
                SegmentPartitioner::are_contiguous(&pair[0], &pair[1]),
                "segment {:?} does not join {:?}",
                pair[0],
                pair[1]
            );
        }
        // The last segment ends at `pts_out`, not at the timestamp of a frame that
        // does not exist: `frame_end == total` takes the `pts_out` branch in
        // `partition`. At exactly 300 frames the two coincide, so say which it is.
        assert_eq!(segs.last().unwrap().frame_end, 300);
        assert_eq!(segs.last().unwrap().pts_end, j.pts_out);
    }

    /// 301 frames over four threads: one segment is one frame longer, none is empty,
    /// and the last one still ends at the job's `pts_out`.
    ///
    /// `partition` sizes every segment with `div_ceil`, so 301/4 is 76/75/75/75 and the
    /// final segment is short. The two ways to get this wrong are both here: lose the
    /// remainder (300 frames exported, one silently dropped) or clamp by subtraction
    /// and produce a zero-length segment, which a worker would then flush with no
    /// frames in it.
    #[test]
    fn partition_absorbs_the_remainder_without_losing_or_inventing_a_frame() {
        let mut j = job("part_remainder");
        j.pts_out = TEN_SECONDS + FRAME_TICKS; // 301 frames
        j.render_threads = 4;
        let segs = SegmentPartitioner::partition(&j);

        assert_eq!(j.total_frames(), 301);
        assert_eq!(segs.len(), 4);
        assert_eq!(
            segs.iter().map(|s| s.frame_count()).sum::<usize>(),
            301,
            "the segments must cover every frame: {segs:?}"
        );
        for seg in &segs {
            assert!(
                seg.frame_count() > 0,
                "a zero-length segment would be handed to a worker: {seg:?}"
            );
            assert!(
                seg.pts_start < seg.pts_end,
                "a segment whose PTS range is empty carries no time: {seg:?}"
            );
        }
        for pair in segs.windows(2) {
            assert!(SegmentPartitioner::are_contiguous(&pair[0], &pair[1]));
        }
        let last = segs.last().unwrap();
        assert_eq!(last.frame_end, 301);
        assert_eq!(last.pts_end, j.pts_out);
        // Only the final segment takes the `pts_out` branch; the others must use the
        // grid, or the seams stop matching the frames the renderer will schedule.
        for seg in &segs[..segs.len() - 1] {
            assert_eq!(
                seg.pts_end,
                j.frame_pts(seg.frame_end),
                "segment {:?}",
                seg.index
            );
        }
    }

    /// A range that does not end on a frame boundary: the last segment stops at the
    /// job's `pts_out`, not at the timestamp of the frame after the selection.
    ///
    /// `partition` has two branches for `pts_end`, and every other partition test here
    /// uses a duration that is an exact number of frames — where both branches compute
    /// the same number and the difference cannot be observed. Rounding the end up to a
    /// whole frame count (`total_frames` uses `div_ceil`) makes that frame land past the
    /// requested end, and the wrong branch would then hand the last segment timeline it
    /// has no frames for.
    #[test]
    fn the_last_segment_stops_at_the_jobs_end_not_the_next_frame() {
        let mut j = job("part_off_grid");
        // 300 frames plus 2_000 ticks, so 301 frames and frame 301 at 903_000 —
        // 1_000 ticks past the end that was asked for.
        j.pts_out = TEN_SECONDS + 2_000;
        j.render_threads = 3;
        let segs = SegmentPartitioner::partition(&j);

        assert_eq!(j.total_frames(), 301);
        assert_eq!(
            segs.iter().map(|s| s.frame_count()).sum::<usize>(),
            301,
            "{segs:?}"
        );
        for pair in segs.windows(2) {
            assert!(SegmentPartitioner::are_contiguous(&pair[0], &pair[1]));
        }

        let last = segs.last().unwrap();
        assert_eq!(last.frame_end, 301);
        assert_eq!(
            last.pts_end, j.pts_out,
            "the partition must end where the job ends"
        );
        assert!(
            last.pts_end < j.frame_pts(last.frame_end),
            "this is the case the two `pts_end` branches differ on: frame 301 is at {}, \
             the job ends at {}",
            j.frame_pts(last.frame_end),
            last.pts_end
        );
    }

    /// More threads than frames, and no frames at all.
    ///
    /// `n_segments = render_threads.min(total)` is the clamp, and the UI can reach it:
    /// the panel offers a thread count and a one-second export on a 16-core machine has
    /// far fewer frames than threads. Without the clamp `div_ceil(total, threads)` is 1
    /// for every thread and the loop's `frame_start >= total` break is the only thing
    /// stopping an empty segment per surplus thread. A zero-duration job partitions to
    /// nothing rather than indexing `frame_pts(0)` on a range with no frames.
    #[test]
    fn partition_never_makes_more_segments_than_frames() {
        let mut j = job("part_threads");
        j.pts_out = 300_000; // 100 frames
        j.render_threads = 7;
        let segs = SegmentPartitioner::partition(&j);
        assert_eq!(segs.len(), 7, "100 frames over 7 threads is 7 segments");
        assert_eq!(
            segs.iter().map(|s| s.frame_count()).sum::<usize>(),
            100,
            "{segs:?}"
        );
        for pair in segs.windows(2) {
            assert!(SegmentPartitioner::are_contiguous(&pair[0], &pair[1]));
        }
        assert_eq!(segs.last().unwrap().frame_end, 100);

        // Threads far past frames: exactly one frame each, and no extras.
        let mut many = job("part_many_threads");
        many.pts_out = 300_000;
        many.render_threads = 200;
        let segs = SegmentPartitioner::partition(&many);
        assert_eq!(segs.len(), 100);
        assert!(segs.iter().all(|s| s.frame_count() == 1), "{segs:?}");
        assert_eq!(segs.last().unwrap().frame_end, 100);
        for pair in segs.windows(2) {
            assert!(SegmentPartitioner::are_contiguous(&pair[0], &pair[1]));
        }

        // A job with no frames in it partitions to nothing. `validate` refuses it
        // before the engine will run it, so this is the partitioner's own contract, not
        // a reachable export.
        let mut empty = job("part_empty");
        empty.pts_out = empty.pts_in;
        assert!(SegmentPartitioner::partition(&empty).is_empty());
    }

    /// The three ways an ETA is withheld, which is the whole of the function's
    /// usefulness: an estimate invented from one frame is worse than none, because the
    /// user reads it as a promise.
    ///
    /// `export::progress::tests::test_eta_computation` covers the branch that does
    /// produce a number; these are the branches that return `None`, which nothing else
    /// called until this file was wired in.
    #[test]
    fn eta_is_withheld_before_the_rate_means_anything() {
        let one_second = Duration::from_secs(1);

        // The floor is five frames. The name this file used for the case said ten,
        // which is what the code does NOT do — 9 frames produce an ETA. Asserting the
        // real boundary on both sides, so a change to the constant is a deliberate one.
        assert_eq!(ProgressUpdate::compute_eta(4, 100, one_second), None);
        assert_eq!(ProgressUpdate::compute_eta(0, 100, one_second), None);
        assert!(
            ProgressUpdate::compute_eta(5, 100, one_second).is_some(),
            "the floor is 5 frames: below it there is no rate to extrapolate from"
        );

        // Nothing left to estimate: exactly finished, and the past-the-end count a
        // worker can report while its final frame is still being muxed.
        assert_eq!(ProgressUpdate::compute_eta(100, 100, one_second), None);
        assert_eq!(ProgressUpdate::compute_eta(101, 100, one_second), None);

        // A total of zero (an empty timeline) must not divide by it.
        assert_eq!(ProgressUpdate::compute_eta(0, 0, one_second), None);

        // And when a number does come out, it is the remaining frames at the observed
        // rate: 10 frames in one second is 10 FPS, so the other 90 are nine seconds
        // away. Arithmetic, not a threshold — an ETA computed from `total` instead of
        // `total - done` would report 10 s here and overstate every estimate.
        let eta = ProgressUpdate::compute_eta(10, 100, one_second).expect("10 frames is a rate");
        let error = (eta.as_secs_f64() - 9.0).abs();
        assert!(error < 0.001, "expected 9 s of remaining time, got {eta:?}");
    }
}
