// examples/make_repro_project.rs
//
// Writes a `.nexp` with one 12 s clip dropped at timeline 0, the same edit the timeline
// makes when the 12 s fixture is dragged onto Video 1: one video clip whose source has
// audio, `pts_in = 0`, `pts_out = source duration`, `source_in = 0`, defaults elsewhere.
// The clip is inserted with the real project API so the file is a genuine project file.
//
//   cargo run -p nexir --example make_repro_project -- <fixture.mp4> <out.nexp> [pts_out] [second_at_secs]
//
// `second_at_secs` adds a second copy of the same clip on Video 2 starting that many seconds
// into the timeline, which leaves a gap: the sound of the first clip ends long before the
// end of the timeline.

use nexir::project::{Project, ProjectSettings};
use nexir::project_file::ProjectFile;
use nexir::timeline::mutation::ClipInsertParams;
use nexir::timeline::rational::Rational;
use nexir::timeline::source::{
    AudioStreamInfo, ColorInfo, PixelFormat, SampleFormat, VideoRotation, VideoStreamInfo,
};
use nexir::timeline::store::ClipKind;
use std::path::PathBuf;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 2 {
        eprintln!("usage: make_repro_project <fixture.mp4> <out.nexp> [pts_out] [second_at_secs]");
        std::process::exit(2);
    }
    let media = PathBuf::from(&args[0]);
    let out = PathBuf::from(&args[1]);
    let tb = Rational {
        num: 1,
        den: 90_000,
    };
    let pts_out: i64 = args
        .get(2)
        .map(|s| s.parse().expect("pts_out"))
        .unwrap_or(1_080_000);
    let second_at_secs: Option<f64> = args.get(3).map(|s| s.parse().expect("second_at_secs"));

    let mut project = Project::with_settings(
        "Repro",
        ProjectSettings {
            width: 1920,
            height: 1080,
            frame_rate: Rational { num: 30, den: 1 },
            timebase: tb,
        },
    );
    let v1 = project.add_video_track("Video 1").expect("add video track");
    let v2 = project.add_video_track("Video 2").expect("add video track");
    project.add_audio_track("Audio 1").expect("add audio track");
    let source = project.register_source(
        media,
        Some(VideoStreamInfo {
            width: 1280,
            height: 720,
            frame_rate: Rational { num: 60, den: 1 },
            pixel_fmt: PixelFormat::Yuv420p,
            color_info: ColorInfo::bt709(),
            duration_pts: pts_out,
            is_vfr: false,
            time_base: Rational {
                num: 1,
                den: 15_360,
            },
            rotation: VideoRotation::None,
        }),
        Some(AudioStreamInfo {
            sample_rate: 48_000,
            channels: 2,
            sample_fmt: SampleFormat::F32Interleaved,
            duration_pts: pts_out,
        }),
    );
    project
        .insert_clip_ripple(ClipInsertParams {
            track_id: v1,
            source_id: source,
            kind: ClipKind::Video,
            pts_in: 0,
            pts_out,
            source_in: 0,
            ..Default::default()
        })
        .expect("insert clip");
    if let Some(at_secs) = second_at_secs {
        let at_pts = (at_secs * 90_000.0) as i64;
        project
            .insert_clip_ripple(ClipInsertParams {
                track_id: v2,
                source_id: source,
                kind: ClipKind::Video,
                pts_in: at_pts,
                pts_out: at_pts + pts_out,
                source_in: 0,
                ..Default::default()
            })
            .expect("insert second clip");
    }
    // The operator's master chain, as in the autosave: one legacy soft limiter. A new
    // project already carries it; `AudioEffectKind` has no variant for it because it is
    // only a compatibility configuration.
    ProjectFile::save(&out, &project).expect("save");
    println!(
        "wrote {out:?}: clip on track {v1:?} from source {source:?}, 0..{pts_out} pts ({:.3} s)\
         {second_note}, duration_frames {}, master chain {} slot(s)",
        pts_out as f64 / 90_000.0,
        project.duration_frames(),
        project.master_audio_effects.slots.len(),
        second_note = second_at_secs
            .map(|at| format!(", second clip from {at:.3} s on track {v2:?}"))
            .unwrap_or_default()
    );
}
