//! ffmpeg を使った入出力形式と CLI のテスト。ffmpeg がない環境ではスキップする。

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;
use std::sync::atomic::AtomicBool;

use face_blur::pipeline::{Options, process_video};
use face_blur::video_io::{EncodeOptions, Rate, probe, require_ffmpeg};
use serde_json::Value;

fn has_ffmpeg() -> bool {
    let ok = require_ffmpeg().is_ok();
    if !ok {
        eprintln!("ffmpeg が必要なのでスキップします");
    }
    ok
}

fn ffmpeg(args: &[&str]) -> bool {
    Command::new("ffmpeg")
        .args(["-v", "error", "-y"])
        .args(args)
        .status()
        .is_ok_and(|s| s.success())
}

/// MP4 / H.264 / 1920x1080 / 30fps / AAC 音声つきの 2 秒の動画。
fn sample_1080p() -> &'static Path {
    static SAMPLE: OnceLock<(tempfile::TempDir, PathBuf)> = OnceLock::new();
    &SAMPLE
        .get_or_init(|| {
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("sample.mp4");
            assert!(ffmpeg(&[
                "-f",
                "lavfi",
                "-i",
                "testsrc2=size=1920x1080:rate=30:duration=2",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=440:sample_rate=48000:duration=2",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-shortest",
                path.to_str().unwrap(),
            ]));
            (dir, path)
        })
        .1
}

fn streams(path: &Path) -> Vec<Value> {
    let out = Command::new("ffprobe")
        .args(["-v", "error", "-count_frames", "-show_streams", "-print_format", "json"])
        .arg(path)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}: {}",
        path.display(),
        String::from_utf8_lossy(&out.stderr)
    );
    let v: Value = serde_json::from_slice(&out.stdout).unwrap();
    v["streams"].as_array().unwrap().clone()
}

fn fast() -> Options {
    Options {
        encode: EncodeOptions {
            preset: "ultrafast".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn run(input: &Path, output: &Path, opts: &Options) -> face_blur::pipeline::Stats {
    process_video(input, output, opts, None, &AtomicBool::new(false)).unwrap()
}

#[test]
fn probe_1080p30() {
    if !has_ffmpeg() {
        return;
    }
    let info = probe(sample_1080p()).unwrap();
    assert_eq!((info.width, info.height), (1920, 1080));
    assert_eq!(info.fps, Rate::new(30, 1));
    assert_eq!(info.frame_count, Some(60));
    assert_eq!(info.audio_codec.as_deref(), Some("aac"));
    assert!(info.bit_rate.is_some_and(|b| b > 0));
}

/// ノイズの多い映像を低ビットレート (約 500kbps) で圧縮した 10 秒の動画。
/// CRF 18 でそのまま再エンコードすると元より大きくなる。
fn low_bitrate_sample() -> &'static Path {
    static SAMPLE: OnceLock<(tempfile::TempDir, PathBuf)> = OnceLock::new();
    &SAMPLE
        .get_or_init(|| {
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("low.mp4");
            assert!(ffmpeg(&[
                "-f",
                "lavfi",
                "-i",
                "testsrc2=size=640x360:rate=30:duration=10,noise=alls=30:allf=t",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-b:v",
                "500k",
                "-maxrate",
                "500k",
                "-bufsize",
                "1M",
                "-pix_fmt",
                "yuv420p",
                path.to_str().unwrap(),
            ]));
            (dir, path)
        })
        .1
}

fn video_bit_rate(path: &Path) -> u64 {
    probe(path).unwrap().bit_rate.unwrap()
}

#[test]
fn output_bitrate_is_capped_at_source() {
    if !has_ffmpeg() {
        return;
    }
    let src = low_bitrate_sample();
    let src_rate = video_bit_rate(src);
    let dir = tempfile::tempdir().unwrap();

    let capped = dir.path().join("capped.mp4");
    run(src, &capped, &fast());
    let capped_rate = video_bit_rate(&capped);
    // VBV はバッファの初期残量ぶん上限を少し超えることがあるので、多少の誤差は許す
    assert!(
        capped_rate as f64 <= src_rate as f64 * 1.1,
        "出力 {capped_rate} bps が元 {src_rate} bps を超えています"
    );

    // 上限なしでは元より大きくなる(このテストが意味を持つことの確認)
    let uncapped = dir.path().join("uncapped.mp4");
    let mut opts = fast();
    opts.encode.cap_bitrate = false;
    run(src, &uncapped, &opts);
    assert!(video_bit_rate(&uncapped) > src_rate);
}

#[test]
fn output_is_h264_1080p30_mp4_with_audio() {
    if !has_ffmpeg() {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("out.mp4");
    let stats = run(sample_1080p(), &out, &fast());
    assert_eq!(stats.frames, 60);

    let streams = streams(&out);
    let video = streams.iter().find(|s| s["codec_type"] == "video").unwrap();
    let audio = streams.iter().find(|s| s["codec_type"] == "audio").unwrap();
    assert_eq!(video["codec_name"], "h264");
    assert_eq!(
        (video["width"].as_u64(), video["height"].as_u64()),
        (Some(1920), Some(1080))
    );
    assert_eq!(video["pix_fmt"], "yuv420p");
    assert_eq!(
        Rate::parse(video["avg_frame_rate"].as_str().unwrap()),
        Some(Rate::new(30, 1))
    );
    assert_eq!(video["nb_read_frames"], "60", "フレームが欠けない");
    assert_eq!(audio["codec_name"], "aac");
}

#[test]
fn no_audio_option() {
    if !has_ffmpeg() {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("out.mp4");
    run(
        sample_1080p(),
        &out,
        &Options {
            keep_audio: false,
            ..fast()
        },
    );
    let kinds: Vec<_> = streams(&out)
        .iter()
        .map(|s| s["codec_type"].as_str().unwrap().to_owned())
        .collect();
    assert_eq!(kinds, vec!["video"]);
}

#[test]
fn rotated_phone_video_keeps_display_orientation() {
    if !has_ffmpeg() {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let (base, src) = (dir.path().join("base.mp4"), dir.path().join("rotated.mp4"));
    assert!(ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=320x240:rate=30:duration=0.5",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-pix_fmt",
        "yuv420p",
        base.to_str().unwrap(),
    ]));
    // スマホの縦撮り動画と同じく、回転は表示行列のメタデータとして持たせる
    if !ffmpeg(&[
        "-display_rotation",
        "90",
        "-i",
        base.to_str().unwrap(),
        "-c",
        "copy",
        src.to_str().unwrap(),
    ]) {
        eprintln!("この ffmpeg は -display_rotation に未対応なのでスキップします");
        return;
    }
    let info = probe(&src).unwrap();
    assert_eq!((info.width, info.height), (240, 320));
    let out = dir.path().join("out.mp4");
    run(&src, &out, &fast());
    let streams = streams(&out);
    let video = streams.iter().find(|s| s["codec_type"] == "video").unwrap();
    assert_eq!(
        (video["width"].as_u64(), video["height"].as_u64()),
        (Some(240), Some(320))
    );
}

#[cfg(target_os = "macos")]
#[test]
fn videotoolbox_encoder_and_coreml() {
    use face_blur::detector::Accel;
    use face_blur::video_io::Encoder;
    if !has_ffmpeg() {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("out.mp4");
    let mut opts = fast();
    opts.encode.encoder = Encoder::Videotoolbox;
    opts.detector.accel = Accel::Coreml;
    let stats = run(sample_1080p(), &out, &opts);
    assert_eq!(stats.frames, 60);
    let streams = streams(&out);
    let video = streams.iter().find(|s| s["codec_type"] == "video").unwrap();
    assert_eq!(video["codec_name"], "h264");
    assert_eq!(video["pix_fmt"], "yuv420p");
    assert_eq!(video["nb_read_frames"], "60");
}

#[cfg(target_os = "macos")]
#[test]
fn videotoolbox_bitrate_is_capped_at_source() {
    use face_blur::video_io::Encoder;
    if !has_ffmpeg() {
        return;
    }
    let src = low_bitrate_sample();
    let src_rate = video_bit_rate(src);
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("out.mp4");
    let mut opts = fast();
    opts.encode.encoder = Encoder::Videotoolbox;
    run(src, &out, &opts);
    let out_rate = video_bit_rate(&out);
    assert!(
        out_rate as f64 <= src_rate as f64 * 1.1,
        "出力 {out_rate} bps が元 {src_rate} bps を超えています"
    );
}

#[test]
fn mediapipe_detector() {
    use face_blur::detector::DetectorKind;
    if !has_ffmpeg() {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("out.mp4");
    let mut opts = fast();
    opts.detector.kind = DetectorKind::Mediapipe;
    opts.detector.score_threshold = DetectorKind::Mediapipe.default_threshold();
    let stats = run(sample_1080p(), &out, &opts);
    assert_eq!(stats.frames, 60);
    let streams = streams(&out);
    let video = streams.iter().find(|s| s["codec_type"] == "video").unwrap();
    assert_eq!(video["nb_read_frames"], "60");
}

// ---- CLI --------------------------------------------------------------------

fn cli(args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_face-blur"))
        .args(args)
        .output()
        .unwrap()
}

#[test]
fn cli_missing_input() {
    let dir = tempfile::tempdir().unwrap();
    let out = cli(&[dir.path().join("nope.mp4").to_str().unwrap()]);
    assert_eq!(out.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&out.stderr).contains("入力ファイルがありません"));
}

#[test]
fn cli_refuses_to_overwrite() {
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("in.mp4");
    std::fs::write(&src, b"x").unwrap();
    std::fs::write(dir.path().join("in_blurred.mp4"), b"x").unwrap();
    let out = cli(&[src.to_str().unwrap()]);
    assert_eq!(out.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&out.stderr).contains("-y"));
}

#[test]
fn cli_rejects_bad_threshold() {
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("in.mp4");
    std::fs::write(&src, b"x").unwrap();
    let out = cli(&[src.to_str().unwrap(), "--threshold", "1.5"]);
    assert_eq!(out.status.code(), Some(2));
}

#[test]
fn cli_rejects_bad_ignore_range() {
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("in.mp4");
    std::fs::write(&src, b"x").unwrap();
    for range in ["1:50-1:46", "abc", "1:75-2:00"] {
        let out = cli(&[src.to_str().unwrap(), "--ignore", range]);
        assert_eq!(out.status.code(), Some(2), "{range}");
    }
}

#[test]
fn cli_end_to_end() {
    if !has_ffmpeg() {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("result.mp4");
    let res = cli(&[
        sample_1080p().to_str().unwrap(),
        "-o",
        out.to_str().unwrap(),
        "--preset",
        "ultrafast",
        "--mode",
        "mosaic",
        "--detect-every",
        "2",
        "--ignore",
        "0:00.5-1",
        "--ignore",
        "1.5-",
    ]);
    let stderr = String::from_utf8_lossy(&res.stderr);
    assert_eq!(res.status.code(), Some(0), "{stderr}");
    assert!(std::fs::metadata(&out).unwrap().len() > 0);
    assert!(stderr.contains("ぼかさない区間: 0:00.5-0:01, 0:01.5-"), "{stderr}");
    assert!(stderr.contains("ぼかした区間: なし"), "顔のない動画: {stderr}");
}

/// 途中まで解析した結果から再開すると、済んだフレームは検出し直さずに前の結果を使い、続きから最後まで検出する
#[test]
fn analyze_resumes_from_checkpoint() {
    use std::collections::BTreeMap;

    use face_blur::detector::FaceBox;
    use face_blur::pipeline::{Partial, analyze};

    if !has_ffmpeg() {
        return;
    }
    // 合成動画に顔はないので、30 フレーム目までの「顔」は前回の結果からしか来ない
    let earlier = FaceBox {
        x: 100.0,
        y: 100.0,
        w: 50.0,
        h: 60.0,
        score: 0.9,
        ..Default::default()
    };
    let resume = Partial {
        next_frame: 30,
        faces: BTreeMap::from([(5, vec![earlier]), (29, vec![earlier])]),
    };
    let mut checkpoints = Vec::new();
    let analysis = analyze(
        sample_1080p(),
        &fast(),
        resume,
        &mut |p, last| {
            checkpoints.push((p.next_frame, last));
            Ok(())
        },
        None,
        &AtomicBool::new(false),
    )
    .unwrap();
    assert_eq!(analysis.frames, 60);
    assert_eq!(analysis.faces.keys().copied().collect::<Vec<_>>(), vec![5, 29]);
    let firsts: Vec<u64> = checkpoints.iter().map(|c| c.0).collect();
    assert_eq!(firsts, (31..=60).collect::<Vec<u64>>(), "検出は 30 フレーム目から");
    assert!(checkpoints.iter().all(|c| !c.1));
}
