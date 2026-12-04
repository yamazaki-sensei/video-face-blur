//! コマンドラインエントリポイント: face-blur INPUT [-o OUTPUT] [options]

use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use clap::Parser;

use face_blur::blur::{BlurOptions, Mode, Shape};
use face_blur::detector::{Accel, DetectorKind, DetectorOptions};
use face_blur::interval::TimeRange;
use face_blur::pipeline::{Interrupted, Options, console_progress, process_video};
use face_blur::video_io::{EncodeOptions, Encoder, FfmpegNotFound};

const PRESETS: [&str; 9] = [
    "ultrafast",
    "superfast",
    "veryfast",
    "faster",
    "fast",
    "medium",
    "slow",
    "slower",
    "veryslow",
];

/// 動画内の人の顔を自動検出してぼかしを入れ、H.264 の MP4 として書き出す
#[derive(Parser, Debug)]
#[command(name = "face-blur", version)]
struct Args {
    /// 入力動画ファイル
    input: PathBuf,

    /// 出力ファイル (既定: <入力名>_blurred.mp4)
    #[arg(short, long)]
    output: Option<PathBuf>,

    /// 出力ファイルが存在する場合に上書きする
    #[arg(short = 'y', long)]
    overwrite: bool,

    /// ぼかし方
    #[arg(long, value_enum, default_value = "gaussian", help_heading = "ぼかし")]
    mode: Mode,

    /// ぼかしの強さ。大きいほど強い
    #[arg(long, default_value_t = 1.0, help_heading = "ぼかし")]
    strength: f32,

    /// 顔の矩形を広げる割合
    #[arg(long, default_value_t = 0.25, allow_negative_numbers = true, help_heading = "ぼかし")]
    padding: f32,

    /// ぼかす領域の形
    #[arg(long, value_enum, default_value = "ellipse", help_heading = "ぼかし")]
    shape: Shape,

    /// 顔検出器。vision は Apple Vision だけ、combined は Apple Vision に YuNet の確実な検出を加える、
    /// both は Apple Vision と YuNet の両方が見つけた顔だけを使う (この 3 つは macOS のみ)。
    /// mediapipe は MediaPipe の BlazeFace (full-range)
    #[arg(long, value_enum, default_value_t = DetectorKind::default(), help_heading = "顔検出")]
    detector: DetectorKind,

    /// YuNet・MediaPipe の検出スコアのしきい値 0〜1。下げると取りこぼしが減り誤検出が増える [既定: combined では 0.8、both と yunet では 0.6、mediapipe では 0.5]
    #[arg(long, help_heading = "顔検出")]
    threshold: Option<f32>,

    /// YuNet の検出時の縮小幅(px)。小さい顔を拾うなら 1920 など、0 で縮小なし [既定: combined では 960、both と yunet では 1280]
    #[arg(long, help_heading = "顔検出")]
    detect_width: Option<u32>,

    /// 顔のほかにぼかす物 (車のスピードメーターなど) のお手本の画像。動画のフレームから、その物の周りを切り出した
    /// PNG や JPEG がよく合う。各フレームでお手本と特徴点が一致する場所を探し、お手本の範囲をぼかす。何回でも指定できる
    #[arg(long, value_name = "IMAGE", help_heading = "顔以外のぼかし")]
    template: Vec<PathBuf>,

    /// この区間では顔を検出してもぼかさない。1:46-1:50 や 90-95.5 のように指定し、4:48- なら最後まで。
    /// 何回でも指定できる
    #[arg(long, value_name = "START-END", allow_hyphen_values = true, help_heading = "顔検出")]
    ignore: Vec<TimeRange>,

    /// 前後何フレームの検出結果を補完に使うか。ちらつき防止
    #[arg(long, default_value_t = 5, help_heading = "顔検出")]
    hold: usize,

    /// 何フレームに 1 回顔を検出するか。2〜3 にすると CPU 使用量が減る(--hold は自動で N-1 以上になる)
    #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u32).range(1..), help_heading = "顔検出")]
    detect_every: u32,

    /// YuNet の検出で、顔の形(縦横比と目の間隔)による誤検出の除外をしない
    #[arg(long, help_heading = "顔検出")]
    no_shape_check: bool,

    /// YuNet・MediaPipe の推論に使うスレッド数
    #[arg(long, default_value_t = 2, value_parser = clap::value_parser!(u32).range(1..), help_heading = "顔検出")]
    threads: u32,

    /// YuNet・MediaPipe の推論を行う場所。coreml は macOS のみ
    #[arg(long, value_enum, default_value = "cpu", help_heading = "顔検出")]
    accel: Accel,

    /// エンコーダ。videotoolbox は macOS のハードウェアエンコーダで CPU をほとんど使わない
    #[arg(long, value_enum, default_value = "x264", help_heading = "出力エンコード")]
    encoder: Encoder,

    /// 画質。x264 の CRF (小さいほど高画質)。videotoolbox ではおおよその品質に換算する
    #[arg(long, default_value_t = 18, help_heading = "出力エンコード")]
    crf: i32,

    /// x264 のプリセット
    #[arg(long, default_value = "medium", value_parser = PRESETS, help_heading = "出力エンコード")]
    preset: String,

    /// 出力のビットレートを元動画以下に抑えない(既定では元動画のビットレートを上限にする)
    #[arg(long, help_heading = "出力エンコード")]
    no_bitrate_cap: bool,

    /// 音声を出力に含めない
    #[arg(long, help_heading = "出力エンコード")]
    no_audio: bool,

    /// デコードにハードウェア (VideoToolbox) を使わない
    #[arg(long, help_heading = "出力エンコード")]
    no_hw_decode: bool,

    /// 検出結果 (矩形・スコア・特徴点) を JSON Lines でこのファイルに書き出す。誤検出の調査用
    #[arg(long, value_name = "FILE", help_heading = "顔検出")]
    dump_detections: Option<PathBuf>,

    /// 進捗を表示しない
    #[arg(short, long)]
    quiet: bool,
}

fn default_output(input: &Path) -> PathBuf {
    let stem = input.file_stem().unwrap_or_default().to_string_lossy();
    input.with_file_name(format!("{stem}_blurred.mp4"))
}

fn usage_error(msg: impl std::fmt::Display) -> ExitCode {
    eprintln!("エラー: {msg}");
    ExitCode::from(2)
}

/// ぼかしたフレームの区間を、--ignore にそのまま渡せる時刻の形で表示する
fn print_blurred(blurred: &[std::ops::Range<u64>], fps: f64) {
    if blurred.is_empty() {
        eprintln!("ぼかした区間: なし");
        return;
    }
    eprintln!("ぼかした区間 ({} か所):", blurred.len());
    for frames in blurred {
        let range = TimeRange::from_frames(frames, fps).to_string();
        eprintln!(
            "  {range:<22} フレーム {}〜{} ({} フレーム)",
            frames.start,
            frames.end - 1,
            frames.end - frames.start
        );
    }
}

fn main() -> ExitCode {
    let args = Args::parse();
    let output = args.output.clone().unwrap_or_else(|| default_output(&args.input));

    if !args.input.is_file() {
        return usage_error(format!("入力ファイルがありません: {}", args.input.display()));
    }
    if output.exists() && !args.overwrite {
        return usage_error(format!(
            "出力ファイルが既に存在します: {} (上書きするには -y)",
            output.display()
        ));
    }
    let threshold = args.threshold.unwrap_or(args.detector.default_threshold());
    if threshold.is_nan() || threshold <= 0.0 || threshold >= 1.0 {
        return usage_error("--threshold は 0 より大きく 1 より小さい値にしてください");
    }
    if cfg!(not(target_os = "macos"))
        && matches!(
            args.detector,
            DetectorKind::Vision | DetectorKind::Combined | DetectorKind::Both
        )
    {
        return usage_error("--detector combined / vision / both は macOS でのみ使えます");
    }
    if let Some(missing) = args.template.iter().find(|p| !p.is_file()) {
        return usage_error(format!("お手本の画像がありません: {}", missing.display()));
    }
    if args.strength.is_nan() || args.strength <= 0.0 {
        return usage_error("--strength は正の値にしてください");
    }
    if !(0..=51).contains(&args.crf) {
        return usage_error("--crf は 0〜51 で指定してください");
    }

    let opts = Options {
        blur: BlurOptions {
            mode: args.mode,
            strength: args.strength,
            padding: args.padding.max(0.0),
            shape: args.shape,
        },
        detector: DetectorOptions {
            kind: args.detector,
            score_threshold: threshold,
            detect_width: args.detect_width.unwrap_or(args.detector.default_detect_width()),
            threads: args.threads as usize,
            accel: args.accel,
            shape_check: !args.no_shape_check,
            templates: args.template.clone(),
        },
        hold_frames: args.hold,
        detect_every: args.detect_every as usize,
        encode: EncodeOptions {
            encoder: args.encoder,
            crf: args.crf as u8,
            preset: args.preset.clone(),
            cap_bitrate: !args.no_bitrate_cap,
        },
        keep_audio: !args.no_audio,
        hw_decode: !args.no_hw_decode,
        detections_log: args.dump_detections.clone(),
        ignore: args.ignore.clone(),
        manual: Vec::new(),
    };

    if let Some(parent) = output.parent().filter(|p| !p.as_os_str().is_empty())
        && let Err(e) = std::fs::create_dir_all(parent)
    {
        eprintln!("エラー: 出力先のフォルダを作れません: {}: {e}", parent.display());
        return ExitCode::from(1);
    }

    let cancel = Arc::new(AtomicBool::new(false));
    {
        let cancel = cancel.clone();
        let _ = ctrlc::set_handler(move || cancel.store(true, Ordering::Relaxed));
    }

    if !args.quiet && !args.ignore.is_empty() {
        let ranges: Vec<String> = args.ignore.iter().map(|r| r.to_string()).collect();
        eprintln!("ぼかさない区間: {}", ranges.join(", "));
    }

    let mut progress = console_progress();
    let progress: Option<&mut dyn FnMut(u64, Option<u64>)> = if args.quiet { None } else { Some(&mut progress) };
    match process_video(&args.input, &output, &opts, progress, &cancel) {
        Ok(stats) => {
            if !args.quiet {
                let info = &stats.info;
                eprintln!(
                    "\n完了: {}\n  {}x{} / {:.3} fps / {} フレーム(顔をぼかしたフレーム: {})/ {:.1} 秒",
                    output.display(),
                    info.width,
                    info.height,
                    info.fps.as_f64(),
                    stats.frames,
                    stats.frames_with_faces,
                    stats.elapsed
                );
                print_blurred(&stats.blurred, info.fps.as_f64());
            }
            ExitCode::SUCCESS
        }
        Err(e) if e.is::<Interrupted>() => {
            eprintln!("\n中断しました");
            ExitCode::from(130)
        }
        Err(e) if e.is::<FfmpegNotFound>() => {
            eprintln!("\nエラー: {e}");
            ExitCode::from(1)
        }
        Err(e) => {
            eprintln!("\nエラー: {e:#}");
            ExitCode::from(1)
        }
    }
}
