//! 動画全体の処理パイプライン(読み込み → 顔検出 → 時間方向の補完 → ぼかし → 書き出し)。
//!
//! デコード・検出とぼかし・エンコードを別スレッドで動かし、待ち時間を重ねる。
//! フレームのバッファはスレッド間で使い回し、余計なコピーをしない。

use std::collections::{BTreeMap, VecDeque};
use std::fs::File;
use std::io::BufWriter;
use std::io::Write;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};
use std::time::Instant;

use anyhow::{Result, anyhow, bail};

use crate::blur::{BlurOptions, Blurrer, ManualBlur};
use crate::detector::{DetectorOptions, FaceBox, Frame, Source, create_detector};
use crate::interval::TimeRange;
use crate::video_io::{EncodeOptions, FrameReader, FrameSink, FrameSource, VideoInfo, VideoWriter, probe};

#[derive(Debug, Clone)]
pub struct Options {
    pub blur: BlurOptions,
    pub detector: DetectorOptions,
    /// 前後何フレームの検出結果を使って補完するか
    pub hold_frames: usize,
    /// 何フレームに 1 回顔を検出するか
    pub detect_every: usize,
    pub encode: EncodeOptions,
    pub keep_audio: bool,
    pub hw_decode: bool,
    /// 検出結果 (矩形・スコア・特徴点) を JSON Lines で書き出す先
    pub detections_log: Option<PathBuf>,
    /// 顔を検出してもぼかさない区間
    pub ignore: Vec<TimeRange>,
    /// 検出とは別に、利用者が指定した時間だけぼかす円 (前後のフレームには広げない)
    pub manual: Vec<ManualBlur>,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            blur: BlurOptions::default(),
            detector: DetectorOptions::default(),
            hold_frames: 5,
            detect_every: 1,
            encode: EncodeOptions::default(),
            keep_audio: true,
            hw_decode: true,
            detections_log: None,
            ignore: Vec::new(),
            manual: Vec::new(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct Stats {
    pub info: VideoInfo,
    pub frames: u64,
    pub frames_with_faces: u64,
    /// ぼかしたフレームの番号の範囲(連続するフレームはまとめる)
    pub blurred: Vec<Range<u64>>,
    pub elapsed: f64,
}

/// Ctrl-C で中断されたことを表すエラー
#[derive(Debug, thiserror::Error)]
#[error("中断しました")]
pub struct Interrupted;

pub type Progress<'a> = &'a mut dyn FnMut(u64, Option<u64>);

/// フレームにぼかしをかける関数。フレーム番号・フレーム・前後 hold フレームで見つかった顔を受け取り、ぼかしたら true を返す
pub type BlurFn<'a> = &'a mut dyn FnMut(u64, &mut [u8], &[FaceBox]) -> bool;

/// 顔を検出する関数。フレーム番号とフレームを受け取る
pub type DetectFn<'a> = &'a mut dyn FnMut(u64, Frame<'_>) -> Result<Vec<FaceBox>>;

/// input の顔をぼかして output (H.264 MP4) に書き出す。
pub fn process_video(
    input: &Path,
    output: &Path,
    opts: &Options,
    progress: Option<Progress<'_>>,
    cancel: &AtomicBool,
) -> Result<Stats> {
    let info = probe_input(input)?;
    let mut detector = create_detector(info.width, info.height, &opts.detector)?;
    match &opts.detections_log {
        Some(path) => {
            let file =
                File::create(path).map_err(|e| anyhow!("検出結果の出力先を作れません: {}: {e}", path.display()))?;
            let mut out = BufWriter::new(file);
            let fps = info.fps.as_f64();
            let mut detect = |index: u64, frame: Frame<'_>| {
                let faces = detector.detect(frame)?;
                log_faces(&mut out, index, fps, &faces)?;
                Ok(faces)
            };
            encode(input, output, info, opts, &mut detect, progress, cancel)
        }
        None => encode(
            input,
            output,
            info,
            opts,
            &mut |_, frame| detector.detect(frame),
            progress,
            cancel,
        ),
    }
}

/// 途中までの解析結果。next_frame より前のフレームは検出が済んでいる
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Partial {
    pub next_frame: u64,
    /// 顔が見つかったフレームの番号と、そのフレームの顔
    pub faces: BTreeMap<u64, Vec<FaceBox>>,
}

/// 途中経過を受け取る関数。検出するたびに (途中経過, false) で呼ぶので、保存するかは呼び出し側が決める。
/// 中断やエラーで終わるときは最後に (途中経過, true) で呼ぶ
pub type CheckpointFn<'a> = &'a mut dyn FnMut(&Partial, bool) -> Result<()>;

/// 動画全体の顔を検出だけして、結果を返す(書き出さない)。GUI で取捨選択してから [`render`] に渡す。
///
/// resume の next_frame より前のフレームは検出せず、resume の結果を使う (中断した解析の続き)。
/// 先頭からデコードし直すのは、シークするとフレームの番号が 1 つずれることがあるため。デコードは検出よりずっと速い
pub fn analyze(
    input: &Path,
    opts: &Options,
    resume: Partial,
    checkpoint: CheckpointFn<'_>,
    progress: Option<Progress<'_>>,
    cancel: &AtomicBool,
) -> Result<Analysis> {
    let info = probe_input(input)?;
    let mut detector = create_detector(info.width, info.height, &opts.detector)?;
    analyze_with(
        input,
        info,
        &mut |_, frame| detector.detect(frame),
        opts,
        resume,
        checkpoint,
        progress,
        cancel,
    )
}

/// [`analyze`] を、opts.detector の代わりに detect で行う。detect はフレーム番号とフレームを受け取る
/// (GUI で、顔とお手本の画像に似た場所を同じフレームで探し、別々に保存するときなど)
#[allow(clippy::too_many_arguments)]
pub fn analyze_with(
    input: &Path,
    info: VideoInfo,
    detect: DetectFn<'_>,
    opts: &Options,
    resume: Partial,
    checkpoint: CheckpointFn<'_>,
    progress: Option<Progress<'_>>,
    cancel: &AtomicBool,
) -> Result<Analysis> {
    let resume_from = resume.next_frame;
    let mut state = resume;
    let reader = FrameReader::open(input, &info, opts.hw_decode)?;
    let result = run(
        &info,
        reader,
        Discard,
        &mut |index, frame| {
            if index < resume_from {
                return Ok(state.faces.get(&index).cloned().unwrap_or_default());
            }
            let found = detect(index, frame)?;
            if !found.is_empty() {
                state.faces.insert(index, found.clone());
            }
            state.next_frame = index + 1;
            checkpoint(&state, false)?;
            Ok(found)
        },
        &mut |_, _, boxes| !boxes.is_empty(),
        opts.hold_frames,
        &schedule(opts, &info),
        progress,
        cancel,
    );
    let counts = match result {
        Ok(counts) => counts,
        Err(e) => {
            let _ = checkpoint(&state, true);
            return Err(e);
        }
    };
    Ok(Analysis {
        info,
        frames: counts.frames,
        hold: opts.hold_frames.max(opts.detect_every.max(1) - 1),
        faces: state.faces,
    })
}

/// [`analyze`] で見つけた顔のうち faces に残したものだけをぼかして書き出す。顔は検出し直さない。
/// opts の検出の設定 (detect_every・hold_frames) は analyze のときと同じにすること。
pub fn render(
    input: &Path,
    output: &Path,
    opts: &Options,
    faces: &BTreeMap<u64, Vec<FaceBox>>,
    progress: Option<Progress<'_>>,
    cancel: &AtomicBool,
) -> Result<Stats> {
    let info = probe_input(input)?;
    let mut replay = |index: u64, _: Frame<'_>| Ok(faces.get(&index).cloned().unwrap_or_default());
    encode(input, output, info, opts, &mut replay, progress, cancel)
}

/// [`analyze`] の結果
#[derive(Debug, Clone)]
pub struct Analysis {
    pub info: VideoInfo,
    /// 読み込んだフレーム数
    pub frames: u64,
    /// 実際に使った hold (detect_every に合わせて引き上げた後の値)
    pub hold: usize,
    /// 顔が見つかったフレームの番号と、そのフレームの顔
    pub faces: BTreeMap<u64, Vec<FaceBox>>,
}

fn probe_input(input: &Path) -> Result<VideoInfo> {
    if !input.is_file() {
        bail!("入力ファイルがありません: {}", input.display());
    }
    probe(input)
}

fn schedule(opts: &Options, info: &VideoInfo) -> Schedule {
    let ignore = opts.ignore.iter().map(|r| r.to_frames(info.fps.as_f64())).collect();
    Schedule::new(opts.detect_every, ignore)
}

fn encode(
    input: &Path,
    output: &Path,
    info: VideoInfo,
    opts: &Options,
    detect: DetectFn<'_>,
    progress: Option<Progress<'_>>,
    cancel: &AtomicBool,
) -> Result<Stats> {
    if output.exists() && input.canonicalize()? == output.canonicalize()? {
        bail!("入力と出力に同じファイルは指定できません");
    }
    let mut blurrer = Blurrer::new(opts.blur.clone());
    let started = Instant::now();
    let reader = FrameReader::open(input, &info, opts.hw_decode)?;
    let audio = if opts.keep_audio { Some(input) } else { None };
    let writer = VideoWriter::create(output, &info, audio, &opts.encode)?;
    let (w, h) = (info.width, info.height);
    let fps = info.fps.as_f64();
    let manual: Vec<(Range<u64>, FaceBox)> = opts.manual.iter().map(|m| (m.frames(fps), m.face_box())).collect();
    let counts = run(
        &info,
        reader,
        writer,
        detect,
        &mut |index, frame, boxes| {
            let manual: Vec<FaceBox> = manual
                .iter()
                .filter(|(frames, _)| frames.contains(&index))
                .map(|(_, b)| *b)
                .collect();
            if boxes.is_empty() && manual.is_empty() {
                return false;
            }
            blurrer.apply(frame, w, h, &[boxes, &manual].concat());
            true
        },
        opts.hold_frames,
        &schedule(opts, &info),
        progress,
        cancel,
    )?;
    Ok(Stats {
        info,
        frames: counts.frames,
        frames_with_faces: counts.blurred.iter().map(|r| r.end - r.start).sum(),
        blurred: counts.blurred,
        elapsed: started.elapsed().as_secs_f64(),
    })
}

/// 書き出さずに捨てる (解析だけするとき)
struct Discard;

impl FrameSink for Discard {
    fn write_frame(&mut self, _: &[u8]) -> Result<()> {
        Ok(())
    }
    fn finish(self) -> Result<()> {
        Ok(())
    }
}

/// どのフレームで顔を検出し、どのフレームをぼかさないか
#[derive(Debug, Clone, Default)]
pub struct Schedule {
    /// 何フレームに 1 回顔を検出するか
    pub every: usize,
    /// 顔を検出せず、ぼかしもしないフレーム番号の範囲
    pub ignore: Vec<Range<u64>>,
}

impl Schedule {
    pub fn new(every: usize, ignore: Vec<Range<u64>>) -> Self {
        Self {
            every: every.max(1),
            ignore,
        }
    }

    pub fn ignored(&self, index: u64) -> bool {
        self.ignore.iter().any(|r| r.contains(&index))
    }

    pub fn detects(&self, index: u64) -> bool {
        index.is_multiple_of(self.every.max(1) as u64) && !self.ignored(index)
    }

    /// from 以降で最初に顔を検出するフレームの番号。最後まで無視するなら u64::MAX
    pub fn next_detect(&self, from: u64) -> u64 {
        let every = self.every.max(1) as u64;
        let mut i = from.div_ceil(every) * every;
        while let Some(r) = self.ignore.iter().find(|r| r.contains(&i)) {
            if r.end == u64::MAX {
                return u64::MAX;
            }
            i = r.end.div_ceil(every) * every;
        }
        i
    }
}

/// run の結果
#[derive(Debug, Clone, Default)]
pub struct RunCounts {
    pub frames: u64,
    /// ぼかしたフレームの番号の範囲(連続するフレームはまとめる)
    pub blurred: Vec<Range<u64>>,
}

/// 検出結果を前後 hold フレームに広げてぼかしをかける本体。
///
/// 検出の取りこぼしによるちらつき(1〜数フレームだけ顔が見える)を防ぐため、
/// 各フレームでは前後 hold フレームで検出された顔もまとめてぼかす。
/// そのため hold フレーム分をバッファしてから書き出す。
///
/// schedule.ignore の区間では顔を検出せず、前後のフレームで見つかった顔もぼかさない(元のまま書き出す)。
#[allow(clippy::too_many_arguments)]
pub fn run<S: FrameSource + Send, W: FrameSink + Send>(
    info: &VideoInfo,
    source: S,
    sink: W,
    detect: DetectFn<'_>,
    blur: BlurFn<'_>,
    hold: usize,
    schedule: &Schedule,
    mut progress: Option<Progress<'_>>,
    cancel: &AtomicBool,
) -> Result<RunCounts> {
    let every = schedule.every.max(1);
    // 検出しないフレームも、前後の検出結果で必ず覆われるようにする
    let hold = hold.max(every - 1);
    let frame_bytes = info.frame_bytes();

    const QUEUE: usize = 4;
    let pool_size = hold + 2 * QUEUE + 4;
    let (free_tx, free_rx) = sync_channel::<Vec<u8>>(pool_size);
    for _ in 0..pool_size {
        free_tx.send(vec![0u8; frame_bytes]).expect("pool has room");
    }
    let (full_tx, full_rx) = sync_channel::<Result<Vec<u8>>>(QUEUE);
    let (out_tx, out_rx) = sync_channel::<Vec<u8>>(QUEUE);

    std::thread::scope(|scope| {
        let reader = scope.spawn(move || read_loop(source, free_rx, full_tx));
        let writer = scope.spawn(move || write_loop(sink, out_rx, free_tx));

        let result = (|| -> Result<RunCounts> {
            let full_rx = full_rx;
            let out_tx = out_tx;
            let mut frames: u64 = 0;
            let mut blurred: Vec<Range<u64>> = Vec::new();
            // (frame, 検出結果) を最大 hold+1 個保持し、検出結果は前後 hold フレーム分を参照する
            let mut pending: VecDeque<Vec<u8>> = VecDeque::new();
            let mut detections: VecDeque<Vec<FaceBox>> = VecDeque::new();
            let mut first_index: u64 = 0; // detections[0] のフレーム番号
            let mut boxes: Vec<FaceBox> = Vec::new();

            let mut emit = |pending: &mut VecDeque<Vec<u8>>,
                            detections: &mut VecDeque<Vec<FaceBox>>,
                            first_index: &mut u64,
                            frames: u64|
             -> Result<()> {
                let mut frame = pending.pop_front().expect("pending frame");
                let index = frames - pending.len() as u64 - 1; // これから書き出すフレームの番号
                let lo = index.saturating_sub(hold as u64);
                let hi = index + hold as u64;
                boxes.clear();
                for (i, dets) in detections.iter().enumerate() {
                    let n = *first_index + i as u64;
                    if lo <= n && n <= hi {
                        boxes.extend_from_slice(dets);
                    }
                }
                if !schedule.ignored(index) && blur(index, &mut frame, &boxes) {
                    match blurred.last_mut() {
                        Some(r) if r.end == index => r.end += 1,
                        _ => blurred.push(index..index + 1),
                    }
                }
                out_tx.send(frame).map_err(|_| anyhow!("書き出しが止まりました"))?;
                // 今後参照されない古い検出結果を捨てる
                while !detections.is_empty() && *first_index + (hold as u64) < index + 1 {
                    detections.pop_front();
                    *first_index += 1;
                }
                Ok(())
            };

            for msg in full_rx.iter() {
                if cancel.load(Ordering::Relaxed) {
                    return Err(Interrupted.into());
                }
                let frame = msg?;
                let dets = if schedule.detects(frames) {
                    detect(
                        frames,
                        Frame {
                            data: &frame,
                            width: info.width,
                            height: info.height,
                        },
                    )?
                } else {
                    Vec::new()
                };
                detections.push_back(dets);
                pending.push_back(frame);
                frames += 1;
                if pending.len() > hold {
                    emit(&mut pending, &mut detections, &mut first_index, frames)?;
                }
                if let Some(p) = progress.as_mut() {
                    p(frames, info.frame_count);
                }
            }
            while !pending.is_empty() {
                emit(&mut pending, &mut detections, &mut first_index, frames)?;
            }
            drop(emit);
            Ok(RunCounts { frames, blurred })
        })();

        // ここまでで full_rx / out_tx は閉じているので、両スレッドとも終わる
        let reader = reader
            .join()
            .map_err(|_| anyhow!("読み込みスレッドが異常終了しました"))?;
        let writer = writer
            .join()
            .map_err(|_| anyhow!("書き出しスレッドが異常終了しました"))?;
        if cancel.load(Ordering::Relaxed) {
            return Err(Interrupted.into());
        }
        // 原因に近いエラーを優先する
        match (&result, writer, reader) {
            (Err(_), Err(we), _) => Err(we),
            (Err(_), _, Err(re)) => Err(re),
            (_, Err(we), _) => Err(we),
            (_, _, Err(re)) => Err(re),
            _ => result,
        }
    })
}

/// 検出結果を 1 フレーム 1 行の JSON で書き出す(しきい値などの調整用)。顔がなければ書かない
fn log_faces(out: &mut impl Write, index: u64, fps: f64, faces: &[FaceBox]) -> Result<()> {
    if faces.is_empty() {
        return Ok(());
    }
    let round = |v: f32| (v * 10.0).round() / 10.0;
    let faces: Vec<_> = faces
        .iter()
        .map(|f| {
            let mut v = serde_json::json!({
                "x": round(f.x), "y": round(f.y), "w": round(f.w), "h": round(f.h),
                "score": (f.score * 1000.0).round() / 1000.0,
                "source": f.source.name(),
            });
            if f.source == Source::YuNet {
                v["landmarks"] = serde_json::json!(f.landmarks.map(|[x, y]| [round(x), round(y)]));
            }
            v
        })
        .collect();
    let line = serde_json::json!({
        "frame": index,
        "time": (index as f64 / fps * 100.0).round() / 100.0,
        "faces": faces,
    });
    writeln!(out, "{line}")?;
    Ok(())
}

fn read_loop<S: FrameSource>(
    mut source: S,
    free_rx: Receiver<Vec<u8>>,
    full_tx: SyncSender<Result<Vec<u8>>>,
) -> Result<()> {
    let result = (|| -> Result<()> {
        while let Ok(mut buf) = free_rx.recv() {
            match source.read_frame(&mut buf) {
                Ok(true) => {
                    if full_tx.send(Ok(buf)).is_err() {
                        break; // 処理側が止まった
                    }
                }
                Ok(false) => break,
                Err(e) => {
                    let _ = full_tx.send(Err(anyhow!("{e:#}")));
                    return Err(e);
                }
            }
        }
        Ok(())
    })();
    drop(full_tx);
    let finished = source.finish();
    result.and(finished)
}

fn write_loop<W: FrameSink>(mut sink: W, out_rx: Receiver<Vec<u8>>, free_tx: SyncSender<Vec<u8>>) -> Result<()> {
    for frame in out_rx.iter() {
        sink.write_frame(&frame)?;
        let _ = free_tx.send(frame);
    }
    sink.finish()
}

/// 進捗を 1 行で表示する。
pub fn console_progress() -> impl FnMut(u64, Option<u64>) {
    let started = Instant::now();
    let mut last: Option<Instant> = None;
    move |done, total| {
        let now = Instant::now();
        if last.is_some_and(|t| now.duration_since(t).as_secs_f64() < 0.5) && Some(done) != total {
            return;
        }
        last = Some(now);
        let rate = done as f64 / now.duration_since(started).as_secs_f64().max(1e-6);
        let msg = match total {
            Some(total) if total > 0 => {
                let pct = (done as f64 * 100.0 / total as f64).min(100.0);
                let eta = (total.saturating_sub(done)) as f64 / rate.max(1e-6);
                format!("\r処理中 {done}/{total} フレーム ({pct:5.1}%)  {rate:5.1} fps  残り約 {eta:4.0} 秒 ")
            }
            _ => format!("\r処理中 {done} フレーム  {rate:5.1} fps "),
        };
        let mut err = std::io::stderr().lock();
        let _ = err.write_all(msg.as_bytes());
        let _ = err.flush();
    }
}

#[cfg(test)]
#[allow(clippy::single_range_in_vec_init)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};
    use std::sync::{Arc, Mutex};

    use super::*;
    use crate::detector::Detect;
    use crate::video_io::Rate;

    const W: u32 = 8;
    const H: u32 = 6;

    /// フレーム番号を画素値に埋め込んだフレームを返す
    struct FakeSource {
        next: u8,
        n: u8,
    }

    impl FrameSource for FakeSource {
        fn read_frame(&mut self, buf: &mut [u8]) -> Result<bool> {
            if self.next >= self.n {
                return Ok(false);
            }
            buf.fill(self.next);
            self.next += 1;
            Ok(true)
        }
        fn finish(self) -> Result<()> {
            Ok(())
        }
    }

    struct FakeSink(Arc<Mutex<Vec<u8>>>);

    impl FrameSink for FakeSink {
        fn write_frame(&mut self, frame: &[u8]) -> Result<()> {
            self.0.lock().unwrap().push(frame[0]);
            Ok(())
        }
        fn finish(self) -> Result<()> {
            Ok(())
        }
    }

    struct FakeDetector {
        detect_on: BTreeSet<u8>,
        called: Vec<u8>,
    }

    const BOX: FaceBox = FaceBox {
        x: 1.0,
        y: 1.0,
        w: 2.0,
        h: 2.0,
        score: 1.0,
        landmarks: [[0.0; 2]; 5],
        source: Source::YuNet,
    };

    impl Detect for FakeDetector {
        fn detect(&mut self, frame: Frame<'_>) -> Result<Vec<FaceBox>> {
            self.called.push(frame.data[0]);
            Ok(if self.detect_on.contains(&frame.data[0]) {
                vec![BOX]
            } else {
                vec![]
            })
        }
    }

    struct Outcome {
        written: Vec<u8>,
        blurred_at: BTreeMap<u8, usize>,
        frames_with_faces: u64,
        blurred: Vec<Range<u64>>,
        detected: Vec<u8>,
    }

    fn fake_run(n: u8, detect_on: &[u8], hold: usize, every: usize) -> Outcome {
        fake_run_ignoring(n, detect_on, hold, every, vec![])
    }

    fn fake_run_ignoring(n: u8, detect_on: &[u8], hold: usize, every: usize, ignore: Vec<Range<u64>>) -> Outcome {
        let info = VideoInfo {
            width: W,
            height: H,
            fps: Rate::new(30, 1),
            frame_count: Some(n as u64),
            audio_codec: None,
            duration: None,
            bit_rate: None,
            color: Default::default(),
        };
        let written = Arc::new(Mutex::new(Vec::new()));
        let mut det = FakeDetector {
            detect_on: detect_on.iter().copied().collect(),
            called: vec![],
        };
        let mut blurred_at = BTreeMap::new();
        let counts = run(
            &info,
            FakeSource { next: 0, n },
            FakeSink(written.clone()),
            &mut |_, f| det.detect(f),
            &mut |_, frame, boxes| {
                if boxes.is_empty() {
                    return false;
                }
                blurred_at.insert(frame[0], boxes.len());
                true
            },
            hold,
            &Schedule::new(every, ignore),
            None,
            &AtomicBool::new(false),
        )
        .unwrap();
        assert_eq!(counts.frames, n as u64);
        let written = written.lock().unwrap().clone();
        Outcome {
            written,
            blurred_at,
            frames_with_faces: counts.blurred.iter().map(|r| r.end - r.start).sum(),
            blurred: counts.blurred,
            detected: det.called,
        }
    }

    #[test]
    fn hold_frames_fill_detection_gaps() {
        for hold in [0usize, 1, 3, 5] {
            let o = fake_run(30, &[10, 20], hold, 1);
            assert_eq!(o.written, (0..30).collect::<Vec<u8>>(), "順序が保たれる");
            let expected: BTreeSet<u8> = [10u8, 20]
                .iter()
                .flat_map(|&c| (c - hold as u8)..=(c + hold as u8))
                .collect();
            assert_eq!(
                o.blurred_at.keys().copied().collect::<BTreeSet<_>>(),
                expected,
                "hold={hold}"
            );
            assert_eq!(o.frames_with_faces, expected.len() as u64);
        }
    }

    #[test]
    fn hold_at_video_edges() {
        let o = fake_run(4, &[0, 3], 5, 1);
        assert_eq!(o.written, vec![0, 1, 2, 3]);
        assert_eq!(o.blurred_at.keys().copied().collect::<Vec<_>>(), vec![0, 1, 2, 3]);
        assert_eq!(o.blurred_at[&0], 2, "前後の検出結果をどちらも使う");
    }

    #[test]
    fn detect_every_skips_frames_but_keeps_faces_covered() {
        // 3 フレームに 1 回だけ検出する。hold=0 でも hold は 2 に引き上げられ、間のフレームも覆われる
        let o = fake_run(12, &[3, 6, 9], 0, 3);
        assert_eq!(o.detected, vec![0, 3, 6, 9]);
        assert_eq!(o.written, (0..12).collect::<Vec<u8>>());
        assert_eq!(
            o.blurred_at.keys().copied().collect::<Vec<_>>(),
            (1..=11).collect::<Vec<u8>>()
        );
    }

    #[test]
    fn ignored_ranges_are_neither_detected_nor_blurred() {
        // 10〜14 フレーム目は無視する。そこで見つかるはずの顔 (12) は検出せず、
        // 区間の外で見つかった顔 (8, 16) の hold も区間の中には広げない
        let o = fake_run_ignoring(25, &[8, 12, 16], 2, 1, vec![10..15]);
        assert_eq!(o.written, (0..25).collect::<Vec<u8>>());
        assert!(o.detected.iter().all(|i| !(10..15).contains(i)));
        assert_eq!(
            o.blurred_at.keys().copied().collect::<Vec<_>>(),
            vec![6, 7, 8, 9, 15, 16, 17, 18]
        );
        assert_eq!(o.frames_with_faces, 8);
        assert_eq!(o.blurred, vec![6..10, 15..19], "連続するフレームはまとめる");
    }

    #[test]
    fn ignore_to_end_of_video() {
        let o = fake_run_ignoring(12, &[3, 9], 1, 1, vec![6..u64::MAX]);
        assert_eq!(o.detected, (0..6).collect::<Vec<u8>>());
        assert_eq!(o.blurred_at.keys().copied().collect::<Vec<_>>(), vec![2, 3, 4]);
    }

    #[test]
    fn next_detect_skips_ignored_ranges() {
        let s = Schedule::new(3, vec![4..10, 12..13]);
        let detects: Vec<u64> = std::iter::successors(Some(s.next_detect(0)), |&i| Some(s.next_detect(i + 1)))
            .take_while(|&i| i < 20)
            .collect();
        assert_eq!(detects, (0..20).filter(|&i| s.detects(i)).collect::<Vec<_>>());
        assert_eq!(detects, vec![0, 3, 15, 18]);
        assert_eq!(Schedule::new(1, vec![5..u64::MAX]).next_detect(5), u64::MAX);
        assert_eq!(Schedule::new(2, vec![0..3]).next_detect(0), 4);
    }

    #[test]
    fn handles_more_frames_than_buffer_pool() {
        let o = fake_run(200, &[], 5, 1);
        assert_eq!(o.written, (0..200).collect::<Vec<u8>>());
        assert!(o.blurred_at.is_empty());
    }
}
