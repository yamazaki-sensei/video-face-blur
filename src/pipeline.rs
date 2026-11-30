//! 動画全体の処理パイプライン(読み込み → 顔検出 → 時間方向の補完 → ぼかし → 書き出し)。
//!
//! デコード・検出とぼかし・エンコードを別スレッドで動かし、待ち時間を重ねる。
//! フレームのバッファはスレッド間で使い回し、余計なコピーをしない。

use std::collections::VecDeque;
use std::fs::File;
use std::io::BufWriter;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};
use std::time::Instant;

use anyhow::{Result, anyhow, bail};

use crate::blur::{BlurOptions, Blurrer};
use crate::detector::{Detect, DetectorOptions, FaceBox, Frame, Source, create_detector};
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
        }
    }
}

#[derive(Debug, Clone)]
pub struct Stats {
    pub info: VideoInfo,
    pub frames: u64,
    pub frames_with_faces: u64,
    pub elapsed: f64,
}

/// Ctrl-C で中断されたことを表すエラー
#[derive(Debug, thiserror::Error)]
#[error("中断しました")]
pub struct Interrupted;

pub type Progress<'a> = &'a mut dyn FnMut(u64, Option<u64>);

/// input の顔をぼかして output (H.264 MP4) に書き出す。
pub fn process_video(
    input: &Path,
    output: &Path,
    opts: &Options,
    progress: Option<Progress<'_>>,
    cancel: &AtomicBool,
) -> Result<Stats> {
    if !input.is_file() {
        bail!("入力ファイルがありません: {}", input.display());
    }
    if output.exists() && input.canonicalize()? == output.canonicalize()? {
        bail!("入力と出力に同じファイルは指定できません");
    }
    let info = probe(input)?;
    let inner = create_detector(info.width, info.height, &opts.detector)?;
    let mut detector: Box<dyn Detect> = match &opts.detections_log {
        Some(path) => {
            let file =
                File::create(path).map_err(|e| anyhow!("検出結果の出力先を作れません: {}: {e}", path.display()))?;
            Box::new(LoggingDetector {
                inner,
                out: BufWriter::new(file),
                every: opts.detect_every.max(1) as u64,
                calls: 0,
                fps: info.fps.as_f64(),
            })
        }
        None => inner,
    };
    let mut blurrer = Blurrer::new(opts.blur.clone());

    let started = Instant::now();
    let reader = FrameReader::open(input, &info, opts.hw_decode)?;
    let audio = if opts.keep_audio { Some(input) } else { None };
    let writer = VideoWriter::create(output, &info, audio, &opts.encode)?;
    let (w, h) = (info.width, info.height);
    let counts = run(
        &info,
        reader,
        writer,
        detector.as_mut(),
        &mut |frame, boxes| blurrer.apply(frame, w, h, boxes),
        opts.hold_frames,
        opts.detect_every,
        progress,
        cancel,
    )?;
    Ok(Stats {
        info,
        frames: counts.0,
        frames_with_faces: counts.1,
        elapsed: started.elapsed().as_secs_f64(),
    })
}

/// 検出結果を前後 hold フレームに広げてぼかしをかける本体。(フレーム数, 顔をぼかしたフレーム数) を返す。
///
/// 検出の取りこぼしによるちらつき(1〜数フレームだけ顔が見える)を防ぐため、
/// 各フレームでは前後 hold フレームで検出された顔もまとめてぼかす。
/// そのため hold フレーム分をバッファしてから書き出す。
#[allow(clippy::too_many_arguments)]
pub fn run<S: FrameSource + Send, W: FrameSink + Send>(
    info: &VideoInfo,
    source: S,
    sink: W,
    detector: &mut dyn Detect,
    blur: &mut dyn FnMut(&mut [u8], &[FaceBox]),
    hold: usize,
    detect_every: usize,
    mut progress: Option<Progress<'_>>,
    cancel: &AtomicBool,
) -> Result<(u64, u64)> {
    let every = detect_every.max(1);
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

        let result = (|| -> Result<(u64, u64)> {
            let full_rx = full_rx;
            let out_tx = out_tx;
            let mut frames: u64 = 0;
            let mut with_faces: u64 = 0;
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
                if !boxes.is_empty() {
                    with_faces += 1;
                    blur(&mut frame, &boxes);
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
                let dets = if frames.is_multiple_of(every as u64) {
                    detector.detect(Frame {
                        data: &frame,
                        width: info.width,
                        height: info.height,
                    })?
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
            Ok((frames, with_faces))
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

/// 検出結果を 1 フレーム 1 行の JSON で書き出す(しきい値などの調整用)。
struct LoggingDetector<D: Detect, O: Write> {
    inner: D,
    out: O,
    every: u64,
    calls: u64,
    fps: f64,
}

impl<D: Detect, O: Write> Detect for LoggingDetector<D, O> {
    fn detect(&mut self, frame: Frame<'_>) -> Result<Vec<FaceBox>> {
        let faces = self.inner.detect(frame)?;
        let index = self.calls * self.every;
        self.calls += 1;
        if !faces.is_empty() {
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
                "time": (index as f64 / self.fps * 100.0).round() / 100.0,
                "faces": faces,
            });
            writeln!(self.out, "{line}")?;
        }
        Ok(faces)
    }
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
mod tests {
    use std::collections::{BTreeMap, BTreeSet};
    use std::sync::{Arc, Mutex};

    use super::*;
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
        detected: Vec<u8>,
    }

    fn fake_run(n: u8, detect_on: &[u8], hold: usize, every: usize) -> Outcome {
        let info = VideoInfo {
            width: W,
            height: H,
            fps: Rate::new(30, 1),
            frame_count: Some(n as u64),
            audio_codec: None,
            duration: None,
            bit_rate: None,
        };
        let written = Arc::new(Mutex::new(Vec::new()));
        let mut det = FakeDetector {
            detect_on: detect_on.iter().copied().collect(),
            called: vec![],
        };
        let mut blurred_at = BTreeMap::new();
        let (frames, with_faces) = run(
            &info,
            FakeSource { next: 0, n },
            FakeSink(written.clone()),
            &mut det,
            &mut |frame, boxes| {
                blurred_at.insert(frame[0], boxes.len());
            },
            hold,
            every,
            None,
            &AtomicBool::new(false),
        )
        .unwrap();
        assert_eq!(frames, n as u64);
        let written = written.lock().unwrap().clone();
        Outcome {
            written,
            blurred_at,
            frames_with_faces: with_faces,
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
    fn handles_more_frames_than_buffer_pool() {
        let o = fake_run(200, &[], 5, 1);
        assert_eq!(o.written, (0..200).collect::<Vec<u8>>());
        assert!(o.blurred_at.is_empty());
    }
}
