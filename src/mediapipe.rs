//! MediaPipe Face Detector の BlazeFace (full-range) による顔検出。ONNX Runtime で推論する。
//!
//! モデルは MediaPipe が配布する TFLite を tools/convert_mediapipe_model.py で ONNX に変換したもの。
//! 前処理・後処理は MediaPipe の face_detection_full_range のグラフ (ImageToTensor, SsdAnchors,
//! TensorsToDetections, NonMaxSuppression, DetectionLetterboxRemoval) と同じ:
//! 画像をアスペクト比を保って 192x192 に縮小して余白を埋め (レターボックス)、RGB を [-1, 1] に正規化して入力し、
//! 48x48 のアンカーからの差分として出る矩形とスコアを復元して、重なる候補をスコアで重み付け平均する。
//!
//! 入力が 192x192 と小さいので、1080p の画面全体だけでは 10 分の 1 に縮小されて遠くの顔を見逃す。
//! Apple Vision と同じく、画面全体と重なりのあるタイル ([`crate::regions`]) を 1 回の推論にまとめて渡す。

use anyhow::{Context, Result, ensure};
use fast_image_resize::images::{Image, ImageRef};
use fast_image_resize::{FilterType, PixelType, ResizeAlg, ResizeOptions, Resizer};
use ort::session::Session;
use ort::value::TensorRef;

use crate::detector::{
    Accel, Detect, DetectorOptions, FaceBox, Frame, Source, environment, session_error, with_coreml,
};
use crate::regions::{iou, layout, merge_overlapping};

/// BlazeFace full-range (tools/convert_mediapipe_model.py で作成。バッチ次元が可変)
const MODEL: &[u8] = include_bytes!("../models/blaze_face_full_range.onnx");
/// 入力画像の一辺 (px)
const INPUT: usize = 192;
/// アンカーの格子の一辺 (stride 4)。アンカーはマスごとに 1 つ
const GRID: usize = 48;
const NUM_ANCHORS: usize = GRID * GRID;
/// アンカーごとの出力: 矩形 (cx, cy, w, h) と特徴点 6 つ (x, y)
const NUM_COORDS: usize = 16;
/// スコアの logit をこの範囲に切り詰めてからシグモイドにかける
const SCORE_CLIP: f32 = 100.0;
/// MediaPipe の minSuppressionThreshold の既定値
const NMS_IOU: f32 = 0.3;

// BlazeFace の矩形は YuNet より背の低い正方形なので、YuNet と同じくらいの範囲に広げる。
// sample.mp4 で両方が見つけた顔 180 件の中央値: 幅は YuNet の 0.96 倍、高さは 0.76 倍で、
// 中心は YuNet より高さの 0.03 倍ほど下にある。
const BOX_SCALE_W: f32 = 1.05;
const BOX_SCALE_H: f32 = 1.3;
/// 中心を元の高さのこの割合だけ上に動かす
const BOX_SHIFT_UP: f32 = 0.03;

/// 検出にかける領域 (元フレームの px) と、レターボックスでの置き場所
struct Region {
    x: u32,
    y: u32,
    w: u32,
    h: u32,
    /// 縮小後の大きさ (入力画像の px)
    rw: u32,
    rh: u32,
    /// 縮小した画像を置く位置 (入力画像の px)。残りは余白
    ox: usize,
    oy: usize,
    resized: Image<'static>,
}

impl Region {
    fn new((x, y, w, h): (u32, u32, u32, u32)) -> Self {
        let scale = INPUT as f64 / w.max(h) as f64;
        let rw = ((w as f64 * scale).round() as u32).clamp(1, INPUT as u32);
        let rh = ((h as f64 * scale).round() as u32).clamp(1, INPUT as u32);
        Self {
            x,
            y,
            w,
            h,
            rw,
            rh,
            ox: (INPUT - rw as usize) / 2,
            oy: (INPUT - rh as usize) / 2,
            resized: Image::new(rw, rh, PixelType::U8x3),
        }
    }

    /// 入力画像の正規化座標 (0〜1) を元フレームの座標に直す。
    fn to_frame(&self, nx: f32, ny: f32) -> (f32, f32) {
        let px = nx * INPUT as f32 - self.ox as f32;
        let py = ny * INPUT as f32 - self.oy as f32;
        (
            self.x as f32 + px * self.w as f32 / self.rw as f32,
            self.y as f32 + py * self.h as f32 / self.rh as f32,
        )
    }
}

/// 入力画像の正規化座標での候補
#[derive(Debug, Clone, Copy, PartialEq)]
struct Candidate {
    /// 左上と右下
    x1: f32,
    y1: f32,
    x2: f32,
    y2: f32,
    score: f32,
}

impl Candidate {
    fn iou(&self, o: &Candidate) -> f32 {
        let as_box = |c: &Candidate| FaceBox {
            x: c.x1,
            y: c.y1,
            w: c.x2 - c.x1,
            h: c.y2 - c.y1,
            ..Default::default()
        };
        iou(&as_box(self), &as_box(o))
    }
}

pub struct MediaPipe {
    session: Session,
    score_threshold: f32,
    frame_w: u32,
    frame_h: u32,
    /// 先頭が画面全体、残りがタイル
    regions: Vec<Region>,
    /// アンカーの中心 (入力画像の正規化座標)
    anchors: Vec<[f32; 2]>,
    resizer: Resizer,
    /// NHWC の float32 (領域の数, 192, 192, 3)
    input: Vec<f32>,
}

/// SsdAnchorsCalculator (stride 4 の 1 層、アスペクト比 1 のみ、fixed_anchor_size, anchor_offset 0.5) と同じアンカー
fn anchors() -> Vec<[f32; 2]> {
    (0..GRID)
        .flat_map(|y| (0..GRID).map(move |x| [(x as f32 + 0.5) / GRID as f32, (y as f32 + 0.5) / GRID as f32]))
        .collect()
}

/// 1 枚分の出力から、スコアがしきい値以上の候補を復元する。
fn decode(regressors: &[f32], scores: &[f32], anchors: &[[f32; 2]], threshold: f32) -> Vec<Candidate> {
    let s = INPUT as f32;
    let mut out = Vec::new();
    for (i, [ax, ay]) in anchors.iter().enumerate() {
        let score = 1.0 / (1.0 + (-scores[i].clamp(-SCORE_CLIP, SCORE_CLIP)).exp());
        if score < threshold {
            continue;
        }
        let r = &regressors[i * NUM_COORDS..i * NUM_COORDS + 4];
        let (cx, cy) = (r[0] / s + ax, r[1] / s + ay);
        let (w, h) = (r[2] / s, r[3] / s);
        if w <= 0.0 || h <= 0.0 {
            continue;
        }
        out.push(Candidate {
            x1: cx - w / 2.0,
            y1: cy - h / 2.0,
            x2: cx + w / 2.0,
            y2: cy + h / 2.0,
            score,
        });
    }
    out
}

/// MediaPipe の NonMaxSuppressionCalculator (WEIGHTED) と同じ。
/// スコアの高い順に、重なる候補をまとめてスコアで重み付け平均した矩形にする。スコアは最も高いもの。
fn weighted_nms(mut cands: Vec<Candidate>, threshold: f32) -> Vec<Candidate> {
    cands.sort_by(|a, b| b.score.total_cmp(&a.score));
    let mut out = Vec::new();
    while let Some(&top) = cands.first() {
        let (overlapping, rest): (Vec<_>, Vec<_>) = cands.into_iter().partition(|c| top.iou(c) > threshold);
        let total: f32 = overlapping.iter().map(|c| c.score).sum();
        let avg = |f: fn(&Candidate) -> f32| overlapping.iter().map(|c| f(c) * c.score).sum::<f32>() / total;
        out.push(Candidate {
            x1: avg(|c| c.x1),
            y1: avg(|c| c.y1),
            x2: avg(|c| c.x2),
            y2: avg(|c| c.y2),
            score: top.score,
        });
        cands = rest;
    }
    out
}

/// 入力画像の正規化座標の候補を、元フレームの矩形に直し、YuNet と同じくらいの大きさに広げる。
fn to_face_box(c: &Candidate, region: &Region) -> FaceBox {
    let (x1, y1) = region.to_frame(c.x1, c.y1);
    let (x2, y2) = region.to_frame(c.x2, c.y2);
    let (w, h) = (x2 - x1, y2 - y1);
    let (cx, cy) = (x1 + w / 2.0, y1 + h / 2.0 - BOX_SHIFT_UP * h);
    let (w, h) = (w * BOX_SCALE_W, h * BOX_SCALE_H);
    FaceBox {
        x: cx - w / 2.0,
        y: cy - h / 2.0,
        w,
        h,
        score: c.score,
        landmarks: [[0.0; 2]; 5],
        source: Source::MediaPipe,
    }
}

impl MediaPipe {
    /// frame_w x frame_h のフレームを検出するための検出器を作る。
    pub fn new(frame_w: u32, frame_h: u32, opts: &DetectorOptions) -> Result<Self> {
        let regions: Vec<Region> = layout(frame_w, frame_h).into_iter().map(Region::new).collect();
        let n = regions.len();
        let mut builder = Session::builder(environment()?)?
            .with_intra_threads(opts.threads.max(1))
            .map_err(session_error)?
            .with_inter_threads(1)
            .map_err(session_error)?
            // 待機中のスレッドが CPU を回し続けないようにする
            .with_intra_op_spinning(false)
            .map_err(session_error)?
            .with_dimension_override("batch", n as i64)
            .map_err(session_error)?;
        if opts.accel == Accel::Coreml {
            builder = with_coreml(builder)?;
        }
        let session = builder
            .commit_from_memory(MODEL)
            .context("顔検出モデル (MediaPipe) を読み込めません")?;
        Ok(Self {
            session,
            score_threshold: opts.score_threshold,
            frame_w,
            frame_h,
            regions,
            anchors: anchors(),
            resizer: Resizer::new(),
            input: vec![-1.0; n * INPUT * INPUT * 3],
        })
    }

    /// 各領域を縮小して、RGB の [-1, 1] で入力に並べる。余白は -1 (黒) のまま。
    fn fill_input(&mut self, frame: Frame<'_>) -> Result<()> {
        let src = ImageRef::new(frame.width, frame.height, frame.data, PixelType::U8x3)?;
        let plane = INPUT * INPUT * 3;
        for (r, dst) in self.regions.iter_mut().zip(self.input.chunks_exact_mut(plane)) {
            let opts = ResizeOptions::new()
                .crop(r.x as f64, r.y as f64, r.w as f64, r.h as f64)
                .resize_alg(ResizeAlg::Convolution(FilterType::Bilinear));
            self.resizer.resize(&src, &mut r.resized, &opts)?;
            let row = r.rw as usize * 3;
            for (y, line) in r.resized.buffer().chunks_exact(row).enumerate() {
                let o = ((r.oy + y) * INPUT + r.ox) * 3;
                for (d, s) in dst[o..o + row]
                    .as_chunks_mut::<3>()
                    .0
                    .iter_mut()
                    .zip(line.as_chunks::<3>().0)
                {
                    let norm = |v: u8| v as f32 / 127.5 - 1.0;
                    *d = [norm(s[2]), norm(s[1]), norm(s[0])];
                }
            }
        }
        Ok(())
    }
}

impl Detect for MediaPipe {
    fn detect(&mut self, frame: Frame<'_>) -> Result<Vec<FaceBox>> {
        ensure!(
            (frame.width, frame.height) == (self.frame_w, self.frame_h),
            "フレームの大きさが違います"
        );
        self.fill_input(frame)?;
        let n = self.regions.len();
        let input = TensorRef::from_array_view(([n, INPUT, INPUT, 3], &self.input[..]))?;
        let outputs = self.session.run(ort::inputs!["input" => input])?;
        let regressors = outputs["reshaped_regressor_face_4"].try_extract_tensor::<f32>()?.1;
        let scores = outputs["reshaped_classifier_face_4"].try_extract_tensor::<f32>()?.1;
        ensure!(
            regressors.len() == n * NUM_ANCHORS * NUM_COORDS && scores.len() == n * NUM_ANCHORS,
            "顔検出モデル (MediaPipe) の出力の形が想定と違います"
        );
        let mut faces = Vec::new();
        for (i, region) in self.regions.iter().enumerate() {
            let cands = decode(
                &regressors[i * NUM_ANCHORS * NUM_COORDS..(i + 1) * NUM_ANCHORS * NUM_COORDS],
                &scores[i * NUM_ANCHORS..(i + 1) * NUM_ANCHORS],
                &self.anchors,
                self.score_threshold,
            );
            faces.extend(
                weighted_nms(cands, NMS_IOU)
                    .iter()
                    .map(|c| to_face_box(c, region))
                    .filter(|b| b.w > 1.0 && b.h > 1.0),
            );
        }
        Ok(merge_overlapping(faces))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f32, b: f32) -> bool {
        (a - b).abs() < 1e-4
    }

    #[test]
    fn anchors_cover_48x48_grid() {
        let a = anchors();
        assert_eq!(a.len(), NUM_ANCHORS);
        assert_eq!(a[0], [0.5 / 48.0, 0.5 / 48.0]);
        // 2 つめは右隣、49 個目は 1 段下
        assert_eq!(a[1], [1.5 / 48.0, 0.5 / 48.0]);
        assert_eq!(a[48], [0.5 / 48.0, 1.5 / 48.0]);
        assert_eq!(a[NUM_ANCHORS - 1], [47.5 / 48.0, 47.5 / 48.0]);
    }

    #[test]
    fn decodes_box_relative_to_anchor() {
        let anchors = [[0.25, 0.5], [0.75, 0.5]];
        let mut reg = [0.0f32; 2 * NUM_COORDS];
        // 2 つめのアンカーから右に 19.2px、幅 48px、高さ 96px
        reg[NUM_COORDS..NUM_COORDS + 4].copy_from_slice(&[19.2, 0.0, 48.0, 96.0]);
        let scores = [-5.0, 2.0];
        let out = decode(&reg, &scores, &anchors, 0.5);
        assert_eq!(out.len(), 1);
        let c = out[0];
        assert!(close(c.score, 1.0 / (1.0 + (-2.0f32).exp())));
        // cx = 0.75 + 0.1 = 0.85, w = 0.25, h = 0.5
        assert!(close(c.x1, 0.725) && close(c.x2, 0.975));
        assert!(close(c.y1, 0.25) && close(c.y2, 0.75));
        // 極端な logit でも NaN にならない
        assert_eq!(decode(&reg, &[f32::MIN, 1e30], &anchors, 0.5).len(), 1);
    }

    #[test]
    fn weighted_nms_blends_overlapping_boxes() {
        let c = |x1: f32, score: f32| Candidate {
            x1,
            y1: 0.0,
            x2: x1 + 0.2,
            y2: 0.2,
            score,
        };
        let out = weighted_nms(vec![c(0.0, 0.6), c(0.02, 0.9), c(0.6, 0.7)], 0.3);
        assert_eq!(out.len(), 2);
        // (0 * 0.6 + 0.02 * 0.9) / 1.5 = 0.012
        assert!(close(out[0].x1, 0.012) && close(out[0].x2, 0.212));
        assert_eq!(out[0].score, 0.9);
        assert_eq!(out[1], c(0.6, 0.7));
    }

    #[test]
    fn maps_letterboxed_coordinates_to_frame() {
        // 横長の領域 (1152, 463, 768x617): 192x154 に縮小され、上下に 19px ずつ余白
        let r = Region::new((1152, 463, 768, 617));
        assert_eq!((r.rw, r.rh, r.ox, r.oy), (192, 154, 0, 19));
        let (x, y) = r.to_frame(0.5, 19.0 / 192.0);
        assert!(close(x, 1152.0 + 384.0) && close(y, 463.0));
        let (_, y) = r.to_frame(0.0, (19.0 + 154.0) / 192.0);
        assert!(close(y, 463.0 + 617.0));
        // 縦長の領域: 左右に余白
        let r = Region::new((0, 0, 540, 1080));
        assert_eq!((r.rw, r.rh, r.ox, r.oy), (96, 192, 48, 0));
        let (x, y) = r.to_frame(48.0 / 192.0, 1.0);
        assert!(close(x, 0.0) && close(y, 1080.0));
        let (x, _) = r.to_frame(144.0 / 192.0, 0.0);
        assert!(close(x, 540.0));
    }

    #[test]
    fn widens_box_like_yunet() {
        // 画面全体 (1920x1080 → 192x108、上下に 42px ずつ余白) の中央の 960x960
        let r = Region::new((0, 0, 1920, 1080));
        let c = Candidate {
            x1: 0.25,
            y1: 0.25,
            x2: 0.75,
            y2: 0.75,
            score: 0.9,
        };
        let f = to_face_box(&c, &r);
        assert!(close(f.w, 960.0 * BOX_SCALE_W) && close(f.h, 960.0 * BOX_SCALE_H));
        assert!(close(f.x + f.w / 2.0, 960.0));
        assert!(close(f.y + f.h / 2.0, 540.0 - BOX_SHIFT_UP * 960.0));
        assert_eq!((f.score, f.source), (0.9, Source::MediaPipe));
    }

    #[test]
    fn runs_model_on_blank_frame() {
        let (w, h) = (640u32, 360u32);
        let data = vec![0u8; (w * h * 3) as usize];
        let mut det = MediaPipe::new(
            w,
            h,
            &DetectorOptions {
                score_threshold: 0.5,
                ..Default::default()
            },
        )
        .unwrap();
        let faces = det
            .detect(Frame {
                data: &data,
                width: w,
                height: h,
            })
            .unwrap();
        assert!(faces.is_empty());
    }
}
