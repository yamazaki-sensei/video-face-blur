//! YuNet (OpenCV Zoo) による顔検出。ONNX Runtime で推論する。
//!
//! 前処理・後処理は OpenCV の `FaceDetectorYN` (modules/objdetect/src/face_detect.cpp) と同じ:
//! BGR の float32 (正規化なし) を 32 の倍数までゼロで埋めて入力し、
//! stride 8/16/32 の出力から矩形とスコアを復元して NMS をかける。

use anyhow::{Context, Result, anyhow};
use fast_image_resize::images::{Image, ImageRef};
use fast_image_resize::{FilterType, PixelType, ResizeAlg, ResizeOptions, Resizer};
use ort::session::Session;
use ort::value::TensorRef;

/// 入力サイズを可変にした YuNet (tools/make_dynamic_model.py で作成)
const MODEL: &[u8] = include_bytes!("../models/face_detection_yunet_2023mar_dynamic.onnx");
const STRIDES: [usize; 3] = [8, 16, 32];
const NMS_THRESHOLD: f32 = 0.3;
const TOP_K: usize = 5000;

/// 元フレーム座標の矩形 (x, y, w, h) と検出スコア・顔の特徴点
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct FaceBox {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
    pub score: f32,
    /// 右目・左目・鼻先・右口角・左口角 (画像上の左から見た向きではなく本人から見た左右)
    pub landmarks: [[f32; 2]; 5],
}

/// BGR (H, W, 3) のフレーム
#[derive(Clone, Copy)]
pub struct Frame<'a> {
    pub data: &'a [u8],
    pub width: u32,
    pub height: u32,
}

pub trait Detect {
    fn detect(&mut self, frame: Frame<'_>) -> Result<Vec<FaceBox>>;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, clap::ValueEnum)]
pub enum Accel {
    /// CPU で推論する
    #[default]
    Cpu,
    /// macOS の CoreML (Neural Engine / GPU) で推論する
    Coreml,
}

#[derive(Debug, Clone)]
pub struct DetectorOptions {
    pub score_threshold: f32,
    /// 検出時にこの幅まで縮小してから推論する。0 以下または元の幅以上なら縮小しない
    pub detect_width: u32,
    /// 推論に使うスレッド数
    pub threads: usize,
    pub accel: Accel,
}

impl Default for DetectorOptions {
    fn default() -> Self {
        Self {
            score_threshold: 0.6,
            detect_width: 1280,
            threads: 2,
            accel: Accel::Cpu,
        }
    }
}

pub struct YuNet {
    session: Session,
    score_threshold: f32,
    /// 縮小後のサイズ
    in_w: u32,
    in_h: u32,
    /// 32 の倍数に切り上げた入力サイズ
    pad_w: usize,
    pad_h: usize,
    /// 元フレーム座標 = 入力座標 / scale
    scale_x: f32,
    scale_y: f32,
    resizer: Resizer,
    resized: Option<Image<'static>>,
    input: Vec<f32>,
}

/// ONNX Runtime の環境はプロセスに 1 つしか作れないので共有する
fn environment() -> Result<&'static ort::environment::Environment> {
    static ENV: std::sync::OnceLock<std::result::Result<ort::environment::Environment, String>> =
        std::sync::OnceLock::new();
    ENV.get_or_init(|| ort::init().with_name("face-blur").build().map_err(|e| e.to_string()))
        .as_ref()
        .map_err(|e| anyhow!("ONNX Runtime を初期化できません: {e}"))
}

fn session_error<T>(e: ort::Error<T>) -> anyhow::Error {
    anyhow!("{e}")
}

/// OpenCV と同じく 32 の倍数に切り上げる
fn pad32(n: u32) -> usize {
    ((n as usize).saturating_sub(1) / 32 + 1) * 32
}

impl YuNet {
    /// frame_w x frame_h のフレームを検出するための検出器を作る。
    pub fn new(frame_w: u32, frame_h: u32, opts: &DetectorOptions) -> Result<Self> {
        let (in_w, in_h) = if opts.detect_width > 0 && opts.detect_width < frame_w {
            let scale = opts.detect_width as f64 / frame_w as f64;
            (opts.detect_width, ((frame_h as f64 * scale).round() as u32).max(1))
        } else {
            (frame_w, frame_h)
        };
        let (pad_w, pad_h) = (pad32(in_w), pad32(in_h));

        let mut builder = Session::builder(environment()?)?
            .with_intra_threads(opts.threads.max(1))
            .map_err(session_error)?
            .with_inter_threads(1)
            .map_err(session_error)?
            // 待機中のスレッドが CPU を回し続けないようにする
            .with_intra_op_spinning(false)
            .map_err(session_error)?
            .with_dimension_override("height", pad_h as i64)
            .map_err(session_error)?
            .with_dimension_override("width", pad_w as i64)
            .map_err(session_error)?;
        if opts.accel == Accel::Coreml {
            builder = with_coreml(builder)?;
        }
        let session = builder
            .commit_from_memory(MODEL)
            .context("顔検出モデルを読み込めません")?;

        Ok(Self {
            session,
            score_threshold: opts.score_threshold,
            in_w,
            in_h,
            pad_w,
            pad_h,
            scale_x: in_w as f32 / frame_w as f32,
            scale_y: in_h as f32 / frame_h as f32,
            resizer: Resizer::new(),
            resized: None,
            input: vec![0.0; 3 * pad_w * pad_h],
        })
    }

    /// BGR (interleaved) を NCHW の float32 に並べ替える。パディング部分は 0 のまま。
    fn fill_input(&mut self, bgr: &[u8], w: usize, h: usize) {
        let plane = self.pad_w * self.pad_h;
        let (b, rest) = self.input.split_at_mut(plane);
        let (g, r) = rest.split_at_mut(plane);
        for y in 0..h {
            let src = &bgr[y * w * 3..(y + 1) * w * 3];
            let o = y * self.pad_w;
            for (x, px) in src.as_chunks::<3>().0.iter().enumerate() {
                b[o + x] = px[0] as f32;
                g[o + x] = px[1] as f32;
                r[o + x] = px[2] as f32;
            }
        }
    }
}

#[cfg(target_os = "macos")]
fn with_coreml(builder: ort::session::builder::SessionBuilder) -> Result<ort::session::builder::SessionBuilder> {
    use ort::ep::coreml::{ComputeUnits, ModelFormat};
    builder
        .with_execution_providers([ort::ep::CoreML::default()
            .with_static_input_shapes(true)
            .with_model_format(ModelFormat::MLProgram)
            .with_compute_units(ComputeUnits::All)
            .build()
            .error_on_failure()])
        .map_err(session_error)
        .context("CoreML を使えません")
}

#[cfg(not(target_os = "macos"))]
fn with_coreml(_builder: ort::session::builder::SessionBuilder) -> Result<ort::session::builder::SessionBuilder> {
    anyhow::bail!("--accel coreml は macOS でのみ使えます")
}

impl Detect for YuNet {
    fn detect(&mut self, frame: Frame<'_>) -> Result<Vec<FaceBox>> {
        let (w, h) = (self.in_w as usize, self.in_h as usize);
        if (self.in_w, self.in_h) == (frame.width, frame.height) {
            self.fill_input(frame.data, w, h);
        } else {
            let src = ImageRef::new(frame.width, frame.height, frame.data, PixelType::U8x3)?;
            let dst = self
                .resized
                .get_or_insert_with(|| Image::new(self.in_w, self.in_h, PixelType::U8x3));
            // OpenCV の INTER_AREA 相当
            let opts = ResizeOptions::new().resize_alg(ResizeAlg::Convolution(FilterType::Box));
            self.resizer.resize(&src, dst, &opts)?;
            let buf = std::mem::take(&mut self.resized);
            self.fill_input(buf.as_ref().unwrap().buffer(), w, h);
            self.resized = buf;
        }

        let input = TensorRef::from_array_view(([1usize, 3, self.pad_h, self.pad_w], &self.input[..]))?;
        let outputs = self.session.run(ort::inputs!["input" => input])?;
        let mut cands = Vec::new();
        for stride in STRIDES {
            let get = |name: &str| -> Result<&[f32]> {
                Ok(outputs[format!("{name}_{stride}").as_str()]
                    .try_extract_tensor::<f32>()?
                    .1)
            };
            decode_stride(
                get("cls")?,
                get("obj")?,
                get("bbox")?,
                get("kps")?,
                stride,
                self.pad_w / stride,
                self.pad_h / stride,
                self.score_threshold,
                &mut cands,
            );
        }
        let kept = nms(&cands, NMS_THRESHOLD, TOP_K);
        Ok(kept
            .into_iter()
            .map(|c| FaceBox {
                x: c.b.x / self.scale_x,
                y: c.b.y / self.scale_y,
                w: c.b.w / self.scale_x,
                h: c.b.h / self.scale_y,
                score: c.score,
                landmarks: c.b.landmarks.map(|[x, y]| [x / self.scale_x, y / self.scale_y]),
            })
            .filter(|b| b.w > 1.0 && b.h > 1.0)
            .collect())
    }
}

#[derive(Debug, Clone, Copy)]
struct Candidate {
    b: FaceBox,
    score: f32,
}

#[allow(clippy::too_many_arguments)]
fn decode_stride(
    cls: &[f32],
    obj: &[f32],
    bbox: &[f32],
    kps: &[f32],
    stride: usize,
    cols: usize,
    rows: usize,
    threshold: f32,
    out: &mut Vec<Candidate>,
) {
    let s = stride as f32;
    for r in 0..rows {
        for c in 0..cols {
            let i = r * cols + c;
            let score = (cls[i].clamp(0.0, 1.0) * obj[i].clamp(0.0, 1.0)).sqrt();
            if score < threshold {
                continue;
            }
            let d = &bbox[i * 4..i * 4 + 4];
            let cx = (c as f32 + d[0]) * s;
            let cy = (r as f32 + d[1]) * s;
            let w = d[2].exp() * s;
            let h = d[3].exp() * s;
            let mut landmarks = [[0.0f32; 2]; 5];
            for (j, lm) in landmarks.iter_mut().enumerate() {
                lm[0] = (kps[i * 10 + 2 * j] + c as f32) * s;
                lm[1] = (kps[i * 10 + 2 * j + 1] + r as f32) * s;
            }
            out.push(Candidate {
                b: FaceBox {
                    x: cx - w / 2.0,
                    y: cy - h / 2.0,
                    w,
                    h,
                    score,
                    landmarks,
                },
                score,
            });
        }
    }
}

/// OpenCV の NMSBoxes と同じく、整数に丸めた矩形で IoU を計算する。
fn iou_int(a: &FaceBox, b: &FaceBox) -> f32 {
    let r = |f: &FaceBox| (f.x as i64, f.y as i64, f.w as i64, f.h as i64);
    let (ax, ay, aw, ah) = r(a);
    let (bx, by, bw, bh) = r(b);
    let iw = ((ax + aw).min(bx + bw) - ax.max(bx)).max(0);
    let ih = ((ay + ah).min(by + bh) - ay.max(by)).max(0);
    let inter = (iw * ih) as f32;
    let union = (aw * ah + bw * bh) as f32 - inter;
    if union <= 0.0 { 0.0 } else { inter / union }
}

fn nms(cands: &[Candidate], threshold: f32, top_k: usize) -> Vec<Candidate> {
    let mut order: Vec<usize> = (0..cands.len()).collect();
    // スコアの降順(同点は元の順序)
    order.sort_by(|&a, &b| cands[b].score.total_cmp(&cands[a].score));
    order.truncate(top_k);
    let mut kept: Vec<Candidate> = Vec::new();
    for i in order {
        let c = cands[i];
        if kept.iter().all(|k| iou_int(&k.b, &c.b) <= threshold) {
            kept.push(c);
        }
    }
    kept
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pads_to_multiple_of_32() {
        assert_eq!(pad32(1280), 1280);
        assert_eq!(pad32(720), 736);
        assert_eq!(pad32(1), 32);
    }

    #[test]
    fn decodes_boxes_from_anchor_offsets() {
        // 2x2 のグリッド (stride 8)。(row 1, col 0) のアンカーだけがしきい値を超える
        let cls = [0.1, 0.1, 0.9, 0.1];
        let obj = [0.9, 0.9, 1.5, 0.9]; // 1 を超える値は 1 に丸められる
        let mut bbox = [0.0f32; 16];
        bbox[8..12].copy_from_slice(&[0.5, 0.25, 2f32.ln(), 1f32.ln()]);
        let kps = [0.0f32; 40];
        let mut out = Vec::new();
        decode_stride(&cls, &obj, &bbox, &kps, 8, 2, 2, 0.6, &mut out);
        assert_eq!(out.len(), 1);
        let c = out[0];
        assert!((c.score - 0.9f32.sqrt()).abs() < 1e-6);
        // cx = (0 + 0.5) * 8 = 4, cy = (1 + 0.25) * 8 = 10, w = 16, h = 8
        assert_eq!((c.b.x, c.b.y, c.b.w, c.b.h), (-4.0, 6.0, 16.0, 8.0));
        // 特徴点はアンカーの左上 (col 0, row 1) からのオフセット
        assert_eq!(c.b.landmarks[0], [0.0, 8.0]);
    }

    #[test]
    fn nms_keeps_best_of_overlapping_boxes() {
        let b = |x: f32, score: f32| Candidate {
            b: FaceBox {
                x,
                y: 0.0,
                w: 100.0,
                h: 100.0,
                ..Default::default()
            },
            score,
        };
        let kept = nms(&[b(0.0, 0.7), b(10.0, 0.9), b(300.0, 0.8)], 0.3, 5000);
        let xs: Vec<f32> = kept.iter().map(|c| c.b.x).collect();
        assert_eq!(xs, vec![10.0, 300.0]);
    }

    #[test]
    fn runs_model_on_blank_frame() {
        let (w, h) = (640u32, 360u32);
        let data = vec![0u8; (w * h * 3) as usize];
        let mut det = YuNet::new(
            w,
            h,
            &DetectorOptions {
                detect_width: 320,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!((det.pad_w, det.pad_h), (320, 192));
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
