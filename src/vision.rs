//! Apple Vision (VNDetectFaceRectanglesRequest) による顔検出。macOS のみ。
//!
//! Vision は画像を内部で縮小してから検出するので、画面全体だけを渡すと幅 60px 程度より小さい顔を見逃す。
//! そこで画面全体に加えて、重なりのあるタイル (横長の動画なら横 3 x 縦 2) に切り出した画像でも検出し、
//! 重なった結果をまとめる。領域ごとに別のスレッドで検出する (Vision は同時に来た検出を並行して処理できるので、
//! 順に処理するより 1.5 倍ほど速い)。
//!
//! タイルは `regionOfInterest` ではなく別の画像として Vision に渡す。
//! `regionOfInterest` を使ったときの結果の座標は ROI 基準とされているが、macOS 27 で試すと画像全体基準で返ってきた。
//! 別の画像にすれば、座標は常にその画像基準になり、この違いに左右されない。

use std::ptr::NonNull;

use anyhow::{Context, Result, anyhow, bail, ensure};
use objc2::AnyThread;
use objc2::rc::autoreleasepool;
use objc2::runtime::AnyObject;
use objc2_core_foundation::{CFRetained, CGRect};
use objc2_core_video::{
    CVPixelBuffer, CVPixelBufferCreate, CVPixelBufferGetBaseAddress, CVPixelBufferGetBytesPerRow,
    CVPixelBufferLockBaseAddress, CVPixelBufferLockFlags, CVPixelBufferUnlockBaseAddress, kCVPixelFormatType_32BGRA,
    kCVReturnSuccess,
};
use objc2_foundation::{NSArray, NSDictionary};
use objc2_vision::{VNDetectFaceRectanglesRequest, VNImageOption, VNImageRequestHandler, VNRequest};

use crate::detector::{Detect, FaceBox, Frame, Source, YuNet};

/// タイルの分割数 (長辺方向, 短辺方向)
const TILES_LONG: u32 = 3;
const TILES_SHORT: u32 = 2;
/// 隣り合うタイルが重なる割合 (タイルの幅・高さに対して)。境界をまたぐ顔もどれかのタイルに収まるように
const TILE_OVERLAP: f64 = 0.25;
/// 画面全体とタイルで同じ顔が見つかったとき、IoU がこれ以上の矩形は 1 つにまとめる
const MERGE_IOU: f32 = 0.5;

// Vision の矩形は YuNet より小さい正方形 (眉から顎くらいまで) なので、YuNet と同じくらいの範囲に広げる。
// sample.mp4 で両方が見つけた顔 22 件の中央値: Vision の幅は YuNet の 0.88 倍、高さは 0.78 倍で、
// 中心は YuNet より高さの 0.07 倍ほど下にある。
const BOX_SCALE_W: f32 = 1.15;
const BOX_SCALE_H: f32 = 1.3;
/// 中心を元の高さのこの割合だけ上に動かす
const BOX_SHIFT_UP: f32 = 0.07;

/// 検出にかける領域 (元フレームの px) と、その領域を BGRA で入れておく画像
struct Region {
    x: u32,
    y: u32,
    w: u32,
    h: u32,
    buffer: SharedBuffer,
}

/// 検出のスレッドから画像を読むためのラッパー。
struct SharedBuffer(CFRetained<CVPixelBuffer>);

// SAFETY: CoreVideo のバッファの参照カウントの操作はスレッド安全。画素は fill で書き込んだ後、
// 検出のスレッドがすべて終わるまでどのスレッドも書き換えない (detect は &mut self で呼ばれる)。
unsafe impl Sync for SharedBuffer {}

pub struct Vision {
    frame_w: u32,
    frame_h: u32,
    /// 先頭が画面全体、残りがタイル
    regions: Vec<Region>,
}

/// 画面全体とタイルの領域 (x, y, w, h)。
fn layout(frame_w: u32, frame_h: u32) -> Vec<(u32, u32, u32, u32)> {
    let (cols, rows) = if frame_w >= frame_h {
        (TILES_LONG, TILES_SHORT)
    } else {
        (TILES_SHORT, TILES_LONG)
    };
    // n 枚のタイルが TILE_OVERLAP ずつ重なって全体を覆う大きさ
    let size = |total: u32, n: u32| total as f64 / (n as f64 - TILE_OVERLAP * (n - 1) as f64);
    let (tw, th) = (size(frame_w, cols), size(frame_h, rows));
    let mut out = vec![(0, 0, frame_w, frame_h)];
    for r in 0..rows {
        for c in 0..cols {
            let x = (c as f64 * tw * (1.0 - TILE_OVERLAP)).round() as u32;
            let y = (r as f64 * th * (1.0 - TILE_OVERLAP)).round() as u32;
            let w = if c + 1 == cols {
                frame_w - x
            } else {
                (tw.round() as u32).min(frame_w - x)
            };
            let h = if r + 1 == rows {
                frame_h - y
            } else {
                (th.round() as u32).min(frame_h - y)
            };
            out.push((x, y, w, h));
        }
    }
    out
}

fn new_pixel_buffer(w: u32, h: u32) -> Result<CFRetained<CVPixelBuffer>> {
    let mut out: *mut CVPixelBuffer = std::ptr::null_mut();
    // SAFETY: out は CVPixelBuffer へのポインタを受け取る有効な場所
    let ret = unsafe {
        CVPixelBufferCreate(
            None,
            w as usize,
            h as usize,
            kCVPixelFormatType_32BGRA,
            None,
            NonNull::from(&mut out),
        )
    };
    ensure!(ret == kCVReturnSuccess, "画像バッファを作れません (CVReturn {ret})");
    let out = NonNull::new(out).ok_or_else(|| anyhow!("画像バッファを作れません"))?;
    // SAFETY: CVPixelBufferCreate が返したオブジェクトは呼び出し側が所有する (+1)
    Ok(unsafe { CFRetained::from_raw(out) })
}

/// ロックしている間だけ画素に書き込める
struct Locked<'a> {
    buffer: &'a CVPixelBuffer,
    data: &'a mut [u8],
    stride: usize,
}

impl<'a> Locked<'a> {
    fn new(buffer: &'a CVPixelBuffer, h: u32) -> Result<Self> {
        let flags = CVPixelBufferLockFlags(0);
        // SAFETY: buffer は有効な CVPixelBuffer。Drop で同じフラグで解除する
        let ret = unsafe { CVPixelBufferLockBaseAddress(buffer, flags) };
        ensure!(
            ret == kCVReturnSuccess,
            "画像バッファをロックできません (CVReturn {ret})"
        );
        let base = CVPixelBufferGetBaseAddress(buffer) as *mut u8;
        let stride = CVPixelBufferGetBytesPerRow(buffer);
        if base.is_null() {
            // SAFETY: 直前にロックしている
            unsafe { CVPixelBufferUnlockBaseAddress(buffer, flags) };
            bail!("画像バッファに書き込めません");
        }
        // SAFETY: ロック中は base から stride * h バイトが書き込み可能
        let data = unsafe { std::slice::from_raw_parts_mut(base, stride * h as usize) };
        Ok(Self { buffer, data, stride })
    }
}

impl Drop for Locked<'_> {
    fn drop(&mut self) {
        // SAFETY: new でロックしたものを解除する
        unsafe { CVPixelBufferUnlockBaseAddress(self.buffer, CVPixelBufferLockFlags(0)) };
    }
}

/// 重なりの大きい矩形を、両方を囲む矩形にまとめる。スコアは大きいほう。
fn merge_overlapping(boxes: Vec<FaceBox>) -> Vec<FaceBox> {
    let mut out: Vec<FaceBox> = Vec::with_capacity(boxes.len());
    for b in boxes {
        match out.iter_mut().find(|o| iou(o, &b) >= MERGE_IOU) {
            Some(o) => {
                let (x1, y1) = (o.x.min(b.x), o.y.min(b.y));
                let (x2, y2) = ((o.x + o.w).max(b.x + b.w), (o.y + o.h).max(b.y + b.h));
                *o = FaceBox {
                    x: x1,
                    y: y1,
                    w: x2 - x1,
                    h: y2 - y1,
                    score: o.score.max(b.score),
                    ..*o
                };
            }
            None => out.push(b),
        }
    }
    out
}

fn iou(a: &FaceBox, b: &FaceBox) -> f32 {
    let iw = ((a.x + a.w).min(b.x + b.w) - a.x.max(b.x)).max(0.0);
    let ih = ((a.y + a.h).min(b.y + b.h) - a.y.max(b.y)).max(0.0);
    let inter = iw * ih;
    let union = a.w * a.h + b.w * b.h - inter;
    if union <= 0.0 { 0.0 } else { inter / union }
}

/// Vision の正規化座標 (領域の左下が原点) を元フレームの矩形に直し、YuNet と同じくらいの大きさに広げる。
fn to_face_box(b: CGRect, score: f32, (rx, ry, rw, rh): (u32, u32, u32, u32)) -> FaceBox {
    let w = b.size.width as f32 * rw as f32;
    let h = b.size.height as f32 * rh as f32;
    let x = rx as f32 + b.origin.x as f32 * rw as f32;
    let y = ry as f32 + (1.0 - (b.origin.y + b.size.height) as f32) * rh as f32;
    let (cx, cy) = (x + w / 2.0, y + h / 2.0 - BOX_SHIFT_UP * h);
    let (w, h) = (w * BOX_SCALE_W, h * BOX_SCALE_H);
    FaceBox {
        x: cx - w / 2.0,
        y: cy - h / 2.0,
        w,
        h,
        score,
        landmarks: [[0.0; 2]; 5],
        source: Source::Vision,
    }
}

impl Vision {
    /// frame_w x frame_h のフレームを検出するための検出器を作る。
    pub fn new(frame_w: u32, frame_h: u32) -> Result<Self> {
        let regions = layout(frame_w, frame_h)
            .into_iter()
            .map(|(x, y, w, h)| {
                Ok(Region {
                    x,
                    y,
                    w,
                    h,
                    buffer: SharedBuffer(new_pixel_buffer(w, h)?),
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            frame_w,
            frame_h,
            regions,
        })
    }

    /// BGR のフレームを、各領域の BGRA の画像に書き写す。
    fn fill(&mut self, bgr: &[u8]) -> Result<()> {
        let fw = self.frame_w as usize;
        let (full, tiles) = self.regions.split_first().expect("全体の領域がある");
        let full = Locked::new(&full.buffer.0, self.frame_h)?;
        for (y, src) in bgr.chunks_exact(fw * 3).enumerate() {
            let dst = &mut full.data[y * full.stride..y * full.stride + fw * 4];
            for (d, s) in dst.as_chunks_mut::<4>().0.iter_mut().zip(src.as_chunks::<3>().0) {
                *d = [s[0], s[1], s[2], 255];
            }
        }
        for t in tiles {
            let tile = Locked::new(&t.buffer.0, t.h)?;
            let row = t.w as usize * 4;
            for y in 0..t.h as usize {
                let src = (t.y as usize + y) * full.stride + t.x as usize * 4;
                tile.data[y * tile.stride..y * tile.stride + row].copy_from_slice(&full.data[src..src + row]);
            }
        }
        Ok(())
    }
}

impl Detect for Vision {
    fn detect(&mut self, frame: Frame<'_>) -> Result<Vec<FaceBox>> {
        ensure!(
            (frame.width, frame.height) == (self.frame_w, self.frame_h),
            "フレームの大きさが違います"
        );
        self.fill(frame.data)?;
        let results: Vec<Result<Vec<FaceBox>>> = std::thread::scope(|s| {
            let handles: Vec<_> = self.regions.iter().map(|r| s.spawn(|| detect_region(r))).collect();
            handles
                .into_iter()
                .map(|h| {
                    h.join()
                        .unwrap_or_else(|_| Err(anyhow!("顔検出のスレッドが異常終了しました")))
                })
                .collect()
        });
        let mut faces = Vec::new();
        for r in results {
            faces.extend(r?);
        }
        Ok(merge_overlapping(faces))
    }
}

/// 1 つの領域の画像から顔を探す。
fn detect_region(r: &Region) -> Result<Vec<FaceBox>> {
    autoreleasepool(|_| {
        let options = NSDictionary::<VNImageOption, AnyObject>::new();
        // SAFETY: 画像は検出が終わるまで書き換えない (SharedBuffer を参照)。options は空の辞書
        let handler = unsafe {
            VNImageRequestHandler::initWithCVPixelBuffer_options(VNImageRequestHandler::alloc(), &r.buffer.0, &options)
        };
        // SAFETY: 引数のない初期化
        let request = unsafe { VNDetectFaceRectanglesRequest::new() };
        let as_request: &VNRequest = &request;
        handler
            .performRequests_error(&NSArray::from_slice(&[as_request]))
            .map_err(|e| anyhow!("{}", e.localizedDescription()))
            .context("Apple Vision で顔を検出できません")?;
        let mut faces = Vec::new();
        // SAFETY: 検出が終わった後に結果を読む
        if let Some(results) = unsafe { request.results() } {
            for obs in results.iter() {
                // SAFETY: VNFaceObservation のプロパティを読むだけ
                let (b, score) = unsafe { (obs.boundingBox(), obs.confidence()) };
                faces.push(to_face_box(b, score, (r.x, r.y, r.w, r.h)));
            }
        }
        Ok(faces)
    })
}

/// Vision の検出に、YuNet の検出 (スコアが高いもの) を加える。
///
/// Vision は誤検出が少ない代わりに、画面の端で切れた顔や一部の横顔を見逃す。
/// YuNet はそれらを拾えるが誤検出も多いので、スコアの高い検出だけを使う (しきい値は YuNet 側で設定する)。
/// 2 つは別のスレッドで同時に動かす (Vision は主に Neural Engine / GPU、YuNet は CPU を使う)。
pub struct Combined {
    vision: Vision,
    yunet: YuNet,
}

impl Combined {
    pub fn new(vision: Vision, yunet: YuNet) -> Self {
        Self { vision, yunet }
    }
}

impl Detect for Combined {
    fn detect(&mut self, frame: Frame<'_>) -> Result<Vec<FaceBox>> {
        let Self { vision, yunet } = self;
        std::thread::scope(|s| {
            let yunet = s.spawn(|| yunet.detect(frame));
            let mut faces = vision.detect(frame)?;
            let yunet = yunet
                .join()
                .map_err(|_| anyhow!("顔検出のスレッドが異常終了しました"))??;
            faces.extend(yunet);
            Ok(faces)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tiles_cover_frame_with_overlap() {
        let regions = layout(1920, 1080);
        assert_eq!(regions[0], (0, 0, 1920, 1080));
        assert_eq!(regions.len(), 1 + 6);
        // 横 3 枚: 幅 768、x は 0, 576, 1152 (隣と 192px 重なる)
        let xs: Vec<_> = regions[1..4].iter().map(|r| (r.0, r.2)).collect();
        assert_eq!(xs, vec![(0, 768), (576, 768), (1152, 768)]);
        // 縦 2 枚: 高さ 617、2 枚目は 463 から下端まで
        assert_eq!((regions[1].1, regions[1].3), (0, 617));
        assert_eq!((regions[4].1, regions[4].3), (463, 617));
        // 縦長の動画では縦に 3 枚
        let portrait = layout(1080, 1920);
        assert_eq!(portrait[1..].iter().filter(|r| r.0 == 0).count(), 3);
        for (w, h) in [(1920, 1080), (1080, 1920), (641, 359)] {
            for &(x, y, rw, rh) in &layout(w, h) {
                assert!(x + rw <= w && y + rh <= h, "{w}x{h}: {x},{y} {rw}x{rh}");
            }
        }
    }

    #[test]
    fn maps_normalized_box_to_frame() {
        // 右側のタイル (1152, 463, 768x617) の左下 1/4
        let b = CGRect::new(
            objc2_core_foundation::CGPoint::new(0.0, 0.0),
            objc2_core_foundation::CGSize::new(0.25, 0.25),
        );
        let f = to_face_box(b, 0.7, (1152, 463, 768, 617));
        let (w, h) = (192.0, 154.25);
        let (cx, cy) = (1152.0 + w / 2.0, 463.0 + 617.0 - h / 2.0 - BOX_SHIFT_UP * h);
        assert!((f.w - w * BOX_SCALE_W).abs() < 1e-3);
        assert!((f.h - h * BOX_SCALE_H).abs() < 1e-3);
        assert!((f.x + f.w / 2.0 - cx).abs() < 1e-3);
        assert!((f.y + f.h / 2.0 - cy).abs() < 1e-3);
        assert_eq!(f.source, Source::Vision);
    }

    #[test]
    fn merges_duplicate_boxes() {
        let b = |x: f32, score: f32| FaceBox {
            x,
            y: 0.0,
            w: 100.0,
            h: 100.0,
            score,
            source: Source::Vision,
            ..Default::default()
        };
        let merged = merge_overlapping(vec![b(0.0, 0.6), b(10.0, 0.8), b(300.0, 0.7)]);
        assert_eq!(merged.len(), 2);
        assert_eq!((merged[0].x, merged[0].w, merged[0].score), (0.0, 110.0, 0.8));
        assert_eq!(merged[1].x, 300.0);
    }

    #[test]
    fn runs_on_blank_frame() {
        let (w, h) = (640u32, 360u32);
        let data = vec![0u8; (w * h * 3) as usize];
        let mut det = Vision::new(w, h).unwrap();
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
