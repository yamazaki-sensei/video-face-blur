//! 顔領域へのぼかし(ガウス / モザイク)。フレームはその場で書き換え、顔の部分だけを処理する。

use std::collections::HashMap;

use fast_image_resize::images::{Image, ImageRef};
use fast_image_resize::{FilterType, PixelType, ResizeAlg, ResizeOptions, Resizer};

use std::ops::Range;

use crate::detector::{FaceBox, Source};
use crate::interval::TimeRange;

#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum Mode {
    /// ガウスぼかし
    Gaussian,
    /// モザイク
    Mosaic,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum Shape {
    /// 楕円(ふちをなめらかにする)
    Ellipse,
    /// 矩形
    Rect,
}

#[derive(Debug, Clone)]
pub struct BlurOptions {
    pub mode: Mode,
    pub strength: f32,
    pub padding: f32,
    pub shape: Shape,
}

impl Default for BlurOptions {
    fn default() -> Self {
        Self {
            mode: Mode::Gaussian,
            strength: 1.0,
            padding: 0.25,
            shape: Shape::Ellipse,
        }
    }
}

/// 利用者が画面で指定した円形のぼかし。中心と半径はフレームの px、時間は秒の区間 [start, end)
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ManualBlur {
    pub x: f32,
    pub y: f32,
    pub radius: f32,
    pub start: f64,
    pub end: f64,
}

impl ManualBlur {
    /// ぼかすフレーム番号の範囲。--ignore と同じく、時刻 i / fps が区間に入るフレーム
    pub fn frames(&self, fps: f64) -> Range<u64> {
        TimeRange {
            start: self.start,
            end: Some(self.end),
        }
        .to_frames(fps)
    }

    /// 円に外接する正方形。Source::Manual なので padding で広げず、楕円のマスクで円になる
    pub fn face_box(&self) -> FaceBox {
        FaceBox {
            x: self.x - self.radius,
            y: self.y - self.radius,
            w: self.radius * 2.0,
            h: self.radius * 2.0,
            score: 1.0,
            source: Source::Manual,
            ..Default::default()
        }
    }
}

/// 矩形を padding(割合)だけ広げた整数矩形 (x0, y0, x1, y1)。画面からはみ出してもよい
fn expand_box_unclipped(b: &FaceBox, padding: f32) -> (i64, i64, i64, i64) {
    // YuNet の矩形は額・顎がやや切れるので、縦方向を少し多めに広げる
    let (px, py) = (b.w * padding, b.h * padding * 1.2);
    (
        (b.x - px).floor() as i64,
        (b.y - py).floor() as i64,
        (b.x + b.w + px).ceil() as i64,
        (b.y + b.h + py).ceil() as i64,
    )
}

/// 矩形を padding(割合)だけ広げ、画面内に収めた整数矩形 (x0, y0, x1, y1) を返す。
pub fn expand_box(b: &FaceBox, padding: f32, width: u32, height: u32) -> Option<(u32, u32, u32, u32)> {
    let (x0, y0, x1, y1) = expand_box_unclipped(b, padding);
    let (x0, y0) = (x0.max(0), y0.max(0));
    let (x1, y1) = (x1.min(width as i64), y1.min(height as i64));
    if x1 - x0 < 2 || y1 - y0 < 2 {
        return None;
    }
    Some((x0 as u32, y0 as u32, x1 as u32, y1 as u32))
}

fn odd(n: f32) -> usize {
    let n = (n as i64).max(3) as usize;
    if n % 2 == 1 { n } else { n + 1 }
}

/// OpenCV の BORDER_REFLECT_101 (…cb|abcd|cb…)
fn reflect101(i: isize, n: usize) -> usize {
    if n == 1 {
        return 0;
    }
    let period = 2 * (n as isize - 1);
    let m = i.rem_euclid(period);
    (if m < n as isize { m } else { period - m }) as usize
}

/// OpenCV の getGaussianKernel(k, sigma=0) と同じ係数
fn gaussian_kernel(k: usize) -> Vec<f32> {
    let sigma = 0.3 * ((k as f64 - 1.0) * 0.5 - 1.0) + 0.8;
    let c = (k / 2) as f64;
    let mut w: Vec<f64> = (0..k)
        .map(|i| (-((i as f64 - c).powi(2)) / (2.0 * sigma * sigma)).exp())
        .collect();
    let sum: f64 = w.iter().sum();
    w.iter_mut().for_each(|v| *v /= sum);
    w.into_iter().map(|v| v as f32).collect()
}

/// ch チャンネル interleaved の f32 画像に分離型ガウスをかける。
fn gaussian_blur(img: &mut [f32], w: usize, h: usize, ch: usize, k: usize, tmp: &mut Vec<f32>) {
    let kernel = gaussian_kernel(k);
    let r = (k / 2) as isize;
    tmp.clear();
    tmp.resize(img.len(), 0.0);
    // 横方向
    for y in 0..h {
        let row = &img[y * w * ch..(y + 1) * w * ch];
        let out = &mut tmp[y * w * ch..(y + 1) * w * ch];
        for x in 0..w {
            for c in 0..ch {
                let mut acc = 0.0;
                for (j, kv) in kernel.iter().enumerate() {
                    let sx = reflect101(x as isize + j as isize - r, w);
                    acc += kv * row[sx * ch + c];
                }
                out[x * ch + c] = acc;
            }
        }
    }
    // 縦方向
    for y in 0..h {
        for (j, kv) in kernel.iter().enumerate() {
            let sy = reflect101(y as isize + j as isize - r, h);
            let src = &tmp[sy * w * ch..(sy + 1) * w * ch];
            let dst = &mut img[y * w * ch..(y + 1) * w * ch];
            if j == 0 {
                dst.iter_mut().zip(src).for_each(|(d, s)| *d = kv * s);
            } else {
                dst.iter_mut().zip(src).for_each(|(d, s)| *d += kv * s);
            }
        }
    }
}

/// 楕円マスク (0〜255)。ガウスのときはふちをなめらかにする。
fn ellipse_mask(w: usize, h: usize, feather: bool) -> Vec<u8> {
    let (cx, cy) = ((w / 2) as f32, (h / 2) as f32);
    let (ax, ay) = ((w / 2).max(1) as f32, (h / 2).max(1) as f32);
    let mut m: Vec<f32> = Vec::with_capacity(w * h);
    for y in 0..h {
        for x in 0..w {
            let dx = (x as f32 - cx) / ax;
            let dy = (y as f32 - cy) / ay;
            m.push(if dx * dx + dy * dy <= 1.0 { 1.0 } else { 0.0 });
        }
    }
    if feather {
        let k = odd(w.min(h) as f32 * 0.15);
        let mut tmp = Vec::new();
        gaussian_blur(&mut m, w, h, 1, k, &mut tmp);
        // 中心部は完全に覆い、ふちだけなめらかにする
        m.iter_mut().for_each(|v| *v = (*v * 1.6).clamp(0.0, 1.0));
    }
    m.into_iter().map(|v| (v * 255.0).round() as u8).collect()
}

/// 画面で切れる前の矩形 (w x h) と、その中で画面内に残った部分の左上 (dx, dy)
#[derive(Debug, Clone, Copy)]
struct MaskWindow {
    w: usize,
    h: usize,
    dx: usize,
    dy: usize,
}

/// ぼかし処理。リサイズ用のバッファとマスクを使い回す。
pub struct Blurrer {
    opts: BlurOptions,
    resizer: Resizer,
    masks: HashMap<(usize, usize), Vec<u8>>,
    tmp: Vec<f32>,
}

impl Blurrer {
    pub fn new(opts: BlurOptions) -> Self {
        Self {
            opts,
            resizer: Resizer::new(),
            masks: HashMap::new(),
            tmp: Vec::new(),
        }
    }

    fn resize(&mut self, src: &[u8], sw: usize, sh: usize, dw: usize, dh: usize, alg: ResizeAlg) -> Vec<u8> {
        let src = ImageRef::new(sw as u32, sh as u32, src, PixelType::U8x3).expect("buffer size");
        let mut dst = Image::new(dw as u32, dh as u32, PixelType::U8x3);
        self.resizer
            .resize(&src, &mut dst, &ResizeOptions::new().resize_alg(alg))
            .expect("same pixel type");
        dst.into_vec()
    }

    /// patch (pw x ph, BGR) をぼかした画像を返す。
    fn blurred_patch(&mut self, patch: &[u8], pw: usize, ph: usize) -> Vec<u8> {
        let size = pw.min(ph);
        let area = ResizeAlg::Convolution(FilterType::Box);
        match self.opts.mode {
            Mode::Mosaic => {
                // strength が大きいほどブロックが粗くなる(顔の短辺あたりのブロック数 ≈ 8 / strength)。
                // これより細かいと、小さい顔では個人が識別できてしまう
                let blocks = (8.0 / self.opts.strength.max(0.1)).round().max(2.0);
                let bw = ((pw as f32 * blocks / size as f32).round() as usize).max(1);
                let bh = ((ph as f32 * blocks / size as f32).round() as usize).max(1);
                let small = self.resize(patch, pw, ph, bw, bh, area);
                // INTER_NEAREST で拡大
                let mut out = vec![0u8; pw * ph * 3];
                for y in 0..ph {
                    let sy = y * bh / ph;
                    for x in 0..pw {
                        let sx = x * bw / pw;
                        out[(y * pw + x) * 3..][..3].copy_from_slice(&small[(sy * bw + sx) * 3..][..3]);
                    }
                }
                out
            }
            Mode::Gaussian => {
                // カーネルを顔サイズに比例させる。一度縮小してからぼかすと大きな顔でも速く、強くかかる
                let factor = if size >= 64 { 4 } else { 1 };
                let (sw, sh) = ((pw / factor).max(1), (ph / factor).max(1));
                let small = if factor == 1 {
                    patch.to_vec()
                } else {
                    self.resize(patch, pw, ph, sw, sh, area)
                };
                let k = odd(sw.min(sh) as f32 * 0.5 * self.opts.strength);
                let mut f: Vec<f32> = small.iter().map(|&v| v as f32).collect();
                let mut tmp = std::mem::take(&mut self.tmp);
                gaussian_blur(&mut f, sw, sh, 3, k, &mut tmp);
                gaussian_blur(&mut f, sw, sh, 3, k, &mut tmp);
                self.tmp = tmp;
                let small: Vec<u8> = f.iter().map(|&v| v.round().clamp(0.0, 255.0) as u8).collect();
                self.resize(&small, sw, sh, pw, ph, ResizeAlg::Convolution(FilterType::Bilinear))
            }
        }
    }

    fn mask(&mut self, w: usize, h: usize) -> &[u8] {
        if self.masks.len() > 256 {
            self.masks.clear();
        }
        let feather = self.opts.mode == Mode::Gaussian;
        self.masks.entry((w, h)).or_insert_with(|| ellipse_mask(w, h, feather))
    }

    /// frame (width x height, BGR) の顔領域をその場でぼかす。
    pub fn apply(&mut self, frame: &mut [u8], width: u32, height: u32, boxes: &[FaceBox]) {
        let stride = width as usize * 3;
        // 元フレームからぼかすことで、重なった顔が二重処理で崩れないようにする
        let patches: Vec<_> = boxes
            .iter()
            .filter_map(|b| {
                let padding = if matches!(b.source, Source::Manual | Source::Template) {
                    0.0
                } else {
                    self.opts.padding
                };
                // 画面の端で切れても楕円(手動なら円)の形を保つため、マスクは切る前の大きさで作る
                let full = expand_box_unclipped(b, padding);
                expand_box(b, padding, width, height).map(|clipped| (clipped, full))
            })
            .map(|((x0, y0, x1, y1), (fx0, fy0, fx1, fy1))| {
                let (x0, y0, x1, y1) = (x0 as usize, y0 as usize, x1 as usize, y1 as usize);
                let mut patch = Vec::with_capacity((x1 - x0) * (y1 - y0) * 3);
                for y in y0..y1 {
                    patch.extend_from_slice(&frame[y * stride + x0 * 3..y * stride + x1 * 3]);
                }
                let full = MaskWindow {
                    w: (fx1 - fx0) as usize,
                    h: (fy1 - fy0) as usize,
                    dx: (x0 as i64 - fx0) as usize,
                    dy: (y0 as i64 - fy0) as usize,
                };
                (x0, y0, x1 - x0, y1 - y0, patch, full)
            })
            .collect();

        for (x0, y0, pw, ph, patch, full) in patches {
            let blurred = self.blurred_patch(&patch, pw, ph);
            if self.opts.shape == Shape::Rect {
                for y in 0..ph {
                    let row = (y0 + y) * stride + x0 * 3;
                    frame[row..row + pw * 3].copy_from_slice(&blurred[y * pw * 3..(y + 1) * pw * 3]);
                }
                continue;
            }
            let mask = self.mask(full.w, full.h);
            for y in 0..ph {
                let row = (y0 + y) * stride + x0 * 3;
                let dst = &mut frame[row..row + pw * 3];
                let src = &blurred[y * pw * 3..(y + 1) * pw * 3];
                let mrow = (full.dy + y) * full.w + full.dx;
                let m = &mask[mrow..mrow + pw];
                for ((d, s), &a) in dst.as_chunks_mut::<3>().0.iter_mut().zip(src.as_chunks::<3>().0).zip(m) {
                    let a = a as u32;
                    if a == 0 {
                        continue;
                    }
                    for (d, &s) in d.iter_mut().zip(s) {
                        *d = ((s as u32 * a + *d as u32 * (255 - a) + 127) / 255) as u8;
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noise(w: usize, h: usize) -> Vec<u8> {
        // 決定的な疑似乱数 (xorshift)
        let mut s: u32 = 0x1234_5678;
        (0..w * h * 3)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                (s >> 24) as u8
            })
            .collect()
    }

    #[test]
    fn changes_only_face_region() {
        let (w, h) = (300usize, 200usize);
        for mode in [Mode::Gaussian, Mode::Mosaic] {
            for shape in [Shape::Ellipse, Shape::Rect] {
                let frame = noise(w, h);
                let mut out = frame.clone();
                let mut blur = Blurrer::new(BlurOptions {
                    mode,
                    shape,
                    padding: 0.0,
                    ..Default::default()
                });
                blur.apply(
                    &mut out,
                    w as u32,
                    h as u32,
                    &[FaceBox {
                        x: 100.0,
                        y: 50.0,
                        w: 60.0,
                        h: 80.0,
                        ..Default::default()
                    }],
                );
                // 顔の中心は大きく変わる
                let mut diff = 0u64;
                for y in 80..100 {
                    for x in 120..140 {
                        for c in 0..3 {
                            let i = (y * w + x) * 3 + c;
                            diff += (out[i] as i32 - frame[i] as i32).unsigned_abs() as u64;
                        }
                    }
                }
                assert!(diff as f64 / (20.0 * 20.0 * 3.0) > 30.0, "{mode:?} {shape:?}");
                // 顔の外は変わらない
                assert_eq!(out[..40 * w * 3], frame[..40 * w * 3]);
                for y in 0..h {
                    assert_eq!(out[y * w * 3..(y * w + 90) * 3], frame[y * w * 3..(y * w + 90) * 3]);
                }
            }
        }
    }

    #[test]
    fn handles_boxes_outside_frame() {
        let mut frame = vec![0u8; 100 * 100 * 3];
        let boxes = [
            FaceBox {
                x: -50.0,
                y: -50.0,
                w: 70.0,
                h: 70.0,
                ..Default::default()
            },
            FaceBox {
                x: 90.0,
                y: 90.0,
                w: 50.0,
                h: 50.0,
                ..Default::default()
            },
            FaceBox {
                x: 500.0,
                y: 500.0,
                w: 10.0,
                h: 10.0,
                ..Default::default()
            },
        ];
        Blurrer::new(BlurOptions::default()).apply(&mut frame, 100, 100, &boxes);
    }

    #[test]
    fn strong_blur_on_tiny_and_huge_faces() {
        let (w, h) = (400usize, 300usize);
        let mut frame = noise(w, h);
        let boxes = [
            FaceBox {
                x: 10.0,
                y: 10.0,
                w: 3.0,
                h: 3.0,
                ..Default::default()
            },
            FaceBox {
                x: 0.0,
                y: 0.0,
                w: 400.0,
                h: 300.0,
                ..Default::default()
            },
        ];
        for mode in [Mode::Gaussian, Mode::Mosaic] {
            Blurrer::new(BlurOptions {
                mode,
                strength: 5.0,
                ..Default::default()
            })
            .apply(&mut frame, 400, 300, &boxes);
        }
    }

    #[test]
    fn manual_blur_is_a_circle_without_padding() {
        let (w, h) = (200usize, 200usize);
        let original = noise(w, h);
        let mut frame = original.clone();
        let m = ManualBlur {
            x: 100.0,
            y: 100.0,
            radius: 40.0,
            start: 0.0,
            end: 1.0,
        };
        Blurrer::new(BlurOptions::default()).apply(&mut frame, w as u32, h as u32, &[m.face_box()]);
        let changed = |x: usize, y: usize| (0..3).any(|c| frame[(y * w + x) * 3 + c] != original[(y * w + x) * 3 + c]);
        assert!(changed(100, 100), "中心はぼける");
        assert!(
            !changed(100, 145) && !changed(145, 100),
            "半径の外 (padding で広げない)"
        );
        // 外接する正方形の中でも、角 (中心から 51px) は円の外。ふちのぼかしは 6px までしか広がらない
        assert!(!changed(136, 136), "正方形の角は円の外");
    }

    #[test]
    fn manual_blur_stays_a_circle_at_the_frame_edge() {
        let (w, h) = (200usize, 200usize);
        let original = noise(w, h);
        let mut frame = original.clone();
        // 中心が左端から 10px。円の左側 30px は画面の外
        let m = ManualBlur {
            x: 10.0,
            y: 100.0,
            radius: 40.0,
            start: 0.0,
            end: 1.0,
        };
        Blurrer::new(BlurOptions::default()).apply(&mut frame, w as u32, h as u32, &[m.face_box()]);
        let changed = |x: usize, y: usize| (0..3).any(|c| frame[(y * w + x) * 3 + c] != original[(y * w + x) * 3 + c]);
        // 中心から 31px。切れた 50x80 の矩形に楕円をはめると、この点は外になる
        assert!(changed(2, 130), "円の内側は画面の端でもぼける");
        assert!(changed(2, 70), "上下対称");
        assert!(!changed(10, 147) && !changed(10, 53), "半径の外");
    }

    #[test]
    fn manual_blur_frames_follow_tenths_of_a_second() {
        let m = ManualBlur {
            x: 0.0,
            y: 0.0,
            radius: 1.0,
            start: 1.2,
            end: 1.5,
        };
        assert_eq!(m.frames(30.0), 36..45);
        assert_eq!(m.frames(30000.0 / 1001.0), 36..45);
    }

    #[test]
    fn expand_box_clips_to_frame() {
        let b = |x, y| FaceBox {
            x,
            y,
            w: 10.0,
            h: 10.0,
            ..Default::default()
        };
        assert_eq!(expand_box(&b(0.0, 0.0), 0.5, 100, 100), Some((0, 0, 15, 16)));
        assert_eq!(expand_box(&b(200.0, 200.0), 0.25, 100, 100), None);
    }

    #[test]
    fn reflect101_matches_opencv() {
        let idx: Vec<usize> = (-3..7).map(|i| reflect101(i, 4)).collect();
        assert_eq!(idx, vec![3, 2, 1, 0, 1, 2, 3, 2, 1, 0]);
        assert_eq!(reflect101(-100, 3), reflect101(-100 + 4 * 25, 3));
    }

    #[test]
    fn gaussian_kernel_sums_to_one() {
        for k in [3, 5, 31] {
            let s: f32 = gaussian_kernel(k).iter().sum();
            assert!((s - 1.0).abs() < 1e-5);
        }
    }
}
