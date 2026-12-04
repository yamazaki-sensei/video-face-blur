//! SIFT (Lowe 2004) の特徴点と記述子。
//!
//! OpenCV の `cv::SIFT` (modules/features2d/src/sift.dispatch.cpp, sift.simd.hpp) と同じ手順・既定値で実装する:
//! 画像を 2 倍に拡大してからガウシアンピラミッドと DoG を作り、極値を 3 次元の 2 次近似で詰め、
//! コントラストと縁らしさで絞り込んでから、向きのヒストグラムと 4x4x8 の記述子を計算する。
//! 小さく映った物 (動画の中のメーターなど) の細かい特徴を拾うため、2 倍の拡大は省かない。

use std::thread;

/// 1 オクターブあたりの層の数
const LAYERS: usize = 3;
const SIGMA: f32 = 1.6;
/// 入力画像がもともと持っているぼけ
const INIT_SIGMA: f32 = 0.5;
const CONTRAST_THRESHOLD: f32 = 0.04;
const EDGE_THRESHOLD: f32 = 10.0;
const IMG_BORDER: usize = 5;
const MAX_INTERP_STEPS: usize = 5;
const ORI_HIST_BINS: usize = 36;
const ORI_SIG_FCTR: f32 = 1.5;
const ORI_RADIUS: f32 = 3.0 * ORI_SIG_FCTR;
const ORI_PEAK_RATIO: f32 = 0.8;
const DESCR_WIDTH: usize = 4;
const DESCR_HIST_BINS: usize = 8;
const DESCR_SCL_FCTR: f32 = 3.0;
const DESCR_MAG_THR: f32 = 0.2;
const INT_DESCR_FCTR: f32 = 512.0;
pub const DESC_LEN: usize = DESCR_WIDTH * DESCR_WIDTH * DESCR_HIST_BINS;

/// 濃淡画像 (0〜255 の f32)
#[derive(Clone)]
pub struct Gray {
    pub w: usize,
    pub h: usize,
    pub data: Vec<f32>,
}

impl Gray {
    pub fn new(w: usize, h: usize) -> Self {
        Self {
            w,
            h,
            data: vec![0.0; w * h],
        }
    }

    /// 8bit の濃淡画像から作る
    pub fn from_u8(w: usize, h: usize, data: &[u8]) -> Self {
        Self {
            w,
            h,
            data: data.iter().map(|&v| v as f32).collect(),
        }
    }

    /// BGR (H, W, 3) の画像のうち (x, y, w, h) の範囲を、OpenCV の COLOR_BGR2GRAY と同じ重みで濃淡にする
    pub fn from_bgr_region(bgr: &[u8], stride_w: usize, x: usize, y: usize, w: usize, h: usize) -> Self {
        let mut data = Vec::with_capacity(w * h);
        for row in y..y + h {
            let line = &bgr[(row * stride_w + x) * 3..(row * stride_w + x + w) * 3];
            data.extend(
                line.as_chunks::<3>()
                    .0
                    .iter()
                    .map(|&[b, g, r]| (0.114 * b as f32 + 0.587 * g as f32 + 0.299 * r as f32).round()),
            );
        }
        Self { w, h, data }
    }

    #[inline]
    fn at(&self, r: usize, c: usize) -> f32 {
        self.data[r * self.w + c]
    }
}

/// 特徴点の位置 (画像の座標) と記述子
#[derive(Clone, Default)]
pub struct Features {
    pub points: Vec<[f32; 2]>,
    pub descriptors: Vec<[f32; DESC_LEN]>,
}

impl Features {
    pub fn len(&self) -> usize {
        self.points.len()
    }

    pub fn is_empty(&self) -> bool {
        self.points.is_empty()
    }
}

fn threads() -> usize {
    thread::available_parallelism().map_or(1, |n| n.get()).min(8)
}

/// out の行を threads() 個に分けて、f(先頭の行, その行たち) を並列に呼ぶ
fn par_rows(out: &mut [f32], w: usize, f: impl Fn(usize, &mut [f32]) + Sync) {
    let h = out.len() / w.max(1);
    let n = threads().min(h.max(1));
    let rows_per = h.div_ceil(n).max(1);
    if n <= 1 || out.len() < 64 * 1024 {
        f(0, out);
        return;
    }
    thread::scope(|s| {
        for (i, chunk) in out.chunks_mut(rows_per * w).enumerate() {
            let f = &f;
            s.spawn(move || f(i * rows_per, chunk));
        }
    });
}

/// 0..n を threads() 個に分けて f を並列に呼び、結果をつなげる
fn par_collect<T: Send>(n: usize, f: impl Fn(std::ops::Range<usize>) -> Vec<T> + Sync) -> Vec<T> {
    let parts = threads().min(n.max(1));
    if parts <= 1 || n < 16 {
        return f(0..n);
    }
    let per = n.div_ceil(parts);
    thread::scope(|s| {
        let handles: Vec<_> = (0..n)
            .step_by(per)
            .map(|start| {
                let f = &f;
                s.spawn(move || f(start..(start + per).min(n)))
            })
            .collect();
        handles
            .into_iter()
            .flat_map(|h| h.join().expect("SIFT のスレッドが落ちました"))
            .collect()
    })
}

/// BORDER_REFLECT_101 の添字
#[inline]
fn reflect(i: isize, n: usize) -> usize {
    let n = n as isize;
    if n == 1 {
        return 0;
    }
    let mut i = i;
    loop {
        if i < 0 {
            i = -i;
        } else if i >= n {
            i = 2 * n - 2 - i;
        } else {
            return i as usize;
        }
    }
}

fn gaussian_kernel(sigma: f32) -> Vec<f32> {
    // OpenCV の GaussianBlur (CV_32F) と同じ大きさ: ksize = round(sigma * 8 + 1) | 1
    let ksize = ((sigma * 8.0 + 1.0).round() as usize) | 1;
    let r = (ksize / 2) as isize;
    let mut k: Vec<f32> = (-r..=r)
        .map(|i| (-(i * i) as f32 / (2.0 * sigma * sigma)).exp())
        .collect();
    let sum: f32 = k.iter().sum();
    k.iter_mut().for_each(|v| *v /= sum);
    k
}

fn gaussian_blur(src: &Gray, sigma: f32) -> Gray {
    let k = gaussian_kernel(sigma);
    let r = k.len() / 2;
    let (w, h) = (src.w, src.h);

    // 横方向: 行を折り返しで広げ、カーネルの係数ごとに行全体へ足し込む (ベクトル化しやすい形)
    let mut tmp = Gray::new(w, h);
    par_rows(&mut tmp.data, w, |y0, out| {
        let mut padded = vec![0.0f32; w + 2 * r];
        for (dy, orow) in out.chunks_mut(w).enumerate() {
            let srow = &src.data[(y0 + dy) * w..(y0 + dy + 1) * w];
            for (i, p) in padded.iter_mut().enumerate() {
                *p = srow[reflect(i as isize - r as isize, w)];
            }
            orow.fill(0.0);
            for (j, &kj) in k.iter().enumerate() {
                for (o, &p) in orow.iter_mut().zip(&padded[j..j + w]) {
                    *o += kj * p;
                }
            }
        }
    });

    // 縦方向
    let mut dst = Gray::new(w, h);
    par_rows(&mut dst.data, w, |y0, out| {
        for (dy, orow) in out.chunks_mut(w).enumerate() {
            let y = (y0 + dy) as isize;
            orow.fill(0.0);
            for (j, &kj) in k.iter().enumerate() {
                let sy = reflect(y + j as isize - r as isize, h);
                for (o, &p) in orow.iter_mut().zip(&tmp.data[sy * w..(sy + 1) * w]) {
                    *o += kj * p;
                }
            }
        }
    });
    dst
}

/// OpenCV の resize (INTER_LINEAR) で 2 倍にする
fn upsample2(src: &Gray) -> Gray {
    let (w, h) = (src.w * 2, src.h * 2);
    let coord = |d: usize, n: usize| -> (usize, usize, f32) {
        let f = (d as f32 + 0.5) * 0.5 - 0.5;
        let s = f.floor();
        let frac = f - s;
        if s < 0.0 {
            (0, 0, 0.0)
        } else if s as usize >= n - 1 {
            (n - 1, n - 1, 0.0)
        } else {
            (s as usize, s as usize + 1, frac)
        }
    };
    let xs: Vec<_> = (0..w).map(|x| coord(x, src.w)).collect();
    let mut dst = Gray::new(w, h);
    par_rows(&mut dst.data, w, |y0, out| {
        for (dy, orow) in out.chunks_mut(w).enumerate() {
            let (y_a, y_b, fy) = coord(y0 + dy, src.h);
            for (o, &(x_a, x_b, fx)) in orow.iter_mut().zip(&xs) {
                let top = src.at(y_a, x_a) * (1.0 - fx) + src.at(y_a, x_b) * fx;
                let bottom = src.at(y_b, x_a) * (1.0 - fx) + src.at(y_b, x_b) * fx;
                *o = top * (1.0 - fy) + bottom * fy;
            }
        }
    });
    dst
}

/// OpenCV の resize (INTER_NEAREST) で半分にする
fn downsample2(src: &Gray) -> Gray {
    let (w, h) = (src.w / 2, src.h / 2);
    let mut dst = Gray::new(w, h);
    for y in 0..h {
        for x in 0..w {
            dst.data[y * w + x] = src.at(y * 2, x * 2);
        }
    }
    dst
}

fn subtract(a: &Gray, b: &Gray) -> Gray {
    Gray {
        w: a.w,
        h: a.h,
        data: a.data.iter().zip(&b.data).map(|(x, y)| x - y).collect(),
    }
}

/// 極値を詰めた結果 (オクターブ内の座標)
struct Keypoint {
    layer: usize,
    /// オクターブ内の座標
    x: f32,
    y: f32,
    /// オクターブ内でのスケール (sigma * 2^((layer + xi) / LAYERS))
    scale: f32,
    /// 向き (度)。OpenCV の KeyPoint::angle と同じく 360 - 勾配の向き
    angle: f32,
}

/// 画像の SIFT 特徴を求める
pub fn detect_and_compute(img: &Gray) -> Features {
    let mut features = Features::default();
    if img.w < 8 || img.h < 8 {
        return features;
    }
    let base = {
        let up = upsample2(img);
        let sig_diff = (SIGMA * SIGMA - INIT_SIGMA * INIT_SIGMA * 4.0).max(0.01).sqrt();
        gaussian_blur(&up, sig_diff)
    };
    let n_octaves = (((base.w.min(base.h)) as f32).log2() - 2.0).round().max(1.0) as usize;

    // 各層のぼかしの差分
    let mut sig = [0.0f32; LAYERS + 3];
    sig[0] = SIGMA;
    let k = 2f32.powf(1.0 / LAYERS as f32);
    for (i, s) in sig.iter_mut().enumerate().skip(1) {
        let prev = k.powi(i as i32 - 1) * SIGMA;
        let total = prev * k;
        *s = (total * total - prev * prev).sqrt();
    }

    let mut first = Some(base);
    for octave in 0..n_octaves {
        let Some(g0) = first.take() else { break };
        if g0.w <= IMG_BORDER * 2 + 2 || g0.h <= IMG_BORDER * 2 + 2 {
            break;
        }
        let mut gauss = Vec::with_capacity(LAYERS + 3);
        gauss.push(g0);
        for s in &sig[1..] {
            let next = gaussian_blur(gauss.last().expect("層がある"), *s);
            gauss.push(next);
        }
        let dog: Vec<Gray> = gauss.windows(2).map(|p| subtract(&p[1], &p[0])).collect();

        let keypoints = find_keypoints(&gauss, &dog);
        let descriptors = par_collect(keypoints.len(), |range| {
            keypoints[range]
                .iter()
                .map(|kp| descriptor(&gauss[kp.layer], kp))
                .collect()
        });
        // オクターブ 0 は 2 倍に拡大した画像なので、元画像の座標は 2^octave / 2 倍
        let to_image = 2f32.powi(octave as i32) * 0.5;
        features
            .points
            .extend(keypoints.iter().map(|kp| [kp.x * to_image, kp.y * to_image]));
        features.descriptors.extend(descriptors);

        first = Some(downsample2(&gauss[LAYERS]));
    }
    features
}

fn find_keypoints(gauss: &[Gray], dog: &[Gray]) -> Vec<Keypoint> {
    let (w, h) = (dog[0].w, dog[0].h);
    let threshold = (0.5 * CONTRAST_THRESHOLD / LAYERS as f32 * 255.0).floor();
    let rows = h - 2 * IMG_BORDER;
    par_collect(rows, |range| {
        let mut out = Vec::new();
        for layer in 1..=LAYERS {
            let (prev, cur, next) = (&dog[layer - 1], &dog[layer], &dog[layer + 1]);
            for r in range.clone().map(|i| i + IMG_BORDER) {
                for c in IMG_BORDER..w - IMG_BORDER {
                    let val = cur.at(r, c);
                    if val.abs() <= threshold || !is_extremum(prev, cur, next, r, c, val) {
                        continue;
                    }
                    let Some((layer, r, c, xs)) = refine(dog, layer, r, c) else {
                        continue;
                    };
                    let scale = SIGMA * 2f32.powf((layer as f32 + xs[2]) / LAYERS as f32);
                    let img = &gauss[layer];
                    let hist = orientation_hist(img, r, c, (ORI_RADIUS * scale).round() as isize, ORI_SIG_FCTR * scale);
                    let omax = hist.iter().copied().fold(0.0f32, f32::max);
                    let mag_thr = omax * ORI_PEAK_RATIO;
                    for j in 0..ORI_HIST_BINS {
                        let l = (j + ORI_HIST_BINS - 1) % ORI_HIST_BINS;
                        let r2 = (j + 1) % ORI_HIST_BINS;
                        if hist[j] > hist[l] && hist[j] > hist[r2] && hist[j] >= mag_thr {
                            let mut bin = j as f32 + 0.5 * (hist[l] - hist[r2]) / (hist[l] - 2.0 * hist[j] + hist[r2]);
                            if bin < 0.0 {
                                bin += ORI_HIST_BINS as f32;
                            } else if bin >= ORI_HIST_BINS as f32 {
                                bin -= ORI_HIST_BINS as f32;
                            }
                            let mut angle = 360.0 - 360.0 / ORI_HIST_BINS as f32 * bin;
                            if (angle - 360.0).abs() < f32::EPSILON {
                                angle = 0.0;
                            }
                            out.push(Keypoint {
                                layer,
                                x: c as f32 + xs[0],
                                y: r as f32 + xs[1],
                                scale,
                                angle,
                            });
                        }
                    }
                }
            }
        }
        out
    })
}

#[inline]
fn is_extremum(prev: &Gray, cur: &Gray, next: &Gray, r: usize, c: usize, val: f32) -> bool {
    let w = cur.w;
    let i = r * w + c;
    let offsets = [
        -(w as isize) - 1,
        -(w as isize),
        -(w as isize) + 1,
        -1,
        0,
        1,
        w as isize - 1,
        w as isize,
        w as isize + 1,
    ];
    let at = |img: &Gray, o: isize| img.data[(i as isize + o) as usize];
    if val > 0.0 {
        offsets
            .iter()
            .all(|&o| val >= at(prev, o) && val >= at(next, o) && (o == 0 || val >= at(cur, o)))
    } else {
        offsets
            .iter()
            .all(|&o| val <= at(prev, o) && val <= at(next, o) && (o == 0 || val <= at(cur, o)))
    }
}

/// 1 次・2 次微分 (OpenCV と同じく 0〜1 の明るさに換算した値)
fn derivatives(dog: &[Gray], layer: usize, r: usize, c: usize) -> ([f32; 3], [[f32; 3]; 3]) {
    let img_scale = 1.0 / 255.0;
    let deriv = img_scale * 0.5;
    let second = img_scale;
    let cross = img_scale * 0.25;
    let (p, cur, n) = (&dog[layer - 1], &dog[layer], &dog[layer + 1]);
    let d = [
        (cur.at(r, c + 1) - cur.at(r, c - 1)) * deriv,
        (cur.at(r + 1, c) - cur.at(r - 1, c)) * deriv,
        (n.at(r, c) - p.at(r, c)) * deriv,
    ];
    let v2 = cur.at(r, c) * 2.0;
    let dxx = (cur.at(r, c + 1) + cur.at(r, c - 1) - v2) * second;
    let dyy = (cur.at(r + 1, c) + cur.at(r - 1, c) - v2) * second;
    let dss = (n.at(r, c) + p.at(r, c) - v2) * second;
    let dxy = (cur.at(r + 1, c + 1) - cur.at(r + 1, c - 1) - cur.at(r - 1, c + 1) + cur.at(r - 1, c - 1)) * cross;
    let dxs = (n.at(r, c + 1) - n.at(r, c - 1) - p.at(r, c + 1) + p.at(r, c - 1)) * cross;
    let dys = (n.at(r + 1, c) - n.at(r - 1, c) - p.at(r + 1, c) + p.at(r - 1, c)) * cross;
    (d, [[dxx, dxy, dxs], [dxy, dyy, dys], [dxs, dys, dss]])
}

/// 3x3 の連立方程式 h x = d を解く。解けなければ 0
fn solve3(h: [[f32; 3]; 3], d: [f32; 3]) -> [f32; 3] {
    let m = h.map(|r| r.map(f64::from));
    let det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    if det.abs() < 1e-30 {
        return [0.0; 3];
    }
    let col = |i: usize| {
        let mut a = m;
        for (row, &v) in a.iter_mut().zip(&d) {
            row[i] = v as f64;
        }
        a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1]) - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
            + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0])
    };
    [(col(0) / det) as f32, (col(1) / det) as f32, (col(2) / det) as f32]
}

/// 極値の位置を 2 次近似で詰め、コントラストが低いものと縁にあるものを捨てる。
/// (層, 行, 列, [列・行・層方向のずれ]) を返す
fn refine(dog: &[Gray], layer: usize, r: usize, c: usize) -> Option<(usize, usize, usize, [f32; 3])> {
    let (w, h) = (dog[0].w, dog[0].h);
    let (mut layer, mut r, mut c) = (layer as isize, r as isize, c as isize);
    let mut x = [0.0f32; 3];
    let mut step = 0;
    while step < MAX_INTERP_STEPS {
        let (d, hess) = derivatives(dog, layer as usize, r as usize, c as usize);
        let s = solve3(hess, d);
        x = [-s[0], -s[1], -s[2]];
        if x.iter().all(|v| v.abs() < 0.5) {
            break;
        }
        if x.iter().any(|v| v.abs() > (i32::MAX / 3) as f32) {
            return None;
        }
        c += x[0].round() as isize;
        r += x[1].round() as isize;
        layer += x[2].round() as isize;
        if layer < 1
            || layer > LAYERS as isize
            || c < IMG_BORDER as isize
            || c >= (w - IMG_BORDER) as isize
            || r < IMG_BORDER as isize
            || r >= (h - IMG_BORDER) as isize
        {
            return None;
        }
        step += 1;
    }
    if step >= MAX_INTERP_STEPS {
        return None;
    }
    let (layer, r, c) = (layer as usize, r as usize, c as usize);
    let (d, hess) = derivatives(dog, layer, r, c);
    let t = d[0] * x[0] + d[1] * x[1] + d[2] * x[2];
    let contrast = dog[layer].at(r, c) / 255.0 + t * 0.5;
    if contrast.abs() * (LAYERS as f32) < CONTRAST_THRESHOLD {
        return None;
    }
    let (dxx, dyy, dxy) = (hess[0][0], hess[1][1], hess[0][1]);
    let tr = dxx + dyy;
    let det = dxx * dyy - dxy * dxy;
    if det <= 0.0 || tr * tr * EDGE_THRESHOLD >= (EDGE_THRESHOLD + 1.0).powi(2) * det {
        return None;
    }
    Some((layer, r, c, x))
}

/// 勾配の向き (度, 0〜360) と大きさ
#[inline]
fn gradient(img: &Gray, y: usize, x: usize) -> (f32, f32) {
    let dx = img.at(y, x + 1) - img.at(y, x - 1);
    let dy = img.at(y - 1, x) - img.at(y + 1, x);
    let mut deg = dy.atan2(dx).to_degrees();
    if deg < 0.0 {
        deg += 360.0;
    }
    (deg, (dx * dx + dy * dy).sqrt())
}

fn orientation_hist(img: &Gray, r: usize, c: usize, radius: isize, sigma: f32) -> [f32; ORI_HIST_BINS] {
    let n = ORI_HIST_BINS;
    let expf_scale = -1.0 / (2.0 * sigma * sigma);
    let mut temp = [0.0f32; ORI_HIST_BINS];
    for i in -radius..=radius {
        let y = r as isize + i;
        if y <= 0 || y >= img.h as isize - 1 {
            continue;
        }
        for j in -radius..=radius {
            let x = c as isize + j;
            if x <= 0 || x >= img.w as isize - 1 {
                continue;
            }
            let (deg, mag) = gradient(img, y as usize, x as usize);
            let weight = (((i * i + j * j) as f32) * expf_scale).exp();
            let mut bin = (n as f32 / 360.0 * deg).round() as isize;
            if bin >= n as isize {
                bin -= n as isize;
            }
            if bin < 0 {
                bin += n as isize;
            }
            temp[bin as usize] += weight * mag;
        }
    }
    let at = |i: isize| temp[i.rem_euclid(n as isize) as usize];
    std::array::from_fn(|i| {
        let i = i as isize;
        (at(i - 2) + at(i + 2)) * (1.0 / 16.0) + (at(i - 1) + at(i + 1)) * (4.0 / 16.0) + at(i) * (6.0 / 16.0)
    })
}

fn descriptor(img: &Gray, kp: &Keypoint) -> [f32; DESC_LEN] {
    let (d, n) = (DESCR_WIDTH, DESCR_HIST_BINS);
    let mut ori = 360.0 - kp.angle;
    if (ori - 360.0).abs() < f32::EPSILON {
        ori = 0.0;
    }
    let (px, py) = (kp.x.round() as isize, kp.y.round() as isize);
    let (sin_t, cos_t) = ori.to_radians().sin_cos();
    let bins_per_deg = n as f32 / 360.0;
    let exp_scale = -1.0 / (d as f32 * d as f32 * 0.5);
    let hist_width = DESCR_SCL_FCTR * kp.scale;
    let radius = ((hist_width * std::f32::consts::SQRT_2 * (d as f32 + 1.0) * 0.5).round() as isize)
        .min(((img.w * img.w + img.h * img.h) as f32).sqrt() as isize);
    let (cos_t, sin_t) = (cos_t / hist_width, sin_t / hist_width);

    let stride_c = n + 2;
    let stride_r = (d + 2) * stride_c;
    let mut hist = vec![0.0f32; (d + 2) * stride_r];
    for i in -radius..=radius {
        for j in -radius..=radius {
            let c_rot = j as f32 * cos_t - i as f32 * sin_t;
            let r_rot = j as f32 * sin_t + i as f32 * cos_t;
            let rbin = r_rot + d as f32 / 2.0 - 0.5;
            let cbin = c_rot + d as f32 / 2.0 - 0.5;
            let (r, c) = (py + i, px + j);
            if !(rbin > -1.0
                && rbin < d as f32
                && cbin > -1.0
                && cbin < d as f32
                && r > 0
                && r < img.h as isize - 1
                && c > 0
                && c < img.w as isize - 1)
            {
                continue;
            }
            let (deg, mag) = gradient(img, r as usize, c as usize);
            let weight = ((c_rot * c_rot + r_rot * r_rot) * exp_scale).exp();
            let obin = (deg - ori) * bins_per_deg;
            let v = mag * weight;

            let (r0, c0, o0) = (rbin.floor(), cbin.floor(), obin.floor());
            let (rf, cf, of) = (rbin - r0, cbin - c0, obin - o0);
            let mut o0 = o0 as isize;
            if o0 < 0 {
                o0 += n as isize;
            }
            if o0 >= n as isize {
                o0 -= n as isize;
            }
            let (r0, c0, o0) = ((r0 as isize + 1) as usize, (c0 as isize + 1) as usize, o0 as usize);
            let v_r1 = v * rf;
            let v_r0 = v - v_r1;
            let v_rc11 = v_r1 * cf;
            let v_rc10 = v_r1 - v_rc11;
            let v_rc01 = v_r0 * cf;
            let v_rc00 = v_r0 - v_rc01;
            let idx = r0 * stride_r + c0 * stride_c + o0;
            for (base, vv) in [
                (idx, v_rc00),
                (idx + stride_c, v_rc01),
                (idx + stride_r, v_rc10),
                (idx + stride_r + stride_c, v_rc11),
            ] {
                let v1 = vv * of;
                hist[base] += vv - v1;
                hist[base + 1] += v1;
            }
        }
    }

    let mut dst = [0.0f32; DESC_LEN];
    for i in 0..d {
        for j in 0..d {
            let idx = (i + 1) * stride_r + (j + 1) * stride_c;
            hist[idx] += hist[idx + n];
            hist[idx + 1] += hist[idx + n + 1];
            for k in 0..n {
                dst[(i * d + j) * n + k] = hist[idx + k];
            }
        }
    }
    let nrm2: f32 = dst.iter().map(|v| v * v).sum();
    let thr = nrm2.sqrt() * DESCR_MAG_THR;
    let mut nrm2 = 0.0;
    for v in dst.iter_mut() {
        *v = v.min(thr);
        nrm2 += *v * *v;
    }
    let scale = INT_DESCR_FCTR / nrm2.sqrt().max(f32::EPSILON);
    for v in dst.iter_mut() {
        *v = (*v * scale).round().clamp(0.0, 255.0);
    }
    dst
}

#[inline]
fn dist2(a: &[f32; DESC_LEN], b: &[f32; DESC_LEN]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum()
}

/// query の各特徴について train の中の最も近い特徴を探し、2 番目との距離の比が ratio 未満のものだけ
/// (query の番号, train の番号) で返す (Lowe の比率テスト)
pub fn match_ratio(query: &Features, train: &Features, ratio: f32) -> Vec<(usize, usize)> {
    if train.len() < 2 {
        return Vec::new();
    }
    par_collect(query.len(), |range| {
        range
            .filter_map(|qi| {
                let q = &query.descriptors[qi];
                let (mut best, mut second, mut best_i) = (f32::MAX, f32::MAX, 0);
                for (ti, t) in train.descriptors.iter().enumerate() {
                    let d = dist2(q, t);
                    if d < best {
                        second = best;
                        best = d;
                        best_i = ti;
                    } else if d < second {
                        second = d;
                    }
                }
                (best.sqrt() < ratio * second.sqrt()).then_some((qi, best_i))
            })
            .collect()
    })
}

/// 相似変換 (回転・拡大・平行移動) x' = a x - b y + tx, y' = b x + a y + ty
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Similarity {
    pub a: f32,
    pub b: f32,
    pub tx: f32,
    pub ty: f32,
}

impl Similarity {
    pub fn apply(&self, [x, y]: [f32; 2]) -> [f32; 2] {
        [self.a * x - self.b * y + self.tx, self.b * x + self.a * y + self.ty]
    }

    pub fn scale(&self) -> f32 {
        self.a.hypot(self.b)
    }

    fn from_two(s: [[f32; 2]; 2], d: [[f32; 2]; 2]) -> Option<Self> {
        let (sx, sy) = (s[1][0] - s[0][0], s[1][1] - s[0][1]);
        let (dx, dy) = (d[1][0] - d[0][0], d[1][1] - d[0][1]);
        let n = sx * sx + sy * sy;
        if n < 1e-6 {
            return None;
        }
        let a = (sx * dx + sy * dy) / n;
        let b = (sx * dy - sy * dx) / n;
        Some(Self {
            a,
            b,
            tx: d[0][0] - (a * s[0][0] - b * s[0][1]),
            ty: d[0][1] - (b * s[0][0] + a * s[0][1]),
        })
    }

    /// 最小二乗で当てはめる
    fn fit(pairs: &[([f32; 2], [f32; 2])]) -> Option<Self> {
        let n = pairs.len() as f32;
        let (mut sx, mut sy, mut dx, mut dy) = (0.0, 0.0, 0.0, 0.0);
        for (s, d) in pairs {
            sx += s[0];
            sy += s[1];
            dx += d[0];
            dy += d[1];
        }
        let (sx, sy, dx, dy) = (sx / n, sy / n, dx / n, dy / n);
        let (mut num_a, mut num_b, mut den) = (0.0, 0.0, 0.0);
        for (s, d) in pairs {
            let (px, py, qx, qy) = (s[0] - sx, s[1] - sy, d[0] - dx, d[1] - dy);
            num_a += px * qx + py * qy;
            num_b += px * qy - py * qx;
            den += px * px + py * py;
        }
        if den < 1e-6 {
            return None;
        }
        let (a, b) = (num_a / den, num_b / den);
        Some(Self {
            a,
            b,
            tx: dx - (a * sx - b * sy),
            ty: dy - (b * sx + a * sy),
        })
    }
}

/// RANSAC で相似変換を推定し、(変換, 外れ値でない対応の数) を返す。
/// 乱数は固定の種から作るので、同じ入力には同じ結果を返す
pub fn ransac_similarity(pairs: &[([f32; 2], [f32; 2])], threshold: f32) -> Option<(Similarity, usize)> {
    const MAX_ITERS: usize = 2000;
    const CONFIDENCE: f64 = 0.99;
    if pairs.len() < 2 {
        return None;
    }
    let thr2 = threshold * threshold;
    let inliers_of = |m: &Similarity| {
        pairs
            .iter()
            .filter(|(s, d)| {
                let p = m.apply(*s);
                (p[0] - d[0]).powi(2) + (p[1] - d[1]).powi(2) <= thr2
            })
            .count()
    };
    let mut rng: u64 = 0x9e37_79b9_7f4a_7c15;
    let mut next = |n: usize| {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        (rng % n as u64) as usize
    };
    let mut best: Option<(Similarity, usize)> = None;
    let mut iters = MAX_ITERS;
    let mut i = 0;
    while i < iters {
        i += 1;
        let (p, q) = (next(pairs.len()), next(pairs.len()));
        if p == q {
            continue;
        }
        let Some(m) = Similarity::from_two([pairs[p].0, pairs[q].0], [pairs[p].1, pairs[q].1]) else {
            continue;
        };
        let count = inliers_of(&m);
        if best.is_none_or(|(_, c)| count > c) {
            best = Some((m, count));
            let ratio = count as f64 / pairs.len() as f64;
            let denom = (1.0 - ratio * ratio).max(f64::MIN_POSITIVE).ln();
            if denom < 0.0 {
                iters = iters.min(((1.0 - CONFIDENCE).ln() / denom).ceil() as usize);
            }
        }
    }
    let (m, _) = best?;
    // 外れ値でない対応で当てはめ直す
    let inliers: Vec<_> = pairs
        .iter()
        .copied()
        .filter(|(s, d)| {
            let p = m.apply(*s);
            (p[0] - d[0]).powi(2) + (p[1] - d[1]).powi(2) <= thr2
        })
        .collect();
    let refined = Similarity::fit(&inliers).unwrap_or(m);
    let count = inliers_of(&refined);
    let count_m = inliers_of(&m);
    Some(if count >= count_m {
        (refined, count)
    } else {
        (m, count_m)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 決まった模様 (重ならない円と四角) を描いた画像
    fn pattern(w: usize, h: usize) -> Gray {
        let mut img = Gray::new(w, h);
        let mut seed: u32 = 12345;
        let mut rnd = |n: usize| {
            seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12345);
            (seed >> 8) as usize % n
        };
        for _ in 0..40 {
            let (cx, cy, rr) = (rnd(w), rnd(h), 3 + rnd(12));
            let v = rnd(256) as f32;
            let square = rnd(2) == 0;
            for y in cy.saturating_sub(rr)..(cy + rr).min(h) {
                for x in cx.saturating_sub(rr)..(cx + rr).min(w) {
                    let (dx, dy) = (x as isize - cx as isize, y as isize - cy as isize);
                    if square || dx * dx + dy * dy <= (rr * rr) as isize {
                        img.data[y * w + x] = v;
                    }
                }
            }
        }
        img
    }

    #[test]
    fn finds_shifted_pattern() {
        let src = pattern(160, 120);
        // 200x180 の画像の (30, 40) に貼る
        let mut big = Gray::new(260, 220);
        for y in 0..src.h {
            for x in 0..src.w {
                big.data[(y + 40) * big.w + x + 30] = src.at(y, x);
            }
        }
        let a = detect_and_compute(&src);
        let b = detect_and_compute(&big);
        assert!(a.len() > 20, "特徴点が少なすぎる: {}", a.len());
        let pairs: Vec<_> = match_ratio(&a, &b, 0.8)
            .into_iter()
            .map(|(q, t)| (a.points[q], b.points[t]))
            .collect();
        let (m, inliers) = ransac_similarity(&pairs, 3.0).expect("変換が見つかる");
        assert!(inliers >= 10, "対応が少ない: {inliers}");
        assert!((m.scale() - 1.0).abs() < 0.02, "{m:?}");
        assert!((m.tx - 30.0).abs() < 1.0 && (m.ty - 40.0).abs() < 1.0, "{m:?}");
    }

    #[test]
    fn ransac_ignores_outliers() {
        let m = Similarity {
            a: 0.8,
            b: 0.3,
            tx: 10.0,
            ty: -5.0,
        };
        let mut pairs: Vec<_> = (0..20)
            .map(|i| {
                let s = [(i * 7 % 13) as f32 * 5.0, (i * 3 % 11) as f32 * 4.0];
                (s, m.apply(s))
            })
            .collect();
        pairs.extend((0..10).map(|i| ([i as f32, 0.0], [100.0 + i as f32 * 9.0, 50.0])));
        let (est, inliers) = ransac_similarity(&pairs, 1.0).unwrap();
        assert_eq!(inliers, 20);
        assert!((est.a - 0.8).abs() < 1e-3 && (est.b - 0.3).abs() < 1e-3, "{est:?}");
    }
}
