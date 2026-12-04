//! 顔以外にぼかす物 (車のスピードメーターなど) を、お手本の画像との特徴点 (SIFT) の一致で見つける。
//!
//! お手本と同じ模様が、大きさ・回転・位置を変えて映っている場所を相似変換で求め、
//! お手本の範囲をその場所へ写した矩形をぼかす。文字盤の針や数字のように変わる部分があっても、
//! 目盛りなど変わらない部分の特徴点が合えば見つかる。
//!
//! 全体を探すのは重いので、一度見つけたら次のフレームでは前の位置の周りだけを探し、
//! 見失っている間は FULL_SEARCH_EVERY 回に 1 回だけ全体を探す。

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use anyhow::{Context, Result, bail};

use crate::detector::{Detect, FaceBox, Frame, Source};
use crate::sift::{self, Features, Gray};
use crate::video_io::require_ffmpeg;

/// Lowe の比率テストのしきい値
const RATIO: f32 = 0.8;
/// 対応点がこの距離 (元フレームの px) 以内に写れば当てはまっているとみなす
const RANSAC_THRESHOLD: f32 = 3.0;
/// 当てはまる対応点がこれより少なければ見つからなかったとみなす。
/// sample.mp4 では 7 以上で誤検出がなく、映っているフレームのほとんどで見つかった
const MIN_INLIERS: usize = 7;
/// お手本に対する大きさの範囲。これを外れる変換は偶然の一致とみなす
const SCALE_RANGE: (f32, f32) = (0.1, 10.0);
/// 前の位置の周りを探すとき、前の矩形の幅・高さのこの倍だけ四方に広げる
const TRACK_MARGIN: f32 = 1.0;
/// 見失っている間は、検出の何回に 1 回だけフレーム全体を探すか
const FULL_SEARCH_EVERY: u32 = 10;

/// お手本の画像 1 枚分
pub struct Template {
    pub path: PathBuf,
    pub width: usize,
    pub height: usize,
    features: Features,
}

impl Template {
    pub fn load(path: &Path) -> Result<Self> {
        let gray = load_gray(path)?;
        Self::from_gray(path, &gray)
    }

    pub fn from_gray(path: &Path, gray: &Gray) -> Result<Self> {
        let features = sift::detect_and_compute(gray);
        if features.len() < MIN_INLIERS {
            bail!(
                "お手本の画像から特徴点がほとんど取れません ({} 個): {}。模様のある範囲を切り出した画像にしてください",
                features.len(),
                path.display()
            );
        }
        Ok(Self {
            path: path.to_path_buf(),
            width: gray.w,
            height: gray.h,
            features,
        })
    }

    pub fn feature_count(&self) -> usize {
        self.features.len()
    }

    /// frame の特徴 (位置は元フレームの座標) からお手本を探し、見つかれば元フレームの座標の矩形を返す
    fn find(&self, frame: &Features, frame_w: f32, frame_h: f32) -> Option<FaceBox> {
        let pairs: Vec<_> = sift::match_ratio(&self.features, frame, RATIO)
            .into_iter()
            .map(|(q, t)| (self.features.points[q], frame.points[t]))
            .collect();
        if pairs.len() < MIN_INLIERS {
            return None;
        }
        let (m, inliers) = sift::ransac_similarity(&pairs, RANSAC_THRESHOLD)?;
        let scale = m.scale();
        if inliers < MIN_INLIERS || !(SCALE_RANGE.0..=SCALE_RANGE.1).contains(&scale) {
            return None;
        }
        let (w, h) = (self.width as f32, self.height as f32);
        let corners = [[0.0, 0.0], [w, 0.0], [w, h], [0.0, h]].map(|p| m.apply(p));
        let x0 = corners.iter().map(|p| p[0]).fold(f32::MAX, f32::min).max(0.0);
        let y0 = corners.iter().map(|p| p[1]).fold(f32::MAX, f32::min).max(0.0);
        let x1 = corners.iter().map(|p| p[0]).fold(f32::MIN, f32::max).min(frame_w);
        let y1 = corners.iter().map(|p| p[1]).fold(f32::MIN, f32::max).min(frame_h);
        if x1 - x0 < 2.0 || y1 - y0 < 2.0 {
            return None;
        }
        Some(FaceBox {
            x: x0,
            y: y0,
            w: x1 - x0,
            h: y1 - y0,
            score: (inliers as f32 / 20.0).min(1.0),
            source: Source::Template,
            ..Default::default()
        })
    }
}

/// 画像ファイルを ffmpeg で 8bit の濃淡画像として読む
pub fn load_gray(path: &Path) -> Result<Gray> {
    let (ffmpeg, ffprobe) = require_ffmpeg()?;
    let out = Command::new(ffprobe)
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height",
            "-of",
            "csv=p=0:s=x",
        ])
        .arg(path)
        .stdin(Stdio::null())
        .output()
        .context("ffprobe を起動できません")?;
    let text = String::from_utf8_lossy(&out.stdout);
    let dims = text
        .trim()
        .lines()
        .next()
        .and_then(|l| l.split_once('x'))
        .and_then(|(w, h)| Some((w.trim().parse::<usize>().ok()?, h.trim().parse::<usize>().ok()?)));
    let Some((w, h)) = dims.filter(|_| out.status.success()) else {
        bail!(
            "お手本の画像を読めません: {}\n{}",
            path.display(),
            String::from_utf8_lossy(&out.stderr).trim()
        );
    };
    let out = Command::new(ffmpeg)
        .args(["-v", "error", "-i"])
        .arg(path)
        .args(["-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "gray", "-"])
        .stdin(Stdio::null())
        .output()
        .context("ffmpeg を起動できません")?;
    if !out.status.success() || out.stdout.len() != w * h {
        bail!(
            "お手本の画像を読めません: {}\n{}",
            path.display(),
            String::from_utf8_lossy(&out.stderr).trim()
        );
    }
    Ok(Gray::from_u8(w, h, &out.stdout))
}

/// お手本の画像に似た場所を探す検出器
pub struct TemplateDetector {
    templates: Vec<Template>,
    /// お手本ごとの、前に見つけた矩形
    last: Vec<Option<FaceBox>>,
    /// 見失ってから全体を探さずに過ごした検出の回数
    since_full: u32,
}

impl TemplateDetector {
    pub fn new(templates: Vec<Template>) -> Self {
        let n = templates.len();
        Self {
            templates,
            last: vec![None; n],
            since_full: FULL_SEARCH_EVERY,
        }
    }

    pub fn load(paths: &[PathBuf]) -> Result<Self> {
        Ok(Self::new(
            paths.iter().map(|p| Template::load(p)).collect::<Result<_>>()?,
        ))
    }
}

/// frame の (x, y, w, h) の範囲の特徴を、元フレームの座標で求める
fn features_in(frame: Frame<'_>, x: usize, y: usize, w: usize, h: usize) -> Features {
    let gray = Gray::from_bgr_region(frame.data, frame.width as usize, x, y, w, h);
    let mut f = sift::detect_and_compute(&gray);
    for p in &mut f.points {
        p[0] += x as f32;
        p[1] += y as f32;
    }
    f
}

impl Detect for TemplateDetector {
    fn detect(&mut self, frame: Frame<'_>) -> Result<Vec<FaceBox>> {
        let (fw, fh) = (frame.width as f32, frame.height as f32);
        let mut found = Vec::new();
        for (t, last) in self.templates.iter().zip(self.last.iter_mut()) {
            let Some(prev) = *last else { continue };
            let (mx, my) = (prev.w * TRACK_MARGIN, prev.h * TRACK_MARGIN);
            let x0 = (prev.x - mx).max(0.0) as usize;
            let y0 = (prev.y - my).max(0.0) as usize;
            let x1 = ((prev.x + prev.w + mx).min(fw) as usize).max(x0);
            let y1 = ((prev.y + prev.h + my).min(fh) as usize).max(y0);
            let feats = features_in(frame, x0, y0, x1 - x0, y1 - y0);
            *last = t.find(&feats, fw, fh);
            found.extend(*last);
        }

        if self.last.iter().any(Option::is_none) {
            self.since_full += 1;
            if self.since_full >= FULL_SEARCH_EVERY {
                self.since_full = 0;
                let feats = features_in(frame, 0, 0, frame.width as usize, frame.height as usize);
                for (t, last) in self.templates.iter().zip(self.last.iter_mut()) {
                    if last.is_none() {
                        *last = t.find(&feats, fw, fh);
                        found.extend(*last);
                    }
                }
            }
        }
        Ok(found)
    }
}

/// 顔の検出器に、お手本の画像に似た場所の検出を加える
pub struct WithTemplates {
    pub faces: Box<dyn Detect>,
    pub templates: TemplateDetector,
}

impl Detect for WithTemplates {
    fn detect(&mut self, frame: Frame<'_>) -> Result<Vec<FaceBox>> {
        let mut found = self.faces.detect(frame)?;
        found.extend(self.templates.detect(frame)?);
        Ok(found)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 模様 (重ならない円と四角) を描いた BGR の画像
    fn pattern(w: usize, h: usize, seed: u32) -> Vec<u8> {
        let mut img = vec![40u8; w * h * 3];
        let mut seed = seed;
        let mut rnd = |n: usize| {
            seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12345);
            (seed >> 8) as usize % n
        };
        for _ in 0..200 {
            let (cx, cy, rr) = (rnd(w), rnd(h), 2 + rnd(8));
            let v = rnd(256) as u8;
            for y in cy.saturating_sub(rr)..(cy + rr).min(h) {
                for x in cx.saturating_sub(rr)..(cx + rr).min(w) {
                    img[(y * w + x) * 3..(y * w + x) * 3 + 3].fill(v);
                }
            }
        }
        img
    }

    fn crop(bgr: &[u8], w: usize, x: usize, y: usize, cw: usize, ch: usize) -> Gray {
        Gray::from_bgr_region(bgr, w, x, y, cw, ch)
    }

    #[test]
    fn finds_and_tracks_template() {
        let (w, h) = (400, 300);
        let scene = pattern(w, h, 7);
        let template = Template::from_gray(Path::new("t"), &crop(&scene, w, 150, 100, 120, 90)).unwrap();
        let mut det = TemplateDetector::new(vec![template]);
        let frame = Frame {
            data: &scene,
            width: w as u32,
            height: h as u32,
        };
        // 1 回目はフレーム全体を探す
        let boxes = det.detect(frame).unwrap();
        assert_eq!(boxes.len(), 1, "{boxes:?}");
        let b = boxes[0];
        assert!((b.x - 150.0).abs() < 2.0 && (b.y - 100.0).abs() < 2.0, "{b:?}");
        assert!((b.w - 120.0).abs() < 3.0 && (b.h - 90.0).abs() < 3.0, "{b:?}");
        assert_eq!(b.source, Source::Template);
        // 2 回目は前の位置の周りだけを探しても見つかる
        let again = det.detect(frame).unwrap();
        assert_eq!(again.len(), 1);
    }

    #[test]
    fn finds_nothing_in_unrelated_frame() {
        let (w, h) = (400, 300);
        let scene = pattern(w, h, 7);
        let other = pattern(w, h, 99);
        let template = Template::from_gray(Path::new("t"), &crop(&scene, w, 150, 100, 120, 90)).unwrap();
        let mut det = TemplateDetector::new(vec![template]);
        let frame = Frame {
            data: &other,
            width: w as u32,
            height: h as u32,
        };
        assert!(det.detect(frame).unwrap().is_empty());
    }
}
