//! 画面全体と、重なりのあるタイルに分けて検出するための領域分割。
//!
//! Apple Vision や MediaPipe は画像を小さく縮小してから検出するので、画面全体だけを渡すと遠くの小さい顔を見逃す。
//! そこで画面全体に加えて、重なりのあるタイル (横長の動画なら横 3 x 縦 2) に切り出した画像でも検出し、
//! 重なった結果をまとめる。

use crate::detector::FaceBox;

/// タイルの分割数 (長辺方向, 短辺方向)
const TILES_LONG: u32 = 3;
const TILES_SHORT: u32 = 2;
/// 隣り合うタイルが重なる割合 (タイルの幅・高さに対して)。境界をまたぐ顔もどれかのタイルに収まるように
const TILE_OVERLAP: f64 = 0.25;
/// 画面全体とタイルで同じ顔が見つかったとき、IoU がこれ以上の矩形は 1 つにまとめる
const MERGE_IOU: f32 = 0.5;

/// 画面全体とタイルの領域 (x, y, w, h)。先頭が画面全体。
pub fn layout(frame_w: u32, frame_h: u32) -> Vec<(u32, u32, u32, u32)> {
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

/// 重なりの大きい矩形を、両方を囲む矩形にまとめる。スコアは大きいほう。
pub fn merge_overlapping(boxes: Vec<FaceBox>) -> Vec<FaceBox> {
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

pub fn iou(a: &FaceBox, b: &FaceBox) -> f32 {
    let iw = ((a.x + a.w).min(b.x + b.w) - a.x.max(b.x)).max(0.0);
    let ih = ((a.y + a.h).min(b.y + b.h) - a.y.max(b.y)).max(0.0);
    let inter = iw * ih;
    let union = a.w * a.h + b.w * b.h - inter;
    if union <= 0.0 { 0.0 } else { inter / union }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::detector::Source;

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
}
