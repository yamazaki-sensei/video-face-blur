//! 前後 hold フレームの検出結果から、あるフレームでぼかす矩形を決める。
//!
//! 検出は 1〜数フレーム途切れることがあるので、前後のフレームで見つかった顔もぼかしてちらつきを防ぐ。
//! ただし前後の矩形をそれぞれの位置のまま全部ぼかすと、動いている顔では顔の通り道全体がぼけてしまう。
//! そこで同じ顔の検出をつなぎ ([`build_tracks`])、顔ごとに 1 つの矩形を求める。
//!
//! - そのフレームの前と後の両方で見つかっている顔: 直前と直後の検出の間で、中心と大きさを線形に補間する
//! - 前だけ (見失った直後) / 後だけ (見つかる直前): 最後 (最初) に見つけた位置と、そこから動きが続いたと
//!   みなした位置の両方を覆う。動きを読み違えても、最後に見えていた場所は必ず覆う
//!
//! 検出器が 1 フレームだけ矩形を小さく返すと、そのフレームで顔のふちが見える。
//! そこで大きさは、近く (前後 [`SIZE_WINDOW`] フレーム) の同じ顔の検出のうちいちばん大きいものに合わせる (中心は動かさない)。

use std::collections::BTreeMap;

use crate::detector::{FaceBox, Source};
use crate::review::{Track, build_tracks};

/// 大きさをそろえる範囲 (前後のフレーム数)
pub const SIZE_WINDOW: u64 = 2;

/// index のフレームでぼかす矩形。window は index の前後 hold フレームで見つかった顔 (フレーム番号, 顔)
pub fn boxes_at<'a>(index: u64, hold: u64, window: impl IntoIterator<Item = (u64, &'a [FaceBox])>) -> Vec<FaceBox> {
    // 顔とお手本に似た場所 (Template) は別々につなぐ
    let mut faces: BTreeMap<u64, Vec<FaceBox>> = BTreeMap::new();
    let mut templates: BTreeMap<u64, Vec<FaceBox>> = BTreeMap::new();
    let lo = index.saturating_sub(hold);
    let hi = index.saturating_add(hold);
    for (n, dets) in window {
        if n < lo || n > hi {
            continue;
        }
        for d in dets {
            let to = if d.source == Source::Template {
                &mut templates
            } else {
                &mut faces
            };
            to.entry(n).or_default().push(*d);
        }
    }
    let gap = 2 * hold + 1;
    let mut out = Vec::new();
    for map in [faces, templates] {
        if map.is_empty() {
            continue;
        }
        out.extend(build_tracks(&map, gap).iter().filter_map(|t| box_at(t, index, hold)));
    }
    out
}

/// track の、index のフレームでの矩形。使うのは index の前後 hold フレームの検出だけ
/// (動画全体のトラックを渡しても、書き出しのときと同じ矩形になる)。その範囲に検出がなければ None
pub fn box_at(track: &Track, index: u64, hold: u64) -> Option<FaceBox> {
    let lo = track.faces.partition_point(|(n, _)| *n < index.saturating_sub(hold));
    let hi = track.faces.partition_point(|(n, _)| *n <= index.saturating_add(hold));
    let faces = &track.faces[lo..hi];
    let after = faces.partition_point(|(n, _)| *n < index);
    // before: index より前で最後の検出、next: index 以降で最初の検出
    let before = after.checked_sub(1).map(|i| faces[i]);
    let next = faces.get(after).copied();
    let mut b = match (before, next) {
        (_, Some((n, f))) if n == index => f,
        (Some((n0, a)), Some((n1, c))) => lerp(&a, &c, (index - n0) as f32 / (n1 - n0) as f32),
        (Some((n, f)), None) => {
            // 見失った直後。直前 2 回の動きが続いた位置も覆う
            let prev = after.checked_sub(2).map(|i| &faces[i]);
            cover_motion(&f, prev.map(|(p, pf)| (pf, n - p)), index - n)
        }
        (None, Some((n, f))) => {
            // 見つかる直前。直後 2 回の動きを過去へさかのぼった位置も覆う
            let following = faces.get(after + 1);
            cover_motion(&f, following.map(|(p, pf)| (pf, p - n)), n - index)
        }
        (None, None) => return None,
    };
    // 大きさは近くの検出のいちばん大きいものに合わせる (中心はそのまま)
    let (mut w, mut h) = (b.w, b.h);
    for (_, f) in faces.iter().filter(|(n, _)| n.abs_diff(index) <= SIZE_WINDOW) {
        w = w.max(f.w);
        h = h.max(f.h);
    }
    b.x -= (w - b.w) / 2.0;
    b.y -= (h - b.h) / 2.0;
    b.w = w;
    b.h = h;
    Some(b)
}

/// a から c へ t (0〜1) だけ進んだ矩形。中心と大きさを補間する。スコアなどは近いほうのもの
fn lerp(a: &FaceBox, c: &FaceBox, t: f32) -> FaceBox {
    let mix = |p: f32, q: f32| p + (q - p) * t;
    let (cx, cy) = (
        mix(a.x + a.w / 2.0, c.x + c.w / 2.0),
        mix(a.y + a.h / 2.0, c.y + c.h / 2.0),
    );
    let (w, h) = (mix(a.w, c.w), mix(a.h, c.h));
    let base = if t < 0.5 { a } else { c };
    FaceBox {
        x: cx - w / 2.0,
        y: cy - h / 2.0,
        w,
        h,
        ..*base
    }
}

/// f と、もう 1 つの検出 other (f からのフレーム差 dt) から求めた速さで steps フレーム動かした位置の両方を囲む矩形。
/// other は f と反対向きにある検出 (見失った直後なら 1 つ前、見つかる直前なら 1 つ後)
fn cover_motion(f: &FaceBox, other: Option<(&FaceBox, u64)>, steps: u64) -> FaceBox {
    let Some((o, dt)) = other else { return *f };
    if dt == 0 {
        return *f;
    }
    let k = steps as f32 / dt as f32;
    let dx = ((f.x + f.w / 2.0) - (o.x + o.w / 2.0)) * k;
    let dy = ((f.y + f.h / 2.0) - (o.y + o.h / 2.0)) * k;
    let (x0, y0) = (f.x.min(f.x + dx), f.y.min(f.y + dy));
    let (x1, y1) = ((f.x + f.w).max(f.x + f.w + dx), (f.y + f.h).max(f.y + f.h + dy));
    FaceBox {
        x: x0,
        y: y0,
        w: x1 - x0,
        h: y1 - y0,
        ..*f
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn face(x: f32, y: f32, w: f32) -> FaceBox {
        FaceBox {
            x,
            y,
            w,
            h: w * 1.2,
            score: 0.9,
            ..Default::default()
        }
    }

    fn at(index: u64, hold: u64, dets: &[(u64, Vec<FaceBox>)]) -> Vec<FaceBox> {
        boxes_at(index, hold, dets.iter().map(|(n, d)| (*n, d.as_slice())))
    }

    #[test]
    fn detected_frame_uses_its_own_box() {
        // 毎フレーム検出できている顔は、そのフレームの位置だけをぼかす (前後の位置まで広げない)
        let dets: Vec<_> = (0..11)
            .map(|i| (i, vec![face(100.0 + i as f32 * 30.0, 50.0, 80.0)]))
            .collect();
        let out = at(5, 5, &dets);
        assert_eq!(out, vec![face(250.0, 50.0, 80.0)]);
    }

    #[test]
    fn gap_is_interpolated() {
        // 3〜6 フレームを見逃した。間は 2 と 7 の間を補間する
        let dets = vec![
            (0, vec![face(0.0, 0.0, 100.0)]),
            (1, vec![face(20.0, 0.0, 100.0)]),
            (2, vec![face(40.0, 0.0, 100.0)]),
            (7, vec![face(140.0, 0.0, 100.0)]),
            (8, vec![face(160.0, 0.0, 100.0)]),
        ];
        let out = at(5, 5, &dets);
        assert_eq!(out.len(), 1);
        assert!((out[0].x - 100.0).abs() < 1e-3, "{:?}", out[0]);
        assert_eq!(out[0].w, 100.0);
    }

    #[test]
    fn lost_face_covers_last_position_and_motion() {
        let dets = vec![(3, vec![face(100.0, 0.0, 100.0)]), (4, vec![face(110.0, 0.0, 100.0)])];
        let out = at(7, 5, &dets);
        assert_eq!(out.len(), 1);
        // 最後の位置 (110) から、1 フレーム 10px の動きで 3 フレーム先 (140) まで
        assert_eq!((out[0].x, out[0].w), (110.0, 130.0));
        // 見つかる直前は、後の 2 回の動きをさかのぼる
        let dets = vec![(6, vec![face(100.0, 0.0, 100.0)]), (7, vec![face(110.0, 0.0, 100.0)])];
        let out = at(4, 5, &dets);
        assert_eq!((out[0].x, out[0].w), (80.0, 120.0));
    }

    #[test]
    fn single_detection_is_held() {
        let dets = vec![(8, vec![face(100.0, 0.0, 100.0)])];
        assert_eq!(at(5, 5, &dets), vec![face(100.0, 0.0, 100.0)]);
        assert!(at(2, 5, &dets).is_empty(), "hold の外");
    }

    #[test]
    fn size_dip_is_covered_by_neighbours() {
        let dets = vec![
            (4, vec![face(100.0, 100.0, 100.0)]),
            (5, vec![face(110.0, 110.0, 80.0)]), // このフレームだけ小さい
            (6, vec![face(100.0, 100.0, 100.0)]),
        ];
        let out = at(5, 5, &dets);
        // 中心 (150, 158) はそのまま、大きさは 100 x 120
        assert_eq!(out, vec![face(100.0, 98.0, 100.0)]);
    }

    #[test]
    fn two_faces_and_templates_stay_separate() {
        let tpl = FaceBox {
            source: Source::Template,
            ..face(100.0, 0.0, 100.0)
        };
        let dets = vec![
            (4, vec![face(100.0, 0.0, 100.0), face(800.0, 0.0, 100.0), tpl]),
            (6, vec![face(120.0, 0.0, 100.0), face(800.0, 0.0, 100.0), tpl]),
        ];
        let mut xs: Vec<(f32, Source)> = at(5, 5, &dets).iter().map(|b| (b.x, b.source)).collect();
        xs.sort_by(|a, b| a.0.total_cmp(&b.0));
        assert_eq!(
            xs,
            vec![
                (100.0, Source::Template),
                (110.0, Source::YuNet),
                (800.0, Source::YuNet)
            ]
        );
    }
}
