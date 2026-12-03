//! 解析で見つけた顔を「同じ顔の続き」ごとにまとめ、ぼかすかどうかを選べる単位にする。
//!
//! GUI では 1 つのトラックが一覧の 1 行になる。同じ時刻に本物の顔と誤検出が並んでいても、
//! 誤検出のトラックだけを外せる。

use std::collections::{BTreeMap, BTreeSet};

use crate::detector::FaceBox;
use crate::regions::iou;

/// 同じ顔とみなした検出の並び (フレーム番号の昇順)
#[derive(Debug, Clone, PartialEq)]
pub struct Track {
    pub id: usize,
    pub faces: Vec<(u64, FaceBox)>,
}

impl Track {
    pub fn first(&self) -> u64 {
        self.faces[0].0
    }

    pub fn last(&self) -> u64 {
        self.faces[self.faces.len() - 1].0
    }

    /// いちばんスコアの高い検出 (一覧のサムネイルに使う)
    pub fn best(&self) -> (u64, FaceBox) {
        *self
            .faces
            .iter()
            .max_by(|a, b| a.1.score.total_cmp(&b.1.score))
            .expect("track has faces")
    }
}

/// 中心どうしの距離を顔の大きさで割った値。これ以下なら同じ顔の続きとみなす
const MAX_DISTANCE: f32 = 0.75;

fn center(b: &FaceBox) -> (f32, f32) {
    (b.x + b.w / 2.0, b.y + b.h / 2.0)
}

impl Track {
    /// frame でこの顔がありそうな位置。直近 2 回の検出の動きがそのまま続くとみなす
    /// (頭部カメラで首を振ると、顔は 1 フレームに 20px 以上動き、数フレームの見逃しで前の位置と重ならなくなる)
    fn predict(&self, frame: u64) -> FaceBox {
        let n = self.faces.len();
        let (f1, mut b) = self.faces[n - 1];
        if n >= 2 {
            let (f0, a) = self.faces[n - 2];
            let k = (frame - f1) as f32 / (f1 - f0) as f32;
            let ((ax, ay), (bx, by)) = (center(&a), center(&b));
            b.x += (bx - ax) * k;
            b.y += (by - ay) * k;
        }
        b
    }
}

/// 予測した位置 p と検出 face の離れ具合。同じ顔とみなせなければ None
fn distance(p: &FaceBox, face: &FaceBox) -> Option<f32> {
    let ((px, py), (fx, fy)) = (center(p), center(face));
    let d = (px - fx).hypot(py - fy) / p.w.max(p.h).max(face.w.max(face.h)).max(1.0);
    (d <= MAX_DISTANCE || iou(p, face) >= 0.1).then_some(d)
}

/// 検出結果をトラックにまとめる。max_gap フレーム以内に、動きから予測した位置の近くで見つかった顔は同じトラックにつなぐ。
/// ぼかしは前後 hold フレームに広がるので、max_gap に 2 * hold + 1 を渡すと、ぼかしが途切れない範囲が 1 トラックになる。
pub fn build_tracks(faces: &BTreeMap<u64, Vec<FaceBox>>, max_gap: u64) -> Vec<Track> {
    let mut tracks: Vec<Track> = Vec::new();
    for (&frame, boxes) in faces {
        // 続きになりうるトラックと検出の組を、近い順に貪欲に結ぶ
        let mut pairs: Vec<(f32, usize, usize)> = Vec::new();
        for (t, track) in tracks.iter().enumerate() {
            let last_frame = track.last();
            if frame - last_frame > max_gap || last_frame == frame {
                continue;
            }
            let predicted = track.predict(frame);
            for (b, face) in boxes.iter().enumerate() {
                if let Some(d) = distance(&predicted, face) {
                    pairs.push((d, t, b));
                }
            }
        }
        pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut used_tracks = BTreeSet::new();
        let mut used_boxes = BTreeSet::new();
        for (_, t, b) in pairs {
            if used_tracks.contains(&t) || used_boxes.contains(&b) {
                continue;
            }
            used_tracks.insert(t);
            used_boxes.insert(b);
            tracks[t].faces.push((frame, boxes[b]));
        }
        for (b, face) in boxes.iter().enumerate() {
            if !used_boxes.contains(&b) {
                tracks.push(Track {
                    id: tracks.len(),
                    faces: vec![(frame, *face)],
                });
            }
        }
    }
    tracks
}

/// keep に含まれるトラックの顔だけを、フレームごとにまとめ直す (render に渡す形)
pub fn kept_faces(tracks: &[Track], keep: &BTreeSet<usize>) -> BTreeMap<u64, Vec<FaceBox>> {
    let mut out: BTreeMap<u64, Vec<FaceBox>> = BTreeMap::new();
    for track in tracks.iter().filter(|t| keep.contains(&t.id)) {
        for &(frame, face) in &track.faces {
            out.entry(frame).or_default().push(face);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn face(x: f32, y: f32) -> FaceBox {
        FaceBox {
            x,
            y,
            w: 100.0,
            h: 120.0,
            score: 0.9,
            ..Default::default()
        }
    }

    fn faces(list: &[(u64, &[FaceBox])]) -> BTreeMap<u64, Vec<FaceBox>> {
        list.iter().map(|(f, b)| (*f, b.to_vec())).collect()
    }

    fn frames(t: &Track) -> Vec<u64> {
        t.faces.iter().map(|f| f.0).collect()
    }

    #[test]
    fn moving_face_is_one_track_and_far_face_is_another() {
        let a = |i: u64| face(100.0 + i as f32 * 10.0, 100.0);
        let far = face(1500.0, 600.0);
        let input = faces(&[(0, &[a(0)]), (1, &[a(1), far]), (2, &[a(2)]), (3, &[far])]);
        let tracks = build_tracks(&input, 11);
        assert_eq!(tracks.len(), 2);
        assert_eq!(frames(&tracks[0]), vec![0, 1, 2]);
        assert_eq!(frames(&tracks[1]), vec![1, 3]);
    }

    #[test]
    fn long_gap_starts_a_new_track() {
        let input = faces(&[(0, &[face(0.0, 0.0)]), (5, &[face(0.0, 0.0)]), (20, &[face(0.0, 0.0)])]);
        let tracks = build_tracks(&input, 11);
        assert_eq!(
            tracks.iter().map(frames).collect::<Vec<_>>(),
            vec![vec![0, 5], vec![20]]
        );
    }

    #[test]
    fn two_faces_side_by_side_stay_apart() {
        let (l, r) = (face(100.0, 100.0), face(205.0, 100.0));
        let input = faces(&[(0, &[l, r]), (1, &[r, l]), (2, &[l, r])]);
        let tracks = build_tracks(&input, 11);
        assert_eq!(tracks.len(), 2);
        assert!(tracks[0].faces.iter().all(|f| f.1 == l));
        assert!(tracks[1].faces.iter().all(|f| f.1 == r));
    }

    #[test]
    fn fast_moving_face_across_a_gap_is_one_track() {
        // 1 フレームに 25px 動く顔を、5 フレーム見逃したあとに見つけても同じトラックにする
        let at = |f: u64| face(100.0 + f as f32 * 25.0, 100.0);
        let input = faces(&[
            (0, &[at(0)]),
            (1, &[at(1)]),
            (6, &[at(6)]),
            (7, &[at(7)]),
            (12, &[at(12)]),
        ]);
        let tracks = build_tracks(&input, 11);
        assert_eq!(
            tracks.iter().map(frames).collect::<Vec<_>>(),
            vec![vec![0, 1, 6, 7, 12]]
        );
    }

    #[test]
    fn kept_faces_drops_unselected_tracks() {
        let (l, r) = (face(100.0, 100.0), face(1000.0, 100.0));
        let input = faces(&[(0, &[l, r]), (1, &[l, r])]);
        let tracks = build_tracks(&input, 11);
        let kept = kept_faces(&tracks, &BTreeSet::from([1]));
        assert_eq!(kept, faces(&[(0, &[r]), (1, &[r])]));
        assert!(kept_faces(&tracks, &BTreeSet::new()).is_empty());
    }
}
