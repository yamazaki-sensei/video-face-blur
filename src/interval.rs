//! 顔を検出してもぼかさない区間 (`--ignore 1:46-1:50` など) の指定。

use std::fmt;
use std::ops::Range;
use std::str::FromStr;

/// 動画の先頭からの秒数で表した区間 [start, end)。end が None なら動画の最後まで。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TimeRange {
    pub start: f64,
    pub end: Option<f64>,
}

impl TimeRange {
    /// フレーム番号の範囲 [start, end) を時刻の区間にする
    pub fn from_frames(frames: &Range<u64>, fps: f64) -> Self {
        Self {
            start: frames.start as f64 / fps,
            end: Some(frames.end as f64 / fps),
        }
    }

    /// この区間に含まれるフレーム番号の範囲。フレーム i の時刻は i / fps とする。
    pub fn to_frames(&self, fps: f64) -> Range<u64> {
        // 浮動小数の誤差で境界のフレームがずれないよう、わずかに内側に寄せる
        let first = |t: f64| (t * fps - 1e-6).ceil().max(0.0) as u64;
        let start = first(self.start);
        let end = self.end.map_or(u64::MAX, first);
        start..end.max(start)
    }
}

impl FromStr for TimeRange {
    type Err = String;

    /// `START-END`・`START-`(最後まで)・`-END`(最初から)。時刻は `SS`・`MM:SS`・`HH:MM:SS`(秒は小数可)
    fn from_str(s: &str) -> Result<Self, String> {
        let (a, b) = s
            .split_once('-')
            .ok_or_else(|| format!("区間は 開始-終了 の形で指定してください (例: 1:46-1:50): {s}"))?;
        let (a, b) = (a.trim(), b.trim());
        if a.is_empty() && b.is_empty() {
            return Err(format!("開始か終了のどちらかは指定してください: {s}"));
        }
        let start = if a.is_empty() { 0.0 } else { parse_time(a)? };
        let end = if b.is_empty() { None } else { Some(parse_time(b)?) };
        if let Some(end) = end
            && end <= start
        {
            return Err(format!("終了は開始より後にしてください: {s}"));
        }
        Ok(Self { start, end })
    }
}

impl fmt::Display for TimeRange {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}-", format_time(self.start))?;
        if let Some(end) = self.end {
            write!(f, "{}", format_time(end))?;
        }
        Ok(())
    }
}

/// `SS`・`MM:SS`・`HH:MM:SS` を秒にする。秒は小数可
fn parse_time(s: &str) -> Result<f64, String> {
    let bad = || format!("時刻が読めません (例: 90, 1:30, 1:02:03.5): {s}");
    let parts: Vec<&str> = s.split(':').collect();
    if parts.len() > 3 {
        return Err(bad());
    }
    let (secs, mins) = parts.split_last().expect("split returns at least one part");
    let sec: f64 = secs.parse().map_err(|_| bad())?;
    if !sec.is_finite() || sec < 0.0 || (!mins.is_empty() && sec >= 60.0) {
        return Err(bad());
    }
    let mut total = 0.0;
    for (i, m) in mins.iter().enumerate() {
        let v: u32 = m.parse().map_err(|_| bad())?;
        // 先頭以外 (HH:MM の MM) は 60 未満
        if i > 0 && v >= 60 {
            return Err(bad());
        }
        total = total * 60.0 + v as f64;
    }
    Ok(total * 60.0 + sec)
}

/// `M:SS` または `H:MM:SS`(秒は小数 3 桁まで)。--ignore にそのまま渡せる形にする。
///
/// ミリ秒未満は切り捨てる。どちらの端も切り捨てれば to_frames で同じフレームに戻る
/// (フレームの間隔が 1ms より長い限り)
fn format_time(t: f64) -> String {
    let ms = (t * 1000.0 + 1e-6).floor().max(0.0) as u64;
    let (h, m, s, frac) = (ms / 3_600_000, ms / 60_000 % 60, ms / 1000 % 60, ms % 1000);
    let mut out = if h > 0 {
        format!("{h}:{m:02}:{s:02}")
    } else {
        format!("{m}:{s:02}")
    };
    if frac > 0 {
        out += format!(".{frac:03}").trim_end_matches('0');
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn r(s: &str) -> TimeRange {
        s.parse().unwrap()
    }

    #[test]
    fn parses_time_formats() {
        assert_eq!(
            r("90-95.5"),
            TimeRange {
                start: 90.0,
                end: Some(95.5)
            }
        );
        assert_eq!(
            r("1:46-1:50"),
            TimeRange {
                start: 106.0,
                end: Some(110.0)
            }
        );
        assert_eq!(
            r("1:02:03.5-1:02:10"),
            TimeRange {
                start: 3723.5,
                end: Some(3730.0)
            }
        );
        assert_eq!(
            r(" 0:05 - 0:07 "),
            TimeRange {
                start: 5.0,
                end: Some(7.0)
            }
        );
    }

    #[test]
    fn open_ended_ranges() {
        assert_eq!(
            r("4:48-"),
            TimeRange {
                start: 288.0,
                end: None
            }
        );
        assert_eq!(
            r("-10"),
            TimeRange {
                start: 0.0,
                end: Some(10.0)
            }
        );
    }

    #[test]
    fn rejects_bad_ranges() {
        for s in [
            "",
            "-",
            "10",
            "5-5",
            "10-5",
            "1:60-2:00",
            "a-b",
            "1:2:3:4-5",
            "1:-1:30",
            "inf-",
        ] {
            assert!(s.parse::<TimeRange>().is_err(), "{s:?} は受け付けない");
        }
    }

    #[test]
    fn converts_to_frames() {
        assert_eq!(r("1-2").to_frames(30.0), 30..60);
        // 29.97fps: 1:46 = 3176.8 フレーム目 → 3177 から
        assert_eq!(r("1:46-1:50").to_frames(30000.0 / 1001.0), 3177..3297);
        assert_eq!(r("10-").to_frames(30.0), 300..u64::MAX);
        // 区間がフレームの間に収まるなら空
        assert!(r("1.01-1.02").to_frames(30.0).is_empty());
    }

    #[test]
    fn displays() {
        assert_eq!(r("1:46-1:50.5").to_string(), "1:46-1:50.5");
        assert_eq!(r("90-").to_string(), "1:30-");
        assert_eq!(r("4.87-5.0125").to_string(), "0:04.87-0:05.012");
        assert_eq!(r("3723.5-3730").to_string(), "1:02:03.5-1:02:10");
    }

    #[test]
    fn frames_round_trip_through_text() {
        // 表示した区間を --ignore に渡すと同じフレームになる
        for fps in [24.0, 30000.0 / 1001.0, 30.0, 60000.0 / 1001.0, 120.0, 240.0] {
            for frames in [0..1, 146..198, 3177..3297, 107_891..107_900] {
                let text = TimeRange::from_frames(&frames, fps).to_string();
                assert_eq!(r(&text).to_frames(fps), frames, "fps={fps} {text}");
            }
        }
    }
}
