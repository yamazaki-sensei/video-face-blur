//! FFmpeg を使った動画の読み込み・書き出し。
//!
//! フレームは ffmpeg の rawvideo (bgr24) パイプでやり取りする。
//! ffmpeg に任せることで、回転メタデータ(スマホ縦動画)の適用、
//! H.264 (libx264 / VideoToolbox) での出力、元動画の音声の引き継ぎを確実に行える。

use std::ffi::OsStr;
use std::io::{ErrorKind, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::thread::JoinHandle;

use anyhow::{Context, Result, anyhow, bail};
use serde_json::Value;

/// MP4 にそのままコピーできる音声コーデック。これ以外は AAC に再エンコードする。
const MP4_COPYABLE_AUDIO: &[&str] = &["aac", "mp3", "alac", "ac3", "eac3", "opus", "flac"];

#[derive(Debug, thiserror::Error)]
#[error("ffmpeg / ffprobe が見つかりません。インストールして PATH を通してください。")]
pub struct FfmpegNotFound;

fn which(name: &str) -> Option<PathBuf> {
    let path = std::env::var_os("PATH")?;
    std::env::split_paths(&path)
        .map(|dir| dir.join(name))
        .find(|p| p.is_file())
}

/// ffmpeg と ffprobe のパスを返す。
pub fn require_ffmpeg() -> Result<(PathBuf, PathBuf)> {
    match (which("ffmpeg"), which("ffprobe")) {
        (Some(ffmpeg), Some(ffprobe)) => Ok((ffmpeg, ffprobe)),
        _ => Err(FfmpegNotFound.into()),
    }
}

/// 有理数のフレームレート (num/den)。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rate {
    pub num: u64,
    pub den: u64,
}

impl Rate {
    pub fn new(num: u64, den: u64) -> Self {
        let g = gcd(num, den).max(1);
        Self {
            num: num / g,
            den: den / g,
        }
    }

    pub fn as_f64(self) -> f64 {
        self.num as f64 / self.den as f64
    }

    /// "30000/1001" や "30" をパースする。0 や不正な値は None。
    pub fn parse(s: &str) -> Option<Self> {
        let s = s.trim();
        let (num, den) = match s.split_once('/') {
            Some((n, d)) => (n.trim().parse::<f64>().ok()?, d.trim().parse::<f64>().ok()?),
            None => (s.parse::<f64>().ok()?, 1.0),
        };
        if !(num.is_finite() && den.is_finite()) || num <= 0.0 || den <= 0.0 {
            return None;
        }
        if num.fract() == 0.0 && den.fract() == 0.0 {
            return Some(Self::new(num as u64, den as u64));
        }
        // "29.97" のような小数は 1/1000 単位の分数にする
        Some(Self::new((num / den * 1000.0).round() as u64, 1000))
    }
}

impl std::fmt::Display for Rate {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.den == 1 {
            write!(f, "{}", self.num)
        } else {
            write!(f, "{}/{}", self.num, self.den)
        }
    }
}

fn gcd(a: u64, b: u64) -> u64 {
    if b == 0 { a } else { gcd(b, a % b) }
}

#[derive(Debug, Clone, PartialEq)]
pub struct VideoInfo {
    /// 回転適用後の幅
    pub width: u32,
    /// 回転適用後の高さ
    pub height: u32,
    pub fps: Rate,
    pub frame_count: Option<u64>,
    pub audio_codec: Option<String>,
    pub duration: Option<f64>,
    /// 映像のビットレート (bps)。映像ストリームにない場合はファイル全体の値で代用する
    pub bit_rate: Option<u64>,
    pub color: Color,
}

/// 元動画の色の表し方。BGR との変換と、出力の色のタグに使う。
///
/// ffmpeg は色行列を指定しないと BT.601 で変換し、出力にタグも付けない。
/// HD の動画 (BT.709) では色がわずかにずれ、プレーヤーによって見え方も変わるので、元動画の値に合わせる。
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Color {
    /// swscale の色行列の名前 (bt709 など)。分からなければ None で、ffmpeg の既定に任せる
    pub matrix: Option<&'static str>,
    /// フルレンジ (0〜255) か。false ならリミテッドレンジ (16〜235)
    pub full_range: bool,
    /// 出力にそのまま付ける ffprobe の color_space / color_primaries / color_transfer
    pub space: Option<String>,
    pub primaries: Option<String>,
    pub transfer: Option<String>,
}

impl Color {
    fn from_stream(stream: &Value) -> Self {
        let tag = |k: &str| {
            stream
                .get(k)
                .and_then(Value::as_str)
                .filter(|v| !matches!(*v, "" | "unknown" | "reserved" | "unspecified"))
                .map(str::to_owned)
        };
        let space = tag("color_space");
        let matrix = match space.as_deref() {
            Some("bt709") => Some("bt709"),
            Some("smpte170m") => Some("smpte170m"),
            Some("bt470bg") => Some("bt470"),
            Some("fcc") => Some("fcc"),
            Some("smpte240m") => Some("smpte240m"),
            Some("bt2020nc" | "bt2020c") => Some("bt2020"),
            _ => None,
        };
        Self {
            matrix,
            full_range: tag("color_range").as_deref() == Some("pc"),
            space: space.filter(|_| matrix.is_some()),
            primaries: tag("color_primaries"),
            transfer: tag("color_transfer"),
        }
    }

    fn range(&self) -> &'static str {
        if self.full_range { "pc" } else { "tv" }
    }

    /// YUV → BGR24 のフィルタ (デコード側)
    fn to_bgr_filter(&self) -> String {
        let mut f = String::from("scale=");
        if let Some(m) = self.matrix {
            f += &format!("in_color_matrix={m}:in_range={}:", self.range());
        }
        f + SWS_FLAGS + ",format=bgr24"
    }

    /// BGR24 → YUV 4:2:0 のフィルタ (エンコード側)。元動画の色のタグも付け直す。
    /// ffmpeg はフレームの値をタグに使うので、-color_primaries などの出力オプションでは付かない
    fn to_yuv_filter(&self) -> String {
        let mut f = String::from("scale=");
        if let Some(m) = self.matrix {
            f += &format!("out_color_matrix={m}:out_range={}:", self.range());
        }
        f += SWS_FLAGS;
        f += ",format=yuv420p";
        let mut params = Vec::new();
        for (key, v) in [
            ("colorspace", &self.space),
            ("color_primaries", &self.primaries),
            ("color_trc", &self.transfer),
        ] {
            if let Some(v) = v {
                params.push(format!("{key}={v}"));
            }
        }
        if self.matrix.is_some() {
            params.push(format!("range={}", self.range()));
        }
        if !params.is_empty() {
            f += &format!(",setparams={}", params.join(":"));
        }
        f
    }
}

/// 色変換の丸めとクロマの補間を正確にする。既定より遅いが、変換による劣化が減る
/// (1080p の実写で PSNR 51 dB → 61 dB)
const SWS_FLAGS: &str = "flags=accurate_rnd+full_chroma_int";

impl VideoInfo {
    /// bgr24 の 1 フレームのバイト数
    pub fn frame_bytes(&self) -> usize {
        self.width as usize * self.height as usize * 3
    }
}

fn as_number(v: &Value) -> Option<f64> {
    match v {
        Value::Number(n) => n.as_f64(),
        Value::String(s) => s.trim().parse().ok(),
        _ => None,
    }
}

fn rotation_of(stream: &Value) -> i64 {
    if let Some(r) = stream.pointer("/tags/rotate").and_then(as_number) {
        return r as i64;
    }
    if let Some(list) = stream.get("side_data_list").and_then(Value::as_array) {
        for side in list {
            if let Some(r) = side.get("rotation").and_then(as_number) {
                return r as i64;
            }
        }
    }
    0
}

/// ffprobe で解像度・フレームレート・回転・音声を調べる。
pub fn probe(path: &Path) -> Result<VideoInfo> {
    let (_, ffprobe) = require_ffmpeg()?;
    let out = Command::new(ffprobe)
        .args(["-v", "error", "-print_format", "json", "-show_streams", "-show_format"])
        .arg(path)
        .stdin(Stdio::null())
        .output()
        .context("ffprobe を起動できません")?;
    if !out.status.success() {
        bail!(
            "動画を解析できません: {}\n{}",
            path.display(),
            String::from_utf8_lossy(&out.stderr).trim()
        );
    }
    let data: Value = serde_json::from_slice(&out.stdout).context("ffprobe の出力を読めません")?;
    let streams = data
        .get("streams")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let kind = |s: &&Value, k: &str| s.get("codec_type").and_then(Value::as_str) == Some(k);
    let video = streams
        .iter()
        .find(|s| kind(s, "video"))
        .ok_or_else(|| anyhow!("映像ストリームがありません: {}", path.display()))?;
    let audio = streams.iter().find(|s| kind(s, "audio"));

    let dim = |k: &str| video.get(k).and_then(as_number).map(|v| v as u32);
    let (mut width, mut height) = match (dim("width"), dim("height")) {
        (Some(w), Some(h)) if w > 0 && h > 0 => (w, h),
        _ => bail!("映像の解像度が分かりません: {}", path.display()),
    };
    if rotation_of(video).abs() % 180 == 90 {
        std::mem::swap(&mut width, &mut height);
    }

    let rate = |k: &str| video.get(k).and_then(Value::as_str).and_then(Rate::parse);
    let fps = rate("avg_frame_rate")
        .or_else(|| rate("r_frame_rate"))
        .unwrap_or(Rate::new(30, 1));

    let mut frame_count = video
        .get("nb_frames")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit()))
        .and_then(|s| s.parse().ok());

    let duration = [Some(video), data.get("format")]
        .into_iter()
        .flatten()
        .find_map(|src| src.get("duration").and_then(as_number));
    if frame_count.is_none()
        && let Some(d) = duration
    {
        frame_count = Some((d * fps.as_f64()).round() as u64);
    }

    // MKV などは映像ストリームに bit_rate がないので、ファイル全体の値(音声込み)で代用する
    let bit_rate = [Some(video), data.get("format")]
        .into_iter()
        .flatten()
        .find_map(|src| src.get("bit_rate").and_then(as_number))
        .filter(|&b| b > 0.0)
        .map(|b| b as u64);

    Ok(VideoInfo {
        width,
        height,
        fps,
        frame_count,
        bit_rate,
        audio_codec: audio
            .and_then(|a| a.get("codec_name"))
            .and_then(Value::as_str)
            .map(str::to_owned),
        duration,
        color: Color::from_stream(video),
    })
}

/// 子プロセスの stderr を別スレッドで読み切る(パイプが詰まって止まらないように)。
fn drain_stderr(child: &mut Child) -> JoinHandle<String> {
    let mut stderr = child.stderr.take().expect("stderr is piped");
    std::thread::spawn(move || {
        let mut buf = Vec::new();
        let _ = stderr.read_to_end(&mut buf);
        String::from_utf8_lossy(&buf).trim().to_string()
    })
}

/// 1 フレームずつ BGR (H, W, 3) で読み込む。可変フレームレートは CFR にそろえる。
pub trait FrameSource {
    /// buf に次のフレームを書き込む。動画の終わりなら false。
    fn read_frame(&mut self, buf: &mut [u8]) -> Result<bool>;
    fn finish(self) -> Result<()>;
}

/// フレームを書き出す先。
pub trait FrameSink {
    fn write_frame(&mut self, frame: &[u8]) -> Result<()>;
    fn finish(self) -> Result<()>;
}

pub struct FrameReader {
    child: Child,
    stdout: ChildStdout,
    stderr: Option<JoinHandle<String>>,
}

impl FrameReader {
    /// hw_decode: macOS では VideoToolbox でデコードする(使えなければ ffmpeg がソフトウェアに切り替える)。
    pub fn open(path: &Path, info: &VideoInfo, hw_decode: bool) -> Result<Self> {
        let (ffmpeg, _) = require_ffmpeg()?;
        let mut cmd = Command::new(ffmpeg);
        cmd.args(["-v", "error", "-nostdin"]);
        if hw_decode && cfg!(target_os = "macos") {
            cmd.args(["-hwaccel", "videotoolbox"]);
        }
        cmd.arg("-i")
            .arg(path)
            .args(["-map", "0:v:0", "-fps_mode", "cfr", "-r"])
            .arg(info.fps.to_string())
            .arg("-vf")
            .arg(info.color.to_bgr_filter())
            .args(["-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1"])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        let mut child = cmd.spawn().context("ffmpeg を起動できません")?;
        let stdout = child.stdout.take().expect("stdout is piped");
        let stderr = Some(drain_stderr(&mut child));
        Ok(Self { child, stdout, stderr })
    }
}

impl FrameSource for FrameReader {
    fn read_frame(&mut self, buf: &mut [u8]) -> Result<bool> {
        let mut filled = 0;
        while filled < buf.len() {
            match self.stdout.read(&mut buf[filled..]) {
                Ok(0) => return Ok(false), // 途中で切れた最後のフレームは捨てる
                Ok(n) => filled += n,
                Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                Err(e) => return Err(e).context("ffmpeg からの読み込みに失敗しました"),
            }
        }
        Ok(true)
    }

    fn finish(mut self) -> Result<()> {
        drop(self.stdout);
        let status = self.child.wait()?;
        let stderr = self.stderr.take().and_then(|h| h.join().ok()).unwrap_or_default();
        // 読み終える前に止めた場合は SIGPIPE で終わるので、シグナル終了はエラーにしない
        if status.code().is_some_and(|c| c != 0) {
            bail!("ffmpeg のデコードに失敗しました:\n{stderr}");
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum Encoder {
    /// libx264 (ソフトウェア)。高画質だが CPU を多く使う
    X264,
    /// macOS の VideoToolbox (ハードウェア)。CPU をほとんど使わない
    Videotoolbox,
}

#[derive(Debug, Clone)]
pub struct EncodeOptions {
    pub encoder: Encoder,
    pub crf: u8,
    pub preset: String,
    /// 出力のビットレートを元動画のビットレート以下に抑える
    pub cap_bitrate: bool,
}

impl Default for EncodeOptions {
    fn default() -> Self {
        Self {
            encoder: Encoder::X264,
            crf: 18,
            preset: "medium".into(),
            cap_bitrate: true,
        }
    }
}

/// VideoToolbox の -q:v (1〜100、大きいほど高画質) を x264 の CRF からおおまかに換算する。
pub fn videotoolbox_quality(crf: u8) -> u8 {
    (100i32 - crf as i32 * 2).clamp(1, 100) as u8
}

/// BGR フレームを受け取り、H.264 / yuv420p の MP4 に書き出す。元動画の音声も引き継ぐ。
pub struct VideoWriter {
    child: Child,
    stdin: Option<ChildStdin>,
    stderr: Option<JoinHandle<String>>,
}

impl VideoWriter {
    pub fn create(output: &Path, info: &VideoInfo, audio_source: Option<&Path>, enc: &EncodeOptions) -> Result<Self> {
        let (ffmpeg, _) = require_ffmpeg()?;
        let mut args: Vec<&OsStr> = Vec::new();
        let size = format!("{}x{}", info.width, info.height);
        let fps = info.fps.to_string();
        let duration = info.duration.map(|d| format!("{d:.6}"));
        let quality = videotoolbox_quality(enc.crf).to_string();
        let crf = enc.crf.to_string();
        // CRF / 品質指定のまま、ピークを元動画のビットレートで頭打ちにする。
        // 元より高いビットレートで再エンコードしても、すでに失われた画質は戻らないため。
        // VBV バッファは 1 秒分。大きくすると短い動画で上限を超えやすくなる
        let max_rate_arg = info.bit_rate.filter(|_| enc.cap_bitrate).map(|b| b.to_string());

        args.extend(
            [
                "-v", "error", "-y", "-nostdin", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s",
            ]
            .map(OsStr::new),
        );
        args.push(size.as_ref());
        args.push("-r".as_ref());
        args.push(fps.as_ref());
        args.extend(["-i", "pipe:0"].map(OsStr::new));

        match (audio_source, &info.audio_codec) {
            (Some(src), Some(codec)) => {
                // 音声は映像の長さで切る。-shortest は最終フレームを落とすことがあるため使わない
                if let Some(d) = &duration {
                    args.push("-t".as_ref());
                    args.push(d.as_ref());
                }
                args.push("-i".as_ref());
                args.push(src.as_os_str());
                args.extend(["-map", "0:v:0", "-map", "1:a:0"].map(OsStr::new));
                if MP4_COPYABLE_AUDIO.contains(&codec.as_str()) {
                    args.extend(["-c:a", "copy"].map(OsStr::new));
                } else {
                    args.extend(["-c:a", "aac", "-b:a", "192k"].map(OsStr::new));
                }
            }
            _ => args.extend(["-map", "0:v:0"].map(OsStr::new)),
        }
        // yuv420p は偶数サイズが必要
        let pad = if info.width % 2 == 1 || info.height % 2 == 1 {
            "pad=ceil(iw/2)*2:ceil(ih/2)*2,"
        } else {
            ""
        };
        let filter = format!("{pad}{}", info.color.to_yuv_filter());
        args.push("-vf".as_ref());
        args.push(filter.as_ref());
        match enc.encoder {
            Encoder::X264 => {
                args.extend(["-c:v", "libx264", "-preset"].map(OsStr::new));
                args.push(enc.preset.as_ref());
                args.push("-crf".as_ref());
                args.push(crf.as_ref());
                if let Some(rate) = &max_rate_arg {
                    args.extend(["-maxrate", rate.as_str(), "-bufsize", rate.as_str()].map(OsStr::new));
                }
            }
            Encoder::Videotoolbox => {
                args.extend(["-c:v", "h264_videotoolbox", "-q:v"].map(OsStr::new));
                args.push(quality.as_ref());
                if let Some(rate) = &max_rate_arg {
                    args.extend(["-maxrate", rate.as_str()].map(OsStr::new));
                }
            }
        }
        args.extend(["-pix_fmt", "yuv420p", "-profile:v", "high", "-movflags", "+faststart"].map(OsStr::new));
        args.push(output.as_os_str());

        let mut child = Command::new(ffmpeg)
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .context("ffmpeg を起動できません")?;
        let stdin = child.stdin.take();
        let stderr = Some(drain_stderr(&mut child));
        Ok(Self { child, stdin, stderr })
    }

    fn wait(&mut self) -> Result<()> {
        drop(self.stdin.take());
        let status = self.child.wait()?;
        let stderr = self.stderr.take().and_then(|h| h.join().ok()).unwrap_or_default();
        if !status.success() {
            bail!("ffmpeg のエンコードに失敗しました:\n{stderr}");
        }
        Ok(())
    }
}

impl FrameSink for VideoWriter {
    fn write_frame(&mut self, frame: &[u8]) -> Result<()> {
        let stdin = self.stdin.as_mut().ok_or_else(|| anyhow!("ffmpeg は終了しています"))?;
        if let Err(e) = stdin.write_all(frame) {
            if e.kind() == ErrorKind::BrokenPipe {
                // ffmpeg が先に落ちた。理由は stderr にある
                self.wait()?;
            }
            return Err(e).context("ffmpeg への書き込みに失敗しました");
        }
        Ok(())
    }

    fn finish(mut self) -> Result<()> {
        self.wait()
    }
}

impl Drop for VideoWriter {
    fn drop(&mut self) {
        if self.stdin.is_some() {
            // エラーで途中終了したときに ffmpeg を残さない
            drop(self.stdin.take());
            let _ = self.child.wait();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_rates() {
        assert_eq!(Rate::parse("30/1"), Some(Rate::new(30, 1)));
        assert_eq!(Rate::parse("30000/1001"), Some(Rate::new(30000, 1001)));
        assert_eq!(Rate::parse("60"), Some(Rate::new(60, 1)));
        assert_eq!(Rate::parse("0/0"), None);
        assert_eq!(Rate::parse("0"), None);
        assert_eq!(Rate::parse(""), None);
        assert_eq!(Rate::new(60, 2).to_string(), "30");
        assert_eq!(Rate::new(30000, 1001).to_string(), "30000/1001");
    }

    #[test]
    fn videotoolbox_quality_is_monotonic() {
        assert!(videotoolbox_quality(18) > videotoolbox_quality(28));
        assert_eq!(videotoolbox_quality(0), 100);
        assert_eq!(videotoolbox_quality(51), 1);
    }
}
