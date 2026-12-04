//! GUI: face-blur-gui を起動すると、ブラウザで操作画面を開く。
//!
//! 1. 動画を選ぶと、動画全体の顔を検出する (書き出しはまだしない)
//! 2. 見つけた顔をトラック (同じ顔の続き) ごとに一覧にし、元動画の上にぼかしを重ねて確認できる
//! 3. ぼかすトラックを選んで書き出す。元動画から 1 回だけエンコードするので、劣化はその 1 回分だけ
//!
//! 画面は 127.0.0.1 だけで待ち受けるローカルの HTTP サーバーが返す。

use std::collections::BTreeSet;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow, bail};
use serde_json::{Value, json};
use tiny_http::{Header, Method, Request, Response, Server, StatusCode};

use clap::ValueEnum;
use face_blur::blur::{ManualBlur, expand_box};
use face_blur::detector::{DetectorKind, DetectorOptions};
use face_blur::pipeline::{Analysis, Interrupted, Options, Partial, analyze, render};
use face_blur::review::{Track, build_tracks, kept_faces};
use face_blur::video_io::{EncodeOptions, Encoder, probe};

mod cache;

use cache::{Cache, Saved};

const PAGE: &str = include_str!("index.html");
/// 解析の途中経過を保存する間隔 (秒)
const CHECKPOINT_SECS: u64 = 30;

/// 今やっていること。画面は /api/status でこれを読んで表示を切り替える
#[derive(Debug, Clone, Default)]
enum Phase {
    #[default]
    Idle,
    Analyzing,
    /// 解析が終わり、ぼかす顔を選んでいるところ
    Ready,
    Rendering,
    Done(PathBuf),
    Failed(String),
}

#[derive(Default)]
struct State {
    phase: Phase,
    input: Option<PathBuf>,
    /// 処理済みのフレーム数と全体のフレーム数
    progress: (u64, Option<u64>),
    /// 今の処理を始めた時刻 (fps と残り時間の計算に使う)
    started: Option<Instant>,
    analysis: Option<Arc<(Analysis, Vec<Track>)>>,
    /// 今の動画の解析結果と選択の保存先
    cache: Option<Cache>,
    /// 前回の続きから解析しているなら、そのフレーム番号 (それより前は読み飛ばす)
    resumed_from: u64,
    /// 解析を飛ばして保存した結果を使ったか
    from_cache: bool,
    cancel: Arc<AtomicBool>,
}

type Shared = Arc<Mutex<State>>;

/// 書き出しの画質
fn encode_options(quality: &str) -> EncodeOptions {
    match quality {
        // ファイルの大きさを元動画と同じくらいに抑える (CLI の既定と同じ)
        "compact" => EncodeOptions::default(),
        // 画質優先。1080p の実写で、元動画との PSNR は上限ありの 35.5 dB に対して 44 dB。ファイルは元の 4 倍ほどになる
        _ => EncodeOptions {
            encoder: Encoder::X264,
            crf: 14,
            preset: "slow".into(),
            cap_bitrate: false,
        },
    }
}

fn main() -> ExitCode {
    let server = match Server::http("127.0.0.1:0") {
        Ok(s) => s,
        Err(e) => {
            eprintln!("エラー: サーバーを起動できません: {e}");
            return ExitCode::from(1);
        }
    };
    let port = server.server_addr().to_ip().map(|a| a.port()).unwrap_or_default();
    let url = format!("http://127.0.0.1:{port}/");
    eprintln!("face-blur GUI: {url}\n(終了するには Ctrl-C)");
    if std::env::var_os("FACE_BLUR_GUI_NO_BROWSER").is_none() {
        open_browser(&url);
    }

    let state: Shared = Arc::default();
    for request in server.incoming_requests() {
        let state = state.clone();
        // 動画の配信は長くかかるので、リクエストごとにスレッドを分ける
        std::thread::spawn(move || {
            if let Err(e) = handle(request, &state, port) {
                eprintln!("{e:#}");
            }
        });
    }
    ExitCode::SUCCESS
}

fn handle(mut req: Request, state: &Shared, port: u16) -> Result<()> {
    // 他のサイトからこのサーバーを操作されないよう、Host と Origin を確かめる (DNS rebinding と CSRF の対策)
    let host_ok =
        header(&req, "Host").is_some_and(|h| h == format!("127.0.0.1:{port}") || h == format!("localhost:{port}"));
    let origin_ok = header(&req, "Origin")
        .is_none_or(|o| o == format!("http://127.0.0.1:{port}") || o == format!("http://localhost:{port}"));
    if !host_ok || !origin_ok {
        return Ok(req.respond(Response::empty(403))?);
    }

    let path = req.url().split('?').next().unwrap_or_default().to_owned();
    let result = match (req.method(), path.as_str()) {
        (Method::Get, "/") => {
            return Ok(req.respond(Response::from_string(PAGE).with_header(content_type("text/html; charset=utf-8")))?);
        }
        (Method::Get, "/video") => return serve_video(req, state),
        (Method::Get, "/api/status") => Ok(status(state)),
        (Method::Get, "/api/detectors") => Ok(detectors_json()),
        (Method::Get, "/api/version") => Ok(version_json()),
        (Method::Get, "/api/analysis") => analysis_json(state),
        (Method::Post, "/api/pick") => pick_file(),
        (Method::Post, "/api/analyze") => read_json(&mut req).and_then(|body| start_analyze(state, &body)),
        (Method::Post, "/api/render") => read_json(&mut req).and_then(|body| start_render(state, &body)),
        (Method::Post, "/api/cancel") => {
            state.lock().unwrap().cancel.store(true, Ordering::Relaxed);
            Ok(json!({}))
        }
        (Method::Post, "/api/reveal") => reveal(state),
        (Method::Post, "/api/selection") => read_json(&mut req).and_then(|body| save_selection(state, &body)),
        (Method::Get, "/api/caches") => cache::list().map(|list| json!({ "caches": list })),
        (Method::Post, "/api/caches/delete") => read_json(&mut req).and_then(|body| delete_cache(state, &body)),
        _ => return Ok(req.respond(Response::empty(404))?),
    };
    let (code, body) = match result {
        Ok(v) => (200, v),
        Err(e) => (400, json!({ "error": format!("{e:#}") })),
    };
    req.respond(
        Response::from_string(body.to_string())
            .with_status_code(code)
            .with_header(content_type("application/json")),
    )?;
    Ok(())
}

fn header(req: &Request, name: &'static str) -> Option<String> {
    req.headers()
        .iter()
        .find(|h| h.field.equiv(name))
        .map(|h| h.value.as_str().to_owned())
}

fn content_type(v: &str) -> Header {
    Header::from_bytes("Content-Type", v).expect("valid header")
}

fn read_json(req: &mut Request) -> Result<Value> {
    let mut body = String::new();
    req.as_reader().read_to_string(&mut body)?;
    Ok(serde_json::from_str(&body)?)
}

/// ビルドしたときの git のコミット (build.rs が入れる)
fn version_json() -> Value {
    json!({
        "version": env!("CARGO_PKG_VERSION"),
        "commit": env!("FACE_BLUR_GIT_COMMIT"),
        "branch": env!("FACE_BLUR_GIT_BRANCH"),
        "dirty": env!("FACE_BLUR_GIT_DIRTY") == "true",
    })
}

fn status(state: &Shared) -> Value {
    let s = state.lock().unwrap();
    let (phase, detail) = match &s.phase {
        Phase::Idle => ("idle", Value::Null),
        Phase::Analyzing => ("analyzing", Value::Null),
        Phase::Ready => ("ready", Value::Null),
        Phase::Rendering => ("rendering", Value::Null),
        Phase::Done(out) => ("done", json!(out.display().to_string())),
        Phase::Failed(msg) => ("error", json!(msg)),
    };
    json!({
        "phase": phase,
        "detail": detail,
        "input": s.input.as_ref().map(|p| p.display().to_string()),
        "done": s.progress.0,
        "total": s.progress.1,
        "elapsed": s.started.map(|t| t.elapsed().as_secs_f64()),
        "resumed_from": s.resumed_from,
        "from_cache": s.from_cache,
    })
}

/// 解析結果をトラックの一覧にして返す。矩形は実際にぼかす範囲 (padding で広げた後)
fn analysis_json(state: &Shared) -> Result<Value> {
    let (analysis, cache) = {
        let s = state.lock().unwrap();
        (s.analysis.clone(), s.cache.clone())
    };
    let analysis = analysis.ok_or_else(|| anyhow!("まだ解析していません"))?;
    let (a, tracks) = analysis.as_ref();
    let padding = Options::default().blur.padding;
    let (w, h) = (a.info.width, a.info.height);
    let tracks: Vec<Value> = tracks
        .iter()
        .map(|t| {
            let faces: Vec<Value> = t
                .faces
                .iter()
                .filter_map(|(frame, b)| {
                    expand_box(b, padding, w, h).map(|(x0, y0, x1, y1)| json!([frame, x0, y0, x1 - x0, y1 - y0]))
                })
                .collect();
            let (best_frame, best) = t.best();
            json!({
                "id": t.id,
                "first": t.first(),
                "last": t.last(),
                "best": { "frame": best_frame, "x": best.x, "y": best.y, "w": best.w, "h": best.h },
                "faces": faces,
            })
        })
        .collect();
    Ok(json!({
        "width": w,
        "height": h,
        "fps": a.info.fps.as_f64(),
        "frames": a.frames,
        "hold": a.hold,
        "tracks": tracks,
        "selection": cache.and_then(|c| c.load_selection()),
    }))
}

/// 処理を別スレッドで始める。すでに何か動いていればエラー
fn start_job(
    state: &Shared,
    phase: Phase,
    input: PathBuf,
    job: impl FnOnce(&mut dyn FnMut(u64, Option<u64>), &AtomicBool) -> Result<Phase> + Send + 'static,
) -> Result<()> {
    let cancel = {
        let mut s = state.lock().unwrap();
        if matches!(s.phase, Phase::Analyzing | Phase::Rendering) {
            bail!("処理中です。終わるか中止してからやり直してください");
        }
        s.phase = phase;
        s.input = Some(input);
        s.progress = (0, None);
        s.started = Some(Instant::now());
        s.resumed_from = 0;
        s.cancel = Arc::new(AtomicBool::new(false));
        s.cancel.clone()
    };
    let state = state.clone();
    std::thread::spawn(move || {
        let mut progress = |done, total| {
            let mut s = state.lock().unwrap();
            // 読み飛ばしが終わったところから測り直し、速さと残り時間に読み飛ばしの分を含めない
            if s.resumed_from > 0 && s.progress.0 <= s.resumed_from && done > s.resumed_from {
                s.started = Some(Instant::now());
            }
            s.progress = (done, total);
        };
        let result = job(&mut progress, &cancel);
        let mut s = state.lock().unwrap();
        s.phase = match result {
            Ok(phase) => phase,
            // 中止したら、解析済みなら選ぶ画面に、そうでなければ最初に戻る
            Err(e) if e.is::<Interrupted>() => {
                if s.analysis.is_some() {
                    Phase::Ready
                } else {
                    Phase::Idle
                }
            }
            Err(e) => Phase::Failed(format!("{e:#}")),
        };
    });
    Ok(())
}

/// 画面で選べる検出器と、その名前・説明。CLI の --detector と同じもの (この OS で使えるものだけ)
fn detector_choices() -> Vec<(DetectorKind, &'static str, &'static str)> {
    let all = [
        (
            DetectorKind::Vision,
            "Apple Vision",
            "誤検出が少ない。画面の端で切れた顔や横顔を見逃すことがある",
        ),
        (
            DetectorKind::Combined,
            "Apple Vision + YuNet",
            "Vision が見逃した顔を YuNet で補う。見逃しが減るが遅い",
        ),
        (
            DetectorKind::Both,
            "Apple Vision と YuNet の両方",
            "両方が見つけた顔だけ。誤検出がいちばん少ないが、見逃しが増える",
        ),
        (DetectorKind::Yunet, "YuNet", "速いが、ハンドルなどの誤検出が多い"),
        (
            DetectorKind::Mediapipe,
            "MediaPipe (BlazeFace)",
            "Google の顔検出。遠くの小さい顔は苦手",
        ),
    ];
    let mac_only = |k: DetectorKind| matches!(k, DetectorKind::Vision | DetectorKind::Combined | DetectorKind::Both);
    all.into_iter()
        .filter(|(k, _, _)| cfg!(target_os = "macos") || !mac_only(*k))
        .collect()
}

/// GUI の既定の検出器。macOS では誤検出がいちばん少ない both (一覧で外す手間が減る)。
/// 見逃しは増えるので、気になれば画面で vision などに切り替える。CLI の既定 (vision) とは違う
fn default_detector() -> DetectorKind {
    if cfg!(target_os = "macos") {
        DetectorKind::Both
    } else {
        DetectorKind::default()
    }
}

/// CLI の --detector に渡す名前 (vision など)
fn detector_name(kind: DetectorKind) -> String {
    kind.to_possible_value()
        .map(|v| v.get_name().to_owned())
        .unwrap_or_default()
}

fn detectors_json() -> Value {
    let choices: Vec<Value> = detector_choices()
        .into_iter()
        .map(|(k, label, hint)| json!({ "value": detector_name(k), "label": label, "hint": hint }))
        .collect();
    json!({ "default": detector_name(default_detector()), "choices": choices })
}

fn start_analyze(state: &Shared, body: &Value) -> Result<Value> {
    let input = PathBuf::from(body["path"].as_str().unwrap_or_default().trim());
    if !input.is_file() {
        bail!("ファイルがありません: {}", input.display());
    }
    let kind = match body["detector"].as_str() {
        Some(name) => DetectorKind::from_str(name, true).map_err(|_| anyhow!("知らない検出器です: {name}"))?,
        None => default_detector(),
    };
    if !detector_choices().iter().any(|(k, _, _)| *k == kind) {
        bail!("この OS では使えない検出器です: {}", detector_name(kind));
    }
    let opts = Options {
        detector: DetectorOptions {
            kind,
            score_threshold: kind.default_threshold(),
            detect_width: kind.default_detect_width(),
            ..DetectorOptions::default()
        },
        ..Options::default()
    };
    // 結果を左右する設定がすべて同じときだけ、保存した結果を使う
    let settings = format!(
        "{:?} every={} hold={}",
        opts.detector, opts.detect_every, opts.hold_frames
    );
    let cache = Cache::new(&input, &detector_name(kind), settings)?;
    if body["force"].as_bool() == Some(true) {
        cache.clear();
    }
    let saved = cache.load();
    let resumed_from = match &saved {
        Some(Saved::Partial(p)) => p.next_frame,
        _ => 0,
    };
    let shared = state.clone();
    let path = input.clone();
    start_job(state, Phase::Analyzing, input, move |progress, cancel| {
        {
            let mut s = shared.lock().unwrap();
            s.analysis = None;
            s.cache = Some(cache.clone());
            s.resumed_from = resumed_from;
            s.from_cache = matches!(saved, Some(Saved::Complete { .. }));
        }
        let analysis = match saved {
            Some(Saved::Complete { frames, faces }) => Analysis {
                info: probe(&path)?,
                frames,
                hold: opts.hold_frames.max(opts.detect_every.max(1) - 1),
                faces,
            },
            saved => {
                let resume = match saved {
                    Some(Saved::Partial(p)) => p,
                    _ => Partial::default(),
                };
                let analysis = analyze(&path, &opts, resume, &mut checkpointer(&cache), Some(progress), cancel)?;
                if let Err(e) = cache.save_complete(analysis.frames, &analysis.faces) {
                    eprintln!("解析結果を保存できませんでした: {e:#}");
                }
                analysis
            }
        };
        let tracks = build_tracks(&analysis.faces, 2 * analysis.hold as u64 + 1);
        shared.lock().unwrap().analysis = Some(Arc::new((analysis, tracks)));
        Ok(Phase::Ready)
    })?;
    Ok(json!({}))
}

/// 途中経過を CHECKPOINT_SECS 秒ごと (FACE_BLUR_CHECKPOINT_SECS で変えられる) と、中断したときに保存する。
/// 保存に失敗しても解析は続ける
fn checkpointer(cache: &Cache) -> impl FnMut(&Partial, bool) -> Result<()> + '_ {
    let every = std::env::var("FACE_BLUR_CHECKPOINT_SECS")
        .ok()
        .and_then(|v| v.parse().ok())
        .map_or(Duration::from_secs(CHECKPOINT_SECS), Duration::from_secs_f64);
    let mut last = Instant::now();
    move |partial, finishing| {
        if finishing || last.elapsed() >= every {
            last = Instant::now();
            if let Err(e) = cache.save_partial(partial) {
                eprintln!("途中経過を保存できませんでした: {e:#}");
            }
        }
        Ok(())
    }
}

/// 確認画面での選択を保存する。次に同じ動画を開いたときに戻す
fn save_selection(state: &Shared, body: &Value) -> Result<Value> {
    let cache = state
        .lock()
        .unwrap()
        .cache
        .clone()
        .ok_or_else(|| anyhow!("まだ解析していません"))?;
    cache.save_selection(body)?;
    Ok(json!({}))
}

/// 1 つの動画の保存 (すべての検出器の解析結果と選択) を消す
fn delete_cache(state: &Shared, body: &Value) -> Result<Value> {
    let key = body["key"]
        .as_str()
        .ok_or_else(|| anyhow!("消す保存を指定してください"))?;
    // 解析を始めるのと入れ違いにならないよう、消し終わるまで止めておく
    let mut s = state.lock().unwrap();
    if s.cache.as_ref().is_some_and(|c| c.key() == key) {
        if matches!(s.phase, Phase::Analyzing) {
            bail!("解析中の動画の保存は消せません。終わるか中止してから消してください");
        }
        // 開いている動画なら、選択の自動保存で書き戻されないようにする
        s.cache = None;
    }
    let deleted = cache::delete(key)?;
    Ok(json!({ "deleted": deleted }))
}

fn start_render(state: &Shared, body: &Value) -> Result<Value> {
    let (input, analysis) = {
        let s = state.lock().unwrap();
        match (&s.input, &s.analysis) {
            (Some(i), Some(a)) => (i.clone(), a.clone()),
            _ => bail!("まだ解析していません"),
        }
    };
    let keep: BTreeSet<usize> = body["keep"]
        .as_array()
        .map(|ids| ids.iter().filter_map(|v| v.as_u64()).map(|v| v as usize).collect())
        .unwrap_or_default();
    let opts = Options {
        encode: encode_options(body["quality"].as_str().unwrap_or("high")),
        manual: parse_manual(&body["manual"])?,
        ..Options::default()
    };
    let output = free_output_path(&input);
    start_job(state, Phase::Rendering, input.clone(), move |progress, cancel| {
        let faces = kept_faces(&analysis.1, &keep);
        let result = render(&input, &output, &opts, &faces, Some(progress), cancel);
        if result.is_err() {
            let _ = std::fs::remove_file(&output); // 書きかけを残さない
        }
        result.map(|_| Phase::Done(output))
    })?;
    Ok(json!({}))
}

/// 画面で加えた円形のぼかし [{x, y, radius, start, end}, ...] を読む
fn parse_manual(v: &Value) -> Result<Vec<ManualBlur>> {
    let Some(items) = v.as_array() else {
        return Ok(Vec::new());
    };
    items
        .iter()
        .map(|item| {
            let num = |k: &str| {
                item[k]
                    .as_f64()
                    .filter(|n| n.is_finite())
                    .ok_or_else(|| anyhow!("手動のぼかしの {k} が数値ではありません"))
            };
            let m = ManualBlur {
                x: num("x")? as f32,
                y: num("y")? as f32,
                radius: num("radius")? as f32,
                start: num("start")?,
                end: num("end")?,
            };
            if m.radius <= 0.0 {
                bail!("手動のぼかしの半径は正の値にしてください");
            }
            if m.start < 0.0 || m.end <= m.start {
                bail!(
                    "手動のぼかしの終了は開始より後にしてください ({:.1}〜{:.1} 秒)",
                    m.start,
                    m.end
                );
            }
            Ok(m)
        })
        .collect()
}

/// <入力名>_blurred.mp4。すでにあれば _blurred-2.mp4 のように番号を付け、既存のファイルは上書きしない
fn free_output_path(input: &Path) -> PathBuf {
    let stem = input.file_stem().unwrap_or_default().to_string_lossy();
    (1..)
        .map(|n| {
            let suffix = if n == 1 { String::new() } else { format!("-{n}") };
            input.with_file_name(format!("{stem}_blurred{suffix}.mp4"))
        })
        .find(|p| !p.exists())
        .expect("some name is free")
}

/// 元動画を返す。<video> のシークのため Range リクエストに応える
fn serve_video(req: Request, state: &Shared) -> Result<()> {
    let Some(path) = state.lock().unwrap().input.clone() else {
        return Ok(req.respond(Response::empty(404))?);
    };
    let mut file = File::open(&path).with_context(|| format!("{}", path.display()))?;
    let size = file.metadata()?.len();
    let range = header(&req, "Range").and_then(|r| parse_range(&r, size));
    let (start, end) = range.unwrap_or((0, size.saturating_sub(1)));
    let len = if size == 0 { 0 } else { end - start + 1 };
    file.seek(SeekFrom::Start(start))?;
    let mut headers = vec![
        content_type("video/mp4"),
        Header::from_bytes("Accept-Ranges", "bytes").expect("valid header"),
    ];
    let code = if range.is_some() {
        headers.push(Header::from_bytes("Content-Range", format!("bytes {start}-{end}/{size}")).expect("valid header"));
        206
    } else {
        200
    };
    let response = Response::new(StatusCode(code), headers, file.take(len), Some(len as usize), None);
    // 再生中のシークでブラウザが接続を切るのは普通のことなので、エラーにしない
    let _ = req.respond(response);
    Ok(())
}

/// "bytes=START-END" / "bytes=START-" / "bytes=-SUFFIX" を (開始, 終了) にする (終了も含む)
fn parse_range(v: &str, size: u64) -> Option<(u64, u64)> {
    let (a, b) = v.strip_prefix("bytes=")?.split(',').next()?.split_once('-')?;
    let last = size.checked_sub(1)?;
    let (start, end) = match (a.trim(), b.trim()) {
        ("", n) => (size.saturating_sub(n.parse().ok()?), last),
        (s, "") => (s.parse().ok()?, last),
        (s, e) => (s.parse().ok()?, e.parse::<u64>().ok()?.min(last)),
    };
    (start <= end).then_some((start, end))
}

/// macOS のファイル選択ダイアログで動画を選ぶ。キャンセルなら path は null
fn pick_file() -> Result<Value> {
    if !cfg!(target_os = "macos") {
        bail!("ファイル選択のダイアログは macOS でのみ使えます。動画のパスを入力してください");
    }
    let out = Command::new("osascript")
        .args([
            "-e",
            "activate",
            "-e",
            r#"POSIX path of (choose file with prompt "ぼかす動画を選んでください" of type {"public.movie"})"#,
        ])
        .output()
        .context("osascript を起動できません")?;
    let path = String::from_utf8_lossy(&out.stdout).trim().to_owned();
    Ok(json!({ "path": if out.status.success() && !path.is_empty() { Some(path) } else { None } }))
}

/// 書き出したファイルを Finder などで表示する
fn reveal(state: &Shared) -> Result<Value> {
    let Phase::Done(out) = state.lock().unwrap().phase.clone() else {
        bail!("まだ書き出していません");
    };
    if cfg!(target_os = "macos") {
        Command::new("open").arg("-R").arg(&out).status()?;
    } else if let Some(dir) = out.parent() {
        opener().arg(dir).status()?;
    }
    Ok(json!({}))
}

fn opener() -> Command {
    if cfg!(target_os = "macos") {
        Command::new("open")
    } else if cfg!(windows) {
        let mut c = Command::new("cmd");
        c.args(["/c", "start", ""]);
        c
    } else {
        Command::new("xdg-open")
    }
}

fn open_browser(url: &str) {
    if opener().arg(url).status().map(|s| !s.success()).unwrap_or(true) {
        eprintln!("ブラウザを開けませんでした。上の URL を開いてください");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ranges() {
        assert_eq!(parse_range("bytes=0-", 100), Some((0, 99)));
        assert_eq!(parse_range("bytes=10-19", 100), Some((10, 19)));
        assert_eq!(parse_range("bytes=90-200", 100), Some((90, 99)));
        assert_eq!(parse_range("bytes=-10", 100), Some((90, 99)));
        assert_eq!(parse_range("bytes=100-", 100), None);
        assert_eq!(parse_range("items=0-1", 100), None);
    }

    #[test]
    fn output_path_never_overwrites() {
        let dir = std::env::temp_dir().join(format!("face-blur-gui-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let input = dir.join("a.mp4");
        assert_eq!(free_output_path(&input), dir.join("a_blurred.mp4"));
        std::fs::write(dir.join("a_blurred.mp4"), b"").unwrap();
        assert_eq!(free_output_path(&input), dir.join("a_blurred-2.mp4"));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
