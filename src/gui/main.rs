//! GUI: face-blur-gui を起動すると、ブラウザで操作画面を開く。
//!
//! 1. 動画を選ぶと、動画全体の顔を検出する (書き出しはまだしない)
//! 2. 見つけた顔をトラック (同じ顔の続き) ごとに一覧にし、元動画の上にぼかしを重ねて確認できる
//!    顔のほかにぼかしたい物 (スピードメーターなど) は、画面で枠に囲んでお手本にすると、動画全体から似た場所を探して一覧に加える
//! 3. ぼかすトラックを選んで書き出す。元動画から 1 回だけエンコードするので、劣化はその 1 回分だけ
//!
//! 画面は 127.0.0.1 だけで待ち受けるローカルの HTTP サーバーが返す。

use std::collections::{BTreeMap, BTreeSet};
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
use face_blur::detector::{Detect, DetectorKind, DetectorOptions, FaceBox, Frame, Source, create_detector};
use face_blur::follow::box_at;
use face_blur::pipeline::{Analysis, Interrupted, Options, Partial, analyze, analyze_with, render};
use face_blur::review::{Track, build_tracks, kept_faces};
use face_blur::template::{Template, TemplateDetector};
use face_blur::video_io::{EncodeOptions, Encoder, VideoInfo, probe, require_ffmpeg};

mod cache;

use cache::{Cache, Saved, SavedTemplate};

const PAGE: &str = include_str!("index.html");
/// 解析の途中経過を保存する間隔 (秒)
const CHECKPOINT_SECS: u64 = 30;
/// お手本で見つけた場所のトラックの番号は、お手本の番号 * これ + 順番。顔のトラックの番号 (0 から) と重ならないようにし、
/// お手本を足したり消したりしても、ほかのトラックの番号 (保存した選択) が変わらないようにする
const TEMPLATE_TRACK_BASE: usize = 1_000_000;
/// お手本として切り出す範囲の最小の幅・高さ (px)
const MIN_TEMPLATE_SIZE: u32 = 16;

/// 今やっていること。画面は /api/status でこれを読んで表示を切り替える
#[derive(Debug, Clone, Default)]
enum Phase {
    #[default]
    Idle,
    /// 動画を開き、解析の前にお手本を切り出しているところ
    Opened,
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
    /// 開いている動画 (解析の前にお手本を切り出すときに使う)
    info: Option<VideoInfo>,
    /// 今の動画の、顔以外にぼかす物のお手本 (探し終えたもの)
    templates: Vec<SavedTemplate>,
    /// 動いている処理の種類 (faces: 顔の解析、faces_template: 顔とお手本、template: お手本だけ、render: 書き出し)。
    /// 画面の見出しに使う
    task: &'static str,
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
        (Method::Get, "/api/template-image") => return serve_template_image(req, state),
        (Method::Get, "/api/video") => video_json(state),
        (Method::Post, "/api/open") => read_json(&mut req).and_then(|body| open_video(state, &body)),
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
        (Method::Post, "/api/templates") => read_json(&mut req).and_then(|body| start_template(state, &body)),
        (Method::Post, "/api/templates/delete") => read_json(&mut req).and_then(|body| delete_template(state, &body)),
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
        Phase::Opened => ("opened", Value::Null),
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
        "task": s.task,
    })
}

/// 解析結果をトラックの一覧にして返す。矩形は実際にぼかす範囲 (padding で広げた後)。
/// faces は検出したフレームの矩形、regions はぼかす各フレームの矩形
fn analysis_json(state: &Shared) -> Result<Value> {
    let (analysis, cache, templates) = {
        let s = state.lock().unwrap();
        (s.analysis.clone(), s.cache.clone(), s.templates.clone())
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
                    let padding = if b.source == Source::Template { 0.0 } else { padding };
                    expand_box(b, padding, w, h).map(|(x0, y0, x1, y1)| json!([frame, x0, y0, x1 - x0, y1 - y0]))
                })
                .collect();
            // 各フレームで実際にぼかす範囲 (書き出しと同じ規則。follow を参照)
            let hold = a.hold as u64;
            let regions: Vec<Value> = (t.first().saturating_sub(hold)..=t.last() + hold)
                .filter(|&frame| frame < a.frames)
                .filter_map(|frame| {
                    let b = box_at(t, frame, hold)?;
                    let padding = if b.source == Source::Template { 0.0 } else { padding };
                    expand_box(&b, padding, w, h).map(|(x0, y0, x1, y1)| json!([frame, x0, y0, x1 - x0, y1 - y0]))
                })
                .collect();
            let (best_frame, best) = t.best();
            json!({
                "id": t.id,
                "first": t.first(),
                "last": t.last(),
                "best": { "frame": best_frame, "x": best.x, "y": best.y, "w": best.w, "h": best.h },
                "faces": faces,
                "regions": regions,
                "template": (t.id >= TEMPLATE_TRACK_BASE).then_some(t.id / TEMPLATE_TRACK_BASE),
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
        "templates": templates_json(&templates),
        "selection": cache.and_then(|c| c.load_selection()),
    }))
}

/// 処理を別スレッドで始める。すでに何か動いていればエラー
fn start_job(
    state: &Shared,
    phase: Phase,
    task: &'static str,
    input: PathBuf,
    job: impl FnOnce(&mut dyn FnMut(u64, Option<u64>), &AtomicBool) -> Result<Phase> + Send + 'static,
) -> Result<()> {
    let cancel = {
        let mut s = state.lock().unwrap();
        if matches!(s.phase, Phase::Analyzing | Phase::Rendering) {
            bail!("処理中です。終わるか中止してからやり直してください");
        }
        s.phase = phase;
        s.task = task;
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
            // 中止したら、解析済みなら選ぶ画面に、そうでなければお手本を切り出す画面に戻る
            Err(e) if e.is::<Interrupted>() => {
                if s.analysis.is_some() {
                    Phase::Ready
                } else if s.info.is_some() {
                    Phase::Opened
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
    let info = probe(&input)?;
    let saved = cache.load();
    // まだ探していないお手本 (解析の前に登録したものや、前に探すのを止めたもの) は、顔と同じフレームで探す
    let pending: Vec<Pending> = cache
        .templates()
        .into_iter()
        .filter(|t| t.faces.is_none())
        .filter_map(|saved| match Template::load(&saved.image) {
            Ok(t) => Some(Pending {
                saved,
                detector: TemplateDetector::new(vec![t]),
                found: BTreeMap::new(),
            }),
            Err(e) => {
                eprintln!("お手本 #{} を読めません: {e:#}", saved.id);
                None
            }
        })
        .collect();
    // お手本を探すときは、解析済みのフレームもデコードして探すので、読み飛ばしにはならない
    let resumed_from = match &saved {
        Some(Saved::Partial(p)) if pending.is_empty() => p.next_frame,
        _ => 0,
    };
    let task = match (&saved, pending.is_empty()) {
        (_, true) => "faces",
        (Some(Saved::Complete { .. }), false) => "template",
        (_, false) => "faces_template",
    };
    let shared = state.clone();
    let path = input.clone();
    start_job(state, Phase::Analyzing, task, input, move |progress, cancel| {
        {
            let mut s = shared.lock().unwrap();
            s.analysis = None;
            s.info = Some(info);
            s.templates = Vec::new();
            s.cache = Some(cache.clone());
            s.resumed_from = resumed_from;
            s.from_cache = matches!(saved, Some(Saved::Complete { .. }));
        }
        let hold = opts.hold_frames.max(opts.detect_every.max(1) - 1);
        let analysis = match saved {
            Some(Saved::Complete { frames, faces }) if pending.is_empty() => Analysis {
                info: probe(&path)?,
                frames,
                hold,
                faces,
            },
            saved if pending.is_empty() => {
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
            saved => analyze_with_templates(&path, &opts, &cache, saved, pending, progress, cancel)?,
        };
        let templates: Vec<SavedTemplate> = cache.templates().into_iter().filter(|t| t.faces.is_some()).collect();
        let tracks = all_tracks(&analysis, &templates);
        let mut s = shared.lock().unwrap();
        s.templates = templates;
        s.analysis = Some(Arc::new((analysis, tracks)));
        Ok(Phase::Ready)
    })?;
    Ok(json!({}))
}

/// まだ探していないお手本と、探している途中で見つけた場所
struct Pending {
    saved: SavedTemplate,
    detector: TemplateDetector,
    found: BTreeMap<u64, Vec<FaceBox>>,
}

/// 顔と、まだ探していないお手本を同じフレームで探し、別々に保存する。
/// 顔の解析が済んでいるフレーム (保存した結果) では顔を検出し直さず、お手本だけを探す
fn analyze_with_templates(
    path: &Path,
    opts: &Options,
    cache: &Cache,
    saved: Option<Saved>,
    mut pending: Vec<Pending>,
    progress: &mut dyn FnMut(u64, Option<u64>),
    cancel: &AtomicBool,
) -> Result<Analysis> {
    let info = probe(path)?;
    let (faces_from, done) = match saved {
        Some(Saved::Complete { faces, .. }) => (u64::MAX, faces),
        Some(Saved::Partial(p)) => (p.next_frame, p.faces),
        None => (0, BTreeMap::new()),
    };
    let faces_complete = faces_from == u64::MAX;
    let mut faces = if faces_complete {
        None
    } else {
        Some(create_detector(info.width, info.height, &opts.detector)?)
    };
    let mut detect = |index: u64, frame: Frame<'_>| -> Result<Vec<FaceBox>> {
        let found = match faces.as_mut() {
            Some(d) if index >= faces_from => d.detect(frame)?,
            _ => done.get(&index).cloned().unwrap_or_default(),
        };
        for p in pending.iter_mut() {
            let boxes = p.detector.detect(frame)?;
            if !boxes.is_empty() {
                p.found.insert(index, boxes);
            }
        }
        Ok(found)
    };
    // 顔の解析が済んでいれば、保存した結果を途中経過で上書きしない
    let mut no_checkpoint = |_: &Partial, _: bool| Ok(());
    let mut checkpoint = checkpointer(cache);
    let analysis = analyze_with(
        path,
        info,
        &mut detect,
        opts,
        Partial::default(),
        if faces_complete {
            &mut no_checkpoint
        } else {
            &mut checkpoint
        },
        Some(progress),
        cancel,
    )?;
    if !faces_complete && let Err(e) = cache.save_complete(analysis.frames, &analysis.faces) {
        eprintln!("解析結果を保存できませんでした: {e:#}");
    }
    for p in pending {
        let t = SavedTemplate {
            faces: Some(p.found),
            ..p.saved
        };
        if let Err(e) = cache.save_template(&t) {
            eprintln!("お手本 #{} で見つけた場所を保存できませんでした: {e:#}", t.id);
        }
    }
    Ok(analysis)
}

/// 顔のトラックと、お手本ごとに見つけた場所のトラック (番号は TEMPLATE_TRACK_BASE を参照)
fn all_tracks(analysis: &Analysis, templates: &[SavedTemplate]) -> Vec<Track> {
    let gap = 2 * analysis.hold as u64 + 1;
    let mut tracks = build_tracks(&analysis.faces, gap);
    for t in templates {
        let Some(faces) = &t.faces else { continue };
        tracks.extend(build_tracks(faces, gap).into_iter().map(|mut track| {
            track.id += t.id as usize * TEMPLATE_TRACK_BASE;
            track
        }));
    }
    tracks
}

/// 動画を開き、解析の前にお手本を切り出せるようにする。body は {path}
fn open_video(state: &Shared, body: &Value) -> Result<Value> {
    let input = PathBuf::from(body["path"].as_str().unwrap_or_default().trim());
    if !input.is_file() {
        bail!("ファイルがありません: {}", input.display());
    }
    let info = probe(&input)?;
    let cache = Cache::for_video(&input)?;
    let mut s = state.lock().unwrap();
    if matches!(s.phase, Phase::Analyzing | Phase::Rendering) {
        bail!("処理中です。終わるか中止してからやり直してください");
    }
    s.phase = Phase::Opened;
    s.input = Some(input);
    s.info = Some(info);
    s.analysis = None;
    s.templates = Vec::new();
    s.cache = Some(cache);
    Ok(json!({}))
}

/// 開いている動画の大きさ・フレームレートと、保存してあるお手本
fn video_json(state: &Shared) -> Result<Value> {
    let s = state.lock().unwrap();
    let (Some(info), Some(cache)) = (&s.info, &s.cache) else {
        bail!("動画を開いていません");
    };
    Ok(json!({
        "width": info.width,
        "height": info.height,
        "fps": info.fps.as_f64(),
        "frames": info.frame_count,
        "templates": templates_json(&cache.templates()),
    }))
}

/// お手本の一覧。found は見つけたフレームの数で、まだ探していなければ null
fn templates_json(templates: &[SavedTemplate]) -> Vec<Value> {
    templates
        .iter()
        .map(|t| {
            json!({
                "id": t.id,
                "frame": t.frame,
                "rect": t.rect,
                "found": t.faces.as_ref().map(|f| f.len()),
            })
        })
        .collect()
}

/// お手本の画像を返す
fn serve_template_image(req: Request, state: &Shared) -> Result<()> {
    let id = req
        .url()
        .split_once('?')
        .and_then(|(_, q)| q.strip_prefix("id="))
        .and_then(|v| v.parse::<u64>().ok());
    let cache = state.lock().unwrap().cache.clone();
    let data = match (id, cache) {
        (Some(id), Some(c)) => std::fs::read(c.template_image(id)).ok(),
        _ => None,
    };
    match data {
        Some(d) => Ok(req.respond(Response::from_data(d).with_header(content_type("image/png")))?),
        None => Ok(req.respond(Response::empty(404))?),
    }
}

/// 今のフレームの範囲をお手本として切り出す。body は {frame, x, y, w, h} (フレームの px)。
/// 解析の前なら保存するだけで、解析のときに顔と一緒に探す。解析の後なら、すぐに動画全体から似た場所を探し始める
fn start_template(state: &Shared, body: &Value) -> Result<Value> {
    let (input, info, analysis, cache) = {
        let s = state.lock().unwrap();
        if matches!(s.phase, Phase::Analyzing | Phase::Rendering) {
            bail!("処理中です。終わるか中止してからやり直してください");
        }
        let info = s.analysis.as_ref().map(|a| a.0.info.clone()).or_else(|| s.info.clone());
        match (&s.input, info, &s.cache) {
            (Some(i), Some(info), Some(c)) => (i.clone(), info, s.analysis.clone(), c.clone()),
            _ => bail!("動画を開いていません"),
        }
    };
    let num = |k: &str| {
        body[k]
            .as_f64()
            .filter(|n| n.is_finite() && *n >= 0.0)
            .map(|n| n.round() as u64)
            .ok_or_else(|| anyhow!("お手本の {k} が正しくありません"))
    };
    let frame = num("frame")?;
    let (x, y) = (num("x")? as u32, num("y")? as u32);
    let w = (num("w")? as u32).min(info.width.saturating_sub(x));
    let h = (num("h")? as u32).min(info.height.saturating_sub(y));
    if w < MIN_TEMPLATE_SIZE || h < MIN_TEMPLATE_SIZE {
        bail!("お手本の範囲が小さすぎます。{MIN_TEMPLATE_SIZE}px 以上の大きさで囲んでください");
    }

    let (id, image) = cache.new_template();
    if let Some(dir) = image.parent() {
        std::fs::create_dir_all(dir).with_context(|| format!("保存先を作れません: {}", dir.display()))?;
    }
    let time = (frame as f64 + 0.5) / info.fps.as_f64();
    let (ffmpeg, _) = require_ffmpeg()?;
    let out = Command::new(ffmpeg)
        .args(["-v", "error", "-y", "-ss", &format!("{time:.6}"), "-i"])
        .arg(&input)
        .args(["-frames:v", "1", "-vf", &format!("crop={w}:{h}:{x}:{y}")])
        .arg(&image)
        .output()
        .context("ffmpeg を起動できません")?;
    if !out.status.success() || !image.is_file() {
        bail!(
            "お手本を切り出せません: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        );
    }
    let template = match Template::load(&image) {
        Ok(t) => t,
        Err(e) => {
            let _ = std::fs::remove_file(&image);
            return Err(e);
        }
    };
    let mut saved = SavedTemplate {
        id,
        image,
        frame,
        rect: [x, y, w, h],
        faces: None,
    };
    cache.save_template(&saved)?;
    let Some(analysis) = analysis else {
        return Ok(json!({ "id": id, "searching": false }));
    };

    let shared = state.clone();
    let path = input.clone();
    let job_cache = cache.clone();
    let result = start_job(state, Phase::Analyzing, "template", input, move |progress, cancel| {
        let mut detector = TemplateDetector::new(vec![template]);
        let found = analyze_with(
            &path,
            info,
            &mut |_, frame| detector.detect(frame),
            &Options::default(),
            Partial::default(),
            &mut |_, _| Ok(()),
            Some(progress),
            cancel,
        );
        let found = match found {
            Ok(a) => a,
            Err(e) => {
                // 途中で止めたお手本は残さない
                let _ = job_cache.delete_template(id);
                return Err(e);
            }
        };
        saved.faces = Some(found.faces);
        job_cache.save_template(&saved)?;
        let mut s = shared.lock().unwrap();
        s.templates.push(saved);
        let tracks = all_tracks(&analysis.0, &s.templates);
        s.analysis = Some(Arc::new((analysis.0.clone(), tracks)));
        Ok(Phase::Ready)
    });
    if let Err(e) = result {
        let _ = cache.delete_template(id);
        return Err(e);
    }
    Ok(json!({ "id": id, "searching": true }))
}

/// お手本と、それで見つけた場所を消す。body は {id}
fn delete_template(state: &Shared, body: &Value) -> Result<Value> {
    let id = body["id"]
        .as_u64()
        .ok_or_else(|| anyhow!("消すお手本を指定してください"))?;
    let mut s = state.lock().unwrap();
    if matches!(s.phase, Phase::Analyzing | Phase::Rendering) {
        bail!("処理中です。終わるか中止してから消してください");
    }
    let Some(cache) = s.cache.clone() else {
        bail!("動画を開いていません");
    };
    cache.delete_template(id)?;
    s.templates.retain(|t| t.id != id);
    if let Some(analysis) = s.analysis.clone() {
        let tracks = all_tracks(&analysis.0, &s.templates);
        s.analysis = Some(Arc::new((analysis.0.clone(), tracks)));
    }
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
    start_job(
        state,
        Phase::Rendering,
        "render",
        input.clone(),
        move |progress, cancel| {
            let faces = kept_faces(&analysis.1, &keep);
            let result = render(&input, &output, &opts, &faces, Some(progress), cancel);
            if result.is_err() {
                let _ = std::fs::remove_file(&output); // 書きかけを残さない
            }
            result.map(|_| Phase::Done(output))
        },
    )?;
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
