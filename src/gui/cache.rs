//! 解析結果の保存。途中で止まった解析を続きから再開し、解析済みの動画は解析を飛ばすために使う。
//!
//! 動画は「先頭 8 MiB の FNV-1a ハッシュ + ファイルの大きさ」で見分ける (1080p で先頭の 5 秒ほど)。
//! ファイル名やパスが変わっても、中身が同じなら同じ動画とみなす。
//! 保存先は macOS では ~/Library/Caches/face-blur/analysis、それ以外では ~/.cache/face-blur/analysis
//! (FACE_BLUR_CACHE_DIR で変えられる)。
//! ファイル名は `{動画のキー}-{検出器}.json` (解析結果) と `{動画のキー}-{検出器}.selection.json` (選択)。
//! 顔以外にぼかす物のお手本は検出器によらず動画ごとで、`{動画のキー}-template-{番号}.png` (画像) と
//! `{動画のキー}-template-{番号}.json` (切り出した場所と、動画全体で見つけた場所)。

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{ErrorKind, Read};
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

use anyhow::{Context, Result, anyhow, bail};
use serde_json::{Value, json};

use face_blur::detector::{FaceBox, Source};
use face_blur::pipeline::Partial;

/// ハッシュをとる先頭の大きさ
const HEAD_BYTES: usize = 8 << 20;
/// 保存形式が変わったら上げる
const FORMAT: u64 = 1;

/// 保存してあった解析結果
#[derive(Debug, Clone, PartialEq)]
pub enum Saved {
    /// 途中まで (next_frame より前は検出済み)
    Partial(Partial),
    /// 最後まで。frames は読み込んだフレーム数
    Complete {
        frames: u64,
        faces: BTreeMap<u64, Vec<FaceBox>>,
    },
}

/// 顔以外にぼかす物のお手本 1 つ
#[derive(Debug, Clone, PartialEq)]
pub struct SavedTemplate {
    pub id: u64,
    pub image: PathBuf,
    /// 切り出したフレームと、その中の範囲 (x, y, w, h)
    pub frame: u64,
    pub rect: [u32; 4],
    /// 動画全体で見つけた場所。まだ探し終えていなければ None
    pub faces: Option<BTreeMap<u64, Vec<FaceBox>>>,
}

/// 1 つの動画と解析の設定に対応する保存先
#[derive(Debug, Clone)]
pub struct Cache {
    path: PathBuf,
    /// 動画のキー (video_key)。同じ動画の保存をまとめて消すときに使う
    key: String,
    /// 動画のパス。保存済みの一覧で名前を出すために記録する
    input: PathBuf,
    /// 検出の設定。保存したときと違えば、保存した結果は使わない
    settings: String,
}

impl Cache {
    pub fn new(input: &Path, detector: &str, settings: String) -> Result<Self> {
        let key = video_key(input)?;
        Ok(Self {
            path: analysis_dir()?.join(format!("{key}-{detector}.json")),
            key,
            input: input.to_path_buf(),
            settings,
        })
    }

    /// 検出器を決める前の、お手本だけを扱う保存先 (解析結果と選択は読み書きしない)
    pub fn for_video(input: &Path) -> Result<Self> {
        Self::new(input, "video", String::new())
    }

    pub fn key(&self) -> &str {
        &self.key
    }

    fn selection_path(&self) -> PathBuf {
        self.path.with_extension("selection.json")
    }

    /// 保存した結果。なければ、または設定や形式が違えば None
    pub fn load(&self) -> Option<Saved> {
        let v: Value = serde_json::from_slice(&std::fs::read(&self.path).ok()?).ok()?;
        if v["format"].as_u64() != Some(FORMAT) || v["settings"].as_str() != Some(&self.settings) {
            return None;
        }
        let faces = parse_faces(&v["faces"])?;
        Some(match v["frames"].as_u64() {
            Some(frames) => Saved::Complete { frames, faces },
            None => Saved::Partial(Partial {
                next_frame: v["next_frame"].as_u64()?,
                faces,
            }),
        })
    }

    pub fn save_partial(&self, p: &Partial) -> Result<()> {
        self.write(json!({
            "format": FORMAT,
            "settings": self.settings,
            "input": self.input.display().to_string(),
            "next_frame": p.next_frame,
            "frames": null,
            "faces": faces_json(&p.faces),
        }))
    }

    pub fn save_complete(&self, frames: u64, faces: &BTreeMap<u64, Vec<FaceBox>>) -> Result<()> {
        self.write(json!({
            "format": FORMAT,
            "settings": self.settings,
            "input": self.input.display().to_string(),
            "frames": frames,
            "faces": faces_json(faces),
        }))
    }

    /// 確認画面での選択 (外したトラックと手動のぼかし)。形は画面が決める
    pub fn load_selection(&self) -> Option<Value> {
        serde_json::from_slice(&std::fs::read(self.selection_path()).ok()?).ok()
    }

    pub fn save_selection(&self, selection: &Value) -> Result<()> {
        write_atomic(&self.selection_path(), selection.to_string().as_bytes())
    }

    /// 解析し直すときに、前の結果と選択を消す
    pub fn clear(&self) {
        let _ = std::fs::remove_file(&self.path);
        let _ = std::fs::remove_file(self.selection_path());
    }

    /// お手本の画像の保存先
    pub fn template_image(&self, id: u64) -> PathBuf {
        self.template_path(id, "png")
    }

    fn template_path(&self, id: u64, ext: &str) -> PathBuf {
        self.path.with_file_name(format!("{}-template-{id}.{ext}", self.key))
    }

    /// 新しいお手本の番号と画像の保存先。画像は呼び出し側が書く
    pub fn new_template(&self) -> (u64, PathBuf) {
        let id = self.templates().iter().map(|t| t.id).max().map_or(1, |m| m + 1);
        (id, self.template_path(id, "png"))
    }

    /// お手本の切り出した場所と、見つけた場所 (探し終えていなければ None) を保存する
    pub fn save_template(&self, t: &SavedTemplate) -> Result<()> {
        write_atomic(
            &self.template_path(t.id, "json"),
            json!({
                "format": FORMAT,
                "input": self.input.display().to_string(),
                "frame": t.frame,
                "rect": t.rect,
                "faces": t.faces.as_ref().map(faces_json),
            })
            .to_string()
            .as_bytes(),
        )
    }

    /// この動画のお手本 (番号順)。画像がないものは除く
    pub fn templates(&self) -> Vec<SavedTemplate> {
        let Some(dir) = self.path.parent() else { return vec![] };
        let prefix = format!("{}-template-", self.key);
        let Ok(read) = std::fs::read_dir(dir) else {
            return vec![];
        };
        let mut out: Vec<SavedTemplate> = read
            .flatten()
            .filter_map(|f| {
                let name = f.file_name().to_string_lossy().into_owned();
                let id: u64 = name.strip_prefix(&prefix)?.strip_suffix(".json")?.parse().ok()?;
                let v: Value = serde_json::from_slice(&std::fs::read(f.path()).ok()?).ok()?;
                if v["format"].as_u64() != Some(FORMAT) {
                    return None;
                }
                let rect = v["rect"].as_array()?;
                let r = |i: usize| rect.get(i)?.as_u64().map(|n| n as u32);
                let image = self.template_path(id, "png");
                image.is_file().then_some(())?;
                Some(SavedTemplate {
                    id,
                    image,
                    frame: v["frame"].as_u64()?,
                    rect: [r(0)?, r(1)?, r(2)?, r(3)?],
                    faces: if v["faces"].is_null() {
                        None
                    } else {
                        Some(parse_faces(&v["faces"])?)
                    },
                })
            })
            .collect();
        out.sort_by_key(|t| t.id);
        out
    }

    pub fn delete_template(&self, id: u64) -> Result<()> {
        for ext in ["json", "png"] {
            let path = self.template_path(id, ext);
            match std::fs::remove_file(&path) {
                Err(e) if e.kind() != ErrorKind::NotFound => {
                    return Err(e).with_context(|| format!("消せません: {}", path.display()));
                }
                _ => {}
            }
        }
        Ok(())
    }

    fn write(&self, v: Value) -> Result<()> {
        write_atomic(&self.path, v.to_string().as_bytes())
    }
}

/// 一時ファイルに書いてから置き換える。書いている途中で止まっても、前に保存した内容が壊れない
fn write_atomic(path: &Path, data: &[u8]) -> Result<()> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).with_context(|| format!("保存先を作れません: {}", dir.display()))?;
    }
    let tmp = path.with_extension("tmp");
    std::fs::write(&tmp, data).with_context(|| format!("保存できません: {}", tmp.display()))?;
    std::fs::rename(&tmp, path).with_context(|| format!("保存できません: {}", path.display()))?;
    Ok(())
}

/// 保存してある解析を動画ごとにまとめた一覧 (新しい順)
pub fn list() -> Result<Vec<Value>> {
    list_in(&analysis_dir()?)
}

/// 1 つの動画の保存 (すべての検出器の解析結果と選択) を消す。消したファイルの数を返す
pub fn delete(key: &str) -> Result<usize> {
    delete_in(&analysis_dir()?, key)
}

#[derive(Default)]
struct Entry {
    input: Option<String>,
    /// 検出器の名前 → (解析結果の中身, 選択があるか)
    detectors: BTreeMap<String, (Option<Value>, bool)>,
    bytes: u64,
    modified: u64,
}

fn list_in(dir: &Path) -> Result<Vec<Value>> {
    let read = match std::fs::read_dir(dir) {
        Ok(r) => r,
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(vec![]),
        Err(e) => return Err(e).with_context(|| format!("読めません: {}", dir.display())),
    };
    let mut entries: BTreeMap<String, Entry> = BTreeMap::new();
    for file in read.flatten() {
        let name = file.file_name().to_string_lossy().into_owned();
        let Some(key) = key_of(&name) else { continue };
        let Ok(meta) = file.metadata() else { continue };
        let entry = entries.entry(key.to_owned()).or_default();
        entry.bytes += meta.len();
        let modified = meta.modified().ok().and_then(|t| t.duration_since(UNIX_EPOCH).ok());
        entry.modified = entry.modified.max(modified.map_or(0, |d| d.as_secs()));
        // 書き途中の一時ファイルは大きさだけ数える
        let rest = &name[key.len() + 1..];
        // お手本は検出器ではないので、大きさだけ数える
        if rest.starts_with("template-") {
            continue;
        }
        if let Some(detector) = rest.strip_suffix(".selection.json") {
            entry.detectors.entry(detector.to_owned()).or_default().1 = true;
        } else if let Some(detector) = rest.strip_suffix(".json") {
            let saved: Option<Value> = std::fs::read(file.path())
                .ok()
                .and_then(|b| serde_json::from_slice(&b).ok());
            if let Some(input) = saved.as_ref().and_then(|v| v["input"].as_str()) {
                entry.input = Some(input.to_owned());
            }
            entry.detectors.entry(detector.to_owned()).or_default().0 = saved;
        }
    }
    let mut out: Vec<(u64, Value)> = entries
        .into_iter()
        .map(|(key, e)| {
            let detectors: Vec<Value> = e
                .detectors
                .into_iter()
                .map(|(name, (saved, selection))| {
                    let saved = saved.unwrap_or(Value::Null);
                    let status = match (saved["frames"].as_u64(), saved["next_frame"].as_u64()) {
                        (Some(_), _) => json!("complete"),
                        (None, Some(_)) => json!("partial"),
                        _ => Value::Null,
                    };
                    json!({
                        "name": name,
                        "status": status,
                        "frames": saved["frames"],
                        "next_frame": saved["next_frame"],
                        "selection": selection,
                    })
                })
                .collect();
            let v = json!({
                "key": key,
                "input": e.input,
                "detectors": detectors,
                "bytes": e.bytes,
                "modified": e.modified,
            });
            (e.modified, v)
        })
        .collect();
    out.sort_by_key(|(modified, _)| std::cmp::Reverse(*modified));
    Ok(out.into_iter().map(|(_, v)| v).collect())
}

fn delete_in(dir: &Path, key: &str) -> Result<usize> {
    if !valid_key(key) {
        bail!("保存の指定が正しくありません: {key}");
    }
    let read = match std::fs::read_dir(dir) {
        Ok(r) => r,
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(0),
        Err(e) => return Err(e).with_context(|| format!("読めません: {}", dir.display())),
    };
    let mut n = 0;
    for file in read.flatten() {
        if key_of(&file.file_name().to_string_lossy()) == Some(key) {
            std::fs::remove_file(file.path()).with_context(|| format!("消せません: {}", file.path().display()))?;
            n += 1;
        }
    }
    Ok(n)
}

/// `{16 桁の 16 進}-{大きさ}` (video_key の形) か
fn valid_key(key: &str) -> bool {
    key.split_once('-').is_some_and(|(hash, size)| {
        hash.len() == 16
            && hash.bytes().all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
            && !size.is_empty()
            && size.bytes().all(|b| b.is_ascii_digit())
    })
}

/// ファイル名の先頭にある動画のキー。保存のファイルでなければ None
fn key_of(name: &str) -> Option<&str> {
    let hash_end = name.find('-')?;
    let size_end = hash_end + 1 + name[hash_end + 1..].find('-')?;
    let key = &name[..size_end];
    valid_key(key).then_some(key)
}

fn analysis_dir() -> Result<PathBuf> {
    Ok(cache_dir()?.join("analysis"))
}

fn cache_dir() -> Result<PathBuf> {
    if let Some(dir) = std::env::var_os("FACE_BLUR_CACHE_DIR") {
        return Ok(PathBuf::from(dir));
    }
    let home = std::env::var_os("HOME").map(PathBuf::from);
    let base = if cfg!(target_os = "macos") {
        home.map(|h| h.join("Library/Caches"))
    } else {
        std::env::var_os("XDG_CACHE_HOME")
            .map(PathBuf::from)
            .or_else(|| home.map(|h| h.join(".cache")))
    };
    Ok(base
        .ok_or_else(|| anyhow!("保存先が分かりません (HOME がありません)"))?
        .join("face-blur"))
}

/// 先頭 HEAD_BYTES の FNV-1a (64 bit) とファイルの大きさ
fn video_key(input: &Path) -> Result<String> {
    let mut file = File::open(input).with_context(|| format!("{}", input.display()))?;
    let size = file.metadata()?.len();
    let mut head = Vec::with_capacity(HEAD_BYTES);
    file.by_ref().take(HEAD_BYTES as u64).read_to_end(&mut head)?;
    Ok(format!("{:016x}-{size}", fnv1a(&head)))
}

fn fnv1a(data: &[u8]) -> u64 {
    data.iter().fold(0xcbf2_9ce4_8422_2325, |h, &b| {
        (h ^ b as u64).wrapping_mul(0x100_0000_01b3)
    })
}

fn source_from(name: &str) -> Option<Source> {
    [
        Source::YuNet,
        Source::Vision,
        Source::MediaPipe,
        Source::Manual,
        Source::Template,
    ]
    .into_iter()
    .find(|s| s.name() == name)
}

/// [[frame, [[x, y, w, h, score, source], ...]], ...]。ぼかしに使わない特徴点は保存しない
fn faces_json(faces: &BTreeMap<u64, Vec<FaceBox>>) -> Value {
    faces
        .iter()
        .map(|(frame, boxes)| {
            let boxes: Vec<Value> = boxes
                .iter()
                .map(|b| json!([b.x, b.y, b.w, b.h, b.score, b.source.name()]))
                .collect();
            json!([frame, boxes])
        })
        .collect()
}

fn parse_faces(v: &Value) -> Option<BTreeMap<u64, Vec<FaceBox>>> {
    v.as_array()?
        .iter()
        .map(|entry| {
            let frame = entry.get(0)?.as_u64()?;
            let boxes = entry
                .get(1)?
                .as_array()?
                .iter()
                .map(|b| {
                    let n = |i: usize| b.get(i)?.as_f64().map(|v| v as f32);
                    Some(FaceBox {
                        x: n(0)?,
                        y: n(1)?,
                        w: n(2)?,
                        h: n(3)?,
                        score: n(4)?,
                        source: source_from(b.get(5)?.as_str()?)?,
                        ..Default::default()
                    })
                })
                .collect::<Option<Vec<_>>>()?;
            Some((frame, boxes))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cache_in(dir: &Path, settings: &str) -> Cache {
        Cache {
            path: dir.join("v-vision.json"),
            key: "v".into(),
            input: "/videos/v.mp4".into(),
            settings: settings.into(),
        }
    }

    const KEY: &str = "0123456789abcdef-42";

    fn cache_for(dir: &Path, key: &str, detector: &str) -> Cache {
        Cache {
            path: dir.join(format!("{key}-{detector}.json")),
            key: key.into(),
            input: "/videos/a.mp4".into(),
            settings: "s".into(),
        }
    }

    #[test]
    fn list_groups_detectors_by_video() {
        let dir = tempfile::tempdir().unwrap();
        assert!(list_in(&dir.path().join("none")).unwrap().is_empty());
        let vision = cache_for(dir.path(), KEY, "vision");
        vision.save_complete(20, &BTreeMap::new()).unwrap();
        vision.save_selection(&json!({ "keep": [] })).unwrap();
        cache_for(dir.path(), KEY, "yunet")
            .save_partial(&Partial {
                next_frame: 8,
                faces: BTreeMap::new(),
            })
            .unwrap();
        std::fs::write(dir.path().join("unrelated.json"), "{}").unwrap();

        let list = list_in(dir.path()).unwrap();
        assert_eq!(list.len(), 1);
        let v = &list[0];
        assert_eq!(v["key"], KEY);
        assert_eq!(v["input"], "/videos/a.mp4");
        assert_eq!(
            v["detectors"],
            json!([
                { "name": "vision", "status": "complete", "frames": 20, "next_frame": null, "selection": true },
                { "name": "yunet", "status": "partial", "frames": null, "next_frame": 8, "selection": false },
            ])
        );
        assert!(v["bytes"].as_u64().unwrap() > 0);
    }

    #[test]
    fn delete_removes_only_that_video() {
        let dir = tempfile::tempdir().unwrap();
        let other = "fedcba9876543210-42";
        for (key, detector) in [(KEY, "vision"), (KEY, "yunet"), (other, "vision")] {
            let c = cache_for(dir.path(), key, detector);
            c.save_complete(1, &BTreeMap::new()).unwrap();
            c.save_selection(&json!({})).unwrap();
        }
        assert_eq!(delete_in(dir.path(), KEY).unwrap(), 4);
        let list = list_in(dir.path()).unwrap();
        assert_eq!(list.len(), 1);
        assert_eq!(list[0]["key"], other);
        assert_eq!(delete_in(dir.path(), KEY).unwrap(), 0);
    }

    #[test]
    fn templates_are_saved_per_video_and_not_listed_as_detectors() {
        let dir = tempfile::tempdir().unwrap();
        let vision = cache_for(dir.path(), KEY, "vision");
        vision.save_complete(20, &BTreeMap::new()).unwrap();
        let (id, image) = vision.new_template();
        assert_eq!(id, 1);
        std::fs::write(&image, b"png").unwrap();
        let mut t = SavedTemplate {
            id,
            image,
            frame: 7,
            rect: [10, 20, 300, 140],
            faces: None,
        };
        vision.save_template(&t).unwrap();
        // 検出器が違っても、同じ動画なら同じお手本
        let yunet = cache_for(dir.path(), KEY, "yunet");
        assert_eq!(yunet.templates(), vec![t.clone()]);
        assert_eq!(yunet.new_template().0, 2);

        t.faces = Some(BTreeMap::from([(
            3,
            vec![FaceBox {
                source: Source::Template,
                ..face(5.0)
            }],
        )]));
        vision.save_template(&t).unwrap();
        assert_eq!(vision.templates(), vec![t.clone()]);

        let list = list_in(dir.path()).unwrap();
        assert_eq!(list[0]["detectors"].as_array().unwrap().len(), 1);

        vision.delete_template(id).unwrap();
        assert!(vision.templates().is_empty());
        assert!(!t.image.exists());
        vision.delete_template(id).unwrap();
    }

    #[test]
    fn delete_rejects_other_keys() {
        let dir = tempfile::tempdir().unwrap();
        for key in [
            "",
            "../x",
            "0123456789abcdef",
            "0123456789ABCDEF-1",
            "0123456789abcdef-",
            "0123456789abcdef-1/..",
        ] {
            assert!(delete_in(dir.path(), key).is_err(), "{key}");
        }
    }

    fn face(x: f32) -> FaceBox {
        FaceBox {
            x,
            y: 2.5,
            w: 30.0,
            h: 40.0,
            score: 0.75,
            source: Source::Vision,
            ..Default::default()
        }
    }

    #[test]
    fn partial_then_complete_round_trip() {
        let dir = tempfile::tempdir().unwrap();
        let cache = cache_in(dir.path(), "a");
        assert_eq!(cache.load(), None);
        let faces = BTreeMap::from([(3, vec![face(1.0), face(9.5)]), (7, vec![face(4.0)])]);
        let p = Partial {
            next_frame: 8,
            faces: faces.clone(),
        };
        cache.save_partial(&p).unwrap();
        assert_eq!(cache.load(), Some(Saved::Partial(p)));
        cache.save_complete(20, &faces).unwrap();
        assert_eq!(cache.load(), Some(Saved::Complete { frames: 20, faces }));
    }

    #[test]
    fn other_settings_do_not_reuse_results() {
        let dir = tempfile::tempdir().unwrap();
        cache_in(dir.path(), "a").save_complete(1, &BTreeMap::new()).unwrap();
        assert_eq!(cache_in(dir.path(), "b").load(), None);
    }

    #[test]
    fn key_depends_on_head_and_size() {
        let dir = tempfile::tempdir().unwrap();
        let write = |name: &str, data: &[u8]| {
            let p = dir.path().join(name);
            std::fs::write(&p, data).unwrap();
            p
        };
        let mut big = vec![7u8; HEAD_BYTES + 100];
        let a = video_key(&write("a.mp4", &big)).unwrap();
        assert_eq!(
            a,
            video_key(&write("copy.mp4", &big)).unwrap(),
            "名前が違っても同じ動画"
        );
        big[HEAD_BYTES + 50] = 8; // 先頭より後ろだけが違う (大きさは同じ) なら見分けない
        assert_eq!(a, video_key(&write("tail.mp4", &big)).unwrap());
        big[10] = 8;
        assert_ne!(a, video_key(&write("head.mp4", &big)).unwrap());
        big.push(0);
        big[10] = 7;
        assert_ne!(a, video_key(&write("longer.mp4", &big)).unwrap());
    }
}
