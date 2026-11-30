# video-face-blur

動画内の人の顔を自動検出してぼかしを入れ、H.264 の MP4 として書き出すコマンドラインツールです。Rust 製の単体バイナリで、Python は不要です。

- 顔検出: macOS では OS 標準の [Apple Vision](https://developer.apple.com/documentation/vision) を使います。
  macOS 以外では [YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet)(モデルはバイナリに同梱、[ONNX Runtime](https://onnxruntime.ai/) で推論)を使います。
  macOS でも `--detector` で YuNet に切り替えたり、2 つを組み合わせたりできます
- 出力: MP4 / H.264 (yuv420p) / 入力と同じ解像度・フレームレート。音声は元動画から引き継ぎます
- 対応確認済み: MP4・H.264・1920x1080・30fps(スマホの縦撮りなど回転メタデータつきの動画も可)

## 必要なもの

- [FFmpeg](https://ffmpeg.org/) 5.1 以上(`ffmpeg` と `ffprobe` に PATH が通っていること。libx264 つきのビルド)
- ビルドする場合: [Rust](https://rustup.rs/) 1.92 以上。macOS では Xcode Command Line Tools も必要

```bash
# macOS
brew install ffmpeg
# Ubuntu / Debian
sudo apt install ffmpeg
# Windows
winget install Gyan.FFmpeg
```

## インストール

```bash
git clone https://github.com/yamazaki-sensei/video-face-blur.git
cd video-face-blur
cargo install --path . --locked
```

`~/.cargo/bin/face-blur` に入ります(rustup で Rust を入れていれば PATH は通っています)。
初回のビルドでは ONNX Runtime のビルド済みライブラリを自動でダウンロードします。

## 使い方

```bash
face-blur input.mp4                      # → input_blurred.mp4
face-blur input.mp4 -o output.mp4        # 出力先を指定
face-blur input.mp4 --mode mosaic        # モザイクにする
face-blur input.mp4 --detect-width 1920  # 遠くの小さい顔も拾う(遅くなる)

# CPU 使用量を抑える (macOS)
face-blur input.mp4 --encoder videotoolbox --detect-every 2

# Vision が見逃す顔(画面の端で切れた顔など)も YuNet で拾う(遅くなる)
face-blur input.mp4 --detector combined

# 速さを優先する(誤検出は増える)
face-blur input.mp4 --detector yunet
```

### 主なオプション

| オプション | 既定値 | 説明 |
|---|---|---|
| `-o, --output` | `<入力名>_blurred.mp4` | 出力ファイル |
| `-y, --overwrite` | | 出力ファイルがあれば上書き |
| `--mode` | `gaussian` | `gaussian`(ぼかし)または `mosaic`(モザイク) |
| `--strength` | `1.0` | ぼかしの強さ。大きいほど強い |
| `--padding` | `0.25` | 顔の矩形を広げる割合。髪や輪郭まで隠したいときは大きく |
| `--shape` | `ellipse` | ぼかす領域の形(`ellipse` / `rect`) |
| `--detector` | macOS: `vision`<br>その他: `yunet` | 顔検出器。`vision` は Apple Vision だけ。`combined` は Apple Vision に YuNet のスコアが高い検出を加える(取りこぼしが減るが遅くなる)。`yunet` は YuNet だけ(速いが誤検出が多い)。`vision` と `combined` は macOS のみ |
| `--threshold` | `combined`: `0.8`<br>`yunet`: `0.6` | YuNet の検出スコアのしきい値。下げると取りこぼしが減り、誤検出が増える。`vision` では使わない |
| `--detect-width` | `combined`: `960`<br>`yunet`: `1280` | YuNet で検出するときに縮小する幅(px)。`0` で縮小しない。`vision` では使わない |
| `--hold` | `5` | 前後何フレームの検出結果を使って補完するか(ちらつき防止) |
| `--detect-every` | `1` | 何フレームに 1 回顔を検出するか。`2`〜`3` で CPU 使用量が減る(`--hold` は自動で N-1 以上になる) |
| `--no-shape-check` | | YuNet の検出で、顔の形(縦横比と目の間隔)による誤検出の除外をしない |
| `--threads` | `2` | YuNet の推論に使うスレッド数 |
| `--accel` | `cpu` | YuNet の推論を行う場所。`coreml` は macOS の Neural Engine / GPU |
| `--dump-detections FILE` | | 検出結果(矩形・スコア・どの検出器で見つけたか・YuNet なら目鼻口の位置)を JSON Lines で書き出す。誤検出の調査用。形による除外の後の結果が出るので、除外前を見たいときは `--no-shape-check` と併用 |
| `--encoder` | `x264` | `x264`(ソフトウェア)または `videotoolbox`(macOS のハードウェアエンコーダ。CPU をほとんど使わない) |
| `--crf` | `18` | 画質(x264 CRF)。小さいほど高画質・大きいファイル。`videotoolbox` ではおおよその品質に換算 |
| `--preset` | `medium` | x264 のプリセット。`veryfast` などで速くなる |
| `--no-bitrate-cap` | | 出力のビットレートを元動画以下に抑えない(既定では元動画のビットレートを上限にして、ファイルが元より大きくならないようにする) |
| `--no-audio` | | 音声を含めない |
| `--no-hw-decode` | | デコードにハードウェア (VideoToolbox) を使わない |
| `-q, --quiet` | | 進捗を表示しない |

## しくみ

1. `ffprobe` で解像度・フレームレート・回転・音声を調べる
2. `ffmpeg` で 1 フレームずつ BGR 画像にデコード(回転は適用済み)
3. 顔を検出する。macOS の既定 (`--detector vision`) では Apple Vision を使い、
   画面全体に加えて、画面を重なりのある 6 枚(横 3 x 縦 2)に分けた画像でも検出する。
   Vision は画像を縮小してから検出するので、画面全体だけでは遠くの小さい顔を見逃すため。
   誤検出が少ない代わりに、画面の端で切れた顔や一部の横顔を見逃す

   `--detector combined` では、Vision と同時に YuNet も動かし、スコアが 0.8 以上の YuNet の検出を加えて
   Vision が見逃した顔を補う(YuNet は幅 960px に縮小して推論)。
   `--detector yunet` では YuNet だけを使う(既定では幅 1280px に縮小し、スコア 0.6 以上)。
   YuNet の検出のうち、正方形に近い矩形の中に目が狭く並んでいるもの(ハンドル中央のエンブレムなどに多い)は、
   スコアが 0.8 未満なら捨てる。フレームの端で切れている検出は縦横比が崩れるので対象外
4. 前後 `--hold` フレームで見つかった顔もまとめてぼかす。横を向いた瞬間などに検出が途切れても顔が一瞬見えてしまうのを防ぐ
5. `ffmpeg` (libx264 / VideoToolbox) で H.264 にエンコードし、元の音声を多重化。ビットレートは元動画の値を上限にする

デコード・検出とぼかし・エンコードは別スレッドで動き、フレームのバッファは使い回します。

## 性能の目安

Apple Silicon (M2 Max) の Mac で 1080p / 30fps の 20 秒の動画を処理したときの CPU 時間:

| 設定 | face-blur | ffmpeg | 処理時間 |
|---|---|---|---|
| 既定 (`--detector vision`) | 18.6 秒 | 22.9 秒 | 21.4 秒 |
| `--encoder videotoolbox` | 18.6 秒 | 5.4 秒 | 20.0 秒 |
| `--encoder videotoolbox --detect-every 2` | 10.4 秒 | 4.8 秒 | 10.7 秒 |
| `--detector combined` | 23.9 秒 | 22.7 秒 | 20.9 秒 |
| `--detector yunet` | 7.3 秒 | 21.3 秒 | 9.9 秒 |
| `--detector yunet --encoder videotoolbox --detect-every 2 --accel coreml` | 4.5 秒 | 3.9 秒 | 4.6 秒 |

Apple Vision を使う `vision` / `combined` は YuNet だけのときより 2 倍ほど時間がかかりますが、誤検出がずっと少なくなります。
運転中の頭部カメラの動画(16 分)で試したところ、顔のない 15 秒間(ハンドルが映っている)でぼかしが入ったフレームは
YuNet だけでは 450 中 272、`vision` と `combined` では 0 でした。人が多く映る場面では、YuNet が見逃していたうつむいた顔なども拾えました。

## 注意

自動検出のため、横顔・後ろ向き・強い逆光・ごく小さい顔などは取りこぼすことがあります。
既定の `vision` では画面の端で切れた顔も取りこぼしやすいので、気になるときは `--detector combined` を試してください。
逆に、ハンドルの中央や手など、顔でないものを短い間だけ誤って検出することもあります。
`--detector yunet` では誤検出が多くなります。顔の形による除外である程度は減らしますが、
誤検出が多い動画では `--threshold 0.65` などで厳しくできます(横顔や遠くの小さい顔は取りこぼしやすくなります)。
Apple Vision の検出結果は macOS のバージョンによって変わることがあります。
公開前には必ず出力を目視で確認してください。

## 開発

```bash
cargo test
```

`ffmpeg` がない環境では、動画を使うテストはスキップされます。
Apple Vision を使うテストは macOS でのみ動きます。

同梱モデルは、OpenCV Zoo の `face_detection_yunet_2023mar.onnx`(入力 640x640 固定)の入力サイズを
`tools/make_dynamic_model.py` で可変にしたものです(`models/face_detection_yunet_2023mar_dynamic.onnx`)。

## ライセンス

[MIT License](LICENSE)

同梱の顔検出モデル `face_detection_yunet_2023mar.onnx` は [OpenCV Zoo](https://github.com/opencv/opencv_zoo) のもので、MIT ライセンスです。
