# video-face-blur

動画内の人の顔を自動検出してぼかしを入れ、H.264 の MP4 として書き出すコマンドラインツールです。Rust 製の単体バイナリで、Python は不要です。

- 顔検出: [YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet)(モデルはバイナリに同梱)を [ONNX Runtime](https://onnxruntime.ai/) で推論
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
| `--threshold` | `0.6` | 検出スコアのしきい値。下げると取りこぼしが減り、誤検出が増える |
| `--detect-width` | `1280` | 検出時に縮小する幅(px)。`0` で縮小しない |
| `--hold` | `5` | 前後何フレームの検出結果を使って補完するか(ちらつき防止) |
| `--detect-every` | `1` | 何フレームに 1 回顔を検出するか。`2`〜`3` で CPU 使用量が減る(`--hold` は自動で N-1 以上になる) |
| `--threads` | `2` | 顔検出の推論に使うスレッド数 |
| `--accel` | `cpu` | 顔検出の推論を行う場所。`coreml` は macOS の Neural Engine / GPU |
| `--dump-detections FILE` | | 検出結果(矩形・スコア・目鼻口の位置)を JSON Lines で書き出す。誤検出の調査用 |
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
3. YuNet で顔を検出(既定では幅 1280px に縮小して推論し、座標を元の解像度に戻す)
4. 前後 `--hold` フレームで見つかった顔もまとめてぼかす。横を向いた瞬間などに検出が途切れても顔が一瞬見えてしまうのを防ぐ
5. `ffmpeg` (libx264 / VideoToolbox) で H.264 にエンコードし、元の音声を多重化。ビットレートは元動画の値を上限にする

デコード・検出とぼかし・エンコードは別スレッドで動き、フレームのバッファは使い回します。

## 性能の目安

Apple Silicon の Mac で 1080p / 30fps の 20 秒の動画を処理したときの CPU 時間:

| 設定 | face-blur | ffmpeg | 処理時間 |
|---|---|---|---|
| 既定 | 7.1 秒 | 21.4 秒 | 9.4 秒 |
| `--encoder videotoolbox` | 7.0 秒 | 3.5 秒 | 8.3 秒 |
| `--encoder videotoolbox --detect-every 2 --accel coreml` | 4.1 秒 | 3.5 秒 | 4.3 秒 |

## 注意

自動検出のため、横顔・後ろ向き・強い逆光・ごく小さい顔などは取りこぼすことがあります。
逆に、ハンドルの中央など顔に似た丸いものを誤って検出することもあります。
公開前には必ず出力を目視で確認してください。

## 開発

```bash
cargo test
```

`ffmpeg` がない環境では、動画を使うテストはスキップされます。

同梱モデルは、OpenCV Zoo の `face_detection_yunet_2023mar.onnx`(入力 640x640 固定)の入力サイズを
`tools/make_dynamic_model.py` で可変にしたものです(`models/face_detection_yunet_2023mar_dynamic.onnx`)。

## ライセンス

[MIT License](LICENSE)

同梱の顔検出モデル `face_detection_yunet_2023mar.onnx` は [OpenCV Zoo](https://github.com/opencv/opencv_zoo) のもので、MIT ライセンスです。
