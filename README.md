# video-face-blur

動画内の人の顔を自動検出してぼかしを入れ、H.264 の MP4 として書き出すコマンドラインツールです。

- 顔検出: [YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet)(OpenCV の `FaceDetectorYN`、モデル同梱)
- 出力: MP4 / H.264 (High, yuv420p) / 入力と同じ解像度・フレームレート。音声は元動画から引き継ぎます
- 対応確認済み: MP4・H.264・1920x1080・30fps(スマホの縦撮りなど回転メタデータつきの動画も可)

## 必要なもの

- Python 3.10 以上
- [FFmpeg](https://ffmpeg.org/) 5.1 以上(`ffmpeg` と `ffprobe` に PATH が通っていること。libx264 つきのビルド)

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
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e .
```

## 使い方

```bash
face-blur input.mp4                      # → input_blurred.mp4
face-blur input.mp4 -o output.mp4        # 出力先を指定
face-blur input.mp4 --mode mosaic        # モザイクにする
face-blur input.mp4 --detect-width 1920  # 遠くの小さい顔も拾う(遅くなる)
```

`python -m face_blur input.mp4` でも実行できます。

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
| `--crf` | `18` | 画質(x264 CRF)。小さいほど高画質・大きいファイル |
| `--preset` | `medium` | x264 のプリセット。`veryfast` などで速くなる |
| `--no-audio` | | 音声を含めない |
| `-q, --quiet` | | 進捗を表示しない |

## しくみ

1. `ffprobe` で解像度・フレームレート・回転・音声を調べる
2. `ffmpeg` で 1 フレームずつ BGR 画像にデコード(回転は適用済み)
3. YuNet で顔を検出(既定では幅 1280px に縮小して推論し、座標を元の解像度に戻す)
4. 前後 `--hold` フレームで見つかった顔もまとめてぼかす。横を向いた瞬間などに検出が途切れても顔が一瞬見えてしまうのを防ぐ
5. `ffmpeg` (libx264) で H.264 にエンコードし、元の音声を多重化

## 性能の目安

1080p / 30fps の動画を 2 コアの CPU で処理して約 11 fps(実時間の約 0.37 倍速)。
`--detect-width 960` や `--preset veryfast` で速くなります。

## 注意

自動検出のため、横顔・後ろ向き・強い逆光・ごく小さい顔などは取りこぼすことがあります。
公開前には必ず出力を目視で確認してください。

## 開発

```bash
pip install -e ".[dev]"
pytest
```

## ライセンス

同梱の顔検出モデル `face_detection_yunet_2023mar.onnx` は [OpenCV Zoo](https://github.com/opencv/opencv_zoo) のもので、MIT ライセンスです。
