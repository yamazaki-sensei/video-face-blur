# video-face-blur

動画内の人の顔を自動検出してぼかしを入れ、H.264 の MP4 として書き出すコマンドラインツールです。Rust 製の単体バイナリで、Python は不要です。

- 顔検出: macOS では OS 標準の [Apple Vision](https://developer.apple.com/documentation/vision) を使います。
  macOS 以外では [YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet)(モデルはバイナリに同梱、[ONNX Runtime](https://onnxruntime.ai/) で推論)を使います。
  macOS でも `--detector` で YuNet に切り替えたり、2 つを組み合わせたりできます。
  Google の [MediaPipe Face Detector](https://developers.google.com/edge/mediapipe/solutions/vision/face_detector)(BlazeFace full-range)も選べます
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

# Vision と YuNet の両方が見つけた顔だけをぼかす(服などの誤検出が減るが、見逃しが増える)
face-blur input.mp4 --detector both

# MediaPipe (BlazeFace full-range) で検出する。macOS では --accel coreml で速くなる
face-blur input.mp4 --detector mediapipe --accel coreml

# 誤検出が出る区間をぼかさない(1:46〜1:50 と、4:48 から最後まで)
face-blur input.mp4 --ignore 1:46-1:50 --ignore 4:48-

# 顔のほかに、車のスピードメーターもぼかす(meter.png は動画のフレームからメーターの周りを切り出した画像)
face-blur input.mp4 --template meter.png
```

処理が終わると、ぼかしを入れた区間を一覧で表示します。時刻は `--ignore` にそのまま渡せる形です。

```text
ぼかした区間 (2 か所):
  0:04.704-0:05.071      フレーム 141〜151 (11 フレーム)
  0:05.538-0:06.439      フレーム 166〜192 (27 フレーム)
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
| `--detector` | macOS: `vision`<br>その他: `yunet` | 顔検出器。`vision` は Apple Vision だけ。`combined` は Apple Vision に YuNet のスコアが高い検出を加える(取りこぼしが減るが遅くなる)。`both` は Apple Vision と YuNet の両方が見つけた顔だけを使う(誤検出が減るが見逃しが増える)。`yunet` は YuNet だけ(速いが誤検出が多い)。`mediapipe` は MediaPipe の BlazeFace (full-range) だけ。`vision`・`combined`・`both` は macOS のみ |
| `--threshold` | `combined`: `0.8`<br>`both`・`yunet`: `0.6`<br>`mediapipe`: `0.5` | YuNet・MediaPipe の検出スコアのしきい値。下げると取りこぼしが減り、誤検出が増える。`vision` では使わない |
| `--detect-width` | `combined`: `960`<br>`both`・`yunet`: `1280` | YuNet で検出するときに縮小する幅(px)。`0` で縮小しない。`vision` と `mediapipe` では使わない |
| `--hold` | `5` | 前後何フレームの検出結果を使って補完するか(ちらつき防止)。同じ顔の検出をつなぎ、検出の間のフレームは位置を補間するので、動く顔でも顔のまわりだけがぼける |
| `--detect-every` | `1` | 何フレームに 1 回顔を検出するか。`2`〜`3` で CPU 使用量が減る(`--hold` は自動で N-1 以上になる) |
| `--ignore START-END` | | この区間では顔を検出してもぼかさない(誤検出が出る場面などに)。時刻は `90`・`1:30`・`1:02:03.5` の形で、秒は小数も可。`4:48-` で最後まで、`-0:10` で最初から。何回でも指定できる。区間内のフレームは元のまま書き出し、区間の外で見つかった顔の補完 (`--hold`) も区間には広げない |
| `--template IMAGE` | | 顔のほかにぼかす物(車のスピードメーターなど)のお手本の画像。各フレームでお手本と特徴点 (SIFT) が一致する場所を探し、お手本の範囲を写した場所をぼかす(`--padding` では広げない)。大きさ・回転・位置が変わっても、針や数字のように一部が変わっても見つかる。お手本は動画のフレームから切り出し、周りの表示も含めて広めにとると見つかりやすい(拡大した画像では細かい特徴が合わず、見逃しが増える)。何回でも指定できる |
| `--no-shape-check` | | YuNet の検出で、顔の形(縦横比と目の間隔)による誤検出の除外をしない |
| `--threads` | `2` | YuNet・MediaPipe の推論に使うスレッド数 |
| `--accel` | `cpu` | YuNet・MediaPipe の推論を行う場所。`coreml` は macOS の Neural Engine / GPU |
| `--dump-detections FILE` | | 検出結果(矩形・スコア・どの検出器で見つけたか・YuNet なら目鼻口の位置)を JSON Lines で書き出す。誤検出の調査用。形による除外の後の結果が出るので、除外前を見たいときは `--no-shape-check` と併用 |
| `--encoder` | `x264` | `x264`(ソフトウェア)または `videotoolbox`(macOS のハードウェアエンコーダ。CPU をほとんど使わない) |
| `--crf` | `18` | 画質(x264 CRF)。小さいほど高画質・大きいファイル。`videotoolbox` ではおおよその品質に換算 |
| `--preset` | `medium` | x264 のプリセット。`veryfast` などで速くなる |
| `--no-bitrate-cap` | | 出力のビットレートを元動画以下に抑えない(既定では元動画のビットレートを上限にして、ファイルが元より大きくならないようにする) |
| `--no-audio` | | 音声を含めない |
| `--no-hw-decode` | | デコードにハードウェア (VideoToolbox) を使わない |
| `-q, --quiet` | | 進捗を表示しない |

## GUI で使う

```bash
face-blur-gui
```

ブラウザで操作画面が開きます(`cargo install` で `face-blur` と一緒に入ります)。

1. 「検出器」で顔検出のアルゴリズムを選ぶ(CLI の `--detector` と同じもの。しきい値などは CLI の既定値。前回選んだものを覚えている)。
   既定は macOS では「Apple Vision と YuNet の両方」(`both`。誤検出がいちばん少ないが見逃しが増える)、それ以外では YuNet
2. 「動画を選ぶ…」で動画を選ぶ(パスを入力して Enter でも可)。動画を再生できる画面になるので、顔以外にぼかしたい物(スピードメーターなど)があれば、
   「枠で囲んで切り出す」を押してから動画の上をドラッグして囲み、お手本にする (`--template` と同じ)。周りの模様も含めて少し広めに囲むと見つかりやすい。
   囲んだ範囲がそのままぼける範囲になる。何も切り出さなくてもよい
3. 「解析する」で、動画全体の顔と、お手本に似た場所を 1 回で検出する(お手本があるとそのぶん遅くなる)。この時点ではまだ書き出さない。
   ヘッダーの「解析する」では、この画面を飛ばしてすぐに解析する
4. ぼかす場所が、同じ顔の続きごとに一覧で出る。お手本で見つけた場所は「ぼかす物 #番号」として並ぶ。サムネイルはぼかす前の顔なので、誤検出かどうかを見分けられる。
   一覧をクリックするとその場面の頭に移動し(再生はしない)、プレビューの映像にぼかしを重ねて表示する。外した場所は赤い点線で出る。← → キーでコマ送りできる
5. 検出から漏れた場所は「手動のぼかし」で加えられる。「クリックでぼかしを追加」を押してから動画の上をクリックすると、その点を中心に円形のぼかしを加える。
   半径 (px) と、ぼかす時間 (開始・終了、0.1 秒単位) は一覧で変えられる。手動のぼかしは前後のフレームに広げず、指定した時間だけぼかす
6. 解析のあとでも、「顔以外にぼかす物」の「枠で囲んで登録」でお手本を足せる。そのお手本だけで動画全体を探し直す(顔の解析はやり直さない)。
   お手本と見つけた場所は動画ごとに保存し(検出器を変えても使う)、一覧から消せる
7. ぼかさない場所のチェックを外し、「選んだ場所をぼかして書き出す」。入力と同じフォルダに `<入力名>_blurred.mp4` を書き出す
   (すでにあれば `_blurred-2.mp4` のように番号を付け、上書きしない)

書き出しでは顔を検出し直さず、解析の結果のうち選んだ場所だけをぼかします。元の動画から 1 回だけエンコードするので、劣化はその 1 回分です。
画質は 2 種類から選べます。

| 画質 | 設定 | 1080p の実写での元動画との差 (PSNR) | ファイルの大きさ |
|---|---|---|---|
| 画質優先(既定) | x264 CRF 14・slow・ビットレート上限なし | 44 dB | 元の 3〜4 倍 |
| 元の動画と同じくらいのサイズ | CLI の既定と同じ(CRF 18・元動画のビットレートが上限) | 35.5 dB | 元とほぼ同じ |

### 解析の再開と、解析済みの動画

解析の途中経過は 30 秒ごとに保存します。アプリが止まったり「中止」したりしても、同じ動画と検出器でもう一度「解析する」と前回の続きから検出します
(済んだところまではデコードして読み飛ばすだけなので、検出よりずっと速く進みます)。
最後まで解析した動画は解析を飛ばして、すぐに確認画面になります。確認画面で外したトラックと手動のぼかしも保存し、次に開いたときに戻します。
最初からやり直すには確認画面の「解析し直す」を押します。

動画は先頭 8 MiB (1080p で 5 秒ほど) のハッシュとファイルの大きさで見分けるので、名前を変えたりコピーしたりしても同じ動画とみなします。
保存先は macOS では `~/Library/Caches/face-blur/analysis`、それ以外では `~/.cache/face-blur/analysis` です。
書き出しは途中から再開できません(中断したら最初から書き出し直します)。

操作画面は 127.0.0.1 だけで待ち受け、他のサイトからは操作できません。ファイル選択のダイアログは macOS のみです(他の OS ではパスを入力します)。

## しくみ

1. `ffprobe` で解像度・フレームレート・回転・音声を調べる
2. `ffmpeg` で 1 フレームずつ BGR 画像にデコード(回転は適用済み)。色の変換は元動画の色空間 (BT.709 など) に合わせ、
   丸めを正確にする。出力にも元動画と同じ色のタグを付ける
3. 顔を検出する。macOS の既定 (`--detector vision`) では Apple Vision を使い、
   画面全体に加えて、画面を重なりのある 6 枚(横 3 x 縦 2)に分けた画像でも検出する。
   Vision は画像を縮小してから検出するので、画面全体だけでは遠くの小さい顔を見逃すため。
   誤検出が少ない代わりに、画面の端で切れた顔や一部の横顔を見逃す

   `--detector combined` では、Vision と同時に YuNet も動かし、スコアが 0.8 以上の YuNet の検出を加えて
   Vision が見逃した顔を補う(YuNet は幅 960px に縮小して推論)。
   `--detector both` では、Vision と YuNet(既定の設定)を同時に動かし、両方が見つけた顔だけをぼかす
   (一方の矩形の中心がもう一方の矩形に入っていれば同じ顔とみなし、両方を囲む範囲をぼかす)。
   `--detector yunet` では YuNet だけを使う(既定では幅 1280px に縮小し、スコア 0.6 以上)。
   YuNet の検出のうち、正方形に近い矩形の中に目が狭く並んでいるもの(ハンドル中央のエンブレムなどに多い)は、
   スコアが 0.8 未満なら捨てる。フレームの端で切れている検出は縦横比が崩れるので対象外

   `--detector mediapipe` では MediaPipe の BlazeFace (full-range) を ONNX Runtime で推論する。
   入力が 192x192 と小さいので、Vision と同じく画面全体と 6 枚のタイルに分け、7 枚をまとめて 1 回で推論する。
   前処理(アスペクト比を保った縮小と余白)・後処理(アンカーからの復元と、重なる候補の重み付け平均)は MediaPipe と同じ
   `--template` があれば、お手本の画像に似た場所も探す。OpenCV の SIFT と同じ手順の特徴点(2 倍に拡大した画像から作るピラミッド)を
   フレームとお手本で求め、比率テストで対応をとり、RANSAC で相似変換を当てはめて、7 点以上が当てはまればお手本の範囲をぼかす。
   全体を探すのは重い(1080p で 1 回約 0.2 秒)ので、一度見つけたら次は前の位置の周りだけを探し、見失っている間は 10 回に 1 回だけ全体を探す
4. 前後 `--hold` フレームで見つかった顔も使ってぼかす。横を向いた瞬間などに検出が途切れても顔が一瞬見えてしまうのを防ぐ。
   前後の矩形をそのまま全部ぼかすと、動く顔では通り道全体がぼけてしまうので、同じ顔の検出をつないで、顔ごとに 1 つの矩形にする。
   - 前と後の両方で見つかっている顔は、直前と直後の検出の間で位置と大きさを補間する
   - 見失った直後(見つかる直前)は、最後(最初)に見つけた位置と、そこから動きが続いたとみなした位置の両方を覆う
   - 大きさは前後 2 フレームの同じ顔の検出のうちいちばん大きいものに合わせ、検出が一瞬小さくなっても顔のふちが見えないようにする

   1 フレームに顔の幅の 4 分の 1 ほど動く顔(1080p で顔の幅 125px、1 フレーム最大 33px)の合成動画では、
   顔のまわり(`--padding` で広げた範囲)の外までぼけた面積が、この範囲の 47% から 3% に減った(`--detect-every 3` では 35% から 2%)。
   顔そのものが覆われる割合は変わらない。
   ただし、検出と検出の間に顔の大きさの 0.75 倍より大きく動くと同じ顔とみなせず、前後の矩形をそれぞれぼかす(以前と同じ)。
   `--ignore` の区間では顔を検出せず、ぼかしもしない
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

`--detector both` は、Vision だけで出ていた誤検出(ピンクのダウンジャケットの袖を顔とみなしたもの)を、
1:46・4:48・5:07 の 3 か所とも消せました(ハンドルの 15 秒間も 0)。処理時間は `vision` とほぼ同じです(20 秒の動画で 20.3 秒)。
代わりに、人が映る 1 分間では、`vision` ならぼかせていた顔のうち 4 か所(子ども 2 人を含む、それぞれ 1 秒以内)が
ぼかされずに見えてしまいました。YuNet のスコアが 0.6 に届かない、うつむいた顔や小さい顔です。

`--detector mediapipe` は、同じ Mac で別の 20 秒の動画を処理したときの処理時間が 19.5 秒(`--accel coreml` で 11.3 秒、
さらに `--encoder videotoolbox --detect-every 2` で 5.0 秒)でした。同じ動画で `yunet` は 11.6 秒、`vision` は 20.5 秒です。
同じ頭部カメラの動画では、上のハンドルの 15 秒間でぼかしが入ったフレームが 450 中 68、
人が映る 1 分間では `vision` が見つけた顔の 55% しか拾えませんでした(`yunet` は 85%)。
BlazeFace は主にスマホのカメラで近くの人を撮る用途向けのモデルなので、このような動画には向かないようです。

## 注意

自動検出のため、横顔・後ろ向き・強い逆光・ごく小さい顔などは取りこぼすことがあります。
既定の `vision` では画面の端で切れた顔も取りこぼしやすいので、気になるときは `--detector combined` を試してください。
逆に、ハンドルの中央や手など、顔でないものを短い間だけ誤って検出することもあります。
`--detector yunet` では誤検出が多くなります。顔の形による除外である程度は減らしますが、
誤検出が多い動画では `--threshold 0.65` などで厳しくできます(横顔や遠くの小さい顔は取りこぼしやすくなります)。
`--detector both` は誤検出が減る代わりに、うつむいた顔や小さい顔を見逃しやすくなります。公開前の確認は特に念入りに行ってください。
`--detector mediapipe` は、遠くの小さい顔の取りこぼしと、顔でないものの誤検出がどちらも多めです(上の性能の目安を参照)。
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

MediaPipe のモデルは、[Hugging Face で配布されている](https://huggingface.co/litert-community/MediaPipe-FaceDetector-BlazeFace-Full-Range)
`blaze_face_full_range.tflite` を `tools/convert_mediapipe_model.py` で ONNX に変換したものです(`models/blaze_face_full_range.onnx`)。

## ライセンス

[MIT License](LICENSE)

同梱の顔検出モデル `face_detection_yunet_2023mar.onnx` は [OpenCV Zoo](https://github.com/opencv/opencv_zoo) のもので、MIT ライセンスです。
同梱の顔検出モデル `blaze_face_full_range.tflite`(とそれを変換した `blaze_face_full_range.onnx`)は Google の
[MediaPipe](https://developers.google.com/edge/mediapipe/solutions/vision/face_detector) のもので、
[Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0) です。
