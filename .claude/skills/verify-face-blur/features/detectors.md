# 顔検出器

利用者は `--detector` で顔の見つけ方を選ぶ。macOS の既定は Apple Vision (`vision`)。`combined` は Vision に YuNet の確実な検出を加え、`both` は両方が見つけた顔だけを使い、`yunet`・`mediapipe` は単体で使う。どれを選んでも、顔はぼけ、顔のない場面はなるべくぼけない。

## Sub-features

- `det-vision` 既定。誤検出が少ない
- `det-combined` Vision が見逃した顔 (画面の端で切れた顔など) を YuNet で補う
- `det-both` 両方が見つけた顔だけ。誤検出が減り見逃しが増える
- `det-yunet` YuNet だけ。速いが誤検出が多い。`--threshold`・`--detect-width`・`--no-shape-check` が効く
- `det-mediapipe` BlazeFace full-range。`--accel coreml` で速くなる
- `det-source` `detections.jsonl` の `source` に検出した検出器が出る

## How to get to it (user POV)

- `face-blur input.mp4 --detector combined`
- `face-blur input.mp4 --detector yunet --threshold 0.65`
- `face-blur input.mp4 --detector mediapipe --accel coreml`

## Driving it with vf

Preconditions:

- `"$VF" doctor` がすべて ok で、OS が macOS (`vision`・`combined`・`both` は macOS のみ)
- `"$VF" clip people 8:30 15` と `"$VF" clip wheel 0:20 15` 済み

- **顔がぼける。** 検出器ごとに `"$VF" run people <det> --detector <det>`。それぞれ `exit=0` で、フレーム 250 の `diff` (矩形は `default` の実行から取る) で顔が 20 以上。
- **誤検出がない。** `"$VF" run wheel vision --detector vision`。stderr が「ぼかした区間: なし」か、顔をぼかしたフレームが 0。
  比べる相手として `"$VF" run wheel yunet --detector yunet` を取り、こちらはぼかしたフレームが多い。
- **どの検出器か分かる。** `"$VF" run people combined --detector combined` の `detections.jsonl` の `source` に `vision` と `yunet` が出る。
- **CoreML。** `"$VF" run people mp-coreml --detector mediapipe --accel coreml`。`exit=0` で、stderr の秒数が `--accel cpu` の実行より短い。

## Gotchas

- サンドボックスの中では Vision も ONNX Runtime も失敗する。外で動かす
- Vision の結果は macOS のバージョンで変わる。ここに書いたフレーム番号と数は macOS 27 のもの。ずれたら利用者に伝えてこのファイルを直す
- `mediapipe` は小さい顔を見逃しやすい。フレーム 250 で見つからなければ、それはモデルの性質 (README に記載) として報告し、手順を弱めない
- `--threshold` は 0〜1 の外だと終了コード 2。`vision` には効かない
