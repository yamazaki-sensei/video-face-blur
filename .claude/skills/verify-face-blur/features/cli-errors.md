# CLI のエラー

利用者が間違った使い方をすると、face-blur は何も書き出さずに日本語の理由を出して終了コード 2 で終わる。既存の出力は `-y` なしでは上書きしない。

## Sub-features

- `err-missing-input` 入力がない
- `err-overwrite` 出力が既にあり `-y` がない
- `err-threshold` `--threshold` が 0〜1 の外
- `err-crf` `--crf` が 0〜51 の外
- `err-strength` `--strength` が 0 以下

## How to get to it (user POV)

- `face-blur nope.mp4`
- `face-blur input.mp4` を 2 回続けて実行する

## Driving it with vf

Preconditions:

- `"$VF" doctor` がすべて ok
- `"$VF" synth noface 2` 済み
- `BIN="$(git rev-parse --show-toplevel)/target/release/face-blur"`、`S="$("$VF" dir)/scratch"`

`vf run` は `-y` を付けるので、ここでは利用者と同じくバイナリを直接呼び、出力をそのまま証拠にする。

- **入力なし。** `"$BIN" "$S/nope.mp4"; echo "exit=$?"`。`exit=2`、「入力ファイルがありません」。
- **上書きの拒否。** `"$BIN" "$S/noface.mp4" -o "$S/twice.mp4" -q` を 2 回。2 回目が `exit=2` で「出力ファイルが既に存在します」、ファイルの更新時刻が変わらない (`stat -f %m`)。
- **不正な値。** `"$VF" run noface bad-th --threshold 1.5`、`--crf 60`、`--strength 0` をそれぞれ。`exit=2` で、`scratch/noface.<TAG>.mp4` ができていない。

## Gotchas

- clap が弾く値 (`--detect-every 0` など) も終了コード 2 だが、メッセージは英語
- 2 回目の実行の前に 1 回目が `exit=0` だったことを確かめる。1 回目が失敗していると、2 回目も別の理由で失敗する
