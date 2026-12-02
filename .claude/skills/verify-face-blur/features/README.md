# face-blur の検証マップ

利用者から見える face-blur の振る舞いを検証するための、保守される手順の置き場。動かす前にこの索引を読み、該当する機能のファイルを手順として使う。

## 前提

- `"$VF" doctor` がすべて `ok` で、バイナリがソースより新しい
- `"$VF" new` で作った、この検証専用の run を使う
- `vf` を使うコマンドはすべて Claude Code のサンドボックスの外で実行する
- 顔のある入力は `"$VF" clip people 8:30 15`、顔のない入力は `"$VF" synth noface 2` を基本にする

## 動かし方の決まり

- 引数は利用者が打つのと同じ形で `"$VF" run NAME TAG ...` に渡す
- 比べるときは同じ入力で既定の実行 (`TAG=default`) を必ず一緒に取る
- 矩形は `$("$VF" box ...)` で渡す

## 証明と、確かめられなかったことの報告

- 操作 (`cmd.txt`) と結果 (`exit.txt`・`stderr.txt`・`ffprobe.json`・PNG・`diff.txt`) を両方残す
- ぼかしの有無は画像と `diff` の数値で示す
- 確かめられなかった入口は、試したコマンドと満たせなかった前提をそのまま報告する。別の入口で確かめたことにはしない

## 機能のファイルの形

H1 の題と、利用者から見た振る舞いの 1 段落。そのあと次の 4 つの H2 をこの順で書く。

1. `Sub-features` 短い ID と 1 行の説明
2. `How to get to it (user POV)` 利用者の入口
3. `Driving it with vf` `Preconditions:` から始め、操作・コマンド・見える結果を組にした箇条書き
4. `Gotchas` 検証を無駄にしたり無効にしたりする落とし穴

## 機能

- [顔をぼかす](./blur.md) 既定の実行、ぼかし方 (gaussian / mosaic・形・強さ)、「ぼかした区間」の一覧
- [顔検出器](./detectors.md) vision / combined / both / yunet / mediapipe の切り替えと誤検出
- [区間を除外する](./ignore.md) `--ignore` で指定した区間はぼかさない
- [出力のエンコード](./encoding.md) H.264 MP4・音声・ビットレートの上限・videotoolbox
- [CLI のエラー](./cli-errors.md) 入力なし・上書きの拒否・不正な値
