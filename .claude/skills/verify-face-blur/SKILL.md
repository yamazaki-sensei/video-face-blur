---
name: verify-face-blur
description: "face-blur (動画の顔をぼかす Rust 製 CLI) を利用者と同じようにコマンドラインから実行し、顔が本当にぼけたか・指定区間がぼけていないか・出力形式が正しいかを、フレーム画像と数値で証明する。ぼかし・顔検出器・--ignore・エンコード・CLI のエラーなど、利用者から見える振る舞いを変えたあとの動作確認に使う。"
---

# face-blur を動かして証明する

face-blur は「動画ファイルを渡すと、顔をぼかした MP4 を書き出す」CLI。利用者が触るのはコマンドラインだけで、
証拠は (1) 終了コードと stderr のまとめ (2) 出力の ffprobe (3) 入力と出力の同じフレームの画像と差分の数値。

操作はすべて同じフォルダの `vf` スクリプトで行う。リポジトリの中なら、どこからでも次のように呼べる。

```bash
VF="$(git rev-parse --show-toplevel)/.claude/skills/verify-face-blur/vf"
```

## Claude Code のサンドボックスでは動かない

macOS の既定の検出器 (Apple Vision) は Neural Engine に触れず、ONNX Runtime (YuNet・MediaPipe) は CoreML の一時ファイルを書けないので、
サンドボックスの中では検出が失敗する。cargo も `~/.cargo` に書けない。`vf` を使うコマンドは **すべてサンドボックスの外で** 実行する。
サンドボックスの中と外では `$TMPDIR` が違うので、作業場所は `$TMPDIR` ではなく `target/verify-face-blur/` に置いている。

## Launch

サーバーはない。バイナリを 1 回ビルドし、実行ごとに専用のフォルダを作る。

```bash
"$VF" build                  # cargo build --release。target/release/face-blur ができる
"$VF" new                    # target/verify-face-blur/<run-id>/{scratch,evidence} を作り、以後の既定にする
```

並行して検証するときは、それぞれ `VF_RUN=<名前> "$VF" new <名前>` のように別の run を作り、以後のコマンドにも同じ `VF_RUN` を渡す
(`current` ファイルは最後に `new` した run を指すだけなので、並行時は `VF_RUN` で明示する)。

入力動画は 2 種類。

- `"$VF" clip NAME START DURATION`: 本物の顔が映る動画 `sample.mp4` (メインのチェックアウトの直下、16 分、1080p 29.97fps、頭部カメラ) から切り出す。
  `-c copy` なので開始はキーフレームに丸まる。フレーム番号は切り出した動画の中での番号で数える
- `"$VF" synth NAME [SECONDS]`: 顔のない合成動画 (testsrc2、1920x1080 30fps、AAC 音声つき)。`sample.mp4` がない環境や、誤検出がないことの確認に

`sample.mp4` の中で使える場所 (macOS 27、`--detector vision` で確認済み):

| 区間 | 中身 | 用途 |
|---|---|---|
| `8:30` から 15 秒 | 人が映る。切り出した動画のフレーム 0〜24・216〜353・389〜401 で顔をぼかす。フレーム 250 は左寄りの子どもの顔 (約 171x193px) | ぼかしの証明の基本 |
| `0:20` から 15 秒 | ハンドルだけで顔はない。`vision` なら 0 フレーム、`yunet` は誤検出が多い | 誤検出の確認 |

## Doctor

何かおかしいと思ったら最初にこれを実行する。読むだけで何も変えない。

```bash
"$VF" doctor
```

ffmpeg/ffprobe と libx264・release バイナリの有無・**バイナリがソースより新しいか**・コミット (変更があれば `+dirty`)・`sample.mp4`・今の run を表示する。
`FAIL バイナリが古い` なら `"$VF" build`。古いバイナリで取った証拠は無効。

## Drive

```bash
"$VF" run NAME TAG [face-blur の引数...]
```

`scratch/NAME.mp4` を `scratch/NAME.TAG.mp4` に書き出す。`-o`・`-y`・`--dump-detections` は `vf` が付けるので渡さない。
残りの引数はそのまま face-blur に渡す (例: `"$VF" run people mosaic --mode mosaic`)。
`--quiet` を渡すと「ぼかした区間」の一覧が出なくなり証拠が減るので、使わない。

結果を確かめる道具:

```bash
"$VF" box NAME TAG FRAME [I]                  # 検出結果から FRAME の I 番目の顔の "X Y W H"
"$VF" frame NAME TAG FRAME $("$VF" box NAME TAG FRAME)   # 入力|出力の PNG と、顔の周りを拡大した PNG
"$VF" diff  NAME TAG FRAME $("$VF" box NAME TAG FRAME)   # 顔の矩形の中と、離れた隅とで入力と出力の差を比べる
```

矩形は必ず `$(...)` で渡す。zsh は `$B` のような変数を単語に分けないので、変数に入れて渡すと失敗する。

`diff` の読み方 (輝度の平均絶対差、0〜255): ぼけた顔は **20 以上**、ぼかしていない場所は再エンコードの誤差だけで **2〜6 程度** (動きの多い場面ほど大きい)。
例: `8:30` の切り出しのフレーム 250 で、既定は顔 27.4 / 隅 1.3、`--ignore 7-12` では顔 1.8 / 隅 1.3。フレーム 10 は顔 31.2 / 隅 5.7。
`box` は検出のあったフレームでしか矩形を出さない。`--hold` で補完しただけのフレーム (区間の端) を指すと「検出結果がありません」で止まる。
ぼかしの有無を問うときは、比べる矩形を「ぼかした実行」の検出結果から取る (`--ignore` の実行では検出結果に出ないことがある)。

## Evidence

`target/verify-face-blur/<run-id>/evidence/` に、実行ごとに `NAME.TAG.` で始まるファイルが残る。

- `cmd.txt` 実行したコマンドそのもの / `exit.txt` 終了コード / `stderr.txt` 進捗とまとめ (完了行・フレーム数・「ぼかした区間」) / `stdout.txt`
- `detections.jsonl` フレームごとの検出結果 (顔のあるフレームだけ)
- `ffprobe.json` 出力の形式 (`-count_frames` つき)
- `fN.before-after.png`・`fN.crop.png` 左が入力・右が出力 / `diff.txt` `diff` の結果 (追記)

証明の基準:

- 利用者と同じ道で動かす。ライブラリの関数を直接呼ぶテストは証明にならない (それは `cargo test` の役目)
- 「ぼかした」は画像と `diff` の数値の両方で示す。stderr の「顔をぼかしたフレーム: N」だけでは、ぼかしが実際にかかったかは分からない
- 「ぼかさなかった」(`--ignore`・誤検出がない) も同じく数値で示す。比べる相手として、同じ入力の既定の実行を必ず並べる
- 出力形式は `ffprobe.json` で確かめる (コーデック・解像度・フレーム数・音声)
- 証拠の画像には本物の人 (子どもを含む) の顔がぼけずに写っている。`target/` は git に入らないが、コミット・PR・外部への貼り付けはしない。
  利用者に見せるときはローカルのパスを示す

## Cleanup

```bash
"$VF" cleanup       # 今の run の scratch/ (切り出した動画と出力) を消す。evidence/ は残す
```

消すのは自分が作った run の `scratch/` だけ。face-blur は終われば終了するプロセスなので、止めるものはない
(長い動画の途中で止めたいときは、自分が起動した face-blur に Ctrl-C。終了コード 130 で「中断しました」と出る)。
古い run をまとめて消すのは利用者に聞いてから。

## 機能ごとの手順

[features/README.md](features/README.md) を読み、該当する機能のファイルの手順で動かす。
