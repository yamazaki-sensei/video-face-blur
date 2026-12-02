# 区間を除外する

利用者は誤検出が出る場面などで `--ignore START-END` を渡し、その区間では顔が見つかってもぼかさないようにする。区間のフレームは元のまま書き出され、区間の外の顔の補完 (`--hold`) も区間に広がらない。

## Sub-features

- `ignore-range` `--ignore 7-12` の区間はぼけない
- `ignore-open-end` `--ignore 4:48-` で最後まで
- `ignore-open-start` `--ignore -0:10` で最初から
- `ignore-multi` 何回でも指定できる
- `ignore-report` 開始時に「ぼかさない区間」が出て、最後の「ぼかした区間」から消える
- `ignore-bad` 不正な区間は終了コード 2

## How to get to it (user POV)

- `face-blur input.mp4 --ignore 1:46-1:50 --ignore 4:48-`

## Driving it with vf

Preconditions:

- `"$VF" doctor` がすべて ok
- `"$VF" clip people 8:30 15` 済みで、`"$VF" run people default` を取ってある

- **区間はぼけない。** `"$VF" run people ignore --ignore 7-12`。stderr の先頭に「ぼかさない区間: 0:07-0:12」、最後の一覧からフレーム 216〜353 の区間が消える。
  `"$VF" diff people ignore 250 $("$VF" box people default 250)` で顔が 2 前後 (例: 1.9)。同じ矩形で `default` は 20 以上。
- **区間の外はぼける。** 同じ実行で `"$VF" diff people ignore 10 $("$VF" box people default 10)` の顔が 20 以上。
- **補完が区間に広がらない。** `ignore` と `default` の stderr の一覧で、区間の後の `フレーム 389〜401` が同じで、フレーム 354〜388 を含む区間がどちらにもない。
  区間内の一覧はフレーム 216〜353 ごと消える (`default` のこの区間の端は検出ではなく `--hold` の補完なので、`box` で 353 は取れない)。
- **開いた区間。** `"$VF" run people ignore-tail --ignore 7-`。一覧にフレーム 216 以降の区間が出ない。
- **不正な値。** `"$VF" run people ignore-bad --ignore 12-7`。`exit=2` で stderr に理由。

## Gotchas

- `--ignore` の実行の `detections.jsonl` には区間内の顔が出ないことがある。比べる矩形は必ず `default` の実行から取る
- 時刻は切り出した動画の中の時刻。`sample.mp4` 全体の時刻 (8:37 など) ではない
- `clip` は開始がキーフレームに丸まるので、切り出しの開始時刻が変わるとフレーム番号もずれる。切り出しを変えたら `default` を取り直す
