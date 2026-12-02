# 顔をぼかす

利用者が `face-blur input.mp4` を実行すると、映っている顔をぼかした `input_blurred.mp4` ができ、最後にぼかした区間の一覧 (`--ignore` にそのまま渡せる時刻) が表示される。

## Sub-features

- `blur-default` 既定 (gaussian・楕円) で顔がぼける
- `blur-mosaic` `--mode mosaic` でモザイクになる
- `blur-shape` `--shape rect` で矩形にぼける
- `blur-strength` `--strength` が大きいほど強くぼける
- `blur-report` 「ぼかした区間」の一覧が出て、時刻とフレーム番号が検出結果と合う
- `blur-default-output` `-o` なしなら `<入力名>_blurred.mp4` に書く

## How to get to it (user POV)

- `face-blur input.mp4`
- `face-blur input.mp4 -o out.mp4 --mode mosaic --shape rect --strength 2`

## Driving it with vf

Preconditions:

- `"$VF" doctor` がすべて ok
- `"$VF" clip people 8:30 15` 済み

- **既定でぼける。** `"$VF" run people default`。`exit=0`、stderr に「ぼかした区間 (3 か所)」とフレーム 216〜353 を含む区間。
  `"$VF" frame people default 250 $("$VF" box people default 250)` の crop.png で右側の顔がぼけている。
  `"$VF" diff people default 250 $("$VF" box people default 250)` で顔が 20 以上、隅が 2 前後。
- **モザイク。** `"$VF" run people mosaic --mode mosaic`。同じフレームの crop.png で顔がブロック状になり、`diff` の顔は 20 以上。
- **矩形。** `"$VF" run people rect --shape rect`。crop.png でぼけの境界が楕円ではなく矩形になる。
- **強さ。** `"$VF" run people strong --strength 3`。同じ矩形で `diff` の顔の値が既定より大きい。
- **区間の一覧が正しい。** `stderr.txt` の各区間のフレーム番号が `detections.jsonl` に顔のあるフレームと (`--hold` 5 フレームの補完の分を除いて) 合う。
- **既定の出力名。** 利用者の入口そのものなので `vf run` を使わず、サンドボックスの外で
  `cd "$("$VF" dir)/scratch" && "$(git rev-parse --show-toplevel)/target/release/face-blur" people.mp4 2> ../evidence/people.default-name.stderr.txt; echo $?` を実行し、`people_blurred.mp4` ができる。

## Gotchas

- 「顔をぼかしたフレーム: N」は検出の数で、ぼかしが実際にかかった証拠ではない。必ず `diff` か画像で確かめる
- `--padding` 既定 0.25 で、ぼける範囲は検出の矩形より広い。`diff` は検出の矩形の中を測るので影響しない
- 顔が小さいフレーム (フレーム 0 付近の約 43x49px) は `diff` の値が出にくい。大きい顔のフレーム 250 を使う
