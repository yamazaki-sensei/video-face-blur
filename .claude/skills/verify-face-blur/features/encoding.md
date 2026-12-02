# 出力のエンコード

出力は入力と同じ解像度・フレームレートの H.264 (yuv420p) MP4 で、音声は元から引き継ぐ。既定ではビットレートを元動画以下に抑え、ファイルが元より大きくならない。macOS では `--encoder videotoolbox` でハードウェアエンコードもできる。

## Sub-features

- `enc-format` H.264・yuv420p・入力と同じ解像度・フレーム数
- `enc-audio` 音声を引き継ぐ。`--no-audio` で消える
- `enc-bitrate-cap` 出力のビットレートが元以下。`--no-bitrate-cap` で外れる
- `enc-videotoolbox` `--encoder videotoolbox` で書き出せる
- `enc-crf-preset` `--crf`・`--preset` が効く

## How to get to it (user POV)

- `face-blur input.mp4 --encoder videotoolbox --detect-every 2`
- `face-blur input.mp4 --no-audio --crf 23 --preset veryfast`

## Driving it with vf

Preconditions:

- `"$VF" doctor` がすべて ok
- `"$VF" clip people 8:30 15` と `"$VF" synth noface 2` 済み

- **形式。** `"$VF" run noface default`。`ffprobe.json` の映像が `codec_name: h264`・`pix_fmt: yuv420p`・1920x1080・`nb_read_frames: 60`、音声が `aac`。
- **音声なし。** `"$VF" run noface noaudio --no-audio`。`ffprobe.json` に音声のストリームがない。
- **ビットレートの上限。** `"$VF" run people default` の `ffprobe.json` の `format.bit_rate` が、
  `ffprobe -v error -show_entries format=bit_rate -of csv=p=0 "$("$VF" dir)/scratch/people.mp4"` 以下。
  `"$VF" run people nocap --no-bitrate-cap --crf 10` では上回ってよい。
- **videotoolbox。** `"$VF" run people vt --encoder videotoolbox`。`exit=0`、`ffprobe.json` が h264、フレーム 250 の `diff` で顔が 20 以上。

## Gotchas

- `clip` は `-c copy` なので、入力のビットレートは元の `sample.mp4` の一部そのもの。合成動画は ultrafast で作るのでビットレートの比較には向かない
- 回転メタデータつきの動画 (スマホの縦撮り) は `sample.mp4` にない。必要なら `cargo test rotated` の作り方を参考に、`synth` の動画に `-display_rotation` を付けて作る
