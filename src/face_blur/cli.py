"""コマンドラインエントリポイント: face-blur INPUT [-o OUTPUT] [options]"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__
from .pipeline import Options, console_progress, process_video
from .video_io import FFmpegNotFoundError

PRESETS = ["ultrafast", "superfast", "veryfast", "faster", "fast", "medium", "slow", "slower", "veryslow"]


def _default_output(input_path: Path) -> Path:
    return input_path.with_name(f"{input_path.stem}_blurred.mp4")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="face-blur",
        description="動画内の人の顔を自動検出してぼかしを入れ、H.264 の MP4 として書き出します。",
    )
    p.add_argument("input", type=Path, help="入力動画ファイル")
    p.add_argument("-o", "--output", type=Path, help="出力ファイル (既定: <入力名>_blurred.mp4)")
    p.add_argument("-y", "--overwrite", action="store_true", help="出力ファイルが存在する場合に上書きする")

    g = p.add_argument_group("ぼかし")
    g.add_argument("--mode", choices=["gaussian", "mosaic"], default="gaussian", help="ぼかし方 (既定: gaussian)")
    g.add_argument("--strength", type=float, default=1.0, help="ぼかしの強さ。大きいほど強い (既定: 1.0)")
    g.add_argument("--padding", type=float, default=0.25, help="顔の矩形を広げる割合 (既定: 0.25)")
    g.add_argument("--shape", choices=["ellipse", "rect"], default="ellipse", help="ぼかす領域の形 (既定: ellipse)")

    g = p.add_argument_group("顔検出")
    g.add_argument("--threshold", type=float, default=0.6, help="検出スコアのしきい値 0〜1。下げると取りこぼしが減り誤検出が増える (既定: 0.6)")
    g.add_argument("--detect-width", type=int, default=1280, help="検出時の縮小幅(px)。小さい顔を拾うなら 1920 など、0 で縮小なし (既定: 1280)")
    g.add_argument("--hold", type=int, default=5, help="前後何フレームの検出結果を補完に使うか。ちらつき防止 (既定: 5)")

    g = p.add_argument_group("出力エンコード")
    g.add_argument("--crf", type=int, default=18, help="x264 の CRF。小さいほど高画質 (既定: 18)")
    g.add_argument("--preset", choices=PRESETS, default="medium", help="x264 のプリセット (既定: medium)")
    g.add_argument("--no-audio", action="store_true", help="音声を出力に含めない")

    p.add_argument("-q", "--quiet", action="store_true", help="進捗を表示しない")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    output = args.output or _default_output(args.input)

    if not args.input.is_file():
        print(f"エラー: 入力ファイルがありません: {args.input}", file=sys.stderr)
        return 2
    if output.exists() and not args.overwrite:
        print(f"エラー: 出力ファイルが既に存在します: {output} (上書きするには -y)", file=sys.stderr)
        return 2
    if not 0 < args.threshold < 1:
        print("エラー: --threshold は 0 より大きく 1 より小さい値にしてください", file=sys.stderr)
        return 2
    if args.strength <= 0:
        print("エラー: --strength は正の値にしてください", file=sys.stderr)
        return 2
    if not 0 <= args.crf <= 51:
        print("エラー: --crf は 0〜51 で指定してください", file=sys.stderr)
        return 2

    opts = Options(
        mode=args.mode,
        strength=args.strength,
        padding=max(0.0, args.padding),
        shape=args.shape,
        score_threshold=args.threshold,
        detect_width=args.detect_width,
        hold_frames=args.hold,
        crf=args.crf,
        preset=args.preset,
        keep_audio=not args.no_audio,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        result = process_video(args.input, output, opts, None if args.quiet else console_progress())
    except FFmpegNotFoundError as e:
        print(f"\nエラー: {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\n中断しました", file=sys.stderr)
        return 130
    except (RuntimeError, ValueError, FileNotFoundError) as e:
        print(f"\nエラー: {e}", file=sys.stderr)
        return 1

    if not args.quiet:
        info = result.info
        print(
            f"\n完了: {output}\n"
            f"  {info.width}x{info.height} / {info.fps_float:.3f} fps / {result.frames} フレーム"
            f"(顔をぼかしたフレーム: {result.frames_with_faces})/ {result.elapsed:.1f} 秒",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
