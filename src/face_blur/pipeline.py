"""動画全体の処理パイプライン(読み込み → 顔検出 → 時間方向の補完 → ぼかし → 書き出し)。"""

from __future__ import annotations

import sys
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from .blur import apply_blur
from .detector import Box, FaceDetector
from .video_io import VideoInfo, VideoWriter, probe, read_frames


@dataclass
class Options:
    mode: str = "gaussian"  # "gaussian" | "mosaic"
    strength: float = 1.0
    padding: float = 0.25
    shape: str = "ellipse"  # "ellipse" | "rect"
    score_threshold: float = 0.6
    detect_width: int = 1280
    hold_frames: int = 5
    crf: int = 18
    preset: str = "medium"
    keep_audio: bool = True


@dataclass
class Result:
    info: VideoInfo
    frames: int
    frames_with_faces: int
    elapsed: float


ProgressFn = Callable[[int, int | None], None]


def process_video(
    input_path: str | Path,
    output_path: str | Path,
    options: Options | None = None,
    progress: ProgressFn | None = None,
) -> Result:
    """input_path の顔をぼかして output_path (H.264 MP4) に書き出す。

    検出の取りこぼしによるちらつき(1〜数フレームだけ顔が見える)を防ぐため、
    各フレームでは前後 hold_frames フレームで検出された顔もまとめてぼかす。
    そのため hold_frames 分のフレームをバッファしてから書き出す。
    """
    opts = options or Options()
    input_path, output_path = Path(input_path), Path(output_path)
    if not input_path.is_file():
        raise FileNotFoundError(f"入力ファイルがありません: {input_path}")
    if input_path.resolve() == output_path.resolve():
        raise ValueError("入力と出力に同じファイルは指定できません")

    info = probe(input_path)
    detector = FaceDetector(opts.score_threshold, opts.detect_width)
    hold = max(0, opts.hold_frames)

    started = time.monotonic()
    frames = 0
    frames_with_faces = 0
    # (frame, 検出結果) を最大 hold+1 個保持し、検出結果は前後 hold フレーム分を参照する
    pending: deque[np.ndarray] = deque()
    detections: deque[list[Box]] = deque()
    first_index = 0  # detections[0] のフレーム番号

    def emit(writer: VideoWriter) -> None:
        nonlocal first_index, frames_with_faces
        frame = pending.popleft()
        index = frames - len(pending) - 1  # これから書き出すフレームの番号
        lo = index - hold - first_index
        hi = index + hold - first_index
        boxes = [b for i, dets in enumerate(detections) if lo <= i <= hi for b in dets]
        if boxes:
            frames_with_faces += 1
        writer.write(
            apply_blur(frame, boxes, opts.mode, opts.strength, opts.padding, opts.shape)
            if boxes
            else frame
        )
        # 今後参照されない古い検出結果を捨てる
        while detections and first_index < index + 1 - hold:
            detections.popleft()
            first_index += 1

    audio = input_path if opts.keep_audio else None
    with VideoWriter(output_path, info, audio, opts.crf, opts.preset) as writer:
        for frame in read_frames(input_path, info):
            detections.append(detector.detect(frame))
            pending.append(frame)
            frames += 1
            if len(pending) > hold:
                emit(writer)
            if progress:
                progress(frames, info.frame_count)
        while pending:
            emit(writer)

    return Result(info, frames, frames_with_faces, time.monotonic() - started)


def console_progress(stream=sys.stderr) -> ProgressFn:
    started = time.monotonic()
    last = [0.0]

    def report(done: int, total: int | None) -> None:
        now = time.monotonic()
        if now - last[0] < 0.5 and done != total:
            return
        last[0] = now
        rate = done / max(now - started, 1e-6)
        if total:
            pct = min(100.0, done * 100 / total)
            eta = max(0.0, (total - done) / max(rate, 1e-6))
            msg = f"\r処理中 {done}/{total} フレーム ({pct:5.1f}%)  {rate:5.1f} fps  残り約 {eta:4.0f} 秒 "
        else:
            msg = f"\r処理中 {done} フレーム  {rate:5.1f} fps "
        stream.write(msg)
        stream.flush()

    return report
