"""FFmpeg を使った動画の読み込み・書き出し。

フレームは ffmpeg の rawvideo (bgr24) パイプでやり取りする。
OpenCV の VideoCapture/VideoWriter を使わないのは、
- 回転メタデータ(スマホ縦動画)を ffmpeg 側で正しく適用できる
- H.264 (libx264) での出力と、元動画の音声の引き継ぎを確実に行える
ため。
"""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Iterator

import numpy as np

# MP4 にそのままコピーできる音声コーデック。これ以外は AAC に再エンコードする。
_MP4_COPYABLE_AUDIO = {"aac", "mp3", "alac", "ac3", "eac3", "opus", "flac"}


class FFmpegNotFoundError(RuntimeError):
    pass


def require_ffmpeg() -> tuple[str, str]:
    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    if not ffmpeg or not ffprobe:
        raise FFmpegNotFoundError(
            "ffmpeg / ffprobe が見つかりません。インストールして PATH を通してください。"
        )
    return ffmpeg, ffprobe


@dataclass(frozen=True)
class VideoInfo:
    width: int  # 回転適用後の幅
    height: int  # 回転適用後の高さ
    fps: Fraction
    frame_count: int | None
    audio_codec: str | None
    duration: float | None

    @property
    def fps_float(self) -> float:
        return float(self.fps)


def _parse_rate(rate: str | None) -> Fraction | None:
    if not rate or rate in ("0/0", "0"):
        return None
    try:
        value = Fraction(rate)
    except (ValueError, ZeroDivisionError):
        return None
    return value if value > 0 else None


def _rotation_of(stream: dict) -> int:
    rotate = stream.get("tags", {}).get("rotate")
    if rotate is not None:
        try:
            return int(float(rotate))
        except ValueError:
            pass
    for side in stream.get("side_data_list", []) or []:
        if "rotation" in side:
            try:
                return int(float(side["rotation"]))
            except (TypeError, ValueError):
                pass
    return 0


def probe(path: str | Path) -> VideoInfo:
    _, ffprobe = require_ffmpeg()
    result = subprocess.run(
        [
            ffprobe,
            "-v", "error",
            "-print_format", "json",
            "-show_streams",
            "-show_format",
            str(path),
        ],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(f"動画を解析できません: {path}\n{result.stderr.strip()}")
    data = json.loads(result.stdout)
    streams = data.get("streams", [])
    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    if video is None:
        raise RuntimeError(f"映像ストリームがありません: {path}")
    audio = next((s for s in streams if s.get("codec_type") == "audio"), None)

    width, height = int(video["width"]), int(video["height"])
    if abs(_rotation_of(video)) % 180 == 90:
        width, height = height, width

    fps = (
        _parse_rate(video.get("avg_frame_rate"))
        or _parse_rate(video.get("r_frame_rate"))
        or Fraction(30)
    )

    frame_count = None
    if video.get("nb_frames", "").isdigit():
        frame_count = int(video["nb_frames"])

    duration = None
    for src in (video, data.get("format", {})):
        if src.get("duration"):
            try:
                duration = float(src["duration"])
                break
            except ValueError:
                pass
    if frame_count is None and duration:
        frame_count = round(duration * float(fps))

    return VideoInfo(
        width=width,
        height=height,
        fps=fps,
        frame_count=frame_count,
        audio_codec=audio.get("codec_name") if audio else None,
        duration=duration,
    )


def read_frames(path: str | Path, info: VideoInfo) -> Iterator[np.ndarray]:
    """入力動画を BGR フレーム (H, W, 3) で順に返す。可変フレームレートは CFR にそろえる。"""
    ffmpeg, _ = require_ffmpeg()
    cmd = [
        ffmpeg, "-v", "error", "-nostdin",
        "-i", str(path),
        "-map", "0:v:0",
        "-fps_mode", "cfr",
        "-r", str(info.fps),
        "-f", "rawvideo",
        "-pix_fmt", "bgr24",
        "pipe:1",
    ]
    frame_size = info.width * info.height * 3
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdout is not None
    try:
        while True:
            buf = proc.stdout.read(frame_size)
            if len(buf) < frame_size:
                break
            yield np.frombuffer(buf, np.uint8).reshape(info.height, info.width, 3).copy()
    finally:
        proc.stdout.close()
        stderr = proc.stderr.read().decode(errors="replace") if proc.stderr else ""
        returncode = proc.wait()
        if returncode not in (0, None) and returncode > 0:
            raise RuntimeError(f"ffmpeg のデコードに失敗しました:\n{stderr.strip()}")


class VideoWriter:
    """BGR フレームを受け取り、H.264 / yuv420p の MP4 に書き出す。元動画の音声も引き継ぐ。"""

    def __init__(
        self,
        output: str | Path,
        info: VideoInfo,
        audio_source: str | Path | None,
        crf: int = 18,
        preset: str = "medium",
    ) -> None:
        ffmpeg, _ = require_ffmpeg()
        if info.width % 2 or info.height % 2:
            # yuv420p は偶数サイズが必要
            scale = ["-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2"]
        else:
            scale = []

        cmd = [
            ffmpeg, "-v", "error", "-y", "-nostdin",
            "-f", "rawvideo",
            "-pix_fmt", "bgr24",
            "-s", f"{info.width}x{info.height}",
            "-r", str(info.fps),
            "-i", "pipe:0",
        ]
        if audio_source is not None and info.audio_codec:
            # 音声は映像の長さで切る。-shortest は最終フレームを落とすことがあるため使わない
            if info.duration:
                cmd += ["-t", f"{info.duration:.6f}"]
            cmd += ["-i", str(audio_source), "-map", "0:v:0", "-map", "1:a:0"]
            if info.audio_codec in _MP4_COPYABLE_AUDIO:
                cmd += ["-c:a", "copy"]
            else:
                cmd += ["-c:a", "aac", "-b:a", "192k"]
        else:
            cmd += ["-map", "0:v:0"]
        cmd += scale + [
            "-c:v", "libx264",
            "-preset", preset,
            "-crf", str(crf),
            "-pix_fmt", "yuv420p",
            "-profile:v", "high",
            "-movflags", "+faststart",
            str(output),
        ]
        self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)

    def write(self, frame: np.ndarray) -> None:
        assert self._proc.stdin is not None
        try:
            self._proc.stdin.write(np.ascontiguousarray(frame).tobytes())
        except BrokenPipeError:
            self.close()
            raise

    def close(self) -> None:
        if self._proc.stdin and not self._proc.stdin.closed:
            try:
                self._proc.stdin.close()
            except BrokenPipeError:
                pass
        stderr = self._proc.stderr.read().decode(errors="replace") if self._proc.stderr else ""
        if self._proc.wait() != 0:
            raise RuntimeError(f"ffmpeg のエンコードに失敗しました:\n{stderr.strip()}")

    def __enter__(self) -> "VideoWriter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is None:
            self.close()
        else:
            try:
                self.close()
            except RuntimeError:
                pass
