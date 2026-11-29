import json
import shutil
import subprocess
from fractions import Fraction

import numpy as np
import pytest

from face_blur import pipeline
from face_blur.blur import apply_blur, expand_box
from face_blur.cli import main
from face_blur.pipeline import Options, process_video
from face_blur.video_io import VideoInfo, probe

needs_ffmpeg = pytest.mark.skipif(
    not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="ffmpeg が必要"
)


def _ffprobe_streams(path):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-count_frames", "-show_streams", "-print_format", "json", str(path)],
        capture_output=True, text=True, check=True,
    ).stdout
    return json.loads(out)["streams"]


@pytest.fixture(scope="module")
def sample_1080p(tmp_path_factory):
    """MP4 / H.264 / 1920x1080 / 30fps / AAC 音声つきの 2 秒の動画。"""
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg が必要")
    path = tmp_path_factory.mktemp("media") / "sample.mp4"
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y",
            "-f", "lavfi", "-i", "testsrc2=size=1920x1080:rate=30:duration=2",
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=2",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-shortest", str(path),
        ],
        check=True,
    )
    return path


# ---- 入出力形式 -------------------------------------------------------------

@needs_ffmpeg
def test_probe_1080p30(sample_1080p):
    info = probe(sample_1080p)
    assert (info.width, info.height) == (1920, 1080)
    assert info.fps == Fraction(30)
    assert info.frame_count == 60
    assert info.audio_codec == "aac"


@needs_ffmpeg
def test_output_is_h264_1080p30_mp4_with_audio(sample_1080p, tmp_path):
    out = tmp_path / "out.mp4"
    result = process_video(sample_1080p, out, Options(preset="ultrafast"))
    assert result.frames == 60

    streams = _ffprobe_streams(out)
    video = next(s for s in streams if s["codec_type"] == "video")
    audio = next(s for s in streams if s["codec_type"] == "audio")
    assert video["codec_name"] == "h264"
    assert (video["width"], video["height"]) == (1920, 1080)
    assert video["pix_fmt"] == "yuv420p"
    assert Fraction(video["avg_frame_rate"]) == 30
    assert int(video["nb_read_frames"]) == 60  # フレームが欠けない
    assert audio["codec_name"] == "aac"


@needs_ffmpeg
def test_no_audio_option(sample_1080p, tmp_path):
    out = tmp_path / "out.mp4"
    process_video(sample_1080p, out, Options(preset="ultrafast", keep_audio=False))
    assert [s["codec_type"] for s in _ffprobe_streams(out)] == ["video"]


@needs_ffmpeg
def test_rotated_phone_video_keeps_display_orientation(tmp_path):
    base, src = tmp_path / "base.mp4", tmp_path / "rotated.mp4"
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y",
            "-f", "lavfi", "-i", "testsrc2=size=320x240:rate=30:duration=0.5",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", str(base),
        ],
        check=True,
    )
    # スマホの縦撮り動画と同じく、回転は表示行列のメタデータとして持たせる
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-display_rotation", "90", "-i", str(base), "-c", "copy", str(src)],
        check=False,
    )
    if not src.exists():
        pytest.skip("この ffmpeg は -display_rotation に未対応")
    info = probe(src)
    out = tmp_path / "out.mp4"
    process_video(src, out, Options(preset="ultrafast"))
    video = next(s for s in _ffprobe_streams(out) if s["codec_type"] == "video")
    assert (video["width"], video["height"]) == (info.width, info.height) == (240, 320)


# ---- 時間方向の補完 ---------------------------------------------------------

def _fake_pipeline(monkeypatch, n_frames, detect_on):
    """検出器・入出力をモックし、各フレームでぼかされた矩形の一覧を返す。"""
    info = VideoInfo(64, 48, Fraction(30), n_frames, None, None)
    frames = [np.full((48, 64, 3), i, np.uint8) for i in range(n_frames)]
    box = (10.0, 10.0, 20.0, 20.0)
    blurred_at: dict[int, list] = {}
    written = []

    class FakeDetector:
        def __init__(self, *a, **k):
            pass

        def detect(self, frame):
            return [box] if int(frame[0, 0, 0]) in detect_on else []

    class FakeWriter:
        def __init__(self, *a, **k):
            pass

        def write(self, frame):
            written.append(frame)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

    def fake_blur(frame, boxes, *a, **k):
        blurred_at[int(frame[0, 0, 0])] = list(boxes)
        return frame

    monkeypatch.setattr(pipeline, "probe", lambda p: info)
    monkeypatch.setattr(pipeline, "read_frames", lambda p, i: iter(frames))
    monkeypatch.setattr(pipeline, "FaceDetector", FakeDetector)
    monkeypatch.setattr(pipeline, "VideoWriter", FakeWriter)
    monkeypatch.setattr(pipeline, "apply_blur", fake_blur)
    return blurred_at, written


@pytest.mark.parametrize("hold", [0, 1, 3, 5])
def test_hold_frames_fill_detection_gaps(monkeypatch, tmp_path, hold):
    src = tmp_path / "in.mp4"
    src.write_bytes(b"")
    blurred_at, written = _fake_pipeline(monkeypatch, 30, detect_on={10, 20})
    result = process_video(src, tmp_path / "out.mp4", Options(hold_frames=hold))

    assert len(written) == 30
    assert [int(f[0, 0, 0]) for f in written] == list(range(30))  # 順序が保たれる
    expected = {i for c in (10, 20) for i in range(c - hold, c + hold + 1)}
    assert set(blurred_at) == expected
    assert result.frames_with_faces == len(expected)


def test_hold_at_video_edges(monkeypatch, tmp_path):
    src = tmp_path / "in.mp4"
    src.write_bytes(b"")
    blurred_at, written = _fake_pipeline(monkeypatch, 4, detect_on={0, 3})
    process_video(src, tmp_path / "out.mp4", Options(hold_frames=5))
    assert len(written) == 4
    assert set(blurred_at) == {0, 1, 2, 3}
    assert len(blurred_at[0]) == 2  # 前後の検出結果をどちらも使う


# ---- ぼかし処理 -------------------------------------------------------------

@pytest.mark.parametrize("mode", ["gaussian", "mosaic"])
@pytest.mark.parametrize("shape", ["ellipse", "rect"])
def test_apply_blur_changes_only_face_region(mode, shape):
    rng = np.random.default_rng(0)
    frame = rng.integers(0, 256, (200, 300, 3), dtype=np.uint8)
    out = apply_blur(frame, [(100, 50, 60, 80)], mode=mode, padding=0.0, shape=shape)
    assert out.shape == frame.shape and out.dtype == np.uint8
    # 顔の中心は大きく変わる
    center = (slice(80, 100), slice(120, 140))
    assert np.abs(out[center].astype(int) - frame[center].astype(int)).mean() > 30
    # 顔の外は変わらない
    assert np.array_equal(out[:40], frame[:40])
    assert np.array_equal(out[:, :90], frame[:, :90])
    # 元フレームは書き換えない
    assert not np.shares_memory(out, frame)


def test_apply_blur_handles_boxes_outside_frame():
    frame = np.zeros((100, 100, 3), np.uint8)
    out = apply_blur(frame, [(-50, -50, 70, 70), (90, 90, 50, 50), (500, 500, 10, 10)])
    assert out.shape == frame.shape


def test_expand_box_clips_to_frame():
    assert expand_box((0, 0, 10, 10), 0.5, 100, 100) == (0, 0, 15, 16)
    assert expand_box((200, 200, 10, 10), 0.25, 100, 100) is None


# ---- CLI --------------------------------------------------------------------

def test_cli_missing_input(tmp_path, capsys):
    assert main([str(tmp_path / "nope.mp4")]) == 2
    assert "入力ファイルがありません" in capsys.readouterr().err


def test_cli_refuses_to_overwrite(tmp_path, capsys):
    src = tmp_path / "in.mp4"
    src.write_bytes(b"x")
    (tmp_path / "in_blurred.mp4").write_bytes(b"x")
    assert main([str(src)]) == 2
    assert "-y" in capsys.readouterr().err


@needs_ffmpeg
def test_cli_end_to_end(sample_1080p, tmp_path):
    out = tmp_path / "result.mp4"
    assert main([str(sample_1080p), "-o", str(out), "-q", "--preset", "ultrafast", "--mode", "mosaic"]) == 0
    assert out.stat().st_size > 0
