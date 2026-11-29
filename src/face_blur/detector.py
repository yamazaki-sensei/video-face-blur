"""YuNet (OpenCV Zoo) による顔検出。"""

from __future__ import annotations

from importlib import resources
from pathlib import Path

import cv2
import numpy as np

# (x, y, w, h) 元フレーム座標
Box = tuple[float, float, float, float]

MODEL_FILE = "face_detection_yunet_2023mar.onnx"


def default_model_path() -> Path:
    return Path(str(resources.files("face_blur") / "models" / MODEL_FILE))


def _silence_opencv_warnings() -> None:
    # OpenCV 5 の DNN が出す無害な WARN (setPreferableTarget など) を抑える
    try:
        cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
    except AttributeError:
        pass


class FaceDetector:
    """フレームから顔の矩形を検出する。

    detect_width: 検出時にこの幅まで縮小してから推論する(高速化)。
        0 以下または元の幅以上なら縮小しない。小さい顔を拾いたい場合は大きくする。
    """

    def __init__(
        self,
        score_threshold: float = 0.6,
        detect_width: int = 1280,
        model_path: str | Path | None = None,
    ) -> None:
        _silence_opencv_warnings()
        path = Path(model_path) if model_path else default_model_path()
        if not path.is_file():
            raise FileNotFoundError(f"顔検出モデルが見つかりません: {path}")
        self._detector = cv2.FaceDetectorYN.create(
            str(path), "", (320, 320), score_threshold, 0.3, 5000
        )
        self._detect_width = detect_width
        self._input_size: tuple[int, int] | None = None

    def detect(self, frame: np.ndarray) -> list[Box]:
        h, w = frame.shape[:2]
        scale = 1.0
        if 0 < self._detect_width < w:
            scale = self._detect_width / w
            frame = cv2.resize(
                frame, (self._detect_width, max(1, round(h * scale))), interpolation=cv2.INTER_AREA
            )
        size = (frame.shape[1], frame.shape[0])
        if size != self._input_size:
            self._detector.setInputSize(size)
            self._input_size = size

        _, faces = self._detector.detect(frame)
        if faces is None:
            return []
        boxes: list[Box] = []
        for face in faces:
            x, y, bw, bh = (float(v) / scale for v in face[:4])
            if bw > 1 and bh > 1:
                boxes.append((x, y, bw, bh))
        return boxes
