"""顔領域へのぼかし(ガウス / モザイク)。"""

from __future__ import annotations

from typing import Iterable

import cv2
import numpy as np

from .detector import Box


def expand_box(box: Box, padding: float, width: int, height: int) -> tuple[int, int, int, int] | None:
    """矩形を padding(割合)だけ広げ、画面内に収めた整数矩形 (x0, y0, x1, y1) を返す。"""
    x, y, w, h = box
    # YuNet の矩形は額・顎がやや切れるので、縦方向を少し多めに広げる
    px, py = w * padding, h * padding * 1.2
    x0 = max(0, int(np.floor(x - px)))
    y0 = max(0, int(np.floor(y - py)))
    x1 = min(width, int(np.ceil(x + w + px)))
    y1 = min(height, int(np.ceil(y + h + py)))
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None
    return x0, y0, x1, y1


def _odd(n: int) -> int:
    n = max(3, int(n))
    return n if n % 2 else n + 1


def _blurred_patch(patch: np.ndarray, mode: str, strength: float) -> np.ndarray:
    ph, pw = patch.shape[:2]
    size = min(ph, pw)
    if mode == "mosaic":
        # strength が大きいほどブロックが粗くなる(顔の短辺あたりのブロック数 ≈ 8 / strength)。
        # これより細かいと、小さい顔では個人が識別できてしまう
        blocks = max(2, round(8 / max(strength, 0.1)))
        bw = max(1, round(pw * blocks / size))
        bh = max(1, round(ph * blocks / size))
        small = cv2.resize(patch, (bw, bh), interpolation=cv2.INTER_AREA)
        return cv2.resize(small, (pw, ph), interpolation=cv2.INTER_NEAREST)
    # ガウス: カーネルを顔サイズに比例させる。一度縮小してからぼかすと大きな顔でも速く、強くかかる
    factor = 4 if size >= 64 else 1
    small = cv2.resize(patch, (max(1, pw // factor), max(1, ph // factor)), interpolation=cv2.INTER_AREA)
    k = _odd(min(small.shape[:2]) * 0.5 * strength)
    small = cv2.GaussianBlur(small, (k, k), 0)
    small = cv2.GaussianBlur(small, (k, k), 0)
    return cv2.resize(small, (pw, ph), interpolation=cv2.INTER_LINEAR)


def _ellipse_mask(h: int, w: int, feather: bool) -> np.ndarray:
    mask = np.zeros((h, w), np.float32)
    cv2.ellipse(mask, (w // 2, h // 2), (max(1, w // 2), max(1, h // 2)), 0, 0, 360, 1.0, -1)
    if feather:
        k = _odd(min(h, w) * 0.15)
        mask = cv2.GaussianBlur(mask, (k, k), 0)
        # 中心部は完全に覆い、ふちだけなめらかにする
        mask = np.clip(mask * 1.6, 0.0, 1.0)
    return mask[..., None]


def apply_blur(
    frame: np.ndarray,
    boxes: Iterable[Box],
    mode: str = "gaussian",
    strength: float = 1.0,
    padding: float = 0.25,
    shape: str = "ellipse",
) -> np.ndarray:
    """frame の顔領域をぼかしたコピーを返す。"""
    out = frame.copy()
    height, width = frame.shape[:2]
    for box in boxes:
        rect = expand_box(box, padding, width, height)
        if rect is None:
            continue
        x0, y0, x1, y1 = rect
        # 元フレームからぼかすことで、重なった顔が二重処理で崩れないようにする
        patch = frame[y0:y1, x0:x1]
        blurred = _blurred_patch(patch, mode, strength)
        if shape == "rect":
            out[y0:y1, x0:x1] = blurred
            continue
        mask = _ellipse_mask(y1 - y0, x1 - x0, feather=(mode == "gaussian"))
        region = out[y0:y1, x0:x1].astype(np.float32)
        out[y0:y1, x0:x1] = (blurred.astype(np.float32) * mask + region * (1 - mask)).astype(np.uint8)
    return out
