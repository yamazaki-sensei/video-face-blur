"""MediaPipe の顔検出モデル BlazeFace (full-range) を TFLite から ONNX に変換する。

元のモデル (models/blaze_face_full_range.tflite) は Hugging Face の
litert-community/MediaPipe-FaceDetector-BlazeFace-Full-Range から取得したもの (Apache-2.0)。
https://huggingface.co/litert-community/MediaPipe-FaceDetector-BlazeFace-Full-Range
SHA-256: 3698b18f063835bc609069ef052228fbe86d9c9a6dc8dcb7c7c2d69aed2b181b

tf2onnx で変換したあと、バッチ次元を可変 ("batch") にする。face-blur は画面全体とタイルの
複数の領域を 1 回の推論にまとめて渡す。変換後のモデルで形状がバッチ 1 に固定されているのは
最後の 2 つの Reshape ([1, -1, C]) だけなので、先頭を 0 (入力の次元をそのまま使う) に書き換える。
また、CoreML (--accel coreml) で読み込めるように、pads を省略した Conv に pads を明示する。

入力: input [batch, 192, 192, 3] (NHWC, RGB, [-1, 1] に正規化)
出力: reshaped_regressor_face_4 [batch, 2304, 16], reshaped_classifier_face_4 [batch, 2304, 1]

使い方:
    uv run --no-project --python 3.11 --with 'tensorflow==2.15.*' --with 'tf2onnx==1.16.1' \
        --with 'numpy<2' python tools/convert_mediapipe_model.py \
        models/blaze_face_full_range.tflite models/blaze_face_full_range.onnx
"""

import sys

import numpy as np
import onnx
import tf2onnx
from onnx import numpy_helper


def main(src: str, dst: str) -> None:
    model, _ = tf2onnx.convert.from_tflite(src, opset=17)
    graph = model.graph
    inits = {i.name: i for i in graph.initializer}
    for node in graph.node:
        if node.op_type != "Reshape":
            continue
        shape = numpy_helper.to_array(inits[node.input[1]])
        if shape[0] == 0:  # 同じ定数を使う Reshape を書き換え済み
            continue
        if shape[0] != 1:
            raise SystemExit(f"想定外の Reshape: {node.name} {shape.tolist()}")
        shape = shape.copy()
        shape[0] = 0
        inits[node.input[1]].CopyFrom(numpy_helper.from_array(shape.astype(np.int64), node.input[1]))
    # pads を省略した Conv (1x1) は ONNX Runtime の CoreML で読み込めない ("Required param 'pad' is missing")
    for node in graph.node:
        if node.op_type == "Conv" and not any(a.name in ("pads", "auto_pad") for a in node.attribute):
            node.attribute.append(onnx.helper.make_attribute("pads", [0, 0, 0, 0]))
    for v in list(graph.input) + list(graph.output):
        d = v.type.tensor_type.shape.dim[0]
        d.ClearField("dim_value")
        d.dim_param = "batch"
    del graph.value_info[:]
    model.producer_name = "face-blur/tools/convert_mediapipe_model.py"
    onnx.checker.check_model(model)
    onnx.save(model, dst)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
