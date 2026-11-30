"""YuNet の ONNX モデルの入力サイズ (640x640 固定) を可変にする。

face-blur は検出時の縮小サイズに合わせて入力サイズを決め、ONNX Runtime の
free dimension override で "height" / "width" を固定してからセッションを作る。
モデル内部の Reshape は [1, -1, C] なので、入力サイズを変えても動く。

使い方:
    uv run --with onnx python tools/make_dynamic_model.py \
        models/face_detection_yunet_2023mar.onnx models/face_detection_yunet_2023mar_dynamic.onnx
"""

import sys

import onnx


def main(src: str, dst: str) -> None:
    model = onnx.load(src)
    graph = model.graph
    (inp,) = graph.input
    dims = inp.type.tensor_type.shape.dim
    dims[2].ClearField("dim_value")
    dims[2].dim_param = "height"
    dims[3].ClearField("dim_value")
    dims[3].dim_param = "width"
    # 出力のアンカー数は入力サイズで変わる
    for out in graph.output:
        d = out.type.tensor_type.shape.dim[1]
        d.ClearField("dim_value")
        d.dim_param = f"anchors_{out.name.split('_')[-1]}"
    # 640x640 で推論済みの中間テンソルの形状は捨てる
    del graph.value_info[:]
    onnx.checker.check_model(model)
    onnx.save(model, dst)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
