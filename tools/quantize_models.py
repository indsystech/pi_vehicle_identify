#!/usr/bin/env python3
"""Optional: static INT8 (QDQ) quantisation of the YOLO models with ONNX Runtime.

INT8 roughly halves inference time on the Pi 4 Cortex-A72. Accuracy depends on
calibration images, so run this AFTER the cameras are installed, using real
snapshots from your docks (the service keeps the last hour in /tmp/anpr_buffer/snapshots).

    pip install onnx                       # one-time, inside the venv
    python tools/quantize_models.py --images /tmp/anpr_buffer/snapshots --bench
    # then in config.yaml:
    #   vehicle_model: "models/yolov8n_int8.onnx"
    #   plate_model:   "models/plate_detector_int8.onnx"

The detection head (last model block) stays in FP32 to keep box precision.
Compare the dashboard results for a day before keeping the INT8 models.
"""
from __future__ import annotations

import argparse
import glob
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from vision_pipeline import letterbox  # noqa: E402

MODELS = Path(__file__).resolve().parent.parent / "models"


class Reader:
    def __init__(self, files, name, size, limit):
        self.files, self.name, self.size = files[:limit], name, size
        self.i = 0

    def get_next(self):
        while self.i < len(self.files):
            img = cv2.imread(self.files[self.i]); self.i += 1
            if img is None:
                continue
            c, _, _, _ = letterbox(img, self.size)
            return {self.name: cv2.dnn.blobFromImage(c, 1 / 255.0, swapRB=True)}
        return None

    def rewind(self):
        self.i = 0


def head_nodes(model_path: str) -> list[str]:
    import onnx
    m = onnx.load(model_path)
    idx = [int(x) for n in m.graph.node for x in re.findall(r"^/model\.(\d+)/", n.name)]
    if not idx:
        return []
    last = f"/model.{max(idx)}/"
    return [n.name for n in m.graph.node if n.name.startswith(last)]


def quantize(src: Path, dst: Path, files: list[str], limit: int) -> None:
    import onnxruntime as ort
    from onnxruntime.quantization import CalibrationMethod, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process
    s = ort.InferenceSession(str(src), providers=["CPUExecutionProvider"])
    inp = s.get_inputs()[0]
    size = int(inp.shape[2]) if isinstance(inp.shape[2], int) else 640
    pre = dst.with_suffix(".pre.onnx")
    quant_pre_process(str(src), str(pre), skip_symbolic_shape=True)
    excl = head_nodes(str(pre))
    print(f"  {src.name}: {len(files[:limit])} calibration images, {len(excl)} head nodes kept FP32")
    quantize_static(str(pre), str(dst), Reader(files, inp.name, size, limit),
                    quant_format=QuantFormat.QDQ, activation_type=QuantType.QUInt8,
                    weight_type=QuantType.QInt8, per_channel=True,
                    calibrate_method=CalibrationMethod.MinMax, nodes_to_exclude=excl)
    pre.unlink(missing_ok=True)
    print(f"  -> {dst} ({dst.stat().st_size / 1e6:.1f} MB)")


def bench(path: Path, runs: int = 5) -> float:
    import onnxruntime as ort
    so = ort.SessionOptions(); so.intra_op_num_threads = 3
    s = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
    i = s.get_inputs()[0]
    x = np.random.rand(1, 3, int(i.shape[2]), int(i.shape[3])).astype(np.float32)
    s.run(None, {i.name: x})
    t = time.perf_counter()
    for _ in range(runs):
        s.run(None, {i.name: x})
    return (time.perf_counter() - t) / runs * 1000


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True, help="folder with real dock snapshots (jpg)")
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--bench", action="store_true")
    a = ap.parse_args()
    files = sorted(glob.glob(str(Path(a.images) / "*.jpg")))
    if len(files) < 10:
        print("need at least 10 calibration images (30-100 recommended, day + night)"); return 2
    for name in ("yolov8n", "plate_detector"):
        src, dst = MODELS / f"{name}.onnx", MODELS / f"{name}_int8.onnx"
        quantize(src, dst, files, a.limit)
        if a.bench:
            print(f"  bench {name}: fp32 {bench(src):.0f} ms  int8 {bench(dst):.0f} ms")
    return 0


if __name__ == "__main__":
    sys.exit(main())
