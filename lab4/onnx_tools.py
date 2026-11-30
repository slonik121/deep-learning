"""ONNX-частина ЛР4: експорт, підготовка графа, статична квантизація, сесії, діапазони ваг."""
from __future__ import annotations

import math
import time
from collections import Counter
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import numpy_helper
from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType,
                                      quantize_static)
from onnxruntime.quantization.shape_inference import quant_pre_process

from common import EVAL_BATCH, OPSET, THREADS

INPUT_NAME = "input"
OUTPUT_NAME = "logits"


# --------------------------------------------------------------------------- модель PyTorch
def load_lab3_model(path: Path):
    """torch.load(weights_only=True) -> resnet18(weights=None) з fc = Linear(512, 6) -> eval()."""
    import torch
    import torchvision

    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = torchvision.models.resnet18(weights=None)
    model.fc = torch.nn.Linear(512, 6)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    meta = {k: ckpt[k] for k in ("regime", "seed", "classes", "img_size")}
    return model, meta


def torch_logits(model, x: np.ndarray, batch: int = EVAL_BATCH) -> np.ndarray:
    import torch

    out = []
    with torch.no_grad():
        for i in range(0, len(x), batch):
            out.append(model(torch.from_numpy(x[i:i + batch])).float().numpy())
    return np.concatenate(out, axis=0)


# --------------------------------------------------------------------------- експорт
def export_fp32(model, path: Path, img_size: int) -> float:
    """Експорт у ONNX (dynamo=False, opset 17, input/logits, динамічна вісь пакета). Повертає час, с."""
    import torch

    dummy = torch.zeros(1, 3, img_size, img_size, dtype=torch.float32)
    model.eval()
    t0 = time.perf_counter()
    torch.onnx.export(
        model, dummy, str(path),
        dynamo=False, opset_version=OPSET,
        input_names=[INPUT_NAME], output_names=[OUTPUT_NAME],
        dynamic_axes={INPUT_NAME: {0: "batch"}, OUTPUT_NAME: {0: "batch"}},
    )
    return time.perf_counter() - t0


def graph_op_counts(path: Path) -> dict:
    m = onnx.load(str(path))
    c = Counter(n.op_type for n in m.graph.node)
    return {"Conv": c.get("Conv", 0), "BatchNormalization": c.get("BatchNormalization", 0),
            "total_nodes": len(m.graph.node), "all": dict(c)}


# --------------------------------------------------------------------------- сесії
def make_session(path: Path) -> ort.InferenceSession:
    """CPUExecutionProvider, 1 потік (intra і inter), рівень оптимізації графа - за замовчуванням."""
    so = ort.SessionOptions()
    so.intra_op_num_threads = THREADS
    so.inter_op_num_threads = THREADS
    return ort.InferenceSession(str(path), sess_options=so, providers=["CPUExecutionProvider"])


def session_info(sess_options_example: ort.SessionOptions | None = None) -> dict:
    so = sess_options_example or ort.SessionOptions()
    return {
        "providers": ["CPUExecutionProvider"],
        "intra_op_num_threads": THREADS,
        "inter_op_num_threads": THREADS,
        "graph_optimization_level_default": str(so.graph_optimization_level),
        "onnxruntime_version": ort.__version__,
    }


def ort_logits(sess: ort.InferenceSession, x: np.ndarray, batch: int = EVAL_BATCH) -> np.ndarray:
    out = []
    for i in range(0, len(x), batch):
        out.append(sess.run([OUTPUT_NAME], {INPUT_NAME: np.ascontiguousarray(x[i:i + batch])})[0])
    return np.concatenate(out, axis=0)


# --------------------------------------------------------------------------- квантизація
class ImageCalibrationReader(CalibrationDataReader):
    """Калібрувальні зображення по одному: форма 1 x 3 x S x S."""

    def __init__(self, arrays: np.ndarray, input_name: str = INPUT_NAME):
        self.arrays = arrays
        self.input_name = input_name
        self.i = 0

    def get_next(self):
        if self.i >= len(self.arrays):
            return None
        x = np.ascontiguousarray(self.arrays[self.i:self.i + 1])
        self.i += 1
        return {self.input_name: x}

    def rewind(self):
        self.i = 0


def prepare_graph(fp32: Path, prep: Path) -> float:
    t0 = time.perf_counter()
    quant_pre_process(str(fp32), str(prep), skip_symbolic_shape=True)
    return time.perf_counter() - t0


def quantize_int8(prep: Path, out: Path, calib: np.ndarray, per_channel: bool) -> float:
    """Статична квантизація QDQ: активації QUInt8, ваги QInt8, MinMax. Повертає час, с."""
    reader = ImageCalibrationReader(calib)
    t0 = time.perf_counter()
    quantize_static(
        str(prep), str(out), reader,
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=per_channel,
        calibrate_method=CalibrationMethod.MinMax,
    )
    return time.perf_counter() - t0


# --------------------------------------------------------------------------- діапазони ваг
def conv_channel_ranges(fp32: Path) -> dict:
    """alpha_c = max|w| за елементами вихідного каналу c; r = max_c alpha_c / median_c alpha_c для кожного Conv."""
    m = onnx.load(str(fp32))
    inits = {i.name: i for i in m.graph.initializer}
    convs = []
    for node in m.graph.node:
        if node.op_type != "Conv":
            continue
        wname = node.input[1]
        if wname not in inits:
            raise RuntimeError(f"Вага {wname!r} вузла {node.name!r} не знайдена в graph.initializer")
        w = numpy_helper.to_array(inits[wname])
        if w.ndim != 4:
            raise RuntimeError(f"Очікувалась вага (Cout, Cin, kH, kW), отримано {w.shape} у {node.name!r}")
        alpha = np.abs(w).reshape(w.shape[0], -1).max(axis=1).astype(np.float64)
        med = float(np.median(alpha))
        r = float(alpha.max() / med) if med > 0 else float("inf")
        convs.append({"name": node.name or node.output[0], "weight": wname, "shape": list(w.shape),
                      "alpha_max": float(alpha.max()), "alpha_median": med, "r": r,
                      "bits_median_channel": math.log2(r) if math.isfinite(r) and r > 0 else float("inf")})
    if not convs:
        raise RuntimeError("У графі немає вузлів Conv")
    rs = [c["r"] for c in convs]
    median_r = float(np.median(rs))
    top3 = sorted(convs, key=lambda c: -c["r"])[:3]
    return {"convs": convs, "n_conv": len(convs), "top3": top3, "median_r": median_r,
            "median_r_bits": math.log2(median_r)}
