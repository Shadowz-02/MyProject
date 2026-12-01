"""Export pretrained YOLO11n to ONNX (FP32 + INT8) and benchmark edge inference."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort
import psutil
from onnxruntime.quantization import QuantType, quantize_dynamic
from ultralytics import YOLO

ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "models"
OUTPUTS_DIR = ROOT_DIR / "outputs"


def ensure_yolo11n_models(models_dir: Path = MODELS_DIR) -> dict[str, Path]:
    """Download/export pretrained yolo11n.pt -> ONNX FP32 and dynamically quantized INT8."""
    models_dir.mkdir(parents=True, exist_ok=True)
    pt_path = models_dir / "yolo11n.pt"
    onnx_fp32_path = models_dir / "yolo11n.onnx"
    onnx_int8_path = models_dir / "yolo11n_int8.onnx"

    if not pt_path.exists():
        # Ultralytics downloads yolo11n.pt into cwd or given path; move/save cleanly in models_dir
        cwd_orig = Path.cwd()
        try:
            os.chdir(models_dir)
            YOLO("yolo11n.pt")
        finally:
            os.chdir(cwd_orig)

    if not onnx_fp32_path.exists():
        model = YOLO(str(pt_path))
        exported = Path(
            model.export(format="onnx", imgsz=640, opset=17, simplify=False, dynamic=False)
        )
        if exported.resolve() != onnx_fp32_path.resolve():
            exported.replace(onnx_fp32_path)

    if not onnx_int8_path.exists():
        # Quantize MatMul/Gemm weights to INT8 for fast CPU edge execution without ConvInteger errors
        quantize_dynamic(
            model_input=str(onnx_fp32_path),
            model_output=str(onnx_int8_path),
            weight_type=QuantType.QInt8,
            op_types_to_quantize=["MatMul", "Gemm"],
        )

    return {
        "pt": pt_path,
        "onnx_fp32": onnx_fp32_path,
        "onnx_int8": onnx_int8_path,
    }


def _read_sample_frames(video_path: Path, max_frames: int = 24) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video for benchmark: {video_path}")
    frames: list[np.ndarray] = []
    while len(frames) < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    if not frames:
        raise RuntimeError(f"No frames read from {video_path}")
    return frames


def _bench_ultralytics_model(model_path: Path, frames: list[np.ndarray], task: str = "detect") -> dict[str, Any]:
    model = YOLO(str(model_path), task=task)
    # Warmup
    model.predict(frames[0], imgsz=640, verbose=False)

    latencies_ms: list[float] = []
    det_counts: list[int] = []
    proc = psutil.Process(os.getpid())
    peak_rss_mb = proc.memory_info().rss / (1024 * 1024)

    for frame in frames:
        t0 = time.perf_counter()
        res = model.predict(frame, imgsz=640, conf=0.25, verbose=False)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(dt_ms)
        det_counts.append(len(res[0].boxes) if res and res[0].boxes is not None else 0)
        peak_rss_mb = max(peak_rss_mb, proc.memory_info().rss / (1024 * 1024))

    mean_ms = float(np.mean(latencies_ms))
    p95_ms = float(np.percentile(latencies_ms, 95))
    return {
        "model_path": str(model_path),
        "model_size_mb": round(model_path.stat().st_size / (1024 * 1024), 2),
        "frames_tested": len(frames),
        "mean_latency_ms": round(mean_ms, 2),
        "p95_latency_ms": round(p95_ms, 2),
        "fps": round(1000.0 / max(mean_ms, 1e-3), 2),
        "avg_detections_per_frame": round(float(np.mean(det_counts)), 2),
        "peak_rss_mb": round(peak_rss_mb, 1),
    }


def benchmark_edge_models(
    video_path: Path,
    models_dir: Path = MODELS_DIR,
    output_json: Path = OUTPUTS_DIR / "edge_benchmark.json",
    max_frames: int = 24,
) -> dict[str, Any]:
    """Export YOLO11n and benchmark PyTorch vs ONNX FP32 vs ONNX INT8."""
    paths = ensure_yolo11n_models(models_dir)
    frames = _read_sample_frames(video_path, max_frames=max_frames)

    pt_stats = _bench_ultralytics_model(paths["pt"], frames)
    fp32_stats = _bench_ultralytics_model(paths["onnx_fp32"], frames)
    int8_stats = _bench_ultralytics_model(paths["onnx_int8"], frames)

    # Also verify raw ONNXRuntime session providers
    sess = ort.InferenceSession(str(paths["onnx_int8"]), providers=["CPUExecutionProvider"])
    report = {
        "backbone": "yolo11n",
        "ort_providers": sess.get_providers(),
        "variants": {
            "pytorch_fp32": pt_stats,
            "onnx_fp32": fp32_stats,
            "onnx_int8": int8_stats,
        },
        "jetson_tensorrt_export_cmd": (
            "yolo export model=models/yolo11n.pt format=engine half=True device=0"
        ),
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    from vision.sample_video import generate_sample_uav_video

    sample = generate_sample_uav_video()
    res = benchmark_edge_models(Path(sample["video_path"]))
    print(json.dumps(res, indent=2))
