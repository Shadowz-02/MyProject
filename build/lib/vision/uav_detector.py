"""Edge-optimised UAV video object detection and browser-friendly annotated video generator."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import cv2
from ultralytics import YOLO

from schemas.contracts import ObjectClass
from vision.export_and_benchmark import MODELS_DIR, OUTPUTS_DIR, ensure_yolo11n_models
from vision.video_codec import BrowserVideoWriter

# Map COCO & custom disaster labels to unified challenge schema classes
LABEL_MAP: dict[str, ObjectClass] = {
    "person": "person",
    "bicycle": "vehicle",
    "car": "vehicle",
    "motorcycle": "vehicle",
    "bus": "vehicle",
    "truck": "vehicle",
    "boat": "vehicle",
    "building": "building",
    "flooded_building": "building",
    "non_flooded_building": "building",
    "flooded_road": "affected_area",
    "water": "affected_area",
    "debris": "affected_area",
}

CLASS_COLORS_BGR: dict[ObjectClass, tuple[int, int, int]] = {
    "person": (60, 220, 255),        # Amber/gold
    "vehicle": (90, 230, 110),       # Emerald
    "building": (255, 165, 65),      # Sky blue
    "affected_area": (70, 80, 250),  # Crimson
}


class UAVDetector:
    """Runs edge-ready YOLO11n ONNX detection and emits browser-playable annotated MP4."""

    def __init__(
        self,
        model_variant: str = "onnx_int8",
        conf_threshold: float = 0.25,
        models_dir: Path = MODELS_DIR,
    ) -> None:
        paths = ensure_yolo11n_models(models_dir)
        if model_variant not in paths:
            raise ValueError(f"Unsupported model_variant={model_variant}. Choose from {list(paths)}")
        self.model_variant = model_variant
        self.model_path = paths[model_variant]
        self.conf_threshold = conf_threshold
        self.model = YOLO(str(self.model_path), task="detect")

    def process_video(
        self,
        video_path: Path,
        output_video_path: Path = OUTPUTS_DIR / "annotated_uav.mp4",
        output_raw_json: Path = OUTPUTS_DIR / "uav_detections_raw.json",
        fps_fallback: float = 15.0,
        frame_stride: int = 1,
    ) -> dict[str, Any]:
        """Detect objects frame-by-frame, render HUD annotations, and save raw detection records."""
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open UAV video: {video_path}")

        fps = float(cap.get(cv2.CAP_PROP_FPS)) or fps_fallback
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        detections_raw: list[dict[str, Any]] = []
        frame_idx = 0
        infer_times_ms: list[float] = []
        det_counter = 0

        with BrowserVideoWriter(output_video_path, width, height, fps=fps) as writer:
            actual_video_out = writer.output_path
            while True:
                ok, frame = cap.read()
                if not ok:
                    break

                timestamp_sec = frame_idx / fps
                annotated = frame.copy()

                if frame_idx % max(1, frame_stride) == 0:
                    t0 = time.perf_counter()
                    results = self.model.predict(
                        frame, imgsz=640, conf=self.conf_threshold, verbose=False
                    )
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    infer_times_ms.append(dt_ms)

                    if results and results[0].boxes is not None:
                        boxes = results[0].boxes
                        names = results[0].names
                        for i in range(len(boxes)):
                            cls_id = int(boxes.cls[i].item())
                            raw_label = str(names.get(cls_id, cls_id)).lower()
                            mapped = LABEL_MAP.get(raw_label)
                            if mapped is None:
                                continue
                            conf = float(boxes.conf[i].item())
                            x1, y1, x2, y2 = [float(v) for v in boxes.xyxy[i].tolist()]
                            det_counter += 1
                            det_id = f"DET-{det_counter:04d}"
                            detections_raw.append(
                                {
                                    "id": det_id,
                                    "frame_idx": frame_idx,
                                    "timestamp_sec": round(timestamp_sec, 4),
                                    "object_class": mapped,
                                    "raw_label": raw_label,
                                    "confidence": round(conf, 4),
                                    "bbox_xyxy": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
                                }
                            )

                            color = CLASS_COLORS_BGR[mapped]
                            cv2.rectangle(
                                annotated, (int(x1), int(y1)), (int(x2), int(y2)), color, 2
                            )
                            tag = f"{mapped} ({raw_label}) {conf:.2f}"
                            (tw, th), _ = cv2.getTextSize(
                                tag, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
                            )
                            ty = max(th + 8, int(y1))
                            cv2.rectangle(
                                annotated, (int(x1), ty - th - 8), (int(x1) + tw + 8, ty), color, -1
                            )
                            cv2.putText(
                                annotated,
                                tag,
                                (int(x1) + 4, ty - 4),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.5,
                                (15, 18, 22),
                                1,
                                cv2.LINE_AA,
                            )

                avg_fps = 1000.0 / max(sum(infer_times_ms) / max(1, len(infer_times_ms)), 1e-3)
                hud = (
                    f"EDGE {self.model_variant.upper()} | F{frame_idx:03d} "
                    f"t={timestamp_sec:.2f}s | {avg_fps:.1f} FPS"
                )
                cv2.rectangle(annotated, (10, height - 34), (430, height - 8), (15, 18, 24), -1)
                cv2.putText(
                    annotated,
                    hud,
                    (18, height - 15),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (120, 240, 180),
                    1,
                    cv2.LINE_AA,
                )
                writer.write(annotated)
                frame_idx += 1

        cap.release()
        output_raw_json.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "video_input": str(video_path),
            "annotated_video": str(actual_video_out),
            "codec": writer.codec_used,
            "model_variant": self.model_variant,
            "frames_processed": frame_idx,
            "fps": fps,
            "mean_inference_ms": round(sum(infer_times_ms) / max(1, len(infer_times_ms)), 2),
            "detection_count": len(detections_raw),
            "detections": detections_raw,
        }
        output_raw_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return payload


if __name__ == "__main__":
    from vision.sample_video import generate_sample_uav_video

    sample = generate_sample_uav_video()
    detector = UAVDetector(model_variant="onnx_int8", conf_threshold=0.25)
    summary = detector.process_video(Path(sample["video_path"]))
    print(
        json.dumps(
            {k: v for k, v in summary.items() if k != "detections"},
            indent=2,
        )
    )
