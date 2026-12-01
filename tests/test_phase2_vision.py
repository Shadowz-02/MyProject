"""Phase 2 tests: YOLO11n ONNX FP32/INT8 export, edge benchmark, H.264 video codec, and satellite SAR/Optical."""

from __future__ import annotations

import json
from pathlib import Path

from vision.export_and_benchmark import benchmark_edge_models, ensure_yolo11n_models
from vision.sample_video import generate_sample_uav_video
from vision.satellite_analyzer import analyze_satellite_scene
from vision.uav_detector import UAVDetector
from vision.video_codec import inspect_video_codec


def test_onnx_export_and_edge_benchmark(tmp_path: Path) -> None:
    sample = generate_sample_uav_video()
    video_path = Path(sample["video_path"])
    assert video_path.exists()

    paths = ensure_yolo11n_models()
    assert paths["pt"].exists()
    assert paths["onnx_fp32"].exists()
    assert paths["onnx_int8"].exists()

    bench_path = tmp_path / "edge_benchmark.json"
    report = benchmark_edge_models(video_path, output_json=bench_path, max_frames=8)
    assert bench_path.exists()
    assert set(report["variants"].keys()) == {"pytorch_fp32", "onnx_fp32", "onnx_int8"}
    for variant, stats in report["variants"].items():
        assert stats["fps"] > 0, f"Invalid FPS for {variant}"
        assert stats["model_size_mb"] > 0


def test_uav_detector_browser_friendly_h264_and_detections(tmp_path: Path) -> None:
    sample = generate_sample_uav_video()
    detector = UAVDetector(model_variant="onnx_int8", conf_threshold=0.25)
    out_video = tmp_path / "annotated_uav.mp4"
    out_json = tmp_path / "uav_detections_raw.json"

    res = detector.process_video(
        Path(sample["video_path"]),
        output_video_path=out_video,
        output_raw_json=out_json,
        frame_stride=3,
    )
    assert out_json.exists()
    assert res["detection_count"] > 0, "Expected YOLO11n ONNX to detect people/vehicles on sample UAV clip"
    classes_found = {d["object_class"] for d in res["detections"]}
    assert classes_found & {"person", "vehicle"}, f"Expected person/vehicle detections, got {classes_found}"

    codec_info = inspect_video_codec(Path(res["annotated_video"]))
    assert codec_info["is_browser_friendly"], f"Unexpected non-browser codec: {codec_info}"
    assert codec_info["fourcc"].lower() != "mp4v"
    assert codec_info["frame_count"] == 90


def test_satellite_optical_sar_hyperspectral_analysis(tmp_path: Path) -> None:
    summary = analyze_satellite_scene(output_dir=tmp_path)
    assert summary.flood_area_sq_km > 0.05
    assert summary.affected_road_km >= 0.0
    assert Path(summary.sar_flood_geojson_path).exists()
    assert Path(summary.optical_damage_geojson_path).exists()
    assert (tmp_path / "satellite_comparison.png").exists()

    sar_gj = json.loads(Path(summary.sar_flood_geojson_path).read_text(encoding="utf-8"))
    opt_gj = json.loads(Path(summary.optical_damage_geojson_path).read_text(encoding="utf-8"))
    assert sar_gj["type"] == "FeatureCollection" and len(sar_gj["features"]) >= 1
    assert opt_gj["type"] == "FeatureCollection" and len(opt_gj["features"]) >= 1
    assert summary.band_indices["mean_sar_drop_db_flooded"] < -3.0
