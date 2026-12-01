"""Phase 1 environment, package, contract, and Chennai cache verification tests."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from schemas.contracts import (
    CameraIntrinsics,
    DetectionRecord,
    TelemetryFrame,
    detections_to_geojson,
    export_detections_csv,
    export_detections_geojson,
)


def test_python_version_is_3_12() -> None:
    assert sys.version_info[:2] == (3, 12), f"Expected Python 3.12, got {sys.version}"


def test_cpu_only_pytorch_and_core_packages() -> None:
    import cv2  # noqa: F401
    import fastapi  # noqa: F401
    import geopandas  # noqa: F401
    import langchain_google_genai  # noqa: F401
    import langgraph  # noqa: F401
    import networkx  # noqa: F401
    import onnx  # noqa: F401
    import onnxruntime  # noqa: F401
    import osmnx  # noqa: F401
    import pyproj  # noqa: F401
    import rasterio  # noqa: F401
    import shapely  # noqa: F401
    import torch
    import ultralytics  # noqa: F401

    assert not torch.cuda.is_available(), "Expected CPU-only PyTorch build on Intel Graphics machine"


def test_contracts_and_exports(tmp_path: Path) -> None:
    intr = CameraIntrinsics(fx=920.0, fy=920.0, cx=640.0, cy=360.0, width=1280, height=720)
    frame = TelemetryFrame(
        frame_idx=0,
        timestamp_sec=0.0,
        lat=12.9815,
        lon=80.2180,
        alt_agl_m=80.0,
        gimbal_pitch_deg=-60.0,
    )
    assert intr.width == 1280 and frame.alt_agl_m == 80.0

    det = DetectionRecord(
        id="det-1",
        frame_idx=0,
        timestamp_sec=0.0,
        object_class="person",
        raw_label="person",
        confidence=0.91,
        bbox_xyxy=(610.0, 320.0, 650.0, 390.0),
        lat=12.9818,
        lon=80.2182,
        damage_level="Major",
    )
    geojson = detections_to_geojson([det])
    assert geojson["type"] == "FeatureCollection"
    assert len(geojson["features"]) == 1
    assert geojson["features"][0]["geometry"]["coordinates"] == [80.2182, 12.9818]

    gj_path = export_detections_geojson([det], tmp_path / "detections.geojson")
    csv_path = export_detections_csv([det], tmp_path / "detections.csv")
    assert gj_path.exists() and csv_path.exists()
    assert "det-1" in csv_path.read_text(encoding="utf-8")


def test_chennai_cache_artifacts_exist() -> None:
    root = Path(__file__).resolve().parent.parent
    cache = root / "data" / "cache"
    sample = root / "data" / "sample_chennai"

    assert (cache / "chennai_roads.graphml").exists()
    assert (cache / "chennai_roads.geojson").exists()
    assert (cache / "chennai_facilities.geojson").exists()
    assert (cache / "resources_inventory.json").exists()

    for tif in (
        "sat_optical_pre.tif",
        "sat_optical_post.tif",
        "sat_sar_pre.tif",
        "sat_sar_post.tif",
        "sat_hyperspectral_post.tif",
    ):
        assert (sample / tif).exists(), f"Missing {tif}"

    telemetry = json.loads((sample / "uav_telemetry.json").read_text(encoding="utf-8"))
    assert len(telemetry["frames"]) == 90
