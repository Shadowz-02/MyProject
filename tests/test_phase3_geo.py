"""Phase 3 tests: Pinhole ray-casting georeferencing, horizon-angle guard, and MPE <= 10 m."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

from geo.camera_math import haversine_m
from geo.evaluate_mpe import evaluate_georeferencing_mpe
from geo.georeferencer import georeference_detections, project_pixel_to_ground
from schemas.contracts import CameraIntrinsics, TelemetryFrame


def test_nadir_and_oblique_round_trip_submeter() -> None:
    intr = CameraIntrinsics(fx=920.0, fy=920.0, cx=640.0, cy=360.0, width=1280, height=720)

    # 1. Nadir center pixel must project directly to drone lat/lon
    nadir_frame = TelemetryFrame(
        frame_idx=0,
        timestamp_sec=0.0,
        lat=12.9815,
        lon=80.2180,
        alt_agl_m=80.0,
        yaw_deg=25.0,
        gimbal_pitch_deg=-90.0,
    )
    lat_n, lon_n, slant_n, flagged_n = project_pixel_to_ground(640.0, 360.0, nadir_frame, intr)
    assert not flagged_n
    assert abs(slant_n - 80.0) < 0.1
    assert haversine_m(lat_n, lon_n, 12.9815, 80.2180) < 0.05

    # 2. 45-deg oblique center pixel at yaw=0 (North) should land ~alt_agl_m North
    oblique_frame = TelemetryFrame(
        frame_idx=1,
        timestamp_sec=0.1,
        lat=12.9815,
        lon=80.2180,
        alt_agl_m=80.0,
        yaw_deg=0.0,
        gimbal_pitch_deg=-45.0,
    )
    lat_o, lon_o, slant_o, flagged_o = project_pixel_to_ground(640.0, 360.0, oblique_frame, intr)
    assert not flagged_o
    assert abs(slant_o - 80.0 * math.sqrt(2)) < 0.2
    dist_north = haversine_m(12.9815, 80.2180, lat_o, lon_o)
    assert abs(dist_north - 80.0) < 0.5
    assert lat_o > 12.9815


def test_horizon_angle_guard_flags_above_horizon_rays() -> None:
    intr = CameraIntrinsics(fx=920.0, fy=920.0, cx=640.0, cy=360.0, width=1280, height=720)
    horizon_frame = TelemetryFrame(
        frame_idx=2,
        timestamp_sec=0.2,
        lat=12.9815,
        lon=80.2180,
        alt_agl_m=80.0,
        yaw_deg=45.0,
        gimbal_pitch_deg=5.0,  # pointing above horizon
    )
    lat, lon, slant, flagged = project_pixel_to_ground(640.0, 100.0, horizon_frame, intr)
    assert flagged is True
    assert math.isfinite(lat) and math.isfinite(lon) and slant > 0


def test_georeference_detections_and_mpe_under_10m(tmp_path: Path) -> None:
    records = georeference_detections(output_dir=tmp_path)
    assert len(records) > 0

    gj_path = tmp_path / "detections.geojson"
    csv_path = tmp_path / "detections.csv"
    assert gj_path.exists() and csv_path.exists()

    gj = json.loads(gj_path.read_text(encoding="utf-8"))
    assert gj["type"] == "FeatureCollection"
    assert len(gj["features"]) == len(records)
    for feat in gj["features"]:
        lon, lat = feat["geometry"]["coordinates"]
        assert 12.95 <= lat <= 13.02
        assert 80.19 <= lon <= 80.25
        props = feat["properties"]
        assert props["object_class"] in {"person", "vehicle", "building", "affected_area"}
        assert "timestamp_sec" in props and "bbox_xyxy" in props

    with csv_path.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
        assert len(rows) == len(records)

    metrics = evaluate_georeferencing_mpe(
        detections_geojson_path=gj_path,
        output_dir=tmp_path,
        target_mpe_m=10.0,
    )
    assert metrics["passes_10m_target"] is True
    assert metrics["mean_positional_error_m"] <= 10.0
    assert metrics["exact_mean_error_m"] < 0.5
    assert Path(metrics["report_chart_path"]).exists()
    assert (tmp_path / "mpe_metrics.json").exists()
