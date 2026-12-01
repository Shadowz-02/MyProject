"""Pinhole ray-casting georeferencer with horizon-angle guard and GeoJSON/CSV export."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
from pyproj import CRS, Transformer
from shapely.geometry import Point
from shapely.ops import unary_union

from geo.camera_math import camera_axes_enu
from schemas.contracts import (
    CameraIntrinsics,
    DamageLevel,
    DetectionRecord,
    TelemetryFrame,
    export_detections_csv,
    export_detections_geojson,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
SAMPLE_DIR = ROOT_DIR / "data" / "sample_chennai"
OUTPUTS_DIR = ROOT_DIR / "outputs"

# Minimum downward Z component in ENU unit ray (~ -2.86 deg below horizon)
MIN_DOWNWARD_RAY_Z = -0.05


def _enu_to_wgs84(east_m: float, north_m: float, ref_lat: float, ref_lon: float) -> tuple[float, float]:
    """Convert local ENU meters offset from drone GNSS to WGS84 (lat, lon) via pyproj."""
    local_crs = CRS.from_proj4(
        f"+proj=aeqd +lat_0={ref_lat} +lon_0={ref_lon} +datum=WGS84 +units=m +no_defs"
    )
    transformer = Transformer.from_crs(local_crs, CRS.from_epsg(4326), always_xy=True)
    lon, lat = transformer.transform(east_m, north_m)
    return float(lat), float(lon)


def project_pixel_to_ground(
    u: float,
    v: float,
    frame: TelemetryFrame,
    intrinsics: CameraIntrinsics,
    min_downward_z: float = MIN_DOWNWARD_RAY_Z,
) -> tuple[float, float, float, bool]:
    """Project image pixel (u, v) onto flat ground plane at -alt_agl_m.

    Returns (lat, lon, slant_range_m, horizon_flagged).
    If ray points at or above the horizon (ray_z >= min_downward_z), clamps safely
    and sets horizon_flagged=True so downstream consumers can reject or warn.
    """
    if frame.alt_agl_m <= 0:
        raise ValueError(f"alt_agl_m must be positive, got {frame.alt_agl_m}")

    x_norm = (u - intrinsics.cx) / intrinsics.fx
    y_norm = (v - intrinsics.cy) / intrinsics.fy

    right, cam_down, fwd = camera_axes_enu(
        yaw_deg=frame.yaw_deg,
        pitch_deg=frame.pitch_deg,
        roll_deg=frame.roll_deg,
        gimbal_pitch_deg=frame.gimbal_pitch_deg,
        gimbal_yaw_deg=frame.gimbal_yaw_deg,
    )

    ray_enu = x_norm * right + y_norm * cam_down + fwd
    ray_enu /= np.linalg.norm(ray_enu)

    horizon_flagged = bool(ray_enu[2] >= min_downward_z)
    dz = float(ray_enu[2])
    if horizon_flagged:
        # Horizon-angle guard: prevent infinite/negative ground intersection
        dz = min_downward_z
        horiz_norm = float(np.hypot(ray_enu[0], ray_enu[1]))
        scale_xy = np.sqrt(max(0.0, 1.0 - dz * dz)) / max(horiz_norm, 1e-9)
        ray_enu = np.array([ray_enu[0] * scale_xy, ray_enu[1] * scale_xy, dz], dtype=np.float64)

    slant_range_m = -frame.alt_agl_m / float(ray_enu[2])
    east_m = slant_range_m * float(ray_enu[0])
    north_m = slant_range_m * float(ray_enu[1])

    lat, lon = _enu_to_wgs84(east_m, north_m, frame.lat, frame.lon)
    return lat, lon, float(slant_range_m), horizon_flagged


def _load_satellite_damage_polygons(
    sar_geojson_path: Path, optical_geojson_path: Path
) -> list[tuple[Any, DamageLevel]]:
    """Load satellite flood/damage polygons for enriching detection damage severity."""
    polygons: list[tuple[Any, DamageLevel]] = []
    for path in (sar_geojson_path, optical_geojson_path):
        if not path.exists():
            continue
        gdf = gpd.read_file(path)
        for _, row in gdf.iterrows():
            if row.geometry is None:
                continue
            lvl = str(row.get("damage_level", "Major"))
            if lvl not in ("No Damage", "Minor", "Major", "Destroyed"):
                lvl = "Major"
            polygons.append((row.geometry, lvl))  # type: ignore[arg-type]
    return polygons


def _infer_damage_level(
    lat: float,
    lon: float,
    sat_polygons: list[tuple[Any, DamageLevel]],
) -> DamageLevel:
    """Assign 4-tier damage level based on overlap/proximity to satellite flood polygons."""
    if not sat_polygons:
        return "Minor"
    pt = Point(lon, lat)
    tier_rank = {"No Damage": 0, "Minor": 1, "Major": 2, "Destroyed": 3}
    best: DamageLevel = "No Damage"
    for geom, lvl in sat_polygons:
        if geom.contains(pt):
            if tier_rank[lvl] > tier_rank[best]:
                best = lvl
        elif geom.distance(pt) <= 0.00025:  # ~27m buffer
            candidate: DamageLevel = "Minor" if lvl == "Minor" else "Major"
            if tier_rank[candidate] > tier_rank[best]:
                best = candidate
    return best if best != "No Damage" else "Minor"


def georeference_detections(
    raw_detections_path: Path = OUTPUTS_DIR / "uav_detections_raw.json",
    telemetry_path: Path = SAMPLE_DIR / "uav_telemetry.json",
    sar_geojson_path: Path = OUTPUTS_DIR / "sat_sar_flood.geojson",
    optical_geojson_path: Path = OUTPUTS_DIR / "sat_optical_damage.geojson",
    output_dir: Path = OUTPUTS_DIR,
) -> list[DetectionRecord]:
    """Project raw pixel detections to WGS84 coordinates and export GeoJSON + CSV."""
    raw_payload = json.loads(raw_detections_path.read_text(encoding="utf-8"))
    telem_payload = json.loads(telemetry_path.read_text(encoding="utf-8"))

    intrinsics = CameraIntrinsics(**telem_payload["intrinsics"])
    frames_by_idx = {
        int(f["frame_idx"]): TelemetryFrame(**f) for f in telem_payload["frames"]
    }
    sat_polygons = _load_satellite_damage_polygons(sar_geojson_path, optical_geojson_path)

    records: list[DetectionRecord] = []
    for det in raw_payload["detections"]:
        frame_idx = int(det["frame_idx"])
        frame = frames_by_idx.get(frame_idx)
        if frame is None:
            continue

        x1, y1, x2, y2 = det["bbox_xyxy"]
        # Bottom-center pixel minimizes object-height parallax error
        u_bottom = 0.5 * (float(x1) + float(x2))
        v_bottom = float(y2)

        lat, lon, _, horizon_flagged = project_pixel_to_ground(
            u_bottom, v_bottom, frame, intrinsics
        )
        damage_lvl = _infer_damage_level(lat, lon, sat_polygons)

        records.append(
            DetectionRecord(
                id=str(det["id"]),
                frame_idx=frame_idx,
                timestamp_sec=float(det["timestamp_sec"]),
                object_class=det["object_class"],
                raw_label=str(det.get("raw_label", "")),
                confidence=float(det["confidence"]),
                bbox_xyxy=(float(x1), float(y1), float(x2), float(y2)),
                lat=lat,
                lon=lon,
                damage_level=damage_lvl,
                horizon_flagged=horizon_flagged,
            )
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    export_detections_geojson(records, output_dir / "detections.geojson")
    export_detections_csv(records, output_dir / "detections.csv")
    return records


if __name__ == "__main__":
    recs = georeference_detections()
    print(f"Georeferenced {len(recs)} detections -> outputs/detections.geojson & .csv")
    if recs:
        print(recs[0].model_dump_json(indent=2))
