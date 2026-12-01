"""Shared Pydantic v2 data contracts and GeoJSON/CSV exporters."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

DamageLevel = Literal["No Damage", "Minor", "Major", "Destroyed"]
ObjectClass = Literal["person", "vehicle", "building", "affected_area"]


class CameraIntrinsics(BaseModel):
    """Pinhole camera intrinsic matrix parameters."""

    fx: float = Field(..., gt=0, description="Focal length X in pixels")
    fy: float = Field(..., gt=0, description="Focal length Y in pixels")
    cx: float = Field(..., ge=0, description="Principal point X in pixels")
    cy: float = Field(..., ge=0, description="Principal point Y in pixels")
    width: int = Field(..., gt=0)
    height: int = Field(..., gt=0)


class TelemetryFrame(BaseModel):
    """Per-frame UAV GNSS, attitude, and gimbal telemetry."""

    frame_idx: int = Field(..., ge=0)
    timestamp_sec: float = Field(..., ge=0)
    lat: float = Field(..., ge=-90, le=90)
    lon: float = Field(..., ge=-180, le=180)
    alt_agl_m: float = Field(..., gt=0, description="Altitude above ground level (m)")
    alt_msl_m: float = Field(default=0.0, description="Altitude above mean sea level (m)")
    yaw_deg: float = Field(default=0.0, description="Heading clockwise from true north (deg)")
    pitch_deg: float = Field(default=0.0, description="Airframe pitch (deg)")
    roll_deg: float = Field(default=0.0, description="Airframe roll (deg)")
    gimbal_pitch_deg: float = Field(
        default=-60.0,
        description="Camera pitch relative to horizon (-90 is straight nadir, 0 is horizon)",
    )
    gimbal_yaw_deg: float = Field(default=0.0, description="Gimbal yaw offset from airframe (deg)")


class DetectionRecord(BaseModel):
    """Georeferenced UAV or satellite detection record."""

    id: str
    frame_idx: int = Field(..., ge=0)
    timestamp_sec: float = Field(..., ge=0)
    object_class: ObjectClass
    raw_label: str = ""
    confidence: float = Field(..., ge=0.0, le=1.0)
    bbox_xyxy: tuple[float, float, float, float]
    lat: float = Field(..., ge=-90, le=90)
    lon: float = Field(..., ge=-180, le=180)
    ground_error_est_m: float | None = None
    damage_level: DamageLevel = "No Damage"
    cluster_id: str | None = None
    horizon_flagged: bool = False


class SatelliteDamageSummary(BaseModel):
    """Multi-temporal satellite (Optical + SAR + Hyperspectral) damage summary."""

    aoi_name: str
    flood_area_sq_km: float = Field(..., ge=0)
    affected_road_km: float = Field(..., ge=0)
    sar_flood_geojson_path: str
    optical_damage_geojson_path: str
    band_indices: dict[str, float] = Field(default_factory=dict)
    severity_breakdown: dict[str, int] = Field(default_factory=dict)


class IncidentCluster(BaseModel):
    """Spatially grouped UAV detections representing an incident hotspot."""

    cluster_id: str
    center_lat: float
    center_lon: float
    person_count: int = 0
    vehicle_count: int = 0
    building_count: int = 0
    avg_confidence: float = 0.0
    needs_human_review: bool = False
    summary: str = ""
    detection_ids: list[str] = Field(default_factory=list)


class ZoneAssessment(BaseModel):
    """Combined damage, accessibility, and priority evaluation for an incident zone."""

    zone_id: str
    cluster_id: str
    center_lat: float
    center_lon: float
    damage_level: DamageLevel
    trapped_people: int = 0
    flooded_road_km: float = 0.0
    nearby_facilities: list[str] = Field(default_factory=list)
    road_accessible: bool = True
    recommended_transport: Literal["ambulance", "rescue_boat", "airlift"] = "ambulance"
    priority_score: float = 0.0
    priority_rank: int = 1
    rationale: str = ""


class RoutePlan(BaseModel):
    """Computed rescue route between an operational base/facility and target zone."""

    zone_id: str
    origin_name: str
    origin_lat: float
    origin_lon: float
    dest_lat: float
    dest_lon: float
    transport_mode: Literal["ambulance", "rescue_boat", "airlift"]
    distance_km: float
    eta_min: float
    passable: bool
    geometry_geojson: dict[str, Any]
    blocked_edges_avoided: int = 0


class DispatchOrder(BaseModel):
    """Concrete emergency resource assignment with route and rationale."""

    order_id: str
    zone_id: str
    priority_rank: int
    resource_type: str
    resource_id: str
    unit_count: int
    route: RoutePlan
    rationale: str


class AgentTraceStep(BaseModel):
    """Auditable trace step for one specialized AI agent."""

    step_idx: int
    agent_name: str
    llm_mode: str
    tool_calls: list[str] = Field(default_factory=list)
    summary: str
    rationale: str
    duration_ms: float = 0.0


class MissionSummary(BaseModel):
    """Complete end-to-end disaster assessment and response output."""

    mission_id: str
    aoi_name: str
    created_at_utc: str
    detections: list[DetectionRecord]
    satellite_summary: SatelliteDamageSummary
    clusters: list[IncidentCluster]
    zones: list[ZoneAssessment]
    dispatch_orders: list[DispatchOrder]
    agent_trace: list[AgentTraceStep]
    mpe_metrics: dict[str, Any] = Field(default_factory=dict)
    edge_benchmark: dict[str, Any] = Field(default_factory=dict)


def detections_to_geojson(detections: list[DetectionRecord]) -> dict[str, Any]:
    """Convert detection records into an RFC 7946 GeoJSON FeatureCollection."""
    features: list[dict[str, Any]] = []
    for det in detections:
        features.append(
            {
                "type": "Feature",
                "geometry": {
                    "type": "Point",
                    "coordinates": [round(det.lon, 7), round(det.lat, 7)],
                },
                "properties": {
                    "id": det.id,
                    "frame_idx": det.frame_idx,
                    "timestamp_sec": round(det.timestamp_sec, 3),
                    "object_class": det.object_class,
                    "raw_label": det.raw_label,
                    "confidence": round(det.confidence, 4),
                    "bbox_xyxy": [round(v, 2) for v in det.bbox_xyxy],
                    "damage_level": det.damage_level,
                    "cluster_id": det.cluster_id,
                    "horizon_flagged": det.horizon_flagged,
                },
            }
        )
    return {"type": "FeatureCollection", "features": features}


def export_detections_geojson(detections: list[DetectionRecord], output_path: Path) -> Path:
    """Write georeferenced detections to GeoJSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = detections_to_geojson(detections)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return output_path


def export_detections_csv(detections: list[DetectionRecord], output_path: Path) -> Path:
    """Write georeferenced detections to CSV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "id",
        "frame_idx",
        "timestamp_sec",
        "object_class",
        "raw_label",
        "confidence",
        "x1",
        "y1",
        "x2",
        "y2",
        "lat",
        "lon",
        "ground_error_est_m",
        "damage_level",
        "cluster_id",
        "horizon_flagged",
    ]
    with output_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for det in detections:
            x1, y1, x2, y2 = det.bbox_xyxy
            writer.writerow(
                {
                    "id": det.id,
                    "frame_idx": det.frame_idx,
                    "timestamp_sec": round(det.timestamp_sec, 3),
                    "object_class": det.object_class,
                    "raw_label": det.raw_label,
                    "confidence": round(det.confidence, 4),
                    "x1": round(x1, 2),
                    "y1": round(y1, 2),
                    "x2": round(x2, 2),
                    "y2": round(y2, 2),
                    "lat": round(det.lat, 7),
                    "lon": round(det.lon, 7),
                    "ground_error_est_m": (
                        round(det.ground_error_est_m, 3)
                        if det.ground_error_est_m is not None
                        else ""
                    ),
                    "damage_level": det.damage_level,
                    "cluster_id": det.cluster_id or "",
                    "horizon_flagged": det.horizon_flagged,
                }
            )
    return output_path
