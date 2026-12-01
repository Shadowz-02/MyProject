"""Deterministic Python tools backing the 5 specialized disaster response agents."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from geo.camera_math import haversine_m
from geo.spatial_router import SpatialRouter
from schemas.contracts import (
    DamageLevel,
    DetectionRecord,
    DispatchOrder,
    IncidentCluster,
    SatelliteDamageSummary,
    ZoneAssessment,
)

DAMAGE_RANK: dict[DamageLevel, int] = {
    "No Damage": 0,
    "Minor": 1,
    "Major": 2,
    "Destroyed": 3,
}


def cluster_detections(
    detections: list[DetectionRecord],
    eps_meters: float = 95.0,
) -> list[IncidentCluster]:
    """Group georeferenced detections into spatial incident hotspots."""
    groups: list[list[DetectionRecord]] = []
    for det in detections:
        assigned = False
        for grp in groups:
            c_lat = sum(d.lat for d in grp) / len(grp)
            c_lon = sum(d.lon for d in grp) / len(grp)
            if haversine_m(det.lat, det.lon, c_lat, c_lon) <= eps_meters:
                grp.append(det)
                assigned = True
                break
        if not assigned:
            groups.append([det])

    clusters: list[IncidentCluster] = []
    for idx, grp in enumerate(groups, start=1):
        cid = f"CLU-{idx:02d}"
        for det in grp:
            det.cluster_id = cid
        c_lat = sum(d.lat for d in grp) / len(grp)
        c_lon = sum(d.lon for d in grp) / len(grp)
        persons = sum(1 for d in grp if d.object_class == "person")
        vehicles = sum(1 for d in grp if d.object_class == "vehicle")
        buildings = sum(1 for d in grp if d.object_class == "building")
        avg_conf = sum(d.confidence for d in grp) / len(grp)
        needs_review = avg_conf < 0.65 or any(d.horizon_flagged for d in grp)

        clusters.append(
            IncidentCluster(
                cluster_id=cid,
                center_lat=round(c_lat, 7),
                center_lon=round(c_lon, 7),
                person_count=persons,
                vehicle_count=vehicles,
                building_count=buildings,
                avg_confidence=round(avg_conf, 4),
                needs_human_review=needs_review,
                summary=(
                    f"{cid}: {persons} people, {vehicles} vehicles, {buildings} buildings "
                    f"at ({c_lat:.5f}, {c_lon:.5f}) | avg conf {avg_conf:.2f}"
                ),
                detection_ids=[d.id for d in grp],
            )
        )
    return clusters


def analyze_cluster_damage(
    cluster: IncidentCluster,
    detections: list[DetectionRecord],
    satellite_summary: SatelliteDamageSummary,
    router: SpatialRouter,
) -> dict[str, Any]:
    """Assign 4-tier damage level & estimate flooded road impact for a cluster."""
    det_by_id = {d.id: d for d in detections}
    cluster_dets = [det_by_id[did] for did in cluster.detection_ids if did in det_by_id]
    isolation = router.assess_zone_isolation(cluster.center_lat, cluster.center_lon)

    worst_det_rank = max((DAMAGE_RANK[d.damage_level] for d in cluster_dets), default=1)
    if isolation["in_flood_polygon"] and isolation["local_flooded_road_km"] >= 0.8:
        damage_level: DamageLevel = "Destroyed" if cluster.person_count >= 8 else "Major"
    elif isolation["in_flood_polygon"] or worst_det_rank >= 2:
        damage_level = "Major"
    elif isolation["local_flooded_road_km"] > 0.0 or worst_det_rank == 1:
        damage_level = "Minor"
    else:
        damage_level = "No Damage"

    # Estimate unique affected people (since multi-frame video tracks same stranded individuals)
    # Use max per-frame persons in cluster or conservative factor over multi-frame detections
    frames_seen = max(1, len({det_by_id[did].frame_idx for did in cluster.detection_ids if did in det_by_id}))
    est_trapped = max(1, round(cluster.person_count / max(1.0, frames_seen * 0.45))) if cluster.person_count > 0 else 0

    return {
        "damage_level": damage_level,
        "estimated_trapped_people": est_trapped,
        "flooded_road_km": isolation["local_flooded_road_km"],
        "sat_flood_sq_km": satellite_summary.flood_area_sq_km,
        "isolation": isolation,
    }


def compute_priority_score(
    trapped_people: int,
    damage_level: DamageLevel,
    road_accessible: bool,
    nearby_facilities_count: int,
) -> float:
    """Explicit transparent priority score (higher = more urgent)."""
    damage_weight = float(DAMAGE_RANK[damage_level])
    isolation_penalty = 1.0 if not road_accessible else 0.0
    facility_risk = 1.0 if nearby_facilities_count == 0 else (0.5 if not road_accessible else 0.2)
    score = (
        4.0 * trapped_people
        + 18.0 * damage_weight
        + 15.0 * isolation_penalty
        + 5.0 * facility_risk
    )
    return round(score, 2)


def plan_resource_dispatch(
    zones: list[ZoneAssessment],
    inventory_path: Path,
    router: SpatialRouter,
) -> list[DispatchOrder]:
    """Allocate available Chennai rescue units to ranked zones without over-allocating inventory."""
    inv_data = json.loads(inventory_path.read_text(encoding="utf-8"))
    bases = [dict(b) for b in inv_data.get("staging_bases", [])]

    orders: list[DispatchOrder] = []
    order_seq = 0

    for zone in sorted(zones, key=lambda z: z.priority_rank):
        preferred_order: list[str]
        if zone.recommended_transport == "rescue_boat":
            preferred_order = ["rescue_boat", "airlift", "ndrf_team", "ambulance"]
        elif zone.recommended_transport == "airlift":
            preferred_order = ["airlift", "rescue_boat", "ndrf_team", "ambulance"]
        else:
            preferred_order = ["ambulance", "ndrf_team", "rescue_boat", "airlift"]

        chosen_base: dict[str, Any] | None = None
        chosen_route = None

        for rtype in preferred_order:
            candidates = [b for b in bases if b["resource_type"] == rtype and b["units_available"] > 0]
            candidates.sort(
                key=lambda b: haversine_m(b["lat"], b["lon"], zone.center_lat, zone.center_lon)
            )
            for cand in candidates:
                mode: Literal["ambulance", "rescue_boat", "airlift"]
                if rtype in ("ambulance", "ndrf_team"):
                    mode = "ambulance"
                elif rtype == "rescue_boat":
                    mode = "rescue_boat"
                else:
                    mode = "airlift"

                route = router.compute_safe_route(
                    zone_id=zone.zone_id,
                    origin_name=cand["base_name"],
                    origin_lat=cand["lat"],
                    origin_lon=cand["lon"],
                    dest_lat=zone.center_lat,
                    dest_lon=zone.center_lon,
                    transport_mode=mode,
                    speed_kmh=float(cand.get("speed_kmh", 25.0)),
                )
                if route.passable:
                    chosen_base = cand
                    chosen_route = route
                    break
            if chosen_base is not None:
                break

        if chosen_base is None or chosen_route is None:
            continue

        cap = max(1, int(chosen_base.get("capacity_people_per_unit", 4)))
        needed = max(1, (max(1, zone.trapped_people) + cap - 1) // cap)
        allocated = min(needed, int(chosen_base["units_available"]))
        chosen_base["units_available"] -= allocated

        order_seq += 1
        orders.append(
            DispatchOrder(
                order_id=f"DSP-{order_seq:02d}",
                zone_id=zone.zone_id,
                priority_rank=zone.priority_rank,
                resource_type=chosen_base["resource_type"],
                resource_id=chosen_base["id"],
                unit_count=allocated,
                route=chosen_route,
                rationale=(
                    f"Dispatched {allocated}x {chosen_base['name']} from {chosen_base['base_name']} "
                    f"via {chosen_route.transport_mode} ({chosen_route.distance_km:.2f} km, "
                    f"ETA {chosen_route.eta_min:.1f} min, avoided {chosen_route.blocked_edges_avoided} blocked edges)."
                ),
            )
        )

    return orders
