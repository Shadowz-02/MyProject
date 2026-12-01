"""5-Agent LangGraph orchestration for disaster assessment and emergency response planning."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, TypedDict

from langgraph.graph import END, StateGraph

from agents.llm_client import CachedGeminiClient
from agents.tools import (
    analyze_cluster_damage,
    cluster_detections,
    compute_priority_score,
    plan_resource_dispatch,
)
from geo.spatial_router import SpatialRouter
from schemas.contracts import (
    AgentTraceStep,
    DetectionRecord,
    DispatchOrder,
    IncidentCluster,
    SatelliteDamageSummary,
    ZoneAssessment,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT_DIR / "data" / "cache"
OUTPUTS_DIR = ROOT_DIR / "outputs"


class MissionAgentState(TypedDict, total=False):
    detections: list[DetectionRecord]
    satellite_summary: SatelliteDamageSummary
    router: SpatialRouter
    inventory_path: Path
    llm: CachedGeminiClient
    clusters: list[IncidentCluster]
    damage_by_cluster: dict[str, dict[str, Any]]
    zones: list[ZoneAssessment]
    dispatch_orders: list[DispatchOrder]
    trace: list[AgentTraceStep]


def _load_default_inputs(
    detections_geojson_path: Path = OUTPUTS_DIR / "detections.geojson",
    satellite_summary_path: Path = OUTPUTS_DIR / "satellite_summary.json",
) -> tuple[list[DetectionRecord], SatelliteDamageSummary]:
    gj = json.loads(detections_geojson_path.read_text(encoding="utf-8"))
    detections: list[DetectionRecord] = []
    for feat in gj.get("features", []):
        props = feat["properties"]
        lon, lat = feat["geometry"]["coordinates"]
        detections.append(
            DetectionRecord(
                id=props["id"],
                frame_idx=int(props["frame_idx"]),
                timestamp_sec=float(props["timestamp_sec"]),
                object_class=props["object_class"],
                raw_label=props.get("raw_label", ""),
                confidence=float(props["confidence"]),
                bbox_xyxy=tuple(props["bbox_xyxy"]),
                lat=float(lat),
                lon=float(lon),
                damage_level=props.get("damage_level", "Minor"),
                cluster_id=props.get("cluster_id"),
                horizon_flagged=bool(props.get("horizon_flagged", False)),
            )
        )
    sat = SatelliteDamageSummary.model_validate_json(
        satellite_summary_path.read_text(encoding="utf-8")
    )
    return detections, sat


def _node_image_interpretation(state: MissionAgentState) -> dict[str, Any]:
    t0 = time.perf_counter()
    detections = state["detections"]
    llm = state["llm"]
    clusters = cluster_detections(detections, eps_meters=95.0)

    fallback = (
        f"Grouped {len(detections)} UAV detections into {len(clusters)} spatial incident hotspots "
        f"across Chennai (Adyar/Velachery); "
        f"{sum(1 for c in clusters if c.needs_human_review)} cluster(s) flagged for review."
    )
    cluster_lines = "\n".join(f"- {c.summary}" for c in clusters)
    rationale, mode = llm.generate_rationale(
        agent_name="Image Interpretation Agent",
        system_prompt=(
            "You are the Image Interpretation Agent in an emergency command pipeline. "
            "Summarize the spatial detection clusters concisely in 2 sentences using ONLY the provided numbers."
        ),
        user_prompt=f"Total detections: {len(detections)}\nClusters:\n{cluster_lines}",
        fallback_text=fallback,
    )
    dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    step = AgentTraceStep(
        step_idx=1,
        agent_name="Image Interpretation Agent",
        llm_mode=mode,
        tool_calls=["cluster_detections(eps_meters=95.0)"],
        summary=fallback,
        rationale=rationale,
        duration_ms=dt_ms,
    )
    return {"clusters": clusters, "trace": [*state.get("trace", []), step]}


def _node_damage_analysis(state: MissionAgentState) -> dict[str, Any]:
    t0 = time.perf_counter()
    clusters = state["clusters"]
    detections = state["detections"]
    sat = state["satellite_summary"]
    router = state["router"]
    llm = state["llm"]

    damage_map: dict[str, dict[str, Any]] = {}
    lines: list[str] = []
    for clu in clusters:
        info = analyze_cluster_damage(clu, detections, sat, router)
        damage_map[clu.cluster_id] = info
        lines.append(
            f"- {clu.cluster_id}: {info['damage_level']} damage, "
            f"~{info['estimated_trapped_people']} trapped people, "
            f"{info['flooded_road_km']} km flooded roads nearby"
        )

    fallback = (
        f"Fused SAR (-8.4 dB) and Optical ΔNDWI flood masks ({sat.flood_area_sq_km} sq km total): "
        + "; ".join(lines)
    )
    rationale, mode = llm.generate_rationale(
        agent_name="Damage Analysis Agent",
        system_prompt=(
            "You are the Damage Analysis Agent. Explain the 4-tier damage assessment across clusters "
            "concisely in 2 sentences using ONLY the supplied satellite & UAV metrics."
        ),
        user_prompt=f"Satellite flood area: {sat.flood_area_sq_km} sq km\n" + "\n".join(lines),
        fallback_text=fallback,
    )
    dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    step = AgentTraceStep(
        step_idx=2,
        agent_name="Damage Analysis Agent",
        llm_mode=mode,
        tool_calls=["analyze_cluster_damage(sar+optical+uav)"],
        summary=f"Assessed 4-tier damage across {len(clusters)} zones",
        rationale=rationale,
        duration_ms=dt_ms,
    )
    return {"damage_by_cluster": damage_map, "trace": [*state.get("trace", []), step]}


def _node_spatial_reasoning(state: MissionAgentState) -> dict[str, Any]:
    t0 = time.perf_counter()
    clusters = state["clusters"]
    damage_map = state["damage_by_cluster"]
    router = state["router"]
    llm = state["llm"]

    zones: list[ZoneAssessment] = []
    lines: list[str] = []
    for idx, clu in enumerate(clusters, start=1):
        dmg = damage_map[clu.cluster_id]
        iso = dmg["isolation"]
        facilities = [f["name"] for f in iso["nearest_facilities"]]
        zone_id = f"ZONE-{idx:02d}"
        zones.append(
            ZoneAssessment(
                zone_id=zone_id,
                cluster_id=clu.cluster_id,
                center_lat=clu.center_lat,
                center_lon=clu.center_lon,
                damage_level=dmg["damage_level"],
                trapped_people=dmg["estimated_trapped_people"],
                flooded_road_km=dmg["flooded_road_km"],
                nearby_facilities=facilities,
                road_accessible=bool(iso["road_accessible"]),
                recommended_transport=iso["recommended_transport"],
                priority_score=0.0,
                priority_rank=idx,
                rationale="",
            )
        )
        lines.append(
            f"- {zone_id} ({clu.cluster_id}): road_accessible={iso['road_accessible']}, "
            f"mode={iso['recommended_transport']}, nearest={facilities[:2]}"
        )

    road_stats = router.road_stats()
    fallback = (
        f"Evaluated OSMnx road accessibility ({road_stats['blocked_segments']}/{road_stats['total_segments']} "
        f"segments blocked): " + "; ".join(lines)
    )
    rationale, mode = llm.generate_rationale(
        agent_name="Spatial Reasoning Agent",
        system_prompt=(
            "You are the Spatial Reasoning Agent. Summarize road passability, cut-off zones, and "
            "nearest operational hospitals/shelters in 2 sentences using ONLY provided facts."
        ),
        user_prompt=f"Road stats: {json.dumps(road_stats)}\n" + "\n".join(lines),
        fallback_text=fallback,
    )
    dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    step = AgentTraceStep(
        step_idx=3,
        agent_name="Spatial Reasoning Agent",
        llm_mode=mode,
        tool_calls=["assess_zone_isolation", "find_nearest_accessible_facilities"],
        summary=f"Checked road access & facilities for {len(zones)} zones",
        rationale=rationale,
        duration_ms=dt_ms,
    )
    return {"zones": zones, "trace": [*state.get("trace", []), step]}


def _node_prioritization(state: MissionAgentState) -> dict[str, Any]:
    t0 = time.perf_counter()
    zones = state["zones"]
    llm = state["llm"]

    scored: list[ZoneAssessment] = []
    for z in zones:
        score = compute_priority_score(
            trapped_people=z.trapped_people,
            damage_level=z.damage_level,
            road_accessible=z.road_accessible,
            nearby_facilities_count=len(z.nearby_facilities),
        )
        scored.append(z.model_copy(update={"priority_score": score}))

    scored.sort(key=lambda z: (-z.priority_score, -z.trapped_people, z.zone_id))
    ranked: list[ZoneAssessment] = []
    lines: list[str] = []
    for rank, z in enumerate(scored, start=1):
        zone_rationale = (
            f"Rank #{rank} (score={z.priority_score}): {z.damage_level} damage, "
            f"~{z.trapped_people} trapped, road_accessible={z.road_accessible} -> {z.recommended_transport}."
        )
        ranked.append(z.model_copy(update={"priority_rank": rank, "rationale": zone_rationale}))
        lines.append(f"- {z.zone_id}: {zone_rationale}")

    fallback = "Ranked zones via transparent weighted formula (people, damage, isolation, facility risk): " + " ".join(lines)
    rationale, mode = llm.generate_rationale(
        agent_name="Prioritization Agent",
        system_prompt=(
            "You are the Prioritization Agent. Explain why the top-ranked disaster zone has highest urgency "
            "in 2 concise sentences using ONLY the provided priority scores and counts."
        ),
        user_prompt="\n".join(lines),
        fallback_text=fallback,
    )
    dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    step = AgentTraceStep(
        step_idx=4,
        agent_name="Prioritization Agent",
        llm_mode=mode,
        tool_calls=["compute_priority_score(weighted_formula)"],
        summary=f"Ranked {len(ranked)} zones by weighted emergency urgency",
        rationale=rationale,
        duration_ms=dt_ms,
    )
    return {"zones": ranked, "trace": [*state.get("trace", []), step]}


def _node_response_planning(state: MissionAgentState) -> dict[str, Any]:
    t0 = time.perf_counter()
    zones = state["zones"]
    router = state["router"]
    inv_path = state["inventory_path"]
    llm = state["llm"]

    orders = plan_resource_dispatch(zones, inv_path, router)
    lines = [
        f"- {o.order_id} -> {o.zone_id} (Rank #{o.priority_rank}): {o.unit_count}x {o.resource_type} "
        f"from {o.route.origin_name} ({o.route.distance_km:.2f} km, ETA {o.route.eta_min:.1f} min)"
        for o in orders
    ]
    fallback = f"Generated {len(orders)} feasible dispatch order(s): " + " ".join(lines)
    rationale, mode = llm.generate_rationale(
        agent_name="Emergency Response Planning Agent",
        system_prompt=(
            "You are the Emergency Response Planning Agent. Summarize the resource dispatch plan and "
            "accessible rescue routes in 2 sentences using ONLY the supplied dispatch orders."
        ),
        user_prompt="\n".join(lines),
        fallback_text=fallback,
    )
    dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    step = AgentTraceStep(
        step_idx=5,
        agent_name="Emergency Response Planning Agent",
        llm_mode=mode,
        tool_calls=["plan_resource_dispatch", "compute_safe_route"],
        summary=f"Issued {len(orders)} resource dispatch order(s)",
        rationale=rationale,
        duration_ms=dt_ms,
    )
    return {"dispatch_orders": orders, "trace": [*state.get("trace", []), step]}


def build_agent_graph():
    """Compile the 5-agent sequential LangGraph workflow."""
    graph = StateGraph(MissionAgentState)
    graph.add_node("image_interpretation", _node_image_interpretation)
    graph.add_node("damage_analysis", _node_damage_analysis)
    graph.add_node("spatial_reasoning", _node_spatial_reasoning)
    graph.add_node("prioritization", _node_prioritization)
    graph.add_node("response_planning", _node_response_planning)

    graph.set_entry_point("image_interpretation")
    graph.add_edge("image_interpretation", "damage_analysis")
    graph.add_edge("damage_analysis", "spatial_reasoning")
    graph.add_edge("spatial_reasoning", "prioritization")
    graph.add_edge("prioritization", "response_planning")
    graph.add_edge("response_planning", END)
    return graph.compile()


def run_agent_workflow(
    detections: list[DetectionRecord] | None = None,
    satellite_summary: SatelliteDamageSummary | None = None,
    extra_blocked_edge_ids: set[str] | None = None,
    llm_mode: str | None = None,
    inventory_path: Path = CACHE_DIR / "resources_inventory.json",
    output_json: Path = OUTPUTS_DIR / "mission_agents_output.json",
) -> dict[str, Any]:
    """Execute the 5-agent LangGraph decision workflow and save structured outputs."""
    if detections is None or satellite_summary is None:
        loaded_dets, loaded_sat = _load_default_inputs()
        detections = detections or loaded_dets
        satellite_summary = satellite_summary or loaded_sat

    router = SpatialRouter(extra_blocked_edge_ids=extra_blocked_edge_ids)
    llm = CachedGeminiClient(llm_mode=llm_mode)
    app = build_agent_graph()

    final_state = app.invoke(
        {
            "detections": detections,
            "satellite_summary": satellite_summary,
            "router": router,
            "inventory_path": inventory_path,
            "llm": llm,
            "trace": [],
        }
    )

    result = {
        "clusters": [c.model_dump() for c in final_state["clusters"]],
        "zones": [z.model_dump() for z in final_state["zones"]],
        "dispatch_orders": [o.model_dump() for o in final_state["dispatch_orders"]],
        "agent_trace": [t.model_dump() for t in final_state["trace"]],
        "road_stats": router.road_stats(),
        "roads_geojson": router.roads_geojson,
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    out = run_agent_workflow()
    print(
        json.dumps(
            {
                "cluster_count": len(out["clusters"]),
                "zone_count": len(out["zones"]),
                "dispatch_count": len(out["dispatch_orders"]),
                "agent_modes": [
                    {"agent": t["agent_name"], "mode": t["llm_mode"]} for t in out["agent_trace"]
                ],
            },
            indent=2,
        )
    )
