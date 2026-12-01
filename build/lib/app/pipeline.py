"""End-to-end mission pipeline orchestrator and dynamic road-blockage rerouter."""

from __future__ import annotations

import json
import os
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from agents.crew import run_agent_workflow
from agents.llm_client import env_gemini_status
from schemas.contracts import (
    AgentTraceStep,
    DetectionRecord,
    DispatchOrder,
    IncidentCluster,
    MissionSummary,
    SatelliteDamageSummary,
    ZoneAssessment,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT_DIR / "data" / "cache"
SAMPLE_DIR = ROOT_DIR / "data" / "sample_chennai"
OUTPUTS_DIR = ROOT_DIR / "outputs"


def writable_outputs_dir() -> Path:
    """Return writable outputs directory (local outputs/ or /tmp/outputs on Vercel serverless)."""
    if os.getenv("VERCEL") or os.getenv("AWS_LAMBDA_FUNCTION_NAME"):
        p = Path(tempfile.gettempdir()) / "promptwars_outputs"
        p.mkdir(parents=True, exist_ok=True)
        return p
    try:
        OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
        probe = OUTPUTS_DIR / ".write_test"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
        return OUTPUTS_DIR
    except OSError:
        p = Path(tempfile.gettempdir()) / "promptwars_outputs"
        p.mkdir(parents=True, exist_ok=True)
        return p


def resolve_output_file(filename: str) -> Path:
    """Prefer runtime writable copy if updated (e.g., after reroute), else bundled outputs/."""
    runtime_path = writable_outputs_dir() / filename
    if runtime_path.exists():
        return runtime_path
    return OUTPUTS_DIR / filename


def ensure_base_artifacts() -> None:
    """Ensure Chennai OSM cache, sample UAV video, and satellite GeoTIFFs exist."""
    if not (CACHE_DIR / "chennai_roads.geojson").exists() or not (SAMPLE_DIR / "sat_sar_post.tif").exists():
        from data.fetch_and_prepare import prepare_all

        prepare_all(force_osm_refresh=False)
    if not (SAMPLE_DIR / "uav_sample.mp4").exists():
        from vision.sample_video import generate_sample_uav_video

        generate_sample_uav_video(force=False)


def run_full_pipeline(
    video_path: Path | None = None,
    telemetry_path: Path | None = None,
    llm_mode: str | None = None,
    force_benchmark: bool = False,
) -> dict[str, Any]:
    """Execute Phases 1-5 end-to-end (or agent/routing refresh in slim serverless runtime)."""
    out_dir = writable_outputs_dir()

    # Check if full vision/GDAL stack is installed (local/Docker) vs slim serverless (Vercel)
    try:
        from geo.evaluate_mpe import evaluate_georeferencing_mpe
        from geo.georeferencer import georeference_detections
        from vision.export_and_benchmark import benchmark_edge_models
        from vision.satellite_analyzer import analyze_satellite_scene
        from vision.uav_detector import UAVDetector

        full_ml_available = True
    except ImportError:
        full_ml_available = False

    if not full_ml_available:
        # Slim serverless refresh: re-run 5-agent LangGraph + SpatialRouter on precomputed detections
        return reroute_with_blocked_edges(blocked_edge_ids=[], llm_mode=llm_mode)

    ensure_base_artifacts()
    vid_path = video_path or (SAMPLE_DIR / "uav_sample.mp4")
    telem_path = telemetry_path or (SAMPLE_DIR / "uav_telemetry.json")

    detector = UAVDetector(model_variant="onnx_int8", conf_threshold=0.25)
    uav_res = detector.process_video(
        video_path=vid_path,
        output_video_path=out_dir / "annotated_uav.mp4",
        output_raw_json=out_dir / "uav_detections_raw.json",
    )

    bench_path = out_dir / "edge_benchmark.json"
    if force_benchmark or not bench_path.exists():
        edge_benchmark = benchmark_edge_models(vid_path, output_json=bench_path, max_frames=16)
    else:
        edge_benchmark = json.loads(bench_path.read_text(encoding="utf-8"))

    sat_summary = analyze_satellite_scene(output_dir=out_dir)

    detections = georeference_detections(
        raw_detections_path=out_dir / "uav_detections_raw.json",
        telemetry_path=telem_path,
        sar_geojson_path=out_dir / "sat_sar_flood.geojson",
        optical_geojson_path=out_dir / "sat_optical_damage.geojson",
        output_dir=out_dir,
    )
    mpe_metrics = evaluate_georeferencing_mpe(
        detections_geojson_path=out_dir / "detections.geojson",
        telemetry_path=telem_path,
        output_dir=out_dir,
    )

    agent_out = run_agent_workflow(
        detections=detections,
        satellite_summary=sat_summary,
        extra_blocked_edge_ids=set(),
        llm_mode=llm_mode,
        output_json=out_dir / "mission_agents_output.json",
    )

    mission = MissionSummary(
        mission_id=f"MSN-{uuid.uuid4().hex[:8].upper()}",
        aoi_name="Chennai (Adyar / Velachery)",
        created_at_utc=datetime.now(timezone.utc).isoformat(),
        detections=detections,
        satellite_summary=sat_summary,
        clusters=[IncidentCluster(**c) for c in agent_out["clusters"]],
        zones=[ZoneAssessment(**z) for z in agent_out["zones"]],
        dispatch_orders=[DispatchOrder(**o) for o in agent_out["dispatch_orders"]],
        agent_trace=[AgentTraceStep(**t) for t in agent_out["agent_trace"]],
        mpe_metrics={k: v for k, v in mpe_metrics.items() if k != "checkpoints"},
        edge_benchmark=edge_benchmark,
    )

    payload = mission.model_dump()
    payload["video_url"] = f"/outputs/{Path(uav_res['annotated_video']).name}"
    payload["video_codec"] = uav_res["codec"]
    payload["road_stats"] = agent_out["road_stats"]
    payload["roads_geojson"] = agent_out["roads_geojson"]
    payload["blocked_edge_ids"] = []
    payload["llm_status"] = env_gemini_status()

    (out_dir / "mission_summary.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    return payload


def load_or_build_mission() -> dict[str, Any]:
    """Load cached mission_summary.json if available, otherwise run pipeline."""
    summary_path = resolve_output_file("mission_summary.json")
    if summary_path.exists():
        data = json.loads(summary_path.read_text(encoding="utf-8"))
        data["llm_status"] = env_gemini_status()
        return data
    return run_full_pipeline()


def reroute_with_blocked_edges(
    blocked_edge_ids: list[str],
    llm_mode: str | None = None,
) -> dict[str, Any]:
    """Re-run Spatial Reasoning + Prioritization + Response Planning with updated road blockages."""
    mission = load_or_build_mission()
    detections = [DetectionRecord(**d) for d in mission["detections"]]
    sat_summary = SatelliteDamageSummary(**mission["satellite_summary"])
    out_dir = writable_outputs_dir()

    agent_out = run_agent_workflow(
        detections=detections,
        satellite_summary=sat_summary,
        extra_blocked_edge_ids=set(blocked_edge_ids),
        llm_mode=llm_mode,
        output_json=out_dir / "mission_agents_output.json",
    )

    mission["clusters"] = agent_out["clusters"]
    mission["zones"] = agent_out["zones"]
    mission["dispatch_orders"] = agent_out["dispatch_orders"]
    mission["agent_trace"] = agent_out["agent_trace"]
    mission["road_stats"] = agent_out["road_stats"]
    mission["roads_geojson"] = agent_out["roads_geojson"]
    mission["blocked_edge_ids"] = list(blocked_edge_ids)
    mission["llm_status"] = env_gemini_status()

    (out_dir / "mission_summary.json").write_text(
        json.dumps(mission, indent=2), encoding="utf-8"
    )
    return mission
