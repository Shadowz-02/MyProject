"""FastAPI server for the Agentic AI Disaster Assessment & Emergency Response Dashboard."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from agents.llm_client import env_gemini_status
from app.pipeline import (
    CACHE_DIR,
    OUTPUTS_DIR,
    ROOT_DIR,
    SAMPLE_DIR,
    load_or_build_mission,
    reroute_with_blocked_edges,
    resolve_output_file,
    run_full_pipeline,
    writable_outputs_dir,
)

DASHBOARD_DIR = ROOT_DIR / "dashboard"

app = FastAPI(
    title="PromptWars x TechSpark: Agentic AI Disaster Response System",
    version="1.0.0",
    description="ISRO-aligned multimodal UAV + satellite disaster assessment & emergency response command center.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

if DASHBOARD_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(DASHBOARD_DIR)), name="static")
if OUTPUTS_DIR.exists():
    app.mount("/outputs", StaticFiles(directory=str(OUTPUTS_DIR)), name="outputs")


class RunPipelineRequest(BaseModel):
    llm_mode: str | None = None
    force_benchmark: bool = False


class RerouteRequest(BaseModel):
    blocked_edge_ids: list[str]
    llm_mode: str | None = None


@app.get("/", response_class=HTMLResponse)
def serve_dashboard() -> HTMLResponse:
    index_path = DASHBOARD_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Dashboard UI not found")
    return HTMLResponse(index_path.read_text(encoding="utf-8"))


@app.get("/api/health")
def health_check() -> dict[str, Any]:
    return {
        "status": "ok",
        "aoi": "Chennai (Adyar / Velachery)",
        "llm": env_gemini_status(),
        "mission_cached": resolve_output_file("mission_summary.json").exists(),
    }


@app.get("/api/mission/summary")
def get_mission_summary() -> JSONResponse:
    data = load_or_build_mission()
    return JSONResponse(content=data)


@app.post("/api/run-pipeline")
def trigger_pipeline(req: RunPipelineRequest) -> JSONResponse:
    data = run_full_pipeline(
        llm_mode=req.llm_mode,
        force_benchmark=req.force_benchmark,
    )
    return JSONResponse(content=data)


@app.post("/api/reroute")
def trigger_reroute(req: RerouteRequest) -> JSONResponse:
    data = reroute_with_blocked_edges(
        blocked_edge_ids=req.blocked_edge_ids,
        llm_mode=req.llm_mode,
    )
    return JSONResponse(content=data)


@app.post("/api/upload-run")
async def upload_and_run(
    video: UploadFile = File(...),
    telemetry: UploadFile | None = File(default=None),
    llm_mode: str = Form(default="auto"),
) -> JSONResponse:
    """Allow users to upload custom UAV video (+ optional telemetry JSON) in full-ML deployments."""
    upload_dir = writable_outputs_dir() / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    safe_vid_name = Path(video.filename or "uploaded_uav.mp4").name
    vid_dest = upload_dir / safe_vid_name
    with vid_dest.open("wb") as fh:
        shutil.copyfileobj(video.file, fh)

    telem_dest = SAMPLE_DIR / "uav_telemetry.json"
    if telemetry is not None and telemetry.filename:
        safe_tel_name = Path(telemetry.filename).name
        telem_dest = upload_dir / safe_tel_name
        with telem_dest.open("wb") as fh:
            shutil.copyfileobj(telemetry.file, fh)

    data = run_full_pipeline(
        video_path=vid_dest,
        telemetry_path=telem_dest,
        llm_mode=llm_mode,
    )
    return JSONResponse(content=data)


@app.get("/api/layers/{layer_name}")
def get_geojson_layer(layer_name: str) -> JSONResponse:
    layer_map = {
        "sar_flood": resolve_output_file("sat_sar_flood.geojson"),
        "optical_damage": resolve_output_file("sat_optical_damage.geojson"),
        "detections": resolve_output_file("detections.geojson"),
        "roads": resolve_output_file("roads_accessibility.geojson"),
        "facilities": CACHE_DIR / "chennai_facilities.geojson",
    }
    path = layer_map.get(layer_name)
    if path is None or not path.exists():
        raise HTTPException(status_code=404, detail=f"Layer '{layer_name}' not available")
    return JSONResponse(content=json.loads(path.read_text(encoding="utf-8")))


@app.get("/api/export/geojson")
def download_detections_geojson() -> FileResponse:
    path = resolve_output_file("detections.geojson")
    if not path.exists():
        load_or_build_mission()
        path = resolve_output_file("detections.geojson")
    return FileResponse(
        path=path,
        media_type="application/geo+json",
        filename="detections.geojson",
    )


@app.get("/api/export/csv")
def download_detections_csv() -> FileResponse:
    path = resolve_output_file("detections.csv")
    if not path.exists():
        load_or_build_mission()
        path = resolve_output_file("detections.csv")
    return FileResponse(
        path=path,
        media_type="text/csv",
        filename="detections.csv",
    )


@app.get("/api/export/dispatch")
def download_dispatch_plan() -> FileResponse:
    path = resolve_output_file("mission_agents_output.json")
    if not path.exists():
        load_or_build_mission()
        path = resolve_output_file("mission_agents_output.json")
    return FileResponse(
        path=path,
        media_type="application/json",
        filename="emergency_dispatch_plan.json",
    )


if __name__ == "__main__":
    import os
    import uvicorn

    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("app.main:app", host=host, port=port, reload=False)
