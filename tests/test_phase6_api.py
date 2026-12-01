"""Phase 6 tests: FastAPI endpoints, dashboard serving, dynamic rerouting, and exports."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_dashboard_and_health_endpoints() -> None:
    resp_home = client.get("/")
    assert resp_home.status_code == 200
    assert "Agentic AI Disaster Assessment" in resp_home.text

    resp_health = client.get("/api/health")
    assert resp_health.status_code == 200
    assert resp_health.json()["status"] == "ok"


def test_mission_summary_reroute_and_exports() -> None:
    resp_sum = client.get("/api/mission/summary")
    assert resp_sum.status_code == 200
    data = resp_sum.json()
    assert len(data["detections"]) > 0
    assert len(data["agent_trace"]) == 5
    assert data["mpe_metrics"]["passes_10m_target"] is True

    # Pick a passable road edge and trigger live rerouting via /api/reroute
    passable_edges = [
        f["properties"]["edge_id"]
        for f in data["roads_geojson"]["features"]
        if f["properties"]["passable"]
    ]
    assert len(passable_edges) >= 1
    resp_reroute = client.post(
        "/api/reroute",
        json={"blocked_edge_ids": [passable_edges[0]], "llm_mode": "offline"},
    )
    assert resp_reroute.status_code == 200
    rerouted = resp_reroute.json()
    assert rerouted["blocked_edge_ids"] == [passable_edges[0]]
    assert len(rerouted["dispatch_orders"]) >= 1

    # Reset blockages back to clean state
    resp_reset = client.post(
        "/api/reroute",
        json={"blocked_edge_ids": [], "llm_mode": "offline"},
    )
    assert resp_reset.status_code == 200

    # Verify GeoJSON, CSV, Dispatch, SAR layer, and H.264 video serving
    assert client.get("/api/export/geojson").status_code == 200
    csv_resp = client.get("/api/export/csv")
    assert csv_resp.status_code == 200 and "object_class" in csv_resp.text
    assert client.get("/api/export/dispatch").status_code == 200
    assert client.get("/api/layers/sar_flood").status_code == 200
    vid_resp = client.get(data["video_url"])
    assert vid_resp.status_code == 200 and len(vid_resp.content) > 10000
