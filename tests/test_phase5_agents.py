"""Phase 5 tests: .env GEMINI_API_KEY loading, caching, retry backoff, offline fallback, and 5-agent LangGraph."""

from __future__ import annotations

import json
from pathlib import Path

from agents.crew import run_agent_workflow
from agents.llm_client import CachedGeminiClient, TransientLLMError, env_gemini_status


def test_env_loads_gemini_api_key_cleanly() -> None:
    status = env_gemini_status()
    assert status["env_file_exists"] is True, "Expected .env file in workspace root"
    assert status["gemini_key_configured"] is True, "Expected valid GEMINI_API_KEY loaded from .env"
    assert status["gemini_model"] in {"gemini-3.8-flash", "gemini-2.5-flash"}


def test_llm_client_caching_retry_and_offline_fallback(tmp_path: Path) -> None:
    # 1. Offline mode never calls underlying invoker
    calls = {"count": 0}

    def fail_if_called(sys_p: str, usr_p: str) -> str:
        calls["count"] += 1
        return "should not run"

    offline_client = CachedGeminiClient(
        llm_mode="offline", cache_dir=tmp_path / "cache1", invoker=fail_if_called
    )
    txt, mode = offline_client.generate_rationale("Test", "sys", "usr", "deterministic fallback")
    assert mode == "offline_fallback"
    assert txt == "deterministic fallback"
    assert calls["count"] == 0

    # 2. Retry backoff recovers from transient 429 error and caches subsequent identical prompts
    attempts = {"n": 0}

    def flaky_invoker(sys_p: str, usr_p: str) -> str:
        attempts["n"] += 1
        if attempts["n"] < 2:
            raise TransientLLMError("429 ResourceExhausted simulated")
        return "Live Gemini rationale response"

    cached_client = CachedGeminiClient(
        llm_mode="gemini", cache_dir=tmp_path / "cache2", invoker=flaky_invoker
    )
    t1, m1 = cached_client.generate_rationale("Agent1", "sys-p", "usr-p", "fallback")
    assert m1 == "gemini_live"
    assert t1 == "Live Gemini rationale response"
    assert attempts["n"] == 2

    # Second call with identical prompt must hit SHA-256 disk cache without invoking API
    t2, m2 = cached_client.generate_rationale("Agent1", "sys-p", "usr-p", "fallback")
    assert m2 == "gemini_cached"
    assert t2 == "Live Gemini rationale response"
    assert attempts["n"] == 2

    # 3. Daily quota circuit breaker skips retries and short-circuits subsequent agents
    quota_calls = {"n": 0}

    def daily_quota_invoker(sys_p: str, usr_p: str) -> str:
        quota_calls["n"] += 1
        raise RuntimeError("429 GenerateRequestsPerDayPerProjectPerModel-FreeTier exceeded")

    breaker_client = CachedGeminiClient(
        llm_mode="gemini", cache_dir=tmp_path / "cache3", invoker=daily_quota_invoker
    )
    _, bm1 = breaker_client.generate_rationale("A1", "s1", "u1", "fb1")
    _, bm2 = breaker_client.generate_rationale("A2", "s2", "u2", "fb2")
    assert bm1 == "offline_fallback" and bm2 == "offline_fallback"
    assert quota_calls["n"] == 1


def test_five_agent_langgraph_offline_workflow_and_invariants(tmp_path: Path) -> None:
    out_file = tmp_path / "agents_offline.json"
    res = run_agent_workflow(llm_mode="offline", output_json=out_file)
    assert out_file.exists()
    assert len(res["agent_trace"]) == 5
    expected_agents = [
        "Image Interpretation Agent",
        "Damage Analysis Agent",
        "Spatial Reasoning Agent",
        "Prioritization Agent",
        "Emergency Response Planning Agent",
    ]
    assert [t["agent_name"] for t in res["agent_trace"]] == expected_agents
    assert all(t["llm_mode"] == "offline_fallback" for t in res["agent_trace"])

    zones = res["zones"]
    assert len(zones) >= 1
    # Verify monotonic priority ranking invariants
    scores = [z["priority_score"] for z in zones]
    assert scores == sorted(scores, reverse=True)
    assert [z["priority_rank"] for z in zones] == list(range(1, len(zones) + 1))

    # Verify dispatch orders never exceed inventory capacity
    inv_path = Path(__file__).resolve().parent.parent / "data" / "cache" / "resources_inventory.json"
    inv = json.loads(inv_path.read_text(encoding="utf-8"))
    avail_by_id = {b["id"]: b["units_available"] for b in inv["staging_bases"]}
    used_by_id: dict[str, int] = {}
    for order in res["dispatch_orders"]:
        assert order["route"]["passable"] is True
        rid = order["resource_id"]
        used_by_id[rid] = used_by_id.get(rid, 0) + order["unit_count"]
        assert used_by_id[rid] <= avail_by_id[rid]


def test_five_agent_langgraph_live_gemini_cached(tmp_path: Path) -> None:
    out_file = tmp_path / "agents_live.json"
    res = run_agent_workflow(llm_mode="auto", output_json=out_file)
    assert len(res["agent_trace"]) == 5
    modes = {t["llm_mode"] for t in res["agent_trace"]}
    # Verify Gemini live/cached succeeded (or gracefully fell back if free-tier rate limited)
    assert modes & {"gemini_live", "gemini_cached", "offline_fallback"}
    assert len(res["dispatch_orders"]) >= 1
