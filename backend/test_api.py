"""
Integration test for the Cross-Layer Speculation web demo API.

Not a pytest suite - a plain script:

    python backend/test_api.py

Uses FastAPI's TestClient to exercise backend/main.py in-process (no
need to separately run uvicorn), but backend/services/agent_service.py
still makes REAL HTTP calls out to the mock tool server
(tools/server.py), so - same pattern as bench/test_run_workload_c4.py
- that server must already be running:

    python tools/server.py --latency-profile fast

Tests:
  1. GET /api/health
  2. POST /api/agent/query with a valid query (uses a canonical
     workload query so real multi-step action+token speculation fires)
  3. empty query -> 422, no server-side crash
  4. invalid request body -> 422
  5. response schema -> all documented top-level fields present
  6. C4 scheduler metadata is present and internally consistent
     (token_budget + action_budget <= joint_budget)
  7. simulated token fields are explicitly *_simulated and never
     mislabeled as real token counts
"""

import sys
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient

from backend.config import MOCK_SERVER_URL
from backend.main import app

client = TestClient(app)


def _assert_mock_server_running() -> None:
    try:
        urllib.request.urlopen(f"{MOCK_SERVER_URL}/health", timeout=3)
    except urllib.error.URLError as exc:
        raise RuntimeError(
            f"Mock tool server not reachable at {MOCK_SERVER_URL}. "
            f"Start it first: python tools/server.py --latency-profile fast\n(underlying error: {exc})"
        )


def test_health() -> int:
    resp = client.get("/api/health")
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body == {"status": "ok", "service": "agent-serving-api"}, body
    print("OK  GET /api/health returns {status: ok, service: agent-serving-api}")
    return 1


def test_config() -> int:
    resp = client.get("/api/config")
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["joint_budget"] == 2, body
    assert body["token_speculation"] == "simulated", body
    assert "environment" in body
    print(f"OK  GET /api/config -> joint_budget={body['joint_budget']}, "
          f"token_speculation={body['token_speculation']!r}, environment={body['environment']!r}")
    return 1


def test_valid_query_multistep() -> int:
    checks = 0
    # W04 = "Find the laptop price and check its inventory." (medium, 2 steps)
    # matches a canonical workload verbatim, so this exercises the real
    # multi-step path (action + token speculation both possible).
    resp = client.post("/api/agent/query", json={"query": "Find the laptop price and check its inventory."})
    assert resp.status_code == 200, resp.text
    checks += 1
    body = resp.json()

    assert body["success"] is True
    checks += 1
    assert body["workload_id"] == "W04", body["workload_id"]
    checks += 1
    assert body["complexity"] == "medium", body["complexity"]
    checks += 1
    assert isinstance(body["answer"], str) and len(body["answer"]) > 0
    checks += 1
    assert len(body["tools"]) == 2, body["tools"]
    checks += 1
    assert all(t["status"] in ("hit", "miss", "executed") for t in body["tools"]), body["tools"]
    checks += 1

    print(f"OK  POST /api/agent/query (W04, multistep) -> 200, answer={body['answer']!r}, "
          f"tools={[t['name'] for t in body['tools']]}, statuses={[t['status'] for t in body['tools']]}")
    return checks


def test_valid_query_freeform() -> int:
    resp = client.post("/api/agent/query", json={"query": "What's the weather in Berlin?"})
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["workload_id"] is None, body["workload_id"]  # not one of the 12 canonical workloads
    assert len(body["tools"]) == 1 and body["tools"][0]["name"] == "get_weather", body["tools"]
    print(f"OK  POST /api/agent/query (free-form, single-step) -> 200, tool={body['tools'][0]['name']!r}")
    return 1


def test_empty_query() -> int:
    resp = client.post("/api/agent/query", json={"query": ""})
    assert resp.status_code == 422, resp.text
    body = resp.json()
    assert "detail" in body  # FastAPI/pydantic's standard validation error shape, no traceback
    assert "Traceback" not in resp.text
    print(f"OK  POST /api/agent/query with empty query -> 422 (no stack trace leaked)")
    return 1


def test_invalid_request_body() -> int:
    resp = client.post("/api/agent/query", json={"not_query": "oops"})
    assert resp.status_code == 422, resp.text
    assert "Traceback" not in resp.text
    print("OK  POST /api/agent/query with a malformed body (missing 'query') -> 422")

    resp2 = client.post("/api/agent/query", data="not json")
    assert resp2.status_code == 422, resp2.text
    print("OK  POST /api/agent/query with non-JSON body -> 422")
    return 2


def test_response_schema() -> int:
    resp = client.post("/api/agent/query", json={"query": "Is the laptop available?"})
    assert resp.status_code == 200, resp.text
    body = resp.json()

    top_level_fields = {"success", "query", "workload_id", "complexity", "answer", "scheduler", "execution", "speculation", "tools"}
    assert top_level_fields.issubset(body.keys()), f"missing: {top_level_fields - body.keys()}"
    print(f"OK  response contains all documented top-level fields: {sorted(top_level_fields)}")

    scheduler_fields = {"decision", "token_budget", "action_budget", "joint_budget"}
    assert scheduler_fields.issubset(body["scheduler"].keys())
    execution_fields = {"latency_ms", "tool_wait_ms"}
    assert execution_fields.issubset(body["execution"].keys())
    speculation_fields = {"action_attempts", "action_hits", "action_misses", "token_drafted_simulated", "token_accepted_simulated"}
    assert speculation_fields.issubset(body["speculation"].keys())
    print("OK  scheduler/execution/speculation sub-objects contain all documented fields")
    return 2


def test_scheduler_metadata_consistent() -> int:
    checks = 0
    for query in [
        "Find the laptop price and check its inventory.",  # W04, medium
        "Search for wireless headphones, get their price, check inventory, read reviews, and calculate shipping to New York.",  # W11, complex
        "Is the laptop available?",  # W02, simple
    ]:
        resp = client.post("/api/agent/query", json={"query": query})
        assert resp.status_code == 200, resp.text
        body = resp.json()
        sched = body["scheduler"]

        assert sched["decision"] in ("token_only", "action_only", "both", "none"), sched
        checks += 1
        assert sched["joint_budget"] == 2, sched  # this demo's configured JOINT_BUDGET
        checks += 1
        assert sched["token_budget"] + sched["action_budget"] <= sched["joint_budget"], sched
        checks += 1

        spec = body["speculation"]
        assert spec["action_hits"] + spec["action_misses"] == spec["action_attempts"], spec
        checks += 1
        assert spec["token_accepted_simulated"] <= spec["token_drafted_simulated"], spec
        checks += 1

    print(f"OK  scheduler metadata is internally consistent across {3} queries "
          f"(valid decision, token+action budget <= joint_budget, hits+misses==attempts, accepted<=drafted)")
    return checks


def test_simulated_token_fields_labeled() -> int:
    resp = client.post("/api/agent/query", json={"query": "Find the laptop price and check its inventory."})
    body = resp.json()
    spec_keys = set(body["speculation"].keys())
    token_keys = {k for k in spec_keys if "token" in k}
    assert token_keys == {"token_drafted_simulated", "token_accepted_simulated"}, token_keys
    assert all(k.endswith("_simulated") for k in token_keys), token_keys
    print(f"OK  every token-related speculation field is explicitly *_simulated: {sorted(token_keys)}")
    return 1


def main() -> None:
    _assert_mock_server_running()
    total = 0
    for test_fn in [
        test_health,
        test_config,
        test_valid_query_multistep,
        test_valid_query_freeform,
        test_empty_query,
        test_invalid_request_body,
        test_response_schema,
        test_scheduler_metadata_consistent,
        test_simulated_token_fields_labeled,
    ]:
        total += test_fn()
    print(f"\n{total}/{total} checks passed.")


if __name__ == "__main__":
    main()
