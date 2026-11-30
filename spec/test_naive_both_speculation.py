"""
Small integration test for spec/naive_both_speculation.py (C3).

Not a pytest suite - a plain script:

    python spec/test_naive_both_speculation.py

Unlike the C1/C2 unit tests, this one is an INTEGRATION test: C3
calls the real mock tool server, so tools/server.py must already be
running (see tools/server.py --latency-profile fast/medium/slow).

Checks:
  - every result matches the required schema
  - a query where ActionPredictor and the real parser are known to
    AGREE produces action_hit=True and no action-level rollback
  - a query where they are known to DISAGREE ("Track my order":
    ActionPredictor guesses get_order_status, but runtime/parser.py's
    "track" keyword actually maps to check_delivery) produces
    action_hit=False
  - tokens_accepted is always <= number of drafted tokens, and
    token_full_accept agrees with that count
  - the trace file actually recorded this run's events, with the
    expected phases in the expected order (including a "rollback"
    exactly where a miss occurred, and none where it didn't)
"""

import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from spec.naive_both_speculation import run_c3_agent, DEFAULT_BASE_URL, C3_LOG_PATH
from runtime.agent import EXAMPLE_QUERIES

REQUIRED_KEYS = {
    "query", "req_id", "predicted_tool", "predicted_confidence", "real_tool", "tool_args",
    "action_hit", "draft_tokens", "draft_confidence", "tokens_accepted", "token_full_accept",
    "real_final_answer", "tool_result", "tool_latency_ms", "total_latency_ms",
}


def _assert_server_running(base_url: str) -> None:
    try:
        urllib.request.urlopen(f"{base_url}/health", timeout=3)
    except urllib.error.URLError as exc:
        raise RuntimeError(
            f"Mock tool server not reachable at {base_url}. "
            f"Start it first: python tools/server.py --latency-profile fast\n(underlying error: {exc})"
        )


def _assert_schema(report: dict) -> None:
    assert set(report.keys()) == REQUIRED_KEYS, f"bad schema: {report.keys()}"
    assert isinstance(report["draft_tokens"], list)
    assert 0.0 <= report["predicted_confidence"] <= 1.0
    assert 0.0 <= report["draft_confidence"] <= 1.0
    assert 0 <= report["tokens_accepted"] <= len(report["draft_tokens"])
    expected_full_accept = len(report["draft_tokens"]) > 0 and report["tokens_accepted"] == len(report["draft_tokens"])
    assert report["token_full_accept"] == expected_full_accept


def _events_for_request(req_id: str) -> list:
    lines = C3_LOG_PATH.read_text(encoding="utf-8").strip().splitlines()
    events = [json.loads(line) for line in lines]
    return [e for e in events if e["req_id"] == req_id]


def main() -> None:
    _assert_server_running(DEFAULT_BASE_URL)
    checks_passed = 0

    # --- Case 1: a query where the two predictors AGREE ------------------
    hit_report = run_c3_agent("What is the price of the laptop?")
    _assert_schema(hit_report)
    assert hit_report["action_hit"] is True, hit_report
    hit_events = _events_for_request(hit_report["req_id"])
    hit_phases = [e["phase"] for e in hit_events]
    assert "rollback" not in hit_phases[:4], f"unexpected action-level rollback: {hit_phases}"
    print(f"OK  action HIT case: {hit_report['predicted_tool']} == {hit_report['real_tool']}, "
          f"phases={hit_phases}")
    checks_passed += 1

    # --- Case 2: a query where the two predictors DISAGREE ---------------
    miss_report = run_c3_agent("Track my order")
    _assert_schema(miss_report)
    assert miss_report["action_hit"] is False, miss_report
    assert miss_report["predicted_tool"] == "get_order_status"
    assert miss_report["real_tool"] == "check_delivery"
    miss_events = _events_for_request(miss_report["req_id"])
    miss_phases = [e["phase"] for e in miss_events]
    # Phase order is: prefill, draft(action), decode, verify(action), rollback(action), draft(token), tool_wait, verify(token), [rollback(token)]
    assert miss_phases[:5] == ["prefill", "draft", "decode", "verify", "rollback"], miss_phases
    print(f"OK  action MISS case: {miss_report['predicted_tool']} != {miss_report['real_tool']}, "
          f"phases={miss_phases}")
    checks_passed += 1

    # --- Broader smoke test across all C0 example queries -----------------
    action_hits = 0
    token_full_accepts = 0
    total_drafted = 0
    total_accepted = 0
    for query in EXAMPLE_QUERIES:
        report = run_c3_agent(query)
        _assert_schema(report)
        action_hits += int(report["action_hit"])
        token_full_accepts += int(report["token_full_accept"])
        total_drafted += len(report["draft_tokens"])
        total_accepted += report["tokens_accepted"]

    n = len(EXAMPLE_QUERIES)
    print(f"OK  ran {n} example queries: "
          f"action_hit_rate={action_hits}/{n}, token_full_accept_rate={token_full_accepts}/{n}, "
          f"tokens_accepted={total_accepted}/{total_drafted}")
    checks_passed += 1

    print(f"\n{checks_passed}/{checks_passed} checks passed.")


if __name__ == "__main__":
    main()
