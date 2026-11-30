"""
Integration test for spec/c4_scheduled_speculation.py and
spec/budget_scheduler.py.

Not a pytest suite - a plain script:

    python spec/test_c4_scheduled_speculation.py

Like C3's test, this is an INTEGRATION test: C4 calls the real mock
tool server, so tools/server.py must already be running.

Covers, in order:
  1. Scheduler decisions - BudgetScheduler.schedule() in isolation,
     including determinism.
  2. Budget enforcement - the full C4 pipeline actually obeys the
     scheduler's decision at budget=0, budget=1, and budget=2.
  3. Hit/miss correctness - a known-agreement query (action HIT) and a
     known-disagreement query (action MISS, same case C3 found:
     ActionPredictor guesses get_order_status for "Track my order",
     but runtime/parser.py's "track" keyword actually resolves to
     check_delivery), checking the reported outcome matches.
  4. No-leak correctness - the critical property: even on repeated
     mispredictions, the returned final answer/tool_result is ALWAYS
     identical to computing the real action directly (parse_query +
     MockToolClient.call + _generate_final_answer), never anything
     derived from the wrong speculative branch.
  5. Rollback - both an action-level rollback (the MISS query above)
     and a token-level rollback (the "Calculate shipping cost to New
     York" case found during C3 testing, where the multi-word
     "New York" argument breaks TokenPredictor's word-level
     pseudo-tokenization) are correctly logged in the trace.
  6. Concurrent trace safety - many requests fired from REAL
     concurrent threads (not just C4's internal thread pool) never
     corrupt trace/results/c4_events.jsonl: every line stays valid
     JSON with every required field.
"""

import json
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from spec.budget_scheduler import BudgetScheduler, SchedulingDecision
from spec.c4_scheduled_speculation import run_c4_agent, DEFAULT_BASE_URL, C4_LOG_PATH
from runtime.parser import parse_query
from runtime.agent import _generate_final_answer
from tools.client import MockToolClient
from trace.logger import REQUIRED_FIELDS, VALID_PHASES

REQUIRED_REPORT_KEYS = {
    "query", "req_id", "budget", "predicted_tool", "predicted_args", "predicted_confidence",
    "real_tool", "tool_args", "action_hit", "speculative_action_call_issued",
    "speculative_action_call_reused", "speculative_action_call_wasted", "tool_calls_made",
    "speculative_token_draft_issued", "draft_tokens", "draft_confidence", "tokens_accepted",
    "token_full_accept", "real_final_answer", "tool_result", "tool_latency_ms", "total_latency_ms",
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
    assert set(report.keys()) == REQUIRED_REPORT_KEYS, f"bad schema: {report.keys()}"
    assert report["tool_calls_made"] in (1, 2), report
    assert 0 <= report["tokens_accepted"] <= len(report["draft_tokens"])


def _ground_truth(query: str, base_url: str) -> tuple:
    """Compute the real answer directly, bypassing all speculation - the reference to check C4 against."""
    real_action = parse_query(query)
    client = MockToolClient(base_url)
    response, _ = client.call(real_action.tool_name, **real_action.tool_args)
    answer = _generate_final_answer(real_action.tool_name, response["result"])
    return real_action.tool_name, response["result"], answer


def _events_for_request(req_id: str) -> list:
    lines = C4_LOG_PATH.read_text(encoding="utf-8").strip().splitlines()
    return [json.loads(line) for line in lines if json.loads(line)["req_id"] == req_id]


def main() -> None:
    _assert_server_running(DEFAULT_BASE_URL)
    checks_passed = 0

    # =====================================================================
    # 1. Scheduler decisions (no server needed - pure function)
    # =====================================================================
    scheduler = BudgetScheduler(action_confidence_threshold=0.8)

    assert scheduler.schedule(action_confidence=0.95, budget=0) == SchedulingDecision(False, False, 0)
    assert scheduler.schedule(action_confidence=0.95, budget=1) == SchedulingDecision(True, False, 1)
    assert scheduler.schedule(action_confidence=0.5, budget=1) == SchedulingDecision(False, True, 1)
    assert scheduler.schedule(action_confidence=0.95, budget=2) == SchedulingDecision(True, True, 2)
    assert scheduler.schedule(action_confidence=0.5, budget=2) == SchedulingDecision(False, True, 1)
    # determinism: same inputs -> same output, every time
    d1 = scheduler.schedule(action_confidence=0.9, budget=2)
    d2 = scheduler.schedule(action_confidence=0.9, budget=2)
    assert d1 == d2
    print("OK  scheduler decisions correct across budget=0/1/2 and confidence above/below threshold, and deterministic")
    checks_passed += 1

    # =====================================================================
    # 2. Budget enforcement in the full pipeline
    # =====================================================================
    high_conf_query = "What is the price of product P1A2B3C4?"  # explicit ID -> confidence 0.95
    med_conf_query = "Is the laptop available?"                   # no explicit ID -> confidence 0.75

    r_budget0 = run_c4_agent(high_conf_query, budget=0)
    _assert_schema(r_budget0)
    assert r_budget0["speculative_action_call_issued"] is False
    assert r_budget0["speculative_token_draft_issued"] is False
    assert r_budget0["tool_calls_made"] == 1
    print("OK  budget=0 -> no speculative work issued at all (falls back to sequential behavior)")
    checks_passed += 1

    r_budget1_high = run_c4_agent(high_conf_query, budget=1)
    _assert_schema(r_budget1_high)
    assert r_budget1_high["speculative_action_call_issued"] is True
    assert r_budget1_high["speculative_token_draft_issued"] is False
    print("OK  budget=1 + high confidence -> the single slot goes to the action call (bigger payoff)")
    checks_passed += 1

    r_budget1_med = run_c4_agent(med_conf_query, budget=1)
    _assert_schema(r_budget1_med)
    assert r_budget1_med["speculative_action_call_issued"] is False
    assert r_budget1_med["speculative_token_draft_issued"] is True
    print("OK  budget=1 + confidence below threshold -> the single slot falls back to token drafting")
    checks_passed += 1

    r_budget2_high = run_c4_agent(high_conf_query, budget=2)
    _assert_schema(r_budget2_high)
    assert r_budget2_high["speculative_action_call_issued"] is True
    assert r_budget2_high["speculative_token_draft_issued"] is True
    print("OK  budget=2 + high confidence -> both slots used (action call AND token draft)")
    checks_passed += 1

    # =====================================================================
    # 3 & 4. Hit/miss correctness, and the no-leak guarantee
    # =====================================================================
    hit_query = high_conf_query
    hit_report = run_c4_agent(hit_query, budget=2)
    assert hit_report["action_hit"] is True
    assert hit_report["speculative_action_call_reused"] is True
    assert hit_report["tool_calls_made"] == 1
    gt_tool, gt_result, gt_answer = _ground_truth(hit_query, DEFAULT_BASE_URL)
    assert hit_report["real_tool"] == gt_tool
    assert hit_report["real_final_answer"] == gt_answer
    print(f"OK  HIT case: speculative call reused, 1 tool call made, answer matches ground truth")
    checks_passed += 1

    # "Track my order" (no explicit ID) is a known ActionPredictor/parser
    # disagreement, but at confidence 0.75 - BELOW the scheduler's 0.8
    # threshold - so the scheduler correctly declines to spend a slot on
    # it at all. Confirm that budget enforcement holds even for a query
    # that WOULD misprediction if speculated on.
    low_conf_miss_query = "Track my order"
    low_conf_miss_report = run_c4_agent(low_conf_miss_query, budget=2)
    assert low_conf_miss_report["predicted_confidence"] == 0.75
    assert low_conf_miss_report["action_hit"] is False
    assert low_conf_miss_report["speculative_action_call_issued"] is False, low_conf_miss_report
    assert low_conf_miss_report["speculative_action_call_wasted"] is False, low_conf_miss_report
    assert low_conf_miss_report["tool_calls_made"] == 1, low_conf_miss_report
    print("OK  low-confidence misprediction (0.75 < 0.8 threshold): scheduler correctly never speculates on it, "
          "so nothing is wasted even though the guess is wrong")
    checks_passed += 1

    # Adding an explicit order ID pushes ActionPredictor's confidence up
    # to 0.95 (>= threshold) for the SAME underlying disagreement
    # (get_order_status predicted vs. check_delivery real, because
    # runtime/parser.py's "track" keyword resolves to check_delivery) -
    # this is the case that actually exercises a wasted speculative call.
    miss_query = "Track my order O9F8E7D6"
    gt_tool, gt_result, gt_answer = _ground_truth(miss_query, DEFAULT_BASE_URL)
    # Run it repeatedly under real concurrency (budget=2) - the mock
    # tool's DATA is deterministic (only latency is randomized), so the
    # correct answer must be identical every single time, regardless of
    # how the speculative-vs-real race resolves timing-wise.
    for i in range(15):
        miss_report = run_c4_agent(miss_query, budget=2)
        assert miss_report["predicted_confidence"] == 0.95, miss_report
        assert miss_report["predicted_tool"] == "get_order_status", miss_report
        assert miss_report["real_tool"] == "check_delivery" == gt_tool, miss_report
        assert miss_report["action_hit"] is False, miss_report
        assert miss_report["speculative_action_call_issued"] is True, miss_report
        assert miss_report["speculative_action_call_wasted"] is True, miss_report
        assert miss_report["speculative_action_call_reused"] is False, miss_report
        assert miss_report["tool_calls_made"] == 2, miss_report
        # THE critical assertion: no leakage, on every single run.
        assert miss_report["real_final_answer"] == gt_answer, (
            f"run {i}: leaked an incorrect result! got {miss_report['real_final_answer']!r}, expected {gt_answer!r}"
        )
        assert miss_report["tool_result"] == gt_result, f"run {i}: tool_result mismatch"
    print(f"OK  high-confidence MISS case run 15x under real concurrency: action always correctly detected as "
          f"wrong, 2 tool calls made each time (1 wasted), and the final answer NEVER leaked the wrong result "
          f"- always exactly {gt_answer!r}")
    checks_passed += 1

    # =====================================================================
    # 5. Rollback: action-level (MISS query above) and token-level
    # =====================================================================
    miss_events = _events_for_request(miss_report["req_id"])
    miss_phases = [e["phase"] for e in miss_events]
    assert "rollback" in miss_phases, f"expected an action-level rollback in {miss_phases}"
    print(f"OK  action-level rollback logged in trace for the MISS case: phases={miss_phases}")
    checks_passed += 1

    token_rollback_query = "Calculate shipping cost to New York"  # known partial token-accept (2/4)
    shipping_report = run_c4_agent(token_rollback_query, budget=2)
    assert shipping_report["action_hit"] is True, shipping_report  # action itself predicts fine
    assert shipping_report["token_full_accept"] is False, shipping_report
    assert 0 < shipping_report["tokens_accepted"] < len(shipping_report["draft_tokens"]), shipping_report
    shipping_events = _events_for_request(shipping_report["req_id"])
    shipping_phases = [e["phase"] for e in shipping_events]
    assert "rollback" in shipping_phases, f"expected a token-level rollback in {shipping_phases}"
    print(f"OK  token-level rollback logged in trace: {shipping_report['tokens_accepted']}/"
          f"{len(shipping_report['draft_tokens'])} tokens accepted, phases={shipping_phases}")
    checks_passed += 1

    # =====================================================================
    # 6. Concurrent trace safety: real concurrent requests, not just C4's
    #    internal per-request thread pool.
    # =====================================================================
    stress_queries = [hit_query, med_conf_query, miss_query, token_rollback_query] * 5  # 20 concurrent requests
    results = []
    lock = threading.Lock()

    def _worker(q: str) -> None:
        report = run_c4_agent(q, budget=2)
        with lock:
            results.append(report)

    threads = [threading.Thread(target=_worker, args=(q,)) for q in stress_queries]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(results) == len(stress_queries)

    lines = C4_LOG_PATH.read_text(encoding="utf-8").strip().splitlines()
    all_req_ids = {r["req_id"] for r in results}
    seen_req_ids = set()
    for line in lines:
        event = json.loads(line)  # raises if any line is corrupted/interleaved
        for field in REQUIRED_FIELDS:
            assert field in event, f"missing field {field} in {event}"
        assert event["phase"] in VALID_PHASES
        seen_req_ids.add(event["req_id"])
    assert all_req_ids.issubset(seen_req_ids), "some concurrent requests' events are missing from the trace"
    print(f"OK  {len(stress_queries)} concurrent requests (real threads) -> {len(lines)} trace lines, "
          f"all valid JSON with required fields, no corruption")
    checks_passed += 1

    print(f"\n{checks_passed}/{checks_passed} checks passed.")


if __name__ == "__main__":
    main()
