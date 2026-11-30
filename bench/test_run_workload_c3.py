"""
Integration test for bench/run_workload_c3.py.

Not a pytest suite - a plain script:

    python bench/test_run_workload_c3.py

Integration test: calls the real mock tool server, so tools/server.py
must already be running.

Runs one simple (W01), one medium (W04), and one complex (W09)
workload through the C3 runner (independent action speculation +
simulated token speculation, no joint scheduler) and verifies:
  - correct final results: every step's tool, order, and RESULT match
    a direct, non-speculative ground-truth call - action speculation
    (hit or miss) never corrupts a result
  - action speculation correctness: hit_or_miss is well-formed and
    consistent with action_speculation_started
  - token simulation consistency: tokens_accepted never exceeds
    tokens_drafted, and draft_tokens_simulated's length matches
    tokens_drafted
  - no result corruption from EITHER layer
  - valid trace events: required fields present, phases valid, and
    total_slots is never negative anywhere
  - token_slots and action_slots are tracked as separate fields (not
    merged into one number)
  - across the tested workloads, at least one step shows BOTH
    action_slots > 0 AND token_slots > 0 at once - i.e. both
    speculative layers really can run concurrently, independently,
    in the same step.
"""

import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bench.run_workload_c3 import run_workload_c3, DEFAULT_BASE_URL, WORKLOAD_C3_LOG_PATH
from bench.workloads import get_workload
from tools.client import MockToolClient
from trace.logger import REQUIRED_FIELDS, VALID_PHASES

TEST_CASES = [("W01", "simple"), ("W04", "medium"), ("W09", "complex")]


def _assert_server_running(base_url: str) -> None:
    try:
        urllib.request.urlopen(f"{base_url}/health", timeout=3)
    except urllib.error.URLError as exc:
        raise RuntimeError(
            f"Mock tool server not reachable at {base_url}. "
            f"Start it first: python tools/server.py --latency-profile fast\n(underlying error: {exc})"
        )


def _events_for_request(req_id: str) -> list:
    lines = WORKLOAD_C3_LOG_PATH.read_text(encoding="utf-8").strip().splitlines()
    return [json.loads(line) for line in lines if json.loads(line)["req_id"] == req_id]


def _check_workload(workload_id: str) -> tuple:
    workload = get_workload(workload_id)
    expected_tools = workload["expected_tools"]
    expected_args = workload["expected_args"]

    client = MockToolClient(DEFAULT_BASE_URL)
    report = run_workload_c3(workload_id, base_url=DEFAULT_BASE_URL, verbose=False)
    steps = report["steps"]

    # correct number of steps, correct order
    assert len(steps) == len(expected_tools), f"{workload_id}: expected {len(expected_tools)} steps, got {len(steps)}"
    actual_order = [s["tool"] for s in steps]
    assert actual_order == expected_tools, f"{workload_id}: tool order mismatch: {actual_order} != {expected_tools}"

    # correct final results - no corruption from action speculation, hit or miss
    for s, tool_name, tool_args in zip(steps, expected_tools, expected_args):
        ground_truth, _ = client.call(tool_name, **tool_args)
        assert s["result"] == ground_truth["result"], (
            f"{workload_id} step {s['step']}: result corrupted (hit_or_miss={s['hit_or_miss']})"
        )

    for s in steps:
        # action speculation correctness
        assert s["hit_or_miss"] in ("hit", "miss", "n/a")
        if s["action_speculation_started"]:
            assert s["hit_or_miss"] in ("hit", "miss")
        else:
            assert s["hit_or_miss"] == "n/a"

        # token simulation consistency (simulated quantities, never real LLM measurements)
        assert s["tokens_accepted"] <= s["tokens_drafted"], (
            f"{workload_id} step {s['step']}: tokens_accepted > tokens_drafted (simulated values inconsistent)"
        )
        assert len(s["draft_tokens_simulated"]) == s["tokens_drafted"], (
            f"{workload_id} step {s['step']}: tokens_drafted does not match len(draft_tokens_simulated)"
        )
        expected_full_accept = s["tokens_drafted"] > 0 and s["tokens_accepted"] == s["tokens_drafted"]
        assert s["token_full_accept"] == expected_full_accept

        # separate resource tracking, never negative
        assert s["action_slots"] in (0, 1), f"{workload_id} step {s['step']}: bad action_slots {s['action_slots']}"
        assert s["token_slots"] in (0, 1), f"{workload_id} step {s['step']}: bad token_slots {s['token_slots']}"
        assert s["total_slots"] >= 0, f"{workload_id} step {s['step']}: total_slots is negative"
        assert s["total_slots"] == s["action_slots"] + s["token_slots"], (
            f"{workload_id} step {s['step']}: total_slots must equal action_slots + token_slots"
        )

    steps[0]["action_speculation_started"] is False  # first step never has prior action speculation

    # valid trace events
    events = _events_for_request(report["req_id"])
    assert len(events) >= 1 + len(expected_tools), f"{workload_id}: too few trace events"
    for e in events:
        for field in REQUIRED_FIELDS:
            assert field in e, f"{workload_id}: missing field {field!r} in {e}"
        assert e["phase"] in VALID_PHASES, f"{workload_id}: invalid phase {e['phase']!r}"
        assert e["slots_used"] >= 0, f"{workload_id}: negative slots_used in {e}"
    phases_seen = {e["phase"] for e in events}
    assert "prefill" in phases_seen and "decode" in phases_seen and "tool_wait" in phases_seen, (
        f"{workload_id}: missing required phases, only saw {phases_seen}"
    )

    return report, events


def main() -> None:
    _assert_server_running(DEFAULT_BASE_URL)
    checks_passed = 0
    both_layers_together = False

    for workload_id, label in TEST_CASES:
        report, events = _check_workload(workload_id)
        steps = report["steps"]
        for s in steps:
            if s["action_slots"] > 0 and s["token_slots"] > 0:
                both_layers_together = True

        action_attempts = sum(1 for s in steps if s["action_speculation_started"])
        token_attempts = sum(1 for s in steps if s["tokens_drafted"] > 0)
        print(f"OK  {workload_id} ({label}, {len(steps)} steps): results verified against ground truth, "
              f"action_attempts={action_attempts}, token_attempts(simulated)={token_attempts}, "
              f"total latency {report['total_latency_ms']:.3f} ms")
        checks_passed += 1

    assert both_layers_together, (
        "expected at least one step, across the tested workloads, where BOTH action_slots > 0 "
        "and token_slots > 0 - i.e. both independent speculative layers running at once"
    )
    print("OK  both action speculation and (simulated) token speculation occurred together in at least one step")
    checks_passed += 1

    print(f"\n{checks_passed}/{checks_passed} checks passed.")
    print("\nC3 = independent token + action speculation with NO joint coordination.")


if __name__ == "__main__":
    main()
