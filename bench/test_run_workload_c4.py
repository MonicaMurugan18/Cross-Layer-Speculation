"""
Integration test for bench/run_workload_c4.py.

Not a pytest suite - a plain script:

    python bench/test_run_workload_c4.py

Integration test: calls the real mock tool server, so tools/server.py
must already be running.

Runs one simple (W01), one medium (W04), and one complex (W09)
workload through the C4 runner (joint token/action budget scheduling)
and verifies:
  - correct final results: every step's result matches a direct,
    non-speculative ground-truth call - neither speculative layer,
    hit or miss, ever corrupts a result
  - scheduler decisions are valid and internally consistent:
    token_budget_allocated + action_budget_allocated <= joint_budget,
    ACTUAL usage (action_slots, token_slots) never exceeds what was
    allocated, and total_slots never exceeds joint_budget
  - action speculation correctness (same checks as C2/C3)
  - token simulation consistency (same checks as C3)
  - valid trace events
  - across the tested workloads, all four scheduler decisions
    (token_only, action_only, both, none) are exercised at least once,
    and at least one step shows both layers active together
    (decision="both")
"""

import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bench.run_workload_c4 import run_workload_c4, DEFAULT_BASE_URL, WORKLOAD_C4_LOG_PATH
from bench.workloads import get_workload
from tools.client import MockToolClient
from trace.logger import REQUIRED_FIELDS, VALID_PHASES
from sched.joint_budget_scheduler import VALID_SCHEDULER_DECISIONS

TEST_CASES = [("W01", "simple"), ("W04", "medium"), ("W09", "complex")]
JOINT_BUDGET = 2


def _assert_server_running(base_url: str) -> None:
    try:
        urllib.request.urlopen(f"{base_url}/health", timeout=3)
    except urllib.error.URLError as exc:
        raise RuntimeError(
            f"Mock tool server not reachable at {base_url}. "
            f"Start it first: python tools/server.py --latency-profile fast\n(underlying error: {exc})"
        )


def _events_for_request(req_id: str) -> list:
    lines = WORKLOAD_C4_LOG_PATH.read_text(encoding="utf-8").strip().splitlines()
    return [json.loads(line) for line in lines if json.loads(line)["req_id"] == req_id]


def _check_workload(workload_id: str) -> tuple:
    workload = get_workload(workload_id)
    expected_tools = workload["expected_tools"]
    expected_args = workload["expected_args"]

    client = MockToolClient(DEFAULT_BASE_URL)
    report = run_workload_c4(workload_id, base_url=DEFAULT_BASE_URL, joint_budget=JOINT_BUDGET, verbose=False)
    steps = report["steps"]

    assert len(steps) == len(expected_tools), f"{workload_id}: expected {len(expected_tools)} steps, got {len(steps)}"
    actual_order = [s["tool"] for s in steps]
    assert actual_order == expected_tools, f"{workload_id}: tool order mismatch: {actual_order} != {expected_tools}"

    # correct final results - no corruption from either speculative layer
    for s, tool_name, tool_args in zip(steps, expected_tools, expected_args):
        ground_truth, _ = client.call(tool_name, **tool_args)
        assert s["result"] == ground_truth["result"], (
            f"{workload_id} step {s['step']}: result corrupted (hit_or_miss={s['hit_or_miss']})"
        )

    for s in steps:
        # scheduler decision validity and the central C4 constraint
        assert s["scheduler_decision"] in VALID_SCHEDULER_DECISIONS, (
            f"{workload_id} step {s['step']}: invalid scheduler_decision {s['scheduler_decision']!r}"
        )
        assert s["joint_budget"] == JOINT_BUDGET
        assert s["token_budget_allocated"] + s["action_budget_allocated"] <= s["joint_budget"], (
            f"{workload_id} step {s['step']}: allocation exceeds joint_budget"
        )
        # actual usage must never exceed what was allocated
        assert s["action_slots"] <= s["action_budget_allocated"], (
            f"{workload_id} step {s['step']}: action_slots exceeds action_budget_allocated"
        )
        assert s["token_slots"] <= s["token_budget_allocated"], (
            f"{workload_id} step {s['step']}: token_slots exceeds token_budget_allocated"
        )
        assert s["total_slots"] <= s["joint_budget"], f"{workload_id} step {s['step']}: total_slots exceeds joint_budget"
        assert s["total_slots"] == s["action_slots"] + s["token_slots"]

        # action speculation correctness
        assert s["hit_or_miss"] in ("hit", "miss", "n/a")
        if s["action_speculation_started"]:
            assert s["hit_or_miss"] in ("hit", "miss")
        else:
            assert s["hit_or_miss"] == "n/a"

        # token simulation consistency
        assert s["tokens_accepted_simulated"] <= s["tokens_drafted_simulated"]
        assert len(s["draft_tokens_simulated"]) == s["tokens_drafted_simulated"]
        # if the scheduler allocated no token budget, nothing should have been drafted
        if s["token_budget_allocated"] == 0:
            assert s["tokens_drafted_simulated"] == 0, (
                f"{workload_id} step {s['step']}: tokens drafted despite 0 token budget allocated"
            )

    # valid trace events
    events = _events_for_request(report["req_id"])
    assert len(events) >= 1 + len(expected_tools), f"{workload_id}: too few trace events"
    for e in events:
        for field in REQUIRED_FIELDS:
            assert field in e, f"{workload_id}: missing field {field!r} in {e}"
        assert e["phase"] in VALID_PHASES, f"{workload_id}: invalid phase {e['phase']!r}"
        assert e["slots_used"] >= 0
    phases_seen = {e["phase"] for e in events}
    assert {"prefill", "decode", "tool_wait"}.issubset(phases_seen), f"{workload_id}: missing required phases, saw {phases_seen}"

    return report, events


def main() -> None:
    _assert_server_running(DEFAULT_BASE_URL)
    checks_passed = 0
    decisions_seen = set()
    both_layers_together = False

    for workload_id, label in TEST_CASES:
        report, events = _check_workload(workload_id)
        steps = report["steps"]
        for s in steps:
            decisions_seen.add(s["scheduler_decision"])
            if s["action_slots"] > 0 and s["token_slots"] > 0:
                both_layers_together = True

        action_attempts = sum(1 for s in steps if s["action_speculation_started"])
        token_attempts = sum(1 for s in steps if s["tokens_drafted_simulated"] > 0)
        print(f"OK  {workload_id} ({label}, {len(steps)} steps): results verified, "
              f"decisions={[s['scheduler_decision'] for s in steps]}, "
              f"action_attempts={action_attempts}, token_attempts(simulated)={token_attempts}, "
              f"total latency {report['total_latency_ms']:.3f} ms")
        checks_passed += 1

    assert decisions_seen == VALID_SCHEDULER_DECISIONS, (
        f"expected all 4 scheduler decisions to occur across the tested workloads, only saw {decisions_seen}"
    )
    print(f"OK  all 4 scheduler decisions occurred at least once across the tested workloads: {sorted(decisions_seen)}")
    checks_passed += 1

    assert both_layers_together, "expected at least one step with both action_slots > 0 and token_slots > 0 ('both' decision actually using both)"
    print("OK  at least one step actually used both action and token slots together (decision='both')")
    checks_passed += 1

    print(f"\n{checks_passed}/{checks_passed} checks passed.")
    print("\nC4 = coordinated joint token/action budget scheduling "
          "(token_budget_allocated + action_budget_allocated <= joint_budget, always).")


if __name__ == "__main__":
    main()
