"""
Integration test for bench/run_workload.py.

Not a pytest suite - a plain script:

    python bench/test_run_workload.py

This is an INTEGRATION test: it calls the real mock tool server, so
tools/server.py must already be running.

Runs one simple (W01), one medium (W04), and one complex (W09)
workload and verifies for each:
  - the number of executed steps matches expected_tools' length
  - tools were called in exactly the expected order
  - every step produced a valid (non-empty) result
  - the trace file recorded exactly one "prefill" + one "tool_wait"
    per step, all sharing the workload's req_id, with correctly
    increasing step numbers and slots_used=1 throughout (the
    sequential baseline - no speculation, no concurrency).
"""

import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bench.run_workload import run_workload, DEFAULT_BASE_URL, WORKLOAD_LOG_PATH
from bench.workloads import get_workload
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
    lines = WORKLOAD_LOG_PATH.read_text(encoding="utf-8").strip().splitlines()
    return [json.loads(line) for line in lines if json.loads(line)["req_id"] == req_id]


def _check_workload(workload_id: str) -> dict:
    workload = get_workload(workload_id)
    expected_tools = workload["expected_tools"]

    report = run_workload(workload_id, base_url=DEFAULT_BASE_URL, verbose=False)

    # correct number of tool steps
    assert len(report["steps"]) == len(expected_tools), (
        f"{workload_id}: expected {len(expected_tools)} steps, got {len(report['steps'])}"
    )

    # correct tool order
    actual_order = [s["tool"] for s in report["steps"]]
    assert actual_order == expected_tools, f"{workload_id}: tool order mismatch: {actual_order} != {expected_tools}"

    # valid (non-empty) results
    for s in report["steps"]:
        assert isinstance(s["result"], dict) and len(s["result"]) > 0, (
            f"{workload_id} step {s['step']}: empty/invalid result {s['result']!r}"
        )
        assert s["tool_latency_ms"] > 0, f"{workload_id} step {s['step']}: non-positive tool latency"

    # valid trace events
    events = _events_for_request(report["req_id"])
    expected_event_count = 1 + len(expected_tools)  # 1 prefill + one tool_wait per step
    assert len(events) == expected_event_count, (
        f"{workload_id}: expected {expected_event_count} trace events, found {len(events)}"
    )

    phases = [e["phase"] for e in events]
    assert phases[0] == "prefill", f"{workload_id}: first event should be prefill, got {phases}"
    assert phases[1:] == ["tool_wait"] * len(expected_tools), f"{workload_id}: unexpected phase sequence {phases}"

    for field in REQUIRED_FIELDS:
        for e in events:
            assert field in e, f"{workload_id}: missing field {field!r} in event {e}"
    for e in events:
        assert e["phase"] in VALID_PHASES, f"{workload_id}: invalid phase {e['phase']!r}"
        assert e["slots_used"] == 1, f"{workload_id}: slots_used must be 1 (sequential baseline), got {e['slots_used']}"

    step_numbers = [e["step"] for e in events]
    assert step_numbers == list(range(1, expected_event_count + 1)), (
        f"{workload_id}: step numbers should be 1..{expected_event_count}, got {step_numbers}"
    )

    return report


def main() -> None:
    _assert_server_running(DEFAULT_BASE_URL)
    checks_passed = 0

    for workload_id, label in TEST_CASES:
        report = _check_workload(workload_id)
        print(f"OK  {workload_id} ({label}, {len(report['steps'])} steps): tool order, results, and trace "
              f"events all verified - total latency {report['total_latency_ms']:.3f} ms")
        checks_passed += 1

    print(f"\n{checks_passed}/{checks_passed} checks passed.")


if __name__ == "__main__":
    main()
