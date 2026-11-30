"""
Integration test for bench/run_workload_c2.py.

Not a pytest suite - a plain script:

    python bench/test_run_workload_c2.py

Integration test: calls the real mock tool server, so tools/server.py
must already be running.

Runs one simple (W01), one medium (W04), and one complex (W09)
workload through the C2 speculative runner and verifies:
  - the number of executed steps matches expected_tools' length
  - tools were called in exactly the expected order
  - every step's RESULT is byte-identical to a direct, non-speculative
    call to the same tool+args - i.e. speculative execution never
    corrupts a result, whether the step was a hit, a miss, or had no
    speculation attempted at all
  - hit_or_miss values are well-formed and consistent with
    speculation_started (no speculation attempted => "n/a"; attempted
    => "hit" or "miss")
  - trace events are valid: required fields present, phase is one of
    the schema's valid phases, no token-speculation fields are faked
    (tokens_drafted == tokens_accepted == 0 on every event), and
    slots_used is always 1 or 2 - NEVER more than 2, since C2 only
    ever runs the current tool plus at most one speculative tool
    concurrently.
"""

import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bench.run_workload_c2 import run_workload_c2, DEFAULT_BASE_URL, WORKLOAD_C2_LOG_PATH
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
    lines = WORKLOAD_C2_LOG_PATH.read_text(encoding="utf-8").strip().splitlines()
    return [json.loads(line) for line in lines if json.loads(line)["req_id"] == req_id]


def _check_workload(workload_id: str) -> dict:
    workload = get_workload(workload_id)
    expected_tools = workload["expected_tools"]
    expected_args = workload["expected_args"]

    client = MockToolClient(DEFAULT_BASE_URL)
    report = run_workload_c2(workload_id, base_url=DEFAULT_BASE_URL, verbose=False)

    # correct number of steps, correct order
    assert len(report["steps"]) == len(expected_tools), (
        f"{workload_id}: expected {len(expected_tools)} steps, got {len(report['steps'])}"
    )
    actual_order = [s["tool"] for s in report["steps"]]
    assert actual_order == expected_tools, f"{workload_id}: tool order mismatch: {actual_order} != {expected_tools}"

    # every result is correct - never corrupted by speculation, hit or miss.
    # The mock server's DATA is deterministic (only latency is randomized),
    # so a fresh, direct, non-speculative call must return identical data.
    for s, tool_name, tool_args in zip(report["steps"], expected_tools, expected_args):
        ground_truth, _ = client.call(tool_name, **tool_args)
        assert s["result"] == ground_truth["result"], (
            f"{workload_id} step {s['step']}: result does not match ground truth "
            f"(hit_or_miss={s['hit_or_miss']}) - speculation corrupted this result!"
        )

    # hit_or_miss well-formed and consistent with speculation_started
    for s in report["steps"]:
        assert s["hit_or_miss"] in ("hit", "miss", "n/a"), f"{workload_id} step {s['step']}: bad hit_or_miss {s['hit_or_miss']!r}"
        if s["speculation_started"]:
            assert s["hit_or_miss"] in ("hit", "miss"), (
                f"{workload_id} step {s['step']}: speculation_started=True but hit_or_miss={s['hit_or_miss']!r}"
            )
        else:
            assert s["hit_or_miss"] == "n/a", (
                f"{workload_id} step {s['step']}: speculation_started=False but hit_or_miss={s['hit_or_miss']!r}"
            )
    # the very first step never has a prior speculation to draw on
    assert report["steps"][0]["speculation_started"] is False, f"{workload_id}: step 1 should never have prior speculation"

    # valid trace events
    events = _events_for_request(report["req_id"])
    assert len(events) >= 1 + len(expected_tools), f"{workload_id}: too few trace events ({len(events)})"

    for e in events:
        for field in REQUIRED_FIELDS:
            assert field in e, f"{workload_id}: missing field {field!r} in event {e}"
        assert e["phase"] in VALID_PHASES, f"{workload_id}: invalid phase {e['phase']!r}"
        assert e["tokens_drafted"] == 0 and e["tokens_accepted"] == 0, (
            f"{workload_id}: token-speculation fields must stay 0 (no token speculation in C2), got {e}"
        )
        assert 1 <= e["slots_used"] <= 2, f"{workload_id}: slots_used must be 1 or 2, never more, got {e['slots_used']} in {e}"

    phases = [e["phase"] for e in events]
    assert phases[0] == "prefill", f"{workload_id}: first event should be prefill, got {phases}"
    n_tool_wait = phases.count("tool_wait")
    assert n_tool_wait == len(expected_tools), f"{workload_id}: expected {len(expected_tools)} tool_wait events, found {n_tool_wait}"

    step_numbers = [e["step"] for e in events]
    assert step_numbers == sorted(step_numbers), f"{workload_id}: step numbers not increasing: {step_numbers}"
    assert len(set(step_numbers)) == len(step_numbers), f"{workload_id}: duplicate step numbers: {step_numbers}"

    return report, events


def main() -> None:
    _assert_server_running(DEFAULT_BASE_URL)
    checks_passed = 0

    for workload_id, label in TEST_CASES:
        report, events = _check_workload(workload_id)
        hits = sum(1 for s in report["steps"] if s["hit_or_miss"] == "hit")
        misses = sum(1 for s in report["steps"] if s["hit_or_miss"] == "miss")
        max_slots = max(e["slots_used"] for e in events)
        print(f"OK  {workload_id} ({label}, {len(report['steps'])} steps): results verified against ground truth, "
              f"{hits} hit(s)/{misses} miss(es), max slots_used={max_slots}, "
              f"total latency {report['total_latency_ms']:.3f} ms")
        checks_passed += 1

    print(f"\n{checks_passed}/{checks_passed} checks passed.")


if __name__ == "__main__":
    main()
