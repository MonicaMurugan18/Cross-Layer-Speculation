"""
Multi-step workload runner.

Executes ONE workload from bench/workloads.py through C0's sequential,
non-speculative execution model: each step in the workload's
expected_tools sequence is called, one at a time, via the existing
tools/client.py MockToolClient - blocking on each call before starting
the next, exactly like runtime/agent.py's C0 baseline agent does for
its own single tool call. This file only ADDS multi-step support
around that same model. It does not add prediction, concurrency, or
speculation of any kind - there is no decode/parsing step here either,
since the tool sequence is already known from the workload definition
rather than derived from the query.

Each step is logged as its own "tool_wait" trace event
(trace/logger.py, unmodified - only imported), all sharing ONE req_id
for the whole workload (so it can later be analyzed as a single
multi-step request), with sequentially increasing step numbers and
slots_used=1 throughout - this is the sequential baseline.

Writes to its own trace file (trace/results/workload_events.jsonl),
never trace/results/events.jsonl (the official, protected C0
baseline) - the same isolation convention C1-C4 already follow.

Does not modify runtime/, tools/, spec/, trace/logger.py, or
analysis/RESULTS.md.

Run:
    python bench/run_workload.py W01
    python bench/run_workload.py W01 --base-url http://127.0.0.1:8000
"""

import argparse
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Dict

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tools.client import MockToolClient
from trace.logger import EventLogger
from bench.workloads import get_workload

DEFAULT_BASE_URL = "http://127.0.0.1:8000"

# Isolated trace file - never the official C0 baseline.
WORKLOAD_LOG_PATH = Path(__file__).resolve().parent.parent / "trace" / "results" / "workload_events.jsonl"
_tracer = EventLogger(path=WORKLOAD_LOG_PATH)


def run_workload(workload_id: str, base_url: str = DEFAULT_BASE_URL, verbose: bool = True) -> Dict[str, Any]:
    """
    Execute one workload's expected tool sequence sequentially.

    Each step blocks on its own tool_wait call (via MockToolClient)
    before the next one starts - no concurrency, no speculation.
    Returns a report dict with the workload's req_id and one entry per
    executed step (tool name, arguments, result, and measured tool
    latency), for the CLI to print and for tests to check.
    """
    workload = get_workload(workload_id)
    client = MockToolClient(base_url)

    req_id = uuid.uuid4().hex
    total_start = time.perf_counter()
    step = 1

    if verbose:
        print(f"workload:    {workload_id}")
        print(f"query:       {workload['query']}")
        print(f"complexity:  {workload['complexity']}")
        print(f"req_id:      {req_id}")
        print(f"steps:       {len(workload['expected_tools'])}")
        print("-" * 70)

    # PREFILL: mirrors C0's convention of logging receipt of the
    # request before any tool work begins. There is no decode phase
    # here (unlike C0) - this runner already knows which tools to call
    # from the workload definition, so no query parsing happens.
    with _tracer.event(req_id, step=step, phase="prefill", slots_used=1):
        query = workload["query"].strip()
    step += 1

    steps_report = []
    total_steps = len(workload["expected_tools"])
    for i, (tool_name, tool_args) in enumerate(zip(workload["expected_tools"], workload["expected_args"]), start=1):
        if verbose:
            print(f"step {i}/{total_steps}: {tool_name}")
            print(f"  arguments: {tool_args}")

        # SEQUENTIAL, BLOCKING tool call - the entire point of the C0
        # baseline model: nothing else happens while this is waiting.
        with _tracer.event(req_id, step=step, phase="tool_wait", slots_used=1):
            response, _wall_clock_ms = client.call(tool_name, **tool_args)

        if verbose:
            print(f"  result:    {response['result']}")
            print(f"  latency:   {response['latency_ms']:.3f} ms")
            print()

        steps_report.append({
            "step": step,
            "tool": tool_name,
            "args": tool_args,
            "result": response["result"],
            "tool_latency_ms": response["latency_ms"],
        })
        step += 1

    total_latency_ms = (time.perf_counter() - total_start) * 1000.0

    if verbose:
        print("-" * 70)
        print(f"total latency: {total_latency_ms:.3f} ms")

    return {
        "workload_id": workload_id,
        "query": query,
        "complexity": workload["complexity"],
        "req_id": req_id,
        "steps": steps_report,
        "total_latency_ms": total_latency_ms,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Execute one multi-step workload sequentially (C0-style: no speculation, no concurrency)."
    )
    parser.add_argument("workload_id", help="Workload id from bench/workloads.py, e.g. W01")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    args = parser.parse_args()
    run_workload(args.workload_id, base_url=args.base_url)


if __name__ == "__main__":
    main()
