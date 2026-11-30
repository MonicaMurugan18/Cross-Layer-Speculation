"""
C2-only pipeline: action speculation in isolation, no token speculation.

This exists so the benchmarking stage can measure action-level
speculation's effect on its own, separate from token-level
speculation (spec/naive_token_speculation.py) and from both combined
(spec/naive_both_speculation.py). It is C0's exact sequential
pipeline (prefill -> decode -> tool_wait, using the REAL parser and
REAL tool call, unmodified) with ONLY an action draft/verify/rollback
step added before decode - there is no TokenPredictor here at all.

Per request:
    1. prefill    - receive/normalize the query (same as C0)
    2. draft      - ActionPredictor guesses the tool BEFORE the real
                     parser runs
    3. decode     - the REAL action, via runtime.parser.parse_query
                     (identical to C0's decode step)
    4. verify     - compare predicted action vs. real action
    4b. rollback   - only logged if the action prediction was WRONG
    5. tool_wait  - the REAL, blocking tool call, using the REAL
                     (verified) action - same as C0. The predicted
                     action is never used to actually call a tool.

Does not modify tools/server.py, tools/client.py, runtime/agent.py,
runtime/parser.py, trace/logger.py, or spec/action_predictor.py.
"""

import argparse
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Dict

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tools.client import MockToolClient
from runtime.parser import parse_query
from runtime.agent import EXAMPLE_QUERIES
from trace.logger import EventLogger
from spec.action_predictor import ActionPredictor

DEFAULT_BASE_URL = "http://127.0.0.1:8000"

# Isolated trace file so this configuration's data never mixes with
# C0's official baseline (trace/results/events.jsonl) or the other
# speculative configurations' traces.
C2_LOG_PATH = Path(__file__).resolve().parent.parent / "trace" / "results" / "c2_events.jsonl"
_tracer = EventLogger(path=C2_LOG_PATH)


def run_c2_agent(query: str, base_url: str = DEFAULT_BASE_URL) -> Dict[str, Any]:
    total_start = time.perf_counter()
    tracer = _tracer
    action_predictor = ActionPredictor()

    req_id = uuid.uuid4().hex
    step = 1

    with tracer.event(req_id, step=step, phase="prefill", slots_used=1):
        query = query.strip()
    step += 1

    # ACTION DRAFT (C2): guess the tool BEFORE the real decision is made.
    with tracer.event(req_id, step=step, phase="draft", tokens_drafted=0, tokens_accepted=0, slots_used=1):
        action_pred = action_predictor.predict(query)
    step += 1

    # DECODE (C0, unchanged): the real action decision.
    with tracer.event(req_id, step=step, phase="decode", tokens_drafted=0, tokens_accepted=0, slots_used=1):
        real_action = parse_query(query)
    step += 1
    tool_name, tool_args = real_action.tool_name, real_action.tool_args

    action_hit = action_pred["tool_name"] == tool_name
    with tracer.event(req_id, step=step, phase="verify", tokens_drafted=0, tokens_accepted=0, slots_used=1):
        pass
    step += 1

    if not action_hit:
        with tracer.event(req_id, step=step, phase="rollback", slots_used=1):
            pass
        step += 1

    # TOOL CALL + WAIT (C0, unchanged): always uses the REAL action -
    # no token speculation happens in this configuration at all.
    client = MockToolClient(base_url)
    with tracer.event(req_id, step=step, phase="tool_wait", slots_used=1):
        response, wall_clock_ms = client.call(tool_name, **tool_args)
    step += 1

    total_latency_ms = (time.perf_counter() - total_start) * 1000.0

    return {
        "query": query,
        "req_id": req_id,
        "predicted_tool": action_pred["tool_name"],
        "predicted_confidence": action_pred["confidence"],
        "real_tool": tool_name,
        "tool_args": tool_args,
        "action_hit": action_hit,
        "tool_result": response["result"],
        "tool_latency_ms": response["latency_ms"],
        "total_latency_ms": total_latency_ms,
    }


def _print_report(report: Dict[str, Any]) -> None:
    print(f"query:              {report['query']}")
    hit_str = "HIT" if report["action_hit"] else "MISS (rolled back)"
    print(f"action prediction:  {report['predicted_tool']!r} (confidence={report['predicted_confidence']:.2f}) -> {hit_str}")
    print(f"real action:        {report['real_tool']!r} args={report['tool_args']}")
    print(f"tool_result:        {report['tool_result']}")
    print(f"total latency:      {report['total_latency_ms']:.3f} ms")
    print("-" * 70)


def main() -> None:
    parser = argparse.ArgumentParser(description="C2-only agent: action speculation, no token speculation.")
    parser.add_argument("--query", default=None)
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    args = parser.parse_args()
    queries = [args.query] if args.query else EXAMPLE_QUERIES
    for query in queries:
        try:
            report = run_c2_agent(query, base_url=args.base_url)
        except Exception as exc:
            print(f"query:  {query}\nERROR:  {exc}\n" + "-" * 70)
            continue
        _print_report(report)


if __name__ == "__main__":
    main()
