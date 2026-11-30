"""
C1-only pipeline: token speculation in isolation, no action speculation.

This exists so the benchmarking stage can measure token-level
speculation's effect on its own, separate from action-level
speculation (spec/naive_action_speculation.py) and from both combined
(spec/naive_both_speculation.py). It is C0's exact sequential
pipeline (prefill -> decode -> tool_wait, using the REAL parser and
REAL tool call, unmodified) with ONLY a token draft/verify/rollback
step added around the tool call - there is no ActionPredictor here at
all.

Per request:
    1. prefill    - receive/normalize the query (same as C0)
    2. decode     - the REAL action, via runtime.parser.parse_query
                     (identical to C0's decode step; no action guess)
    3. draft      - TokenPredictor drafts leading answer tokens using
                     the real action's tool_name/args
    4. tool_wait  - the REAL, blocking tool call (same as C0)
    5. verify     - compare drafted tokens vs. the real final answer's
                     tokens (longest matching prefix)
    5b. rollback   - only logged if not every drafted token matched

Does not modify tools/server.py, tools/client.py, runtime/agent.py,
runtime/parser.py, trace/logger.py, or spec/token_predictor.py.
"""

import argparse
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tools.client import MockToolClient
from runtime.parser import parse_query
from runtime.agent import _generate_final_answer, EXAMPLE_QUERIES
from trace.logger import EventLogger
from spec.token_predictor import TokenPredictor

DEFAULT_BASE_URL = "http://127.0.0.1:8000"

# Isolated trace file so this configuration's data never mixes with
# C0's official baseline (trace/results/events.jsonl) or the other
# speculative configurations' traces.
C1_LOG_PATH = Path(__file__).resolve().parent.parent / "trace" / "results" / "c1_events.jsonl"
_tracer = EventLogger(path=C1_LOG_PATH)


def run_c1_agent(query: str, base_url: str = DEFAULT_BASE_URL) -> Dict[str, Any]:
    total_start = time.perf_counter()
    tracer = _tracer
    token_predictor = TokenPredictor()

    req_id = uuid.uuid4().hex
    step = 1

    with tracer.event(req_id, step=step, phase="prefill", slots_used=1):
        query = query.strip()
    step += 1

    # DECODE (C0, unchanged): no action-level speculation in this config.
    with tracer.event(req_id, step=step, phase="decode", tokens_drafted=0, tokens_accepted=0, slots_used=1):
        real_action = parse_query(query)
    step += 1
    tool_name, tool_args = real_action.tool_name, real_action.tool_args

    # TOKEN DRAFT (C1): draft leading answer tokens ahead of the tool call.
    t_start_ms = time.perf_counter() * 1000.0
    token_pred = token_predictor.predict(tool_name, tool_args)
    t_end_ms = time.perf_counter() * 1000.0
    drafted_tokens: List[str] = token_pred["draft_tokens"]
    tracer.log_event(
        req_id=req_id, step=step, phase="draft",
        t_start_ms=t_start_ms, t_end_ms=t_end_ms,
        tokens_drafted=len(drafted_tokens), tokens_accepted=0, slots_used=1,
    )
    step += 1

    client = MockToolClient(base_url)
    with tracer.event(req_id, step=step, phase="tool_wait", slots_used=1):
        response, wall_clock_ms = client.call(tool_name, **tool_args)
    step += 1

    tool_result = response["result"]
    tool_latency_ms = response["latency_ms"]

    real_answer = _generate_final_answer(tool_name, tool_result)
    real_tokens = real_answer.split()

    accepted = 0
    for drafted, actual in zip(drafted_tokens, real_tokens):
        if drafted == actual:
            accepted += 1
        else:
            break
    token_full_accept = len(drafted_tokens) > 0 and accepted == len(drafted_tokens)

    with tracer.event(
        req_id, step=step, phase="verify",
        tokens_drafted=len(drafted_tokens), tokens_accepted=accepted, slots_used=1,
    ):
        pass
    step += 1

    if not token_full_accept:
        with tracer.event(
            req_id, step=step, phase="rollback",
            tokens_drafted=len(drafted_tokens), tokens_accepted=accepted, slots_used=1,
        ):
            pass
        step += 1

    total_latency_ms = (time.perf_counter() - total_start) * 1000.0

    return {
        "query": query,
        "req_id": req_id,
        "real_tool": tool_name,
        "tool_args": tool_args,
        "draft_tokens": drafted_tokens,
        "draft_confidence": token_pred["confidence"],
        "tokens_accepted": accepted,
        "token_full_accept": token_full_accept,
        "real_final_answer": real_answer,
        "tool_result": tool_result,
        "tool_latency_ms": tool_latency_ms,
        "total_latency_ms": total_latency_ms,
    }


def _print_report(report: Dict[str, Any]) -> None:
    print(f"query:              {report['query']}")
    print(f"real action:        {report['real_tool']!r} args={report['tool_args']}")
    accept_str = "FULL ACCEPT" if report["token_full_accept"] else "PARTIAL/NO ACCEPT (rolled back)"
    print(f"token draft:        {report['draft_tokens']} (confidence={report['draft_confidence']:.2f})")
    print(f"tokens accepted:    {report['tokens_accepted']}/{len(report['draft_tokens'])} -> {accept_str}")
    print(f"real final answer:  {report['real_final_answer']}")
    print(f"total latency:      {report['total_latency_ms']:.3f} ms")
    print("-" * 70)


def main() -> None:
    parser = argparse.ArgumentParser(description="C1-only agent: token speculation, no action speculation.")
    parser.add_argument("--query", default=None)
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    args = parser.parse_args()
    queries = [args.query] if args.query else EXAMPLE_QUERIES
    for query in queries:
        try:
            report = run_c1_agent(query, base_url=args.base_url)
        except Exception as exc:
            print(f"query:  {query}\nERROR:  {exc}\n" + "-" * 70)
            continue
        _print_report(report)


if __name__ == "__main__":
    main()
