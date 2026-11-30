"""
C3: Naive Both Speculation.

Combines C2's ActionPredictor and C1's TokenPredictor around the
UNMODIFIED C0 pipeline pieces (runtime/parser.py's parse_query,
tools/client.py's MockToolClient, and runtime/agent.py's
_generate_final_answer) to measure how often each predictor's guess
would have been right - without yet doing anything clever about it.

"Naive" specifically means:
  - Still fully sequential/blocking, exactly like C0: the agent
    always waits for the REAL tool call before answering.
  - The predicted action is NEVER used to actually call a tool - only
    the verified, real action is. Speculation here is pure
    measurement/instrumentation, not yet an optimization.
  - No concurrency, no scheduler, no execution race between the
    speculative and real paths. That is future work (a scheduler
    stage), explicitly out of scope here.

Per request, the pipeline is:
    1. prefill        - receive/normalize the query (same as C0)
    2. draft           - ActionPredictor guesses the tool BEFORE the
                          real parser runs
    3. decode          - the REAL action, via runtime.parser.parse_query
                          (identical to C0's decode step)
    4. verify          - compare predicted action vs. real action
    4b. rollback        - only logged if the action prediction was WRONG
    5. draft           - TokenPredictor drafts leading answer tokens,
                          using the REAL action's tool_name/args (never
                          the possibly-wrong predicted one)
    6. tool_wait        - the REAL, blocking tool call (same as C0)
    7. verify          - compare drafted tokens vs. the real final
                          answer's tokens (longest matching prefix)
    7b. rollback        - only logged if not every drafted token matched

This file does not modify tools/server.py, tools/client.py,
runtime/agent.py, runtime/parser.py, trace/logger.py,
spec/action_predictor.py, or spec/token_predictor.py - it only
imports and composes them.
"""

import argparse
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tools.client import MockToolClient          # existing client, unmodified
from runtime.parser import parse_query            # C0's real/ground-truth action decision
from runtime.agent import _generate_final_answer, EXAMPLE_QUERIES  # C0's real answer template (pure fn) + example queries
from trace.logger import EventLogger               # Stage 1 JSONL trace instrumentation (class, not the C0 singleton)
from spec.action_predictor import ActionPredictor  # C2
from spec.token_predictor import TokenPredictor    # C1

DEFAULT_BASE_URL = "http://127.0.0.1:8000"

# C3 gets its OWN trace file, separate from trace/results/events.jsonl.
# That file is the official C0 baseline (see analysis/analyze_c0.py) -
# mixing C3's draft/verify/rollback events into it would corrupt that
# baseline for future comparisons. Same EventLogger class, just a
# different `path`; trace/logger.py itself is unmodified.
C3_LOG_PATH = Path(__file__).resolve().parent.parent / "trace" / "results" / "c3_events.jsonl"
_tracer = EventLogger(path=C3_LOG_PATH)


def run_c3_agent(query: str, base_url: str = DEFAULT_BASE_URL) -> Dict[str, Any]:
    """
    Run one request through the naive-both-speculation pipeline and
    return a report dict describing what was predicted, what actually
    happened, and how the two compared.
    """
    total_start = time.perf_counter()
    tracer = _tracer
    action_predictor = ActionPredictor()
    token_predictor = TokenPredictor()

    req_id = uuid.uuid4().hex
    step = 1

    # -----------------------------------------------------------------
    # PREFILL - identical in spirit to C0: just receive/normalize the query.
    # -----------------------------------------------------------------
    with tracer.event(req_id, step=step, phase="prefill", slots_used=1):
        query = query.strip()
    step += 1

    # -----------------------------------------------------------------
    # ACTION DRAFT (C2): guess the tool BEFORE the real decision is made.
    # Not a token-generation step, so tokens_drafted/accepted stay 0 -
    # what's being drafted here is an action, not tokens.
    # -----------------------------------------------------------------
    with tracer.event(req_id, step=step, phase="draft", tokens_drafted=0, tokens_accepted=0, slots_used=1):
        action_pred = action_predictor.predict(query)
    step += 1

    # -----------------------------------------------------------------
    # DECODE (C0, unchanged): the real action decision. This is the
    # ground truth the speculative guess above gets checked against.
    # -----------------------------------------------------------------
    with tracer.event(req_id, step=step, phase="decode", tokens_drafted=0, tokens_accepted=0, slots_used=1):
        real_action = parse_query(query)
    step += 1
    tool_name, tool_args = real_action.tool_name, real_action.tool_args

    # -----------------------------------------------------------------
    # ACTION VERIFY: did the draft predict the same tool the real
    # decision picked? (Argument values aren't compared - a different
    # tool_name is what would actually derail speculative work.)
    # -----------------------------------------------------------------
    action_hit = action_pred["tool_name"] == tool_name
    with tracer.event(req_id, step=step, phase="verify", tokens_drafted=0, tokens_accepted=0, slots_used=1):
        pass  # the comparison above IS the verification work; timed for consistency with other phases
    step += 1

    if not action_hit:
        # ACTION ROLLBACK: the speculative action was wrong, so any
        # work that would have been started from it must be discarded.
        # Naive C3 didn't actually start such work (no concurrency
        # yet), so this event exists purely to record that a rollback
        # WOULD have been required.
        with tracer.event(req_id, step=step, phase="rollback", slots_used=1):
            pass
        step += 1

    client = MockToolClient(base_url)

    # -----------------------------------------------------------------
    # TOKEN DRAFT (C1): draft leading answer tokens using the REAL
    # action's tool_name/args - never the possibly-wrong predicted
    # one, since naive C3 never acts on an unverified prediction.
    #
    # tokens_drafted is only known once predict() returns, so this
    # phase is timed manually (via log_event) rather than with the
    # `event()` context manager, which needs tokens_drafted up front.
    # -----------------------------------------------------------------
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

    # -----------------------------------------------------------------
    # TOOL CALL + SYNCHRONOUS WAIT (C0, unchanged): still fully
    # blocking - this is what "naive" means here. No speculative
    # execution races the real call.
    # -----------------------------------------------------------------
    with tracer.event(req_id, step=step, phase="tool_wait", slots_used=1):
        response, wall_clock_ms = client.call(tool_name, **tool_args)
    step += 1

    tool_result = response["result"]
    tool_latency_ms = response["latency_ms"]

    # Real final answer, using C0's own (unmodified) template function -
    # this is the ground truth the token draft gets checked against.
    real_answer = _generate_final_answer(tool_name, tool_result)
    real_tokens = real_answer.split()

    # -----------------------------------------------------------------
    # TOKEN VERIFY: accept the longest matching PREFIX of drafted vs.
    # real tokens - the standard speculative-decoding acceptance rule
    # (stop at the first mismatch; a token can't be "accepted" if an
    # earlier one in the same draft was already wrong).
    # -----------------------------------------------------------------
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
        pass  # the prefix comparison above IS the verification work
    step += 1

    if not token_full_accept:
        # TOKEN ROLLBACK: at least one drafted token didn't match (or
        # nothing was drafted at all) - the un-accepted suffix must be
        # discarded/regenerated for real, same as real speculative
        # decoding falls back to normal generation past the first miss.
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
        "predicted_tool": action_pred["tool_name"],
        "predicted_confidence": action_pred["confidence"],
        "real_tool": tool_name,
        "tool_args": tool_args,
        "action_hit": action_hit,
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
    print(f"req_id:             {report['req_id']}")
    hit_str = "HIT" if report["action_hit"] else "MISS (rolled back)"
    print(f"action prediction:  {report['predicted_tool']!r} (confidence={report['predicted_confidence']:.2f}) -> {hit_str}")
    print(f"real action:        {report['real_tool']!r} args={report['tool_args']}")
    accept_str = "FULL ACCEPT" if report["token_full_accept"] else "PARTIAL/NO ACCEPT (rolled back)"
    print(f"token draft:        {report['draft_tokens']} (confidence={report['draft_confidence']:.2f})")
    print(f"tokens accepted:    {report['tokens_accepted']}/{len(report['draft_tokens'])} -> {accept_str}")
    print(f"real final answer:  {report['real_final_answer']}")
    print(f"tool latency:       {report['tool_latency_ms']:.3f} ms")
    print(f"total latency:      {report['total_latency_ms']:.3f} ms")
    print("-" * 70)


def main() -> None:
    parser = argparse.ArgumentParser(description="C3 naive-both-speculation agent (measurement only, no scheduler).")
    parser.add_argument("--query", default=None, help="A single user query to run.")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL, help=f"Mock tool server URL (default: {DEFAULT_BASE_URL})")
    args = parser.parse_args()

    queries = [args.query] if args.query else EXAMPLE_QUERIES

    for query in queries:
        try:
            report = run_c3_agent(query, base_url=args.base_url)
        except Exception as exc:
            print(f"query:  {query}")
            print(f"ERROR:  {exc}")
            print("-" * 70)
            continue
        _print_report(report)


if __name__ == "__main__":
    main()
