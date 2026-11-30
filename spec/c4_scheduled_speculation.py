"""
C4: Scheduled (budget-aware) speculation with genuine concurrency.

Builds on C1's TokenPredictor, C2's ActionPredictor, and the
BudgetScheduler policy (spec/budget_scheduler.py) to run REAL
concurrent speculative execution. Unlike C3 ("naive"), which only
ever measured what speculation WOULD have done - always fully
sequential, the predicted action never actually used to call a tool -
C4 actually races a speculative tool call for the PREDICTED action
against real verification, and REUSES its result (saving the tool
call's wait, the dominant cost in this system) whenever the
prediction turns out fully correct.

Concurrency model: a shared ThreadPoolExecutor. Per request, the
BudgetScheduler decides (from the action prediction's confidence and
the caller-supplied `budget`) whether to spend a concurrent slot on:
  - a speculative tool call for the predicted action, submitted BEFORE
    the real decision (runtime.parser.parse_query) runs, so it
    genuinely overlaps decode/verify instead of following them; and/or
  - speculative token drafting, likewise submitted concurrently,
    before decode.

CORRECTNESS INVARIANT (this is what "a miss can never leak an
incorrect result" means concretely): the final answer is always built
from a tool_result that came from calling the tool with the REAL
action's exact tool_name AND args - never merely a matching
tool_name. The speculative call's result is only ever reused when

    action_pred["tool_name"] == real_action.tool_name AND
    action_pred["args"] == real_action.tool_args

(see `_specs_match`), checked explicitly BEFORE the speculative
future's result is ever read. Note this is stricter than C2/C3's
"action_hit", which only compared tool_name - here, reusing a result
computed from the wrong ARGS would silently return the wrong DATA
(e.g. another product's price), so args must match exactly too. If
they don't, the speculative result is discarded (its Future is never
read) and a fresh, real tool call is made instead - the ordinary
speculative-execution rollback cost.

Does not modify tools/server.py, tools/client.py, runtime/agent.py,
runtime/parser.py, trace/logger.py, spec/action_predictor.py,
spec/token_predictor.py, or any C0-C3 file.
"""

import argparse
import sys
import time
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tools.client import MockToolClient
from runtime.parser import parse_query
from runtime.agent import _generate_final_answer, EXAMPLE_QUERIES
from trace.logger import EventLogger
from spec.action_predictor import ActionPredictor
from spec.token_predictor import TokenPredictor
from spec.budget_scheduler import BudgetScheduler

DEFAULT_BASE_URL = "http://127.0.0.1:8000"
DEFAULT_BUDGET = 2

# Isolated trace file, separate from C0's official baseline and from
# C1/C2/C3's own trace files.
C4_LOG_PATH = Path(__file__).resolve().parent.parent / "trace" / "results" / "c4_events.jsonl"
_tracer = EventLogger(path=C4_LOG_PATH)

# Shared thread pool for all speculative work across every request. At
# most 2 speculative operations are ever submitted per request (one
# action tool call, one token draft), so this is sized generously.
_executor = ThreadPoolExecutor(max_workers=8, thread_name_prefix="c4-spec")


def _specs_match(predicted_tool_name: str, predicted_args: Dict[str, Any], real_tool_name: str, real_args: Dict[str, Any]) -> bool:
    """Whether the predicted action is safe to treat as the real one (see module docstring)."""
    return predicted_tool_name == real_tool_name and predicted_args == real_args


def run_c4_agent(query: str, base_url: str = DEFAULT_BASE_URL, budget: int = DEFAULT_BUDGET) -> Dict[str, Any]:
    total_start = time.perf_counter()
    tracer = _tracer
    action_predictor = ActionPredictor()
    token_predictor = TokenPredictor()
    scheduler = BudgetScheduler()
    client = MockToolClient(base_url)

    req_id = uuid.uuid4().hex
    step = 1

    with tracer.event(req_id, step=step, phase="prefill", slots_used=1):
        query = query.strip()
    step += 1

    # ACTION DRAFT (C2): guess the tool before the real decision runs.
    with tracer.event(req_id, step=step, phase="draft", tokens_drafted=0, tokens_accepted=0, slots_used=1):
        action_pred = action_predictor.predict(query)
    step += 1

    decision = scheduler.schedule(action_confidence=action_pred["confidence"], budget=budget)

    # --- launch speculative work BEFORE the real decision, so it genuinely overlaps decode/verify ---
    action_future: Optional[Future] = None
    if decision.speculative_action_call:
        action_future = _executor.submit(client.call, action_pred["tool_name"], **action_pred["args"])

    token_future: Optional[Future] = None
    if decision.speculative_token_draft:
        token_future = _executor.submit(token_predictor.predict, action_pred["tool_name"], action_pred["args"])

    # DECODE (C0, unchanged): the real action, computed on the main
    # thread WHILE any speculative futures above run concurrently.
    with tracer.event(req_id, step=step, phase="decode", tokens_drafted=0, tokens_accepted=0, slots_used=1):
        real_action = parse_query(query)
    step += 1
    tool_name, tool_args = real_action.tool_name, real_action.tool_args

    action_hit = _specs_match(action_pred["tool_name"], action_pred["args"], tool_name, tool_args)
    with tracer.event(req_id, step=step, phase="verify", tokens_drafted=0, tokens_accepted=0, slots_used=1):
        pass
    step += 1

    if not action_hit:
        with tracer.event(req_id, step=step, phase="rollback", slots_used=1):
            pass
        step += 1

    speculative_action_wasted = decision.speculative_action_call and not action_hit
    if speculative_action_wasted and action_future is not None:
        action_future.cancel()  # best-effort only; a no-op once the call is already in flight

    # --- resolve the real tool result: reuse the speculative call IFF it's provably safe ---
    tool_calls_made = 1
    t_start_ms = time.perf_counter() * 1000.0
    if action_hit and action_future is not None:
        response, _wall_clock_ms = action_future.result()  # the speculative call WAS the real one - just wait for it
    else:
        if speculative_action_wasted:
            tool_calls_made = 2  # the wasted speculative call, plus this fresh, real one
        response, _wall_clock_ms = client.call(tool_name, **tool_args)
    t_end_ms = time.perf_counter() * 1000.0
    tracer.log_event(
        req_id=req_id, step=step, phase="tool_wait",
        t_start_ms=t_start_ms, t_end_ms=t_end_ms,
        tokens_drafted=0, tokens_accepted=0, slots_used=tool_calls_made,
    )
    step += 1

    tool_result = response["result"]
    tool_latency_ms = response["latency_ms"]
    real_answer = _generate_final_answer(tool_name, tool_result)
    real_tokens = real_answer.split()

    # --- resolve the token draft, if the scheduler allocated a slot to it ---
    drafted_tokens: List[str] = []
    draft_confidence = 0.0
    accepted = 0
    token_full_accept = False
    if token_future is not None:
        token_pred = token_future.result()
        drafted_tokens = token_pred["draft_tokens"]
        draft_confidence = token_pred["confidence"]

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
        "budget": budget,
        "predicted_tool": action_pred["tool_name"],
        "predicted_args": action_pred["args"],
        "predicted_confidence": action_pred["confidence"],
        "real_tool": tool_name,
        "tool_args": tool_args,
        "action_hit": action_hit,
        "speculative_action_call_issued": decision.speculative_action_call,
        "speculative_action_call_reused": bool(action_hit and action_future is not None),
        "speculative_action_call_wasted": speculative_action_wasted,
        "tool_calls_made": tool_calls_made,
        "speculative_token_draft_issued": decision.speculative_token_draft,
        "draft_tokens": drafted_tokens,
        "draft_confidence": draft_confidence,
        "tokens_accepted": accepted,
        "token_full_accept": token_full_accept,
        "real_final_answer": real_answer,
        "tool_result": tool_result,
        "tool_latency_ms": tool_latency_ms,
        "total_latency_ms": total_latency_ms,
    }


def _print_report(report: Dict[str, Any]) -> None:
    print(f"query:                {report['query']}")
    print(f"budget:               {report['budget']}")
    hit_str = "HIT (reused speculative call)" if report["speculative_action_call_reused"] else (
        "MISS (rolled back)" if not report["action_hit"] else "HIT (no speculation attempted)"
    )
    print(f"action prediction:    {report['predicted_tool']!r} (confidence={report['predicted_confidence']:.2f}) -> {hit_str}")
    print(f"real action:          {report['real_tool']!r} args={report['tool_args']}")
    print(f"tool calls made:      {report['tool_calls_made']} (1 = no waste, 2 = speculative call wasted)")
    print(f"token draft:          {report['draft_tokens']} (confidence={report['draft_confidence']:.2f})")
    print(f"tokens accepted:      {report['tokens_accepted']}/{len(report['draft_tokens'])}")
    print(f"real final answer:    {report['real_final_answer']}")
    print(f"total latency:        {report['total_latency_ms']:.3f} ms")
    print("-" * 70)


def main() -> None:
    parser = argparse.ArgumentParser(description="C4 scheduled speculation agent (real concurrency + budget policy).")
    parser.add_argument("--query", default=None)
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--budget", type=int, default=DEFAULT_BUDGET, help="Max concurrent speculative slots per request.")
    args = parser.parse_args()
    queries = [args.query] if args.query else EXAMPLE_QUERIES
    for query in queries:
        try:
            report = run_c4_agent(query, base_url=args.base_url, budget=args.budget)
        except Exception as exc:
            print(f"query:  {query}\nERROR:  {exc}\n" + "-" * 70)
            continue
        _print_report(report)


if __name__ == "__main__":
    main()
