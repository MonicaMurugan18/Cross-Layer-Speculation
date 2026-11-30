"""
Multi-step C2 (action-level speculation) workload runner.

Extends bench/run_workload.py's sequential, C0-style multi-step
execution with ONE addition: while waiting for the CURRENT step's
tool call, speculatively start the NEXT step's tool call in the
background, using the existing spec/action_predictor.py to guess what
that next call will be.

IMPORTANT design note on how "predict the next action" works here:
spec/action_predictor.py's ActionPredictor.predict() takes a single
raw query string and has no notion of "steps" or "what already
happened" - it is the same single-shot predictor built for one-shot
C0-C4 queries. This runner does not modify it or teach it about
multi-step context; it simply asks it, at every step transition,
"given this workload's whole query, what tool comes next?" using the
workload's own natural-language query text. Because the predictor is
deterministic and the query text does not change between steps, it
returns the SAME guess at every transition of a given workload. This
is an honest, unmodified reuse of the existing single-shot predictor
applied naively to a multi-step setting - not a new, context-aware
predictor - and its hit rate on later steps is expected to degrade
for exactly that reason. That is a real, interesting property of this
runner, not a bug to work around.

Per step transition (from step i to step i+1), before/while resolving
step i's own tool call:
  1. DRAFT: run ActionPredictor.predict(workload_query). If its
     confidence is >= ACTION_CONFIDENCE_THRESHOLD, submit its
     predicted tool call to a background thread (ThreadPoolExecutor) -
     this genuinely overlaps with step i's own tool_wait, since it is
     submitted before that wait begins.
  2. TOOL_WAIT: resolve step i's own tool call - reusing the PRIOR
     iteration's speculative result if it exactly matches (tool name
     AND arguments - see _specs_match, same no-leak principle used by
     C4) step i's real tool+args, otherwise calling it fresh.
  3. If the prior iteration's speculation did NOT match: ROLLBACK -
     the stale speculative work is discarded (never read - its result
     is simply never called on the unmatched future) before the fresh
     call is made.

No token-level speculation of any kind: every "draft"/"verify"-style
event this file logs sets tokens_drafted=0, tokens_accepted=0. This
file does not implement C3, C4, or a scheduler - just C2's action
speculation, applied to a multi-step sequence with genuine
concurrency.

Writes to its own trace file (trace/results/workload_c2_events.jsonl)
- never trace/results/events.jsonl (the official C0 baseline), never
bench's own trace/results/workload_events.jsonl (the C0 multi-step
runner's file), and never any existing benchmark CSV.

Does not modify runtime/, tools/, tools/server.py, tools/client.py,
trace/logger.py, or spec/action_predictor.py - all imported as-is.

Run:
    python bench/run_workload_c2.py W01
    python bench/run_workload_c2.py W01 --base-url http://127.0.0.1:8000
"""

import argparse
import sys
import time
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tools.client import MockToolClient
from trace.logger import EventLogger
from spec.action_predictor import ActionPredictor
from bench.workloads import get_workload

DEFAULT_BASE_URL = "http://127.0.0.1:8000"
ACTION_CONFIDENCE_THRESHOLD = 0.8  # same value used by C4's BudgetScheduler, for consistency; not imported from it

# Isolated trace file - separate from C0's official baseline, from
# bench/run_workload.py's own trace file, and from every prior
# benchmark round's trace/CSV files.
WORKLOAD_C2_LOG_PATH = Path(__file__).resolve().parent.parent / "trace" / "results" / "workload_c2_events.jsonl"
_tracer = EventLogger(path=WORKLOAD_C2_LOG_PATH)

# Shared thread pool for all speculative work across every workload run.
_executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="c2-spec")


class SpeculativeFuture(NamedTuple):
    tool_name: str
    args: Dict[str, Any]
    confidence: float
    future: Future


def _specs_match(predicted_tool: str, predicted_args: Dict[str, Any], real_tool: str, real_args: Dict[str, Any]) -> bool:
    """
    Whether a speculative result is safe to reuse for the real next
    step. Comparing ONLY the tool name is not enough - args must match
    exactly too, or reusing the result could silently return the
    wrong data (same no-leak principle C4 uses for its own action
    speculation).
    """
    return predicted_tool == real_tool and predicted_args == real_args


def run_workload_c2(workload_id: str, base_url: str = DEFAULT_BASE_URL, verbose: bool = True) -> Dict[str, Any]:
    workload = get_workload(workload_id)
    query = workload["query"].strip()
    expected_tools = workload["expected_tools"]
    expected_args = workload["expected_args"]
    total_steps = len(expected_tools)

    client = MockToolClient(base_url)
    predictor = ActionPredictor()

    req_id = uuid.uuid4().hex
    total_start = time.perf_counter()
    trace_step = 1

    if verbose:
        print(f"workload:    {workload_id}")
        print(f"query:       {query}")
        print(f"complexity:  {workload['complexity']}")
        print(f"req_id:      {req_id}")
        print(f"steps:       {total_steps}")
        print("-" * 70)

    with _tracer.event(req_id, step=trace_step, phase="prefill", slots_used=1):
        pass
    trace_step += 1

    speculative: Optional[SpeculativeFuture] = None
    steps_report: List[Dict[str, Any]] = []

    for i in range(total_steps):
        tool_name, tool_args = expected_tools[i], expected_args[i]

        # --- resolve whether the PRIOR iteration's speculation (if any) matches this step ---
        predicted_tool = speculative.tool_name if speculative else None
        predicted_confidence = speculative.confidence if speculative else None
        speculation_started = speculative is not None
        hit: Optional[bool] = None

        if speculative is not None:
            hit = _specs_match(speculative.tool_name, speculative.args, tool_name, tool_args)
            if not hit:
                # ROLLBACK: the prior speculation was for the wrong tool/args -
                # discard it (its result is simply never read) before the real call.
                with _tracer.event(req_id, step=trace_step, phase="rollback", slots_used=1):
                    speculative.future.cancel()  # best-effort; a no-op once already running
                trace_step += 1

        # --- DRAFT: predict + (maybe) launch speculation for the NEXT step, before waiting on this one ---
        next_speculative: Optional[SpeculativeFuture] = None
        launched_next = False
        if i + 1 < total_steps:
            t_start_ms = time.perf_counter() * 1000.0
            pred = predictor.predict(query)
            if pred["confidence"] >= ACTION_CONFIDENCE_THRESHOLD:
                future = _executor.submit(client.call, pred["tool_name"], **pred["args"])
                next_speculative = SpeculativeFuture(pred["tool_name"], pred["args"], pred["confidence"], future)
                launched_next = True
            t_end_ms = time.perf_counter() * 1000.0
            _tracer.log_event(
                req_id=req_id, step=trace_step, phase="draft",
                t_start_ms=t_start_ms, t_end_ms=t_end_ms,
                tokens_drafted=0, tokens_accepted=0, slots_used=1,
            )
            trace_step += 1

        # --- TOOL_WAIT: resolve this step's tool call (reuse on hit, fresh call otherwise) ---
        slots_used_for_wait = 2 if launched_next else 1
        t_start_ms = time.perf_counter() * 1000.0
        if hit:
            response, _wall_clock_ms = speculative.future.result()
        else:
            response, _wall_clock_ms = client.call(tool_name, **tool_args)
        t_end_ms = time.perf_counter() * 1000.0
        _tracer.log_event(
            req_id=req_id, step=trace_step, phase="tool_wait",
            t_start_ms=t_start_ms, t_end_ms=t_end_ms,
            tokens_drafted=0, tokens_accepted=0, slots_used=slots_used_for_wait,
        )
        trace_step += 1

        if verbose:
            hit_str = "HIT (reused speculative result)" if hit else ("MISS (rolled back)" if hit is False else "n/a (no prior speculation)")
            print(f"step {i + 1}/{total_steps}: {tool_name}")
            print(f"  arguments:          {tool_args}")
            print(f"  predicted (for this step, from previous iteration): {predicted_tool!r} "
                  f"(confidence={predicted_confidence})" if speculation_started else "  predicted: none")
            print(f"  hit/miss:           {hit_str}")
            print(f"  result:             {response['result']}")
            print(f"  tool latency:       {response['latency_ms']:.3f} ms")
            print()

        steps_report.append({
            "step": i + 1,
            "tool": tool_name,
            "args": tool_args,
            "predicted_tool": predicted_tool,
            "actual_tool": tool_name,
            "confidence": predicted_confidence,
            "hit_or_miss": ("hit" if hit else "miss") if hit is not None else "n/a",
            "speculation_started": speculation_started,
            "result": response["result"],
            "tool_latency_ms": response["latency_ms"],
        })

        speculative = next_speculative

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
        description="Execute one multi-step workload with C2 action-level speculation (real concurrency)."
    )
    parser.add_argument("workload_id", help="Workload id from bench/workloads.py, e.g. W01")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    args = parser.parse_args()
    run_workload_c2(args.workload_id, base_url=args.base_url)


if __name__ == "__main__":
    main()
