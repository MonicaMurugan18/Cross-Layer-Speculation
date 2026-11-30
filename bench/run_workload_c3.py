"""
Multi-step C3 (independent token + action speculation) workload runner.

Research configuration for this file:

    C3 = token-level speculation + action-level speculation,
         run INDEPENDENTLY, with NO joint scheduler and NO budget
         coordination between the two.

This is built starting from bench/run_workload_c2.py's architecture
(action-level speculation: predict the NEXT step's tool with
spec/action_predictor.py's ActionPredictor, and race it - via a real
ThreadPoolExecutor - against the CURRENT step's tool call). C2 itself
is NOT modified; this file reimplements the same mechanism locally so
C3 can add a second, independent layer without touching it.

The second layer is TOKEN speculation. A real speculative-decoding
draft model needs the later NVIDIA GPU environment this local project
does not have. Here, token speculation is represented by a
deterministic SIMULATION: spec/token_predictor.py's TokenPredictor
(already a template-based, non-LLM deterministic drafter - see its own
docstring) drafts the leading words of a step's own answer from its
tool_name/args, and that draft is verified once the step's real result
comes back. Every tokens_drafted/tokens_accepted value produced here
is a SIMULATED quantity - never a real LLM measurement - and this is
labeled at every point it appears (report keys are token_* /
*_simulated, and every place this matters is called out in comments).

THE TWO LAYERS DO NOT COORDINATE. There is no shared budget, no
scheduler, and no logic that trades slots between them - each step
independently runs (a) action speculation targeting the NEXT step and
(b) token simulation for THIS step's own answer, with its own fixed,
un-tuned budget (TOKEN_BUDGET, ACTION_BUDGET - constants, never
adjusted). This is exactly what distinguishes C3 from C4: C4 (not
implemented here) adds a BudgetScheduler that jointly allocates a
shared concurrency budget across both layers; C3 does not.

Resource usage is tracked separately per step:
    action_slots - 1 if a speculative tool call (genuine concurrent
                   execution via ThreadPoolExecutor) was launched this
                   step targeting the next step, else 0.
    token_slots  - 1 if the (simulated) token draft for this step
                   produced at least one token, else 0.
    total_slots  - action_slots + token_slots (0, 1, or 2 - never
                   negative, since both terms are always 0 or 1).

Writes to its own trace file (trace/results/workload_c3_events.jsonl)
- never trace/results/events.jsonl, workload_events.jsonl, or
workload_c2_events.jsonl, and never any existing benchmark CSV.

Does not modify runtime/, tools/, tools/server.py, tools/client.py,
trace/logger.py, spec/action_predictor.py, spec/token_predictor.py,
spec/budget_scheduler.py, bench/run_workload.py, or
bench/run_workload_c2.py - all imported as-is.

Run:
    python bench/run_workload_c3.py W04
    python bench/run_workload_c3.py W04 --base-url http://127.0.0.1:8000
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
from spec.token_predictor import TokenPredictor
from runtime.agent import _generate_final_answer
from bench.workloads import get_workload

DEFAULT_BASE_URL = "http://127.0.0.1:8000"

# Fixed, INDEPENDENT, un-tuned budgets - one per layer, never traded
# against each other and never adjusted based on history or outcome.
# "Budget" here just means "at most this many speculative slots of
# this type per step" - there is no joint pool to coordinate.
ACTION_BUDGET = 1
TOKEN_BUDGET = 1
ACTION_CONFIDENCE_THRESHOLD = 0.8  # same value C2/C4 use, for consistency; not imported from either

WORKLOAD_C3_LOG_PATH = Path(__file__).resolve().parent.parent / "trace" / "results" / "workload_c3_events.jsonl"
_tracer = EventLogger(path=WORKLOAD_C3_LOG_PATH)

_executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="c3-action-spec")


class ActionSpeculativeFuture(NamedTuple):
    tool_name: str
    args: Dict[str, Any]
    confidence: float
    future: Future


def _specs_match(predicted_tool: str, predicted_args: Dict[str, Any], real_tool: str, real_args: Dict[str, Any]) -> bool:
    """Same no-leak principle as C2/C4: a speculative result is only reused if tool name AND args match exactly."""
    return predicted_tool == real_tool and predicted_args == real_args


def run_workload_c3(workload_id: str, base_url: str = DEFAULT_BASE_URL, verbose: bool = True) -> Dict[str, Any]:
    workload = get_workload(workload_id)
    query = workload["query"].strip()
    expected_tools = workload["expected_tools"]
    expected_args = workload["expected_args"]
    total_steps = len(expected_tools)

    client = MockToolClient(base_url)
    action_predictor = ActionPredictor()
    token_predictor = TokenPredictor()

    req_id = uuid.uuid4().hex
    total_start = time.perf_counter()
    trace_step = 1

    if verbose:
        print(f"workload:    {workload_id}")
        print(f"query:       {query}")
        print(f"complexity:  {workload['complexity']}")
        print(f"req_id:      {req_id}")
        print(f"steps:       {total_steps}")
        print(f"budgets:     action_budget={ACTION_BUDGET}, token_budget={TOKEN_BUDGET} (independent, fixed, uncoordinated)")
        print("-" * 70)

    with _tracer.event(req_id, step=trace_step, phase="prefill", slots_used=1):
        pass
    trace_step += 1

    action_speculative: Optional[ActionSpeculativeFuture] = None
    steps_report: List[Dict[str, Any]] = []

    for i in range(total_steps):
        step_start = time.perf_counter()
        tool_name, tool_args = expected_tools[i], expected_args[i]

        # ---- DECODE: confirm the real tool for this step. -------------
        # (In this workload-driven runner the sequence is already known
        # from the workload definition, so there is nothing to actually
        # parse - this event just records the moment the real action for
        # this step becomes certain, matching the project's decode phase.)
        with _tracer.event(req_id, step=trace_step, phase="decode", slots_used=1):
            pass
        trace_step += 1

        # ==================================================================
        # LAYER 1: ACTION SPECULATION (same mechanism as bench/run_workload_c2.py)
        # ==================================================================
        predicted_tool = action_speculative.tool_name if action_speculative else None
        predicted_confidence = action_speculative.confidence if action_speculative else None
        action_speculation_started = action_speculative is not None
        action_hit: Optional[bool] = None

        if action_speculative is not None:
            action_hit = _specs_match(action_speculative.tool_name, action_speculative.args, tool_name, tool_args)
            if not action_hit:
                with _tracer.event(req_id, step=trace_step, phase="rollback", slots_used=1):
                    action_speculative.future.cancel()  # best-effort; discard, never read
                trace_step += 1

        next_action_speculative: Optional[ActionSpeculativeFuture] = None
        action_slots = 0
        if i + 1 < total_steps:
            t0 = time.perf_counter() * 1000.0
            pred = action_predictor.predict(query)
            launched = False
            if ACTION_BUDGET > 0 and pred["confidence"] >= ACTION_CONFIDENCE_THRESHOLD:
                future = _executor.submit(client.call, pred["tool_name"], **pred["args"])
                next_action_speculative = ActionSpeculativeFuture(pred["tool_name"], pred["args"], pred["confidence"], future)
                action_slots = 1
                launched = True
            t1 = time.perf_counter() * 1000.0
            _tracer.log_event(
                req_id=req_id, step=trace_step, phase="draft",
                t_start_ms=t0, t_end_ms=t1, tokens_drafted=0, tokens_accepted=0, slots_used=1,
            )
            trace_step += 1

        # ==================================================================
        # LAYER 2: TOKEN SPECULATION - SIMULATED, independent of layer 1.
        # Drafts the leading words of THIS step's own answer, using
        # TokenPredictor (deterministic template drafting - not a real
        # LLM). Always attempted (own fixed TOKEN_BUDGET, never gated on
        # what layer 1 did or on any shared resource).
        # ==================================================================
        t0 = time.perf_counter() * 1000.0
        token_pred = token_predictor.predict(tool_name, tool_args) if TOKEN_BUDGET > 0 else {"draft_tokens": [], "confidence": 0.0}
        drafted_tokens: List[str] = token_pred["draft_tokens"]
        token_slots = 1 if len(drafted_tokens) > 0 else 0
        t1 = time.perf_counter() * 1000.0
        _tracer.log_event(
            req_id=req_id, step=trace_step, phase="draft",
            t_start_ms=t0, t_end_ms=t1,
            tokens_drafted=len(drafted_tokens), tokens_accepted=0, slots_used=1,
        )
        trace_step += 1

        # ---- TOOL_WAIT: resolve this step's tool call. -----------------
        # slots_used reflects how many concurrent tool-call operations are
        # associated with resolving this step: 1 for the step itself, +1
        # if an action-speculative call for the NEXT step is concurrently
        # in flight (token simulation is CPU-only and never adds a slot
        # here - it has already finished by this point).
        slots_used_for_wait = 1 + action_slots
        t0 = time.perf_counter() * 1000.0
        if action_hit:
            response, _wall_clock_ms = action_speculative.future.result()
        else:
            response, _wall_clock_ms = client.call(tool_name, **tool_args)
        t1 = time.perf_counter() * 1000.0
        _tracer.log_event(
            req_id=req_id, step=trace_step, phase="tool_wait",
            t_start_ms=t0, t_end_ms=t1, tokens_drafted=0, tokens_accepted=0, slots_used=slots_used_for_wait,
        )
        trace_step += 1

        # ---- TOKEN VERIFY: compare the (simulated) draft against the real answer. ----
        real_answer = _generate_final_answer(tool_name, response["result"])
        real_tokens = real_answer.split()
        accepted = 0
        for drafted, actual in zip(drafted_tokens, real_tokens):
            if drafted == actual:
                accepted += 1
            else:
                break
        token_full_accept = len(drafted_tokens) > 0 and accepted == len(drafted_tokens)

        with _tracer.event(
            req_id, step=trace_step, phase="verify",
            tokens_drafted=len(drafted_tokens), tokens_accepted=accepted, slots_used=1,
        ):
            pass
        trace_step += 1

        if not token_full_accept:
            with _tracer.event(
                req_id, step=trace_step, phase="rollback",
                tokens_drafted=len(drafted_tokens), tokens_accepted=accepted, slots_used=1,
            ):
                pass
            trace_step += 1

        total_slots = action_slots + token_slots  # always 0/1 + 0/1 => never negative
        duration_ms = (time.perf_counter() - step_start) * 1000.0

        if verbose:
            action_hit_str = {"True": "HIT", "False": "MISS", "None": "n/a"}[str(action_hit)]
            print(f"step {i + 1}/{total_steps}: {tool_name}  args={tool_args}")
            print(f"  [action]  predicted={predicted_tool!r} confidence={predicted_confidence} -> {action_hit_str}"
                  if action_speculation_started else "  [action]  no prior speculation")
            print(f"  [token]   drafted(simulated)={drafted_tokens} accepted={accepted}/{len(drafted_tokens)} "
                  f"{'FULL ACCEPT' if token_full_accept else ''}")
            print(f"  slots:    action_slots={action_slots} token_slots={token_slots} total_slots={total_slots}")
            print(f"  result:   {response['result']}")
            print(f"  duration: {duration_ms:.3f} ms")
            print()

        steps_report.append({
            "req_id": req_id,
            "workload_id": workload_id,
            "step": i + 1,
            "tool": tool_name,
            "args": tool_args,
            "result": response["result"],
            "tool_latency_ms": response["latency_ms"],
            "token_budget": TOKEN_BUDGET,
            "action_budget": ACTION_BUDGET,
            "tokens_drafted": len(drafted_tokens),        # SIMULATED - not a real LLM measurement
            "tokens_accepted": accepted,                   # SIMULATED - not a real LLM measurement
            "draft_tokens_simulated": drafted_tokens,      # SIMULATED
            "token_full_accept": token_full_accept,
            "predicted_tool": predicted_tool,
            "actual_tool": tool_name,
            "confidence": predicted_confidence,
            "hit_or_miss": ("hit" if action_hit else "miss") if action_hit is not None else "n/a",
            "action_speculation_started": action_speculation_started,
            "token_slots": token_slots,
            "action_slots": action_slots,
            "total_slots": total_slots,
            "duration_ms": duration_ms,
        })

        action_speculative = next_action_speculative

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
        description="Execute one multi-step workload with C3: independent action speculation (C2) + "
                    "simulated token speculation, no joint scheduler."
    )
    parser.add_argument("workload_id", help="Workload id from bench/workloads.py, e.g. W04")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    args = parser.parse_args()
    run_workload_c3(args.workload_id, base_url=args.base_url)
    print("\nC3 = independent token + action speculation with NO joint coordination.")


if __name__ == "__main__":
    main()
