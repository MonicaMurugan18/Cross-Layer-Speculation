"""
Multi-step C4 (joint token/action budget scheduling) workload runner.

Builds on the SAME mechanisms C2 (action speculation, real concurrent
tool execution) and C3 (independent token simulation) already use, but
adds the ONE thing C3 explicitly does not have: a shared, coordinated
budget. sched/joint_budget_scheduler.py's JointBudgetScheduler decides,
ONCE PER STEP, how many of the joint budget's slots go to action
speculation and how many go to (simulated) token speculation - and
each mechanism's actual execution is gated by that decision, not by
its own independent judgment. The central constraint

    token_budget_allocated + action_budget_allocated <= joint_budget

holds by construction (see the scheduler itself), and this runner
additionally never lets ACTUAL usage (token_slots + action_slots)
exceed the joint budget either.

C2 and C3 (bench/run_workload_c2.py, bench/run_workload_c3.py) are NOT
modified or imported as libraries - this file reimplements the same
two mechanisms locally (same pattern C3 already used relative to C2),
so C4 can add the scheduler without touching either.

TOKEN SPECULATION IS STILL A SIMULATION. spec/token_predictor.py is a
deterministic, template-based drafter - not a real language model, and
not real speculative decoding (that needs the later GPU environment
this project does not have). Every simulated field is named
*_simulated, both in this file's report dicts and in
bench/benchmark_c4_multistep.py's output columns.

Per step i (0-indexed):
  1. DECODE - confirm the real tool for this step.
  2. Resolve the PRIOR step's action speculation (if any): hit -> reuse
     it; miss -> ROLLBACK (discard, never read) and call the real tool
     fresh.
  3. Compute BOTH predictions (ActionPredictor for step i+1, if any;
     TokenPredictor for step i's own answer) - cheap, CPU-only, always
     computed so the scheduler has both confidence scores to decide
     from.
  4. Ask JointBudgetScheduler.decide(action_confidence, token_confidence)
     for THIS step's allocation.
  5. DRAFT (action): only actually submit a speculative tool call (real
     ThreadPoolExecutor concurrency) for step i+1 if
     action_budget_allocated > 0.
  6. DRAFT (token): only actually commit to the drafted tokens (and
     later verify them) if token_budget_allocated > 0 - otherwise this
     step's token contribution is 0, even if TokenPredictor could have
     drafted something, because the scheduler did not allocate budget
     for it.
  7. TOOL_WAIT - resolve step i's own tool call.
  8. VERIFY (token) - only if token budget was allocated this step.
     ROLLBACK (token) - only if the draft was not fully accepted.

Writes to its own trace file (trace/results/workload_c4_events.jsonl)
- never trace/results/events.jsonl, workload_events.jsonl,
workload_c2_events.jsonl, workload_c3_events.jsonl, or any existing
benchmark CSV.

Does not modify runtime/, tools/, tools/server.py, tools/client.py,
trace/logger.py, spec/action_predictor.py, spec/token_predictor.py,
sched/joint_budget_scheduler.py, bench/run_workload_c2.py, or
bench/run_workload_c3.py - all imported as-is.

Run:
    python bench/run_workload_c4.py W04
    python bench/run_workload_c4.py W04 --base-url http://127.0.0.1:8000 --joint-budget 2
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
from sched.joint_budget_scheduler import JointBudgetScheduler, DEFAULT_JOINT_BUDGET

DEFAULT_BASE_URL = "http://127.0.0.1:8000"

WORKLOAD_C4_LOG_PATH = Path(__file__).resolve().parent.parent / "trace" / "results" / "workload_c4_events.jsonl"
_tracer = EventLogger(path=WORKLOAD_C4_LOG_PATH)

_executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="c4-action-spec")


class ActionSpeculativeFuture(NamedTuple):
    tool_name: str
    args: Dict[str, Any]
    confidence: float
    future: Future


def _specs_match(predicted_tool: str, predicted_args: Dict[str, Any], real_tool: str, real_args: Dict[str, Any]) -> bool:
    """Same no-leak principle as C2/C3: a speculative result is only reused if tool name AND args match exactly."""
    return predicted_tool == real_tool and predicted_args == real_args


def run_workload_c4(
    workload_id: str,
    base_url: str = DEFAULT_BASE_URL,
    joint_budget: int = DEFAULT_JOINT_BUDGET,
    verbose: bool = True,
) -> Dict[str, Any]:
    workload = get_workload(workload_id)
    query = workload["query"].strip()
    expected_tools = workload["expected_tools"]
    expected_args = workload["expected_args"]
    total_steps = len(expected_tools)

    client = MockToolClient(base_url)
    action_predictor = ActionPredictor()
    token_predictor = TokenPredictor()
    scheduler = JointBudgetScheduler(joint_budget=joint_budget)

    req_id = uuid.uuid4().hex
    total_start = time.perf_counter()
    trace_step = 1

    if verbose:
        print(f"workload:     {workload_id}")
        print(f"query:        {query}")
        print(f"complexity:   {workload['complexity']}")
        print(f"req_id:       {req_id}")
        print(f"steps:        {total_steps}")
        print(f"joint_budget: {joint_budget} (shared, coordinated - NOT independent per mechanism)")
        print("-" * 70)

    with _tracer.event(req_id, step=trace_step, phase="prefill", slots_used=1):
        pass
    trace_step += 1

    action_speculative: Optional[ActionSpeculativeFuture] = None
    steps_report: List[Dict[str, Any]] = []

    for i in range(total_steps):
        step_start = time.perf_counter()
        tool_name, tool_args = expected_tools[i], expected_args[i]

        with _tracer.event(req_id, step=trace_step, phase="decode", slots_used=1):
            pass
        trace_step += 1

        # ---- resolve the PRIOR step's action speculation, if any ----
        predicted_tool = action_speculative.tool_name if action_speculative else None
        predicted_action_confidence = action_speculative.confidence if action_speculative else None
        action_speculation_started = action_speculative is not None
        action_hit: Optional[bool] = None

        if action_speculative is not None:
            action_hit = _specs_match(action_speculative.tool_name, action_speculative.args, tool_name, tool_args)
            if not action_hit:
                with _tracer.event(req_id, step=trace_step, phase="rollback", slots_used=1):
                    action_speculative.future.cancel()  # best-effort; discard, never read
                trace_step += 1

        # ---- compute BOTH predictions (cheap, CPU-only) so the scheduler has both confidences ----
        next_action_pred = action_predictor.predict(query) if i + 1 < total_steps else None
        token_pred = token_predictor.predict(tool_name, tool_args)

        decision = scheduler.decide(
            action_confidence=(next_action_pred["confidence"] if next_action_pred else None),
            token_confidence=token_pred["confidence"],
        )

        # ==================================================================
        # DRAFT (action) - only actually launched (real concurrency) if the
        # scheduler allocated it a budget this step.
        # ==================================================================
        next_action_speculative: Optional[ActionSpeculativeFuture] = None
        action_slots = 0
        if next_action_pred is not None:
            t0 = time.perf_counter() * 1000.0
            if decision.action_budget_allocated > 0:
                future = _executor.submit(client.call, next_action_pred["tool_name"], **next_action_pred["args"])
                next_action_speculative = ActionSpeculativeFuture(
                    next_action_pred["tool_name"], next_action_pred["args"], next_action_pred["confidence"], future
                )
                action_slots = 1
            t1 = time.perf_counter() * 1000.0
            _tracer.log_event(
                req_id=req_id, step=trace_step, phase="draft",
                t_start_ms=t0, t_end_ms=t1, tokens_drafted=0, tokens_accepted=0, slots_used=1,
            )
            trace_step += 1

        # ==================================================================
        # DRAFT (token, SIMULATED) - only committed to if the scheduler
        # allocated it a budget this step; otherwise this step contributes
        # 0 drafted tokens even if TokenPredictor found something draftable.
        # ==================================================================
        drafted_tokens: List[str] = []
        token_slots = 0
        t0 = time.perf_counter() * 1000.0
        if decision.token_budget_allocated > 0:
            drafted_tokens = token_pred["draft_tokens"]
            token_slots = 1 if len(drafted_tokens) > 0 else 0
        t1 = time.perf_counter() * 1000.0
        _tracer.log_event(
            req_id=req_id, step=trace_step, phase="draft",
            t_start_ms=t0, t_end_ms=t1, tokens_drafted=len(drafted_tokens), tokens_accepted=0, slots_used=1,
        )
        trace_step += 1

        # ---- the central C4 constraint: never exceed the joint budget in ACTUAL usage either ----
        assert action_slots + token_slots <= joint_budget, (
            f"C4 constraint violated: action_slots({action_slots}) + token_slots({token_slots}) > joint_budget({joint_budget})"
        )

        # ==================================================================
        # TOOL_WAIT - resolve this step's own tool call.
        # ==================================================================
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

        # ==================================================================
        # VERIFY (token) - only if a token budget was actually allocated.
        # ==================================================================
        accepted = 0
        token_full_accept = False
        if decision.token_budget_allocated > 0:
            real_answer = _generate_final_answer(tool_name, response["result"])
            real_tokens = real_answer.split()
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

        total_slots = action_slots + token_slots
        duration_ms = (time.perf_counter() - step_start) * 1000.0

        if verbose:
            action_hit_str = {"True": "HIT", "False": "MISS", "None": "n/a"}[str(action_hit)]
            print(f"step {i + 1}/{total_steps}: {tool_name}  args={tool_args}")
            print(f"  scheduler: decision={decision.scheduler_decision!r} "
                  f"token_budget_allocated={decision.token_budget_allocated} "
                  f"action_budget_allocated={decision.action_budget_allocated} "
                  f"(joint_budget={decision.joint_budget})")
            print(f"  [action]  predicted={predicted_tool!r} confidence={predicted_action_confidence} -> {action_hit_str}"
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
            "scheduler_decision": decision.scheduler_decision,
            "token_budget_allocated": decision.token_budget_allocated,
            "action_budget_allocated": decision.action_budget_allocated,
            "joint_budget": decision.joint_budget,
            "tokens_drafted_simulated": len(drafted_tokens),
            "tokens_accepted_simulated": accepted,
            "draft_tokens_simulated": drafted_tokens,
            "token_full_accept": token_full_accept,
            "predicted_tool": predicted_tool,
            "actual_tool": tool_name,
            "confidence": predicted_action_confidence,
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
        "joint_budget": joint_budget,
        "steps": steps_report,
        "total_latency_ms": total_latency_ms,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Execute one multi-step workload with C4: joint token/action budget scheduling."
    )
    parser.add_argument("workload_id", help="Workload id from bench/workloads.py, e.g. W04")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--joint-budget", type=int, default=DEFAULT_JOINT_BUDGET)
    args = parser.parse_args()
    run_workload_c4(args.workload_id, base_url=args.base_url, joint_budget=args.joint_budget)
    print("\nC4 = coordinated joint token/action budget scheduling "
          "(token_budget_allocated + action_budget_allocated <= joint_budget, always).")


if __name__ == "__main__":
    main()
