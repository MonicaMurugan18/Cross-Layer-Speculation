"""
Agent Runtime for the Cross-Layer Speculation web demo.

This is the "Agent Runtime" layer in:

    React -> FastAPI -> Agent Runtime -> C4 Scheduler -> Tools

It REUSES, unmodified, the same building blocks
bench/run_workload_c4.py already uses:

    sched.joint_budget_scheduler.JointBudgetScheduler   (the actual C4 scheduler - not duplicated)
    spec.action_predictor.ActionPredictor
    spec.token_predictor.TokenPredictor                 (SIMULATED token drafting - never real LLM decoding)
    tools.client.MockToolClient
    runtime.parser.parse_query                          (C0's real, deterministic query -> tool decision)
    runtime.agent._generate_final_answer
    bench.workloads.WORKLOADS                           (the project's 12 canonical multi-step workloads)

It deliberately does NOT import or call bench/run_workload_c4.py
itself. That module writes trace events to
trace/results/workload_c4_events.jsonl - the same file
bench/benchmark_c4_multistep.py uses for the official C4 benchmark
run. Calling it from a live web API would mix ad-hoc frontend traffic
into that benchmark trace file, which the integration brief explicitly
prohibits. Instead, this module reimplements run_workload_c4's
per-step loop - the SAME pattern this project already used at every
prior stage (C3 reimplements C2's mechanisms locally instead of
importing them; C4 reimplements C2/C3's locally) - generalized to run
over any ordered list of (tool_name, tool_args) steps, and logs to its
own, separate application trace file:

    trace/results/application_events.jsonl

Query resolution has two paths:
  1. If the incoming query text (or a bare workload id like "W04")
     exactly matches one of the project's 12 canonical multi-step
     workloads (bench/workloads.py), reuse that workload's real,
     hand-verified step sequence. This is what lets the demo exercise
     genuine multi-step action speculation (action_only / both
     decisions), not just single-tool queries.
  2. Otherwise the query is genuinely free-form: fall back to
     runtime/parser.py's parse_query(), the SAME deterministic
     rule-based decision C0 uses, which always resolves to exactly one
     real tool call. A free-form query is therefore always single-step
     - there is no fabricated "next step" to speculate on, so action
     speculation naturally does not fire for it (action_confidence is
     None, exactly as it is for the last step of any workload in
     bench/run_workload_c4.py). This is honest behavior, not a
     limitation being hidden.

TOKEN SPECULATION IS STILL SIMULATED (spec/token_predictor.py, a
deterministic template drafter) - every *_simulated field here is
exactly that: simulated, never real LLM speculative decoding.
"""

import sys
import time
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from tools.client import MockToolClient
from trace.logger import EventLogger
from spec.action_predictor import ActionPredictor
from spec.token_predictor import TokenPredictor
from runtime.parser import parse_query
from runtime.agent import _generate_final_answer
from bench.workloads import WORKLOADS
from sched.joint_budget_scheduler import JointBudgetScheduler

from backend.config import JOINT_BUDGET, MOCK_SERVER_URL

APPLICATION_LOG_PATH = Path(__file__).resolve().parent.parent.parent / "trace" / "results" / "application_events.jsonl"
_tracer = EventLogger(path=APPLICATION_LOG_PATH)
_executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="webapp-action-spec")


class ActionSpeculativeFuture(NamedTuple):
    tool_name: str
    args: Dict[str, Any]
    confidence: float
    future: Future


def _specs_match(predicted_tool: str, predicted_args: Dict[str, Any], real_tool: str, real_args: Dict[str, Any]) -> bool:
    """Same no-leak principle as C2/C3/C4: reuse only on an exact tool+args match."""
    return predicted_tool == real_tool and predicted_args == real_args


def resolve_steps(query: str) -> Tuple[List[Tuple[str, Dict[str, Any]]], Optional[str], str]:
    """
    Decide the ordered list of (tool_name, tool_args) steps for `query`.
    Returns (steps, workload_id_or_None, complexity).
    """
    q = query.strip()
    for workload in WORKLOADS:
        if workload["workload_id"].lower() == q.lower() or workload["query"].strip().lower() == q.lower():
            steps = list(zip(workload["expected_tools"], workload["expected_args"]))
            return steps, workload["workload_id"], workload["complexity"]

    action = parse_query(q)
    return [(action.tool_name, action.tool_args)], None, "simple"


def run_agent_query(query: str, joint_budget: Optional[int] = None, base_url: str = MOCK_SERVER_URL) -> Dict[str, Any]:
    """
    Run one user query end-to-end through the real C4 scheduler and
    return a plain dict shaped for the API's response schema. Every
    number returned here comes from an actual scheduler decision, an
    actual (simulated) token draft, or an actual mock tool response -
    nothing is fabricated.
    """
    if joint_budget is None:
        joint_budget = JOINT_BUDGET

    steps_plan, workload_id, complexity = resolve_steps(query)
    total_steps = len(steps_plan)

    client = MockToolClient(base_url)
    action_predictor = ActionPredictor()
    token_predictor = TokenPredictor()
    scheduler = JointBudgetScheduler(joint_budget=joint_budget)

    req_id = uuid.uuid4().hex
    total_start = time.perf_counter()
    trace_step = 1

    with _tracer.event(req_id, step=trace_step, phase="prefill", slots_used=1):
        pass
    trace_step += 1

    action_speculative: Optional[ActionSpeculativeFuture] = None
    steps_report: List[Dict[str, Any]] = []
    tool_wait_ms_total = 0.0
    final_answer: Optional[str] = None

    for i in range(total_steps):
        tool_name, tool_args = steps_plan[i]

        with _tracer.event(req_id, step=trace_step, phase="decode", slots_used=1):
            pass
        trace_step += 1

        # ---- resolve the PRIOR step's action speculation, if any ----
        action_speculation_started = action_speculative is not None
        action_hit: Optional[bool] = None
        if action_speculative is not None:
            action_hit = _specs_match(action_speculative.tool_name, action_speculative.args, tool_name, tool_args)
            if not action_hit:
                with _tracer.event(req_id, step=trace_step, phase="rollback", slots_used=1):
                    action_speculative.future.cancel()  # best-effort; discard, never read
                trace_step += 1

        # ---- compute BOTH predictions (cheap, CPU-only) ----
        next_action_pred = action_predictor.predict(query) if i + 1 < total_steps else None
        token_pred = token_predictor.predict(tool_name, tool_args)

        decision = scheduler.decide(
            action_confidence=(next_action_pred["confidence"] if next_action_pred else None),
            token_confidence=token_pred["confidence"],
        )

        # ---- DRAFT (action): only actually launched if budget was allocated ----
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
            _tracer.log_event(req_id=req_id, step=trace_step, phase="draft", t_start_ms=t0, t_end_ms=t1, slots_used=1)
            trace_step += 1

        # ---- DRAFT (token, SIMULATED): only committed to if budget was allocated ----
        drafted_tokens: List[str] = []
        token_slots = 0
        t0 = time.perf_counter() * 1000.0
        if decision.token_budget_allocated > 0:
            drafted_tokens = token_pred["draft_tokens"]
            token_slots = 1 if drafted_tokens else 0
        t1 = time.perf_counter() * 1000.0
        _tracer.log_event(
            req_id=req_id, step=trace_step, phase="draft",
            t_start_ms=t0, t_end_ms=t1, tokens_drafted=len(drafted_tokens), slots_used=1,
        )
        trace_step += 1

        assert action_slots + token_slots <= joint_budget, (
            f"C4 constraint violated: action_slots({action_slots}) + token_slots({token_slots}) > joint_budget({joint_budget})"
        )

        # ---- TOOL_WAIT: resolve this step's own tool call ----
        slots_used_for_wait = 1 + action_slots
        t0 = time.perf_counter() * 1000.0
        if action_hit:
            response, _wall_clock_ms = action_speculative.future.result()
        else:
            response, _wall_clock_ms = client.call(tool_name, **tool_args)
        t1 = time.perf_counter() * 1000.0
        _tracer.log_event(
            req_id=req_id, step=trace_step, phase="tool_wait",
            t_start_ms=t0, t_end_ms=t1, slots_used=slots_used_for_wait,
        )
        trace_step += 1
        tool_wait_ms_total += response["latency_ms"]

        # ---- VERIFY (token) - only if a token budget was actually allocated ----
        step_answer = _generate_final_answer(tool_name, response["result"])
        accepted = 0
        if decision.token_budget_allocated > 0:
            real_tokens = step_answer.split()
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

        final_answer = step_answer  # the last step's answer is what the user sees

        status = ("hit" if action_hit else "miss") if action_speculation_started else "executed"
        steps_report.append({
            "step": i + 1,
            "tool": tool_name,
            "status": status,
            "scheduler_decision": decision.scheduler_decision,
            "token_budget_allocated": decision.token_budget_allocated,
            "action_budget_allocated": decision.action_budget_allocated,
            "joint_budget": decision.joint_budget,
            "tokens_drafted_simulated": len(drafted_tokens),
            "tokens_accepted_simulated": accepted,
            "action_attempted": action_speculation_started,
            "action_hit": action_hit,
            "total_slots": action_slots + token_slots,
        })

        action_speculative = next_action_speculative

    total_latency_ms = (time.perf_counter() - total_start) * 1000.0

    action_attempts = sum(1 for s in steps_report if s["action_attempted"])
    action_hits = sum(1 for s in steps_report if s["action_hit"] is True)
    action_misses = sum(1 for s in steps_report if s["action_hit"] is False)
    tokens_drafted_total = sum(s["tokens_drafted_simulated"] for s in steps_report)
    tokens_accepted_total = sum(s["tokens_accepted_simulated"] for s in steps_report)

    # Representative allocation for the top-level `scheduler` field: the
    # step with the highest total_slots (same peak-step technique used
    # in bench/benchmark_c4_multistep.py and the budget ablation script
    # to collapse a multi-step run's per-step decisions into one summary).
    peak_idx = max(range(len(steps_report)), key=lambda idx: steps_report[idx]["total_slots"])
    peak_step = steps_report[peak_idx]

    return {
        "query": query,
        "workload_id": workload_id,
        "complexity": complexity,
        "req_id": req_id,
        "answer": final_answer,
        "scheduler": {
            "decision": peak_step["scheduler_decision"],
            "token_budget": peak_step["token_budget_allocated"],
            "action_budget": peak_step["action_budget_allocated"],
            "joint_budget": peak_step["joint_budget"],
        },
        "execution": {
            "latency_ms": round(total_latency_ms, 3),
            "tool_wait_ms": round(tool_wait_ms_total, 3),
        },
        "speculation": {
            "action_attempts": action_attempts,
            "action_hits": action_hits,
            "action_misses": action_misses,
            "token_drafted_simulated": tokens_drafted_total,
            "token_accepted_simulated": tokens_accepted_total,
        },
        "tools": [{"step": s["step"], "name": s["tool"], "status": s["status"]} for s in steps_report],
    }
