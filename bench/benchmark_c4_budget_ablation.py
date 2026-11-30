"""
C4 joint-budget ablation benchmark.

Runs the SAME 12 workloads x 10 repetitions (120 executions) through
the EXISTING, UNMODIFIED bench/run_workload_c4.py runner, varying ONLY
the `joint_budget` parameter that runner already accepts
(run_workload_c4(..., joint_budget=...)) - no new speculation logic,
no new runner. The scheduler policy (sched/joint_budget_scheduler.py)
and workload definitions (bench/workloads.py) are untouched; only the
budget number changes between invocations.

This script's per-execution aggregation mirrors
bench/benchmark_c4_multistep.py's own (reimplemented here, not
imported or modified, so both scripts and their outputs stay fully
independent - bench/results/c4_multistep.csv, the existing C4
benchmark, is never read or written by this script).

Produces ONE of three new, isolated CSVs per invocation, selected by
--joint-budget:
    --joint-budget 1 -> bench/results/c4_budget1_multistep.csv
    --joint-budget 2 -> bench/results/c4_budget2_multistep.csv
    --joint-budget 3 -> bench/results/c4_budget3_multistep.csv

Run this script three times, once per budget, to produce the full
ablation dataset:
    python bench/benchmark_c4_budget_ablation.py --joint-budget 1
    python bench/benchmark_c4_budget_ablation.py --joint-budget 2
    python bench/benchmark_c4_budget_ablation.py --joint-budget 3

Does not modify runtime/, tools/, spec/, trace/logger.py,
sched/joint_budget_scheduler.py, bench/workloads.py,
bench/run_workload_c4.py, bench/benchmark_c4_multistep.py, its output
CSV, any other existing benchmark CSV, or analysis/RESULTS.md.

TOKEN SPECULATION IS STILL A SIMULATION (spec/token_predictor.py, a
deterministic template drafter) - every tokens_*_simulated field here
is exactly that: simulated, never real LLM speculative decoding.
"""

import argparse
import json
import random
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from bench.run_workload_c4 import run_workload_c4, DEFAULT_BASE_URL
from bench.workloads import WORKLOADS

random.seed(42)  # no randomness is used by this script itself; set defensively, matching every other benchmark script

REPEAT_COUNT = 10
EXPECTED_LATENCY_PROFILE = "slow"  # matches every other multi-step benchmark in this project

RESULTS_DIR = Path(__file__).resolve().parent / "results"
VALID_BUDGETS = (1, 2, 3)

assert len(WORKLOADS) == 12, f"expected exactly 12 workloads in bench/workloads.py, found {len(WORKLOADS)}"


def output_path_for_budget(joint_budget: int) -> Path:
    return RESULTS_DIR / f"c4_budget{joint_budget}_multistep.csv"


def _check_latency_profile(base_url: str) -> None:
    try:
        with urllib.request.urlopen(f"{base_url}/health", timeout=3) as resp:
            health = json.loads(resp.read())
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Mock tool server not reachable at {base_url}.\n(underlying error: {exc})")
    actual = health.get("latency_profile")
    if actual != EXPECTED_LATENCY_PROFILE:
        raise RuntimeError(
            f"Server at {base_url} is running latency_profile={actual!r}, but every other multi-step "
            f"benchmark in this project (including the existing C4 benchmark) was run under "
            f"{EXPECTED_LATENCY_PROFILE!r}. Start a server with --latency-profile {EXPECTED_LATENCY_PROFILE} "
            f"so this ablation is comparable to the rest of the project."
        )
    print(f"Server latency_profile confirmed: {actual!r} (matches C0/C2/C3/C4)")


def run_benchmark(joint_budget: int, base_url: str = DEFAULT_BASE_URL) -> pd.DataFrame:
    """Execute every workload REPEAT_COUNT times through the C4 runner at a fixed joint_budget."""
    rows: List[Dict[str, Any]] = []

    for workload in WORKLOADS:
        workload_id = workload["workload_id"]
        complexity = workload["complexity"]
        default_steps = len(workload["expected_tools"])

        for repetition in range(1, REPEAT_COUNT + 1):
            success = True
            number_of_steps = default_steps
            latency_ms = tool_wait_ms = None
            action_attempts = action_hits = action_misses = None
            action_hit_rate = None
            tokens_drafted_simulated = tokens_accepted_simulated = None
            token_acceptance_rate_simulated = None
            scheduler_decision = None
            token_budget_allocated = action_budget_allocated = None
            recorded_joint_budget = joint_budget
            max_token_slots = max_action_slots = max_total_slots = None

            try:
                report = run_workload_c4(workload_id, base_url=base_url, joint_budget=joint_budget, verbose=False)
                run_id = report["req_id"]
                steps = report["steps"]
                number_of_steps = len(steps)
                latency_ms = report["total_latency_ms"]
                tool_wait_ms = sum(s["tool_latency_ms"] for s in steps)

                action_attempts = sum(1 for s in steps if s["action_speculation_started"])
                action_hits = sum(1 for s in steps if s["hit_or_miss"] == "hit")
                action_misses = sum(1 for s in steps if s["hit_or_miss"] == "miss")
                action_hit_rate = (action_hits / action_attempts) if action_attempts > 0 else float("nan")

                tokens_drafted_simulated = sum(s["tokens_drafted_simulated"] for s in steps)
                tokens_accepted_simulated = sum(s["tokens_accepted_simulated"] for s in steps)
                token_acceptance_rate_simulated = (
                    (tokens_accepted_simulated / tokens_drafted_simulated) if tokens_drafted_simulated > 0 else float("nan")
                )

                scheduler_decision = ",".join(s["scheduler_decision"] for s in steps)

                # Representative allocation: the step with the highest total_slots
                # (ties -> first occurrence) - a real, single step's actual scheduler
                # output, so token_budget_allocated + action_budget_allocated <=
                # joint_budget holds by construction (same approach as
                # bench/benchmark_c4_multistep.py; reimplemented here, not imported).
                peak_idx = max(range(len(steps)), key=lambda i: steps[i]["total_slots"])
                token_budget_allocated = steps[peak_idx]["token_budget_allocated"]
                action_budget_allocated = steps[peak_idx]["action_budget_allocated"]
                recorded_joint_budget = steps[peak_idx]["joint_budget"]

                max_token_slots = max((s["token_slots"] for s in steps), default=0)
                max_action_slots = max((s["action_slots"] for s in steps), default=0)
                max_total_slots = max((s["total_slots"] for s in steps), default=0)
            except Exception as exc:
                success = False
                run_id = f"FAILED-{workload_id}-{repetition}"
                print(f"  ERROR running {workload_id} rep {repetition}: {exc}")

            rows.append({
                "run_id": run_id,
                "workload_id": workload_id,
                "complexity": complexity,
                "repetition": repetition,
                "number_of_steps": number_of_steps,
                "latency_ms": latency_ms,
                "tool_wait_ms": tool_wait_ms,
                "action_attempts": action_attempts,
                "action_hits": action_hits,
                "action_misses": action_misses,
                "action_hit_rate": action_hit_rate,
                "tokens_drafted_simulated": tokens_drafted_simulated,
                "tokens_accepted_simulated": tokens_accepted_simulated,
                "token_acceptance_rate_simulated": token_acceptance_rate_simulated,
                "scheduler_decision": scheduler_decision,
                "token_budget_allocated": token_budget_allocated,
                "action_budget_allocated": action_budget_allocated,
                "joint_budget": recorded_joint_budget,
                "max_token_slots": max_token_slots,
                "max_action_slots": max_action_slots,
                "max_total_slots": max_total_slots,
                "success": success,
            })

            status = "OK" if success else "FAILED"
            latency_str = f"{latency_ms:.3f} ms" if latency_ms is not None else "n/a"
            spec_str = (
                f"action={action_hits}H/{action_misses}M tok(sim)={tokens_accepted_simulated}/{tokens_drafted_simulated}"
            ) if success else "n/a"
            print(f"  {workload_id} rep {repetition}/{REPEAT_COUNT}: {status} ({number_of_steps} steps, {latency_str}, {spec_str})")

    return pd.DataFrame(rows)


def verify(df: pd.DataFrame, joint_budget: int) -> None:
    assert len(df) == 120, f"expected 120 rows, found {len(df)}"
    assert df["workload_id"].nunique() == 12, f"expected 12 workloads, found {df['workload_id'].nunique()}"
    counts = df.groupby("workload_id").size()
    assert (counts == REPEAT_COUNT).all(), f"not every workload has exactly {REPEAT_COUNT} repetitions: {counts.to_dict()}"
    assert int((~df["success"]).sum()) == 0, f"{int((~df['success']).sum())} failed executions found"
    assert not df[["workload_id", "repetition"]].duplicated().any(), "duplicate (workload_id, repetition) pairs found"
    assert (df["token_budget_allocated"] + df["action_budget_allocated"] <= df["joint_budget"]).all(), (
        "token_budget_allocated + action_budget_allocated exceeds joint_budget somewhere"
    )
    assert (df["max_total_slots"] <= df["joint_budget"]).all(), "max_total_slots exceeds joint_budget somewhere"
    print(f"Self-check passed for joint_budget={joint_budget}: 120 rows, 12 workloads, 10 repetitions each, "
          f"zero failures, no duplicate (workload_id, repetition), joint budget constraint never violated.")


def main() -> None:
    parser = argparse.ArgumentParser(description="C4 joint-budget ablation: run 120 executions at a single fixed joint_budget.")
    parser.add_argument("--joint-budget", type=int, required=True, choices=VALID_BUDGETS)
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    args = parser.parse_args()

    output_csv = output_path_for_budget(args.joint_budget)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if output_csv.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing benchmark results at {output_csv}. "
            f"Move, rename, or delete it first if you intend to regenerate this dataset."
        )

    _check_latency_profile(args.base_url)

    total_planned = len(WORKLOADS) * REPEAT_COUNT
    print(f"Joint budget under test: {args.joint_budget}")
    print(f"Running {len(WORKLOADS)} workloads x {REPEAT_COUNT} repetitions = {total_planned} total executions...\n")

    df = run_benchmark(args.joint_budget, base_url=args.base_url)
    verify(df, args.joint_budget)
    df.to_csv(output_csv, index=False)

    total = len(df)
    successful = int(df["success"].sum())
    print()
    print(f"C4 BUDGET ABLATION (joint_budget={args.joint_budget}) - OVERALL")
    print(f"Total executions:      {total}")
    print(f"Successful executions: {successful}")
    print(f"Failed executions:     {total - successful}")
    print(f"Mean latency_ms:       {df['latency_ms'].mean():.3f}")
    print(f"Mean tool_wait_ms:     {df['tool_wait_ms'].mean():.3f}")
    print(f"Overall action hit rate: {df['action_hits'].sum() / df['action_attempts'].sum() * 100:.1f}%"
          if df["action_attempts"].sum() > 0 else "Overall action hit rate: n/a")
    print(f"\nResults saved to: {output_csv}")
    print("\nNOTE: token_*_simulated fields are from a deterministic local SIMULATION "
          "(spec/token_predictor.py), never real LLM speculative decoding.")


if __name__ == "__main__":
    main()
