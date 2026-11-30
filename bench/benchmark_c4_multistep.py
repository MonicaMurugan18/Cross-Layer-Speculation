"""
Multi-step C4 (joint token/action budget scheduling) benchmark.

Runs the SAME 12 workloads from bench/workloads.py, 10 times each
(120 total executions), through bench/run_workload_c4.py, mirroring
the C0/C2/C3 multi-step benchmarks' structure and repetition count so
all four datasets are collected under matching conditions.

Design note on the per-execution CSV columns: scheduler_decision,
token_budget_allocated, and action_budget_allocated are decided FRESH
by JointBudgetScheduler at EVERY step of a workload (a 4-step workload
can get 4 different decisions - see bench/run_workload_c4.py). To
report them as a single value per execution while still satisfying
    token_budget_allocated + action_budget_allocated <= joint_budget
at the row level (a requirement this script's own validation checks),
this benchmark reports the ALLOCATION FROM THE STEP WITH THE HIGHEST
total_slots (ties broken by first occurrence) - i.e. a real, single
step's actual scheduler output, for which the constraint holds by
construction (the scheduler already guarantees it per step). The full
per-step decision sequence is also recorded (comma-joined) so no
information is lost.

IMPORTANT: every "*_simulated" field is from spec/token_predictor.py's
deterministic, template-based drafter - NOT a real language model and
NOT real speculative decoding. Do not read these as real LLM
measurements.

This script ONLY produces the C4 dataset
(bench/results/c4_multistep.csv). It does NOT compare C4 against C0,
C2, or C3 - that is separate, later work.

Does not modify runtime/, tools/, spec/, trace/logger.py,
sched/joint_budget_scheduler.py, bench/run_workload.py,
bench/run_workload_c2.py, bench/run_workload_c3.py,
bench/run_workload_c4.py, any existing benchmark CSV, or
analysis/RESULTS.md - it only calls the existing, unmodified
run_workload_c4().

Run:
    python bench/benchmark_c4_multistep.py
    python bench/benchmark_c4_multistep.py --base-url http://127.0.0.1:8000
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
from sched.joint_budget_scheduler import DEFAULT_JOINT_BUDGET

# No random choices are made by this script itself - set defensively,
# same as the C0, C2, and C3 multi-step benchmark scripts.
random.seed(42)

REPEAT_COUNT = 10
# The C0, C2, and C3 multi-step benchmarks were all run against a
# server reporting this profile - matched here so all four datasets
# are collected under the same latency conditions.
EXPECTED_LATENCY_PROFILE = "slow"
JOINT_BUDGET = DEFAULT_JOINT_BUDGET  # 2

RESULTS_DIR = Path(__file__).resolve().parent / "results"
OUTPUT_CSV = RESULTS_DIR / "c4_multistep.csv"
C0_REFERENCE_CSV = RESULTS_DIR / "c0_multistep.csv"  # read-only reference, never written here
C2_REFERENCE_CSV = RESULTS_DIR / "c2_multistep.csv"  # read-only reference, never written here
C3_REFERENCE_CSV = RESULTS_DIR / "c3_multistep.csv"  # read-only reference, never written here

assert len(WORKLOADS) == 12, f"expected exactly 12 workloads in bench/workloads.py, found {len(WORKLOADS)}"


def _check_latency_profile(base_url: str) -> None:
    try:
        with urllib.request.urlopen(f"{base_url}/health", timeout=3) as resp:
            health = json.loads(resp.read())
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Mock tool server not reachable at {base_url}.\n(underlying error: {exc})")
    actual = health.get("latency_profile")
    if actual != EXPECTED_LATENCY_PROFILE:
        raise RuntimeError(
            f"Server at {base_url} is running latency_profile={actual!r}, but the C0/C2/C3 multi-step "
            f"benchmarks were all run under {EXPECTED_LATENCY_PROFILE!r}. Start a server with "
            f"--latency-profile {EXPECTED_LATENCY_PROFILE} so all four datasets are comparable."
        )
    print(f"Server latency_profile confirmed: {actual!r} (matches the C0, C2, and C3 multi-step benchmarks)")


def run_benchmark(base_url: str = DEFAULT_BASE_URL) -> pd.DataFrame:
    """Execute every workload REPEAT_COUNT times through the C4 runner and collect one row per execution."""
    rows: List[Dict[str, Any]] = []

    for workload in WORKLOADS:
        workload_id = workload["workload_id"]
        complexity = workload["complexity"]
        default_steps = len(workload["expected_tools"])

        for repetition in range(1, REPEAT_COUNT + 1):
            success = True
            number_of_steps = default_steps
            latency_ms = None
            tool_wait_ms = None
            action_attempts = action_hits = action_misses = None
            action_hit_rate = None
            tokens_drafted_simulated = tokens_accepted_simulated = None
            token_acceptance_rate_simulated = None
            scheduler_decision = None
            token_budget_allocated = action_budget_allocated = None
            joint_budget = JOINT_BUDGET
            max_token_slots = max_action_slots = max_total_slots = None

            try:
                report = run_workload_c4(workload_id, base_url=base_url, joint_budget=JOINT_BUDGET, verbose=False)
                run_id = report["req_id"]
                steps = report["steps"]
                number_of_steps = len(steps)
                latency_ms = report["total_latency_ms"]
                tool_wait_ms = sum(s["tool_latency_ms"] for s in steps)

                action_attempts = sum(1 for s in steps if s["action_speculation_started"])
                action_hits = sum(1 for s in steps if s["hit_or_miss"] == "hit")
                action_misses = sum(1 for s in steps if s["hit_or_miss"] == "miss")
                action_hit_rate = (action_hits / action_attempts) if action_attempts > 0 else float("nan")

                # SIMULATED token-speculation quantities - see module docstring.
                tokens_drafted_simulated = sum(s["tokens_drafted_simulated"] for s in steps)
                tokens_accepted_simulated = sum(s["tokens_accepted_simulated"] for s in steps)
                token_acceptance_rate_simulated = (
                    (tokens_accepted_simulated / tokens_drafted_simulated) if tokens_drafted_simulated > 0 else float("nan")
                )

                scheduler_decision = ",".join(s["scheduler_decision"] for s in steps)

                # Representative allocation: the step with the highest total_slots
                # (ties -> first occurrence). A real, single step's actual scheduler
                # output, so token_budget_allocated + action_budget_allocated <=
                # joint_budget holds by construction (see module docstring).
                peak_idx = max(range(len(steps)), key=lambda i: steps[i]["total_slots"])
                token_budget_allocated = steps[peak_idx]["token_budget_allocated"]
                action_budget_allocated = steps[peak_idx]["action_budget_allocated"]
                joint_budget = steps[peak_idx]["joint_budget"]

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
                "joint_budget": joint_budget,
                "max_token_slots": max_token_slots,
                "max_action_slots": max_action_slots,
                "max_total_slots": max_total_slots,
                "success": success,
            })

            status = "OK" if success else "FAILED"
            latency_str = f"{latency_ms:.3f} ms" if latency_ms is not None else "n/a"
            spec_str = (
                f"action={action_hits}H/{action_misses}M tok(sim)={tokens_accepted_simulated}/{tokens_drafted_simulated} "
                f"peak_alloc=(tok={token_budget_allocated},act={action_budget_allocated})"
            ) if success else "n/a"
            print(f"  {workload_id} rep {repetition}/{REPEAT_COUNT}: {status} ({number_of_steps} steps, {latency_str}, {spec_str})")

    return pd.DataFrame(rows)


def verify(df: pd.DataFrame) -> None:
    """Structural self-check before declaring the run complete (see also bench/test_benchmark_c4_multistep.py)."""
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
    print("Self-check passed: 120 rows, 12 workloads, 10 repetitions each, zero failures, "
          "no duplicate (workload_id, repetition), joint budget constraint never violated.")


def print_summary(df: pd.DataFrame, group_col: str, title: str) -> None:
    print()
    print("=" * 100)
    print(title)
    print("=" * 100)
    agg = df.groupby(group_col).agg(
        n=("run_id", "count"),
        mean_latency_ms=("latency_ms", "mean"),
        median_latency_ms=("latency_ms", "median"),
        mean_action_hit_rate=("action_hit_rate", "mean"),
        mean_token_acceptance_rate_simulated=("token_acceptance_rate_simulated", "mean"),
    ).round(3)
    print(agg.to_string())


def print_scheduler_decision_distribution(df: pd.DataFrame) -> None:
    print()
    print("=" * 100)
    print("SCHEDULER DECISION DISTRIBUTION (per step, across all 120 executions)")
    print("=" * 100)
    all_decisions = df["scheduler_decision"].str.split(",").explode()
    counts = all_decisions.value_counts()
    total = int(counts.sum())
    for decision, count in counts.items():
        print(f"  {decision:<12} {count:>5}  ({count / total * 100:5.1f}%)")
    print(f"  {'TOTAL':<12} {total:>5}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run all 12 multi-step workloads x 10 repetitions through the C4 runner (joint token/action budget scheduling).")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if OUTPUT_CSV.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing benchmark results at {OUTPUT_CSV}. "
            f"Move, rename, or delete it first if you intend to regenerate this dataset."
        )
    for ref in (C0_REFERENCE_CSV, C2_REFERENCE_CSV, C3_REFERENCE_CSV):
        if not ref.exists():
            print(f"NOTE: {ref} not found - this script does not require it, but a later formal comparison will.")

    _check_latency_profile(args.base_url)

    total_planned = len(WORKLOADS) * REPEAT_COUNT
    print(f"Joint budget: {JOINT_BUDGET} (shared, coordinated - see sched/joint_budget_scheduler.py)")
    print(f"Running {len(WORKLOADS)} workloads x {REPEAT_COUNT} repetitions = {total_planned} total executions "
          f"through the C4 runner...\n")

    df = run_benchmark(base_url=args.base_url)
    verify(df)
    df.to_csv(OUTPUT_CSV, index=False)

    total = len(df)
    successful = int(df["success"].sum())
    print()
    print("=" * 100)
    print("C4 MULTI-STEP BENCHMARK - OVERALL")
    print("=" * 100)
    print(f"Total executions:      {total}")
    print(f"Successful executions: {successful}")
    print(f"Failed executions:     {total - successful}")

    print_summary(df, "complexity", "SUMMARY BY COMPLEXITY")
    print_summary(df, "workload_id", "SUMMARY BY WORKLOAD")
    print_scheduler_decision_distribution(df)

    print(f"\nResults saved to: {OUTPUT_CSV}")
    print("\nNOTE: this script only creates the C4 dataset. It does not compare C4 against C0, C2, or C3 -")
    print("that formal, matched comparison is separate future work. All *_simulated fields are from a")
    print("deterministic local SIMULATION (spec/token_predictor.py), never real LLM speculative decoding.")


if __name__ == "__main__":
    main()
