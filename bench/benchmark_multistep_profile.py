"""
Latency-profile sensitivity benchmark for C0/C2/C3/C4 (Experiment 3).

Runs one of the FOUR EXISTING, UNMODIFIED multi-step runners
(bench/run_workload.py, run_workload_c2.py, run_workload_c3.py,
run_workload_c4.py) against a mock tool server running at a
NON-"slow" latency profile (fast or medium), producing a NEW,
separate dataset per (config, profile) combination.

This script does not implement any new runner logic - it reuses
run_workload()/run_workload_c2()/run_workload_c3()/run_workload_c4()
exactly as bench/benchmark_c{0,2,3,4}_multistep.py already do, and
reproduces each one's exact per-execution row schema (reimplemented
here, not imported, so this script and the four "official" slow-profile
benchmark scripts stay fully independent - none of
bench/results/c0_multistep.csv, c2_multistep.csv, c3_multistep.csv,
c4_multistep.csv, or any budget-ablation CSV is ever read or written
by this script).

Output naming: bench/results/c{config}_multistep_{profile}.csv, e.g.
    bench/results/c0_multistep_fast.csv
    bench/results/c4_multistep_medium.csv

C4 always runs at joint_budget=2 (DEFAULT_JOINT_BUDGET), matching the
existing bench/benchmark_c4_multistep.py's slow-profile run - this
script varies ONLY the latency profile, nothing else.

Does not modify runtime/, tools/, spec/, trace/logger.py,
sched/joint_budget_scheduler.py, bench/run_workload*.py, or any
existing benchmark CSV/analysis file.

Run (one config/profile combination per invocation):
    python bench/benchmark_multistep_profile.py --config c0 --latency-profile fast
    python bench/benchmark_multistep_profile.py --config c4 --latency-profile medium --base-url http://127.0.0.1:8020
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

from bench.run_workload import run_workload
from bench.run_workload_c2 import run_workload_c2
from bench.run_workload_c3 import run_workload_c3
from bench.run_workload_c4 import run_workload_c4
from bench.workloads import WORKLOADS
from sched.joint_budget_scheduler import DEFAULT_JOINT_BUDGET

DEFAULT_BASE_URL = "http://127.0.0.1:8000"

random.seed(42)  # no randomness used by this script itself; set defensively, matching every other benchmark script

REPEAT_COUNT = 10
VALID_CONFIGS = ("c0", "c2", "c3", "c4")
VALID_PROFILES = ("fast", "medium", "slow")
JOINT_BUDGET = DEFAULT_JOINT_BUDGET  # 2 - matches the existing c4_multistep.csv's configuration

RESULTS_DIR = Path(__file__).resolve().parent / "results"

assert len(WORKLOADS) == 12, f"expected exactly 12 workloads in bench/workloads.py, found {len(WORKLOADS)}"


def output_path(config: str, profile: str) -> Path:
    return RESULTS_DIR / f"{config}_multistep_{profile}.csv"


def _check_latency_profile(base_url: str, expected_profile: str) -> None:
    try:
        with urllib.request.urlopen(f"{base_url}/health", timeout=3) as resp:
            health = json.loads(resp.read())
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Mock tool server not reachable at {base_url}.\n(underlying error: {exc})")
    actual = health.get("latency_profile")
    if actual != expected_profile:
        raise RuntimeError(
            f"Server at {base_url} is running latency_profile={actual!r}, but this run requested "
            f"{expected_profile!r}. Start a server with --latency-profile {expected_profile}."
        )
    print(f"Server latency_profile confirmed: {actual!r}")


# ============================================================================
# Per-config row builders - each reproduces its respective official
# bench/benchmark_c{0,2,3,4}_multistep.py's exact row schema.
# ============================================================================

def _run_c0(workload_id: str, base_url: str) -> Dict[str, Any]:
    report = run_workload(workload_id, base_url=base_url, verbose=False)
    steps = report["steps"]
    return {
        "number_of_steps": len(steps),
        "total_latency_ms": report["total_latency_ms"],
        "total_tool_wait_ms": sum(s["tool_latency_ms"] for s in steps),
        "run_id": report["req_id"],
    }


def _run_c2(workload_id: str, base_url: str) -> Dict[str, Any]:
    report = run_workload_c2(workload_id, base_url=base_url, verbose=False)
    steps = report["steps"]
    speculative_attempts = sum(1 for s in steps if s["speculation_started"])
    speculative_hits = sum(1 for s in steps if s["hit_or_miss"] == "hit")
    speculative_misses = sum(1 for s in steps if s["hit_or_miss"] == "miss")
    hit_rate = (speculative_hits / speculative_attempts) if speculative_attempts > 0 else float("nan")
    max_slots_used = 2 if any(s["speculation_started"] for s in steps) else 1
    return {
        "number_of_steps": len(steps),
        "total_latency_ms": report["total_latency_ms"],
        "total_tool_wait_ms": sum(s["tool_latency_ms"] for s in steps),
        "speculative_attempts": speculative_attempts,
        "speculative_hits": speculative_hits,
        "speculative_misses": speculative_misses,
        "hit_rate": hit_rate,
        "max_slots_used": max_slots_used,
        "run_id": report["req_id"],
    }


def _run_c3(workload_id: str, base_url: str) -> Dict[str, Any]:
    report = run_workload_c3(workload_id, base_url=base_url, verbose=False)
    steps = report["steps"]
    action_attempts = sum(1 for s in steps if s["action_speculation_started"])
    action_hits = sum(1 for s in steps if s["hit_or_miss"] == "hit")
    action_misses = sum(1 for s in steps if s["hit_or_miss"] == "miss")
    action_hit_rate = (action_hits / action_attempts) if action_attempts > 0 else float("nan")
    token_attempts_simulated = sum(1 for s in steps if s["token_slots"] == 1)
    tokens_drafted_simulated = sum(s["tokens_drafted"] for s in steps)
    tokens_accepted_simulated = sum(s["tokens_accepted"] for s in steps)
    token_acceptance_rate_simulated = (
        (tokens_accepted_simulated / tokens_drafted_simulated) if tokens_drafted_simulated > 0 else float("nan")
    )
    return {
        "number_of_steps": len(steps),
        "total_latency_ms": report["total_latency_ms"],
        "total_tool_wait_ms": sum(s["tool_latency_ms"] for s in steps),
        "action_attempts": action_attempts, "action_hits": action_hits, "action_misses": action_misses,
        "action_hit_rate": action_hit_rate,
        "token_attempts_simulated": token_attempts_simulated,
        "tokens_drafted_simulated": tokens_drafted_simulated,
        "tokens_accepted_simulated": tokens_accepted_simulated,
        "token_acceptance_rate_simulated": token_acceptance_rate_simulated,
        "max_token_slots": max((s["token_slots"] for s in steps), default=0),
        "max_action_slots": max((s["action_slots"] for s in steps), default=0),
        "max_total_slots": max((s["total_slots"] for s in steps), default=0),
        "run_id": report["req_id"],
    }


def _run_c4(workload_id: str, base_url: str) -> Dict[str, Any]:
    report = run_workload_c4(workload_id, base_url=base_url, joint_budget=JOINT_BUDGET, verbose=False)
    steps = report["steps"]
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
    peak_idx = max(range(len(steps)), key=lambda i: steps[i]["total_slots"])
    return {
        "number_of_steps": len(steps),
        "latency_ms": report["total_latency_ms"],
        "tool_wait_ms": sum(s["tool_latency_ms"] for s in steps),
        "action_attempts": action_attempts, "action_hits": action_hits, "action_misses": action_misses,
        "action_hit_rate": action_hit_rate,
        "tokens_drafted_simulated": tokens_drafted_simulated,
        "tokens_accepted_simulated": tokens_accepted_simulated,
        "token_acceptance_rate_simulated": token_acceptance_rate_simulated,
        "scheduler_decision": scheduler_decision,
        "token_budget_allocated": steps[peak_idx]["token_budget_allocated"],
        "action_budget_allocated": steps[peak_idx]["action_budget_allocated"],
        "joint_budget": steps[peak_idx]["joint_budget"],
        "max_token_slots": max((s["token_slots"] for s in steps), default=0),
        "max_action_slots": max((s["action_slots"] for s in steps), default=0),
        "max_total_slots": max((s["total_slots"] for s in steps), default=0),
        "run_id": report["req_id"],
    }


_RUNNERS = {"c0": _run_c0, "c2": _run_c2, "c3": _run_c3, "c4": _run_c4}

_NA_TEMPLATES = {
    "c0": {"number_of_steps": None, "total_latency_ms": None, "total_tool_wait_ms": None},
    "c2": {"number_of_steps": None, "total_latency_ms": None, "total_tool_wait_ms": None,
           "speculative_attempts": None, "speculative_hits": None, "speculative_misses": None,
           "hit_rate": None, "max_slots_used": None},
    "c3": {"number_of_steps": None, "total_latency_ms": None, "total_tool_wait_ms": None,
           "action_attempts": None, "action_hits": None, "action_misses": None, "action_hit_rate": None,
           "token_attempts_simulated": None, "tokens_drafted_simulated": None, "tokens_accepted_simulated": None,
           "token_acceptance_rate_simulated": None, "max_token_slots": None, "max_action_slots": None, "max_total_slots": None},
    "c4": {"number_of_steps": None, "latency_ms": None, "tool_wait_ms": None,
           "action_attempts": None, "action_hits": None, "action_misses": None, "action_hit_rate": None,
           "tokens_drafted_simulated": None, "tokens_accepted_simulated": None, "token_acceptance_rate_simulated": None,
           "scheduler_decision": None, "token_budget_allocated": None, "action_budget_allocated": None,
           "joint_budget": JOINT_BUDGET, "max_token_slots": None, "max_action_slots": None, "max_total_slots": None},
}


def run_benchmark(config: str, base_url: str) -> pd.DataFrame:
    runner = _RUNNERS[config]
    na_template = _NA_TEMPLATES[config]
    rows: List[Dict[str, Any]] = []

    for workload in WORKLOADS:
        workload_id = workload["workload_id"]
        complexity = workload["complexity"]
        default_steps = len(workload["expected_tools"])

        for repetition in range(1, REPEAT_COUNT + 1):
            success = True
            fields = dict(na_template)
            fields["number_of_steps"] = default_steps
            run_id = None

            try:
                fields = runner(workload_id, base_url)
                run_id = fields.pop("run_id")
            except Exception as exc:
                success = False
                run_id = f"FAILED-{workload_id}-{repetition}"
                print(f"  ERROR running {workload_id} rep {repetition}: {exc}")

            row = {"run_id": run_id, "workload_id": workload_id, "complexity": complexity, "repetition": repetition}
            row.update(fields)
            row["success"] = success
            rows.append(row)

            lat_key = "latency_ms" if config == "c4" else "total_latency_ms"
            lat = row.get(lat_key)
            status = "OK" if success else "FAILED"
            latency_str = f"{lat:.3f} ms" if lat is not None else "n/a"
            print(f"  {workload_id} rep {repetition}/{REPEAT_COUNT}: {status} ({row['number_of_steps']} steps, {latency_str})")

    return pd.DataFrame(rows)


def verify(df: pd.DataFrame, config: str) -> None:
    assert len(df) == 120, f"expected 120 rows, found {len(df)}"
    assert df["workload_id"].nunique() == 12, f"expected 12 workloads, found {df['workload_id'].nunique()}"
    counts = df.groupby("workload_id").size()
    assert (counts == REPEAT_COUNT).all(), f"not every workload has exactly {REPEAT_COUNT} repetitions: {counts.to_dict()}"
    assert int((~df["success"]).sum()) == 0, f"{int((~df['success']).sum())} failed executions found"
    assert not df[["workload_id", "repetition"]].duplicated().any(), "duplicate (workload_id, repetition) pairs found"
    if config == "c4":
        assert (df["token_budget_allocated"] + df["action_budget_allocated"] <= df["joint_budget"]).all(), (
            "token_budget_allocated + action_budget_allocated exceeds joint_budget somewhere"
        )
        assert (df["max_total_slots"] <= df["joint_budget"]).all(), "max_total_slots exceeds joint_budget somewhere"
    print(f"Self-check passed for {config}: 120 rows, 12 workloads, 10 repetitions each, zero failures, "
          f"no duplicate (workload_id, repetition).")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one C0/C2/C3/C4 multi-step benchmark at a non-slow latency profile.")
    parser.add_argument("--config", required=True, choices=VALID_CONFIGS)
    parser.add_argument("--latency-profile", required=True, choices=VALID_PROFILES)
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    args = parser.parse_args()

    out_csv = output_path(args.config, args.latency_profile)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if out_csv.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing benchmark results at {out_csv}. "
            f"Move, rename, or delete it first if you intend to regenerate this dataset."
        )

    _check_latency_profile(args.base_url, args.latency_profile)

    total_planned = len(WORKLOADS) * REPEAT_COUNT
    print(f"config={args.config} latency_profile={args.latency_profile}")
    print(f"Running {len(WORKLOADS)} workloads x {REPEAT_COUNT} repetitions = {total_planned} total executions...\n")

    df = run_benchmark(args.config, args.base_url)
    verify(df, args.config)
    df.to_csv(out_csv, index=False)

    total = len(df)
    successful = int(df["success"].sum())
    lat_key = "latency_ms" if args.config == "c4" else "total_latency_ms"
    print()
    print(f"{args.config.upper()} MULTI-STEP BENCHMARK @ {args.latency_profile} - OVERALL")
    print(f"Total executions:      {total}")
    print(f"Successful executions: {successful}")
    print(f"Failed executions:     {total - successful}")
    print(f"Mean latency_ms:       {df[lat_key].mean():.3f}")
    print(f"\nResults saved to: {out_csv}")


if __name__ == "__main__":
    main()
