"""
Multi-step C2 (action-level speculation) benchmark.

Runs the SAME 12 workloads from bench/workloads.py, 10 times each
(120 total executions), through bench/run_workload_c2.py - the
concurrent, action-speculating multi-step runner - exactly mirroring
bench/benchmark_c0_multistep.py's structure and repetition count so
the two datasets are directly comparable later.

This script ONLY produces the C2 dataset (bench/results/c2_multistep.csv).
It does NOT compare C2 against C0, and does not claim any speedup or
slowdown - the mock tool server's latency is randomized per call
(unseeded, by design - see tools/server.py), so a difference between
two INDEPENDENT runs (like this one and the earlier C0 run) can never
be attributed to the mechanism from raw means alone. A rigorous,
matched (paired-by-workload-and-repetition) comparison, with proper
significance testing, is future work for a separate analysis script -
not part of this file.

Neither bench/results/c0_multistep.csv, any other existing benchmark
result, analysis/RESULTS.md, runtime/, tools/, spec/, nor
trace/logger.py is read or written by this script - it only calls the
existing, unmodified run_workload_c2().

Run:
    python bench/benchmark_c2_multistep.py
    python bench/benchmark_c2_multistep.py --base-url http://127.0.0.1:8000
"""

import argparse
import random
import sys
import urllib.error
import urllib.request
import json
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from bench.run_workload_c2 import run_workload_c2, DEFAULT_BASE_URL
from bench.workloads import WORKLOADS

# No random choices are made by this script itself (workload order and
# repetition count are fixed/deterministic) - set defensively, same as
# bench/benchmark_c0_multistep.py. The mock server's own tool latency
# remains separately, deliberately unseeded.
random.seed(42)

REPEAT_COUNT = 10
# The C0 multi-step benchmark (bench/benchmark_c0_multistep.py) was run
# against a server reporting this profile - matched here so the two
# datasets are collected under the same latency conditions.
EXPECTED_LATENCY_PROFILE = "slow"

RESULTS_DIR = Path(__file__).resolve().parent / "results"
OUTPUT_CSV = RESULTS_DIR / "c2_multistep.csv"
C0_OUTPUT_CSV = RESULTS_DIR / "c0_multistep.csv"  # read-only reference, never written here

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
            f"Server at {base_url} is running latency_profile={actual!r}, but the C0 multi-step "
            f"benchmark was run under {EXPECTED_LATENCY_PROFILE!r}. Start a server with "
            f"--latency-profile {EXPECTED_LATENCY_PROFILE} so the two datasets are comparable."
        )
    print(f"Server latency_profile confirmed: {actual!r} (matches the C0 multi-step benchmark)")


def run_benchmark(base_url: str = DEFAULT_BASE_URL) -> pd.DataFrame:
    """Execute every workload REPEAT_COUNT times through the C2 runner and collect one row per execution."""
    rows: List[Dict[str, Any]] = []

    for workload in WORKLOADS:
        workload_id = workload["workload_id"]
        complexity = workload["complexity"]
        default_steps = len(workload["expected_tools"])

        for repetition in range(1, REPEAT_COUNT + 1):
            success = True
            number_of_steps = default_steps
            total_latency_ms = None
            total_tool_wait_ms = None
            speculative_attempts = None
            speculative_hits = None
            speculative_misses = None
            hit_rate = None
            max_slots_used = None

            try:
                report = run_workload_c2(workload_id, base_url=base_url, verbose=False)
                run_id = report["req_id"]
                steps = report["steps"]
                number_of_steps = len(steps)
                total_latency_ms = report["total_latency_ms"]
                total_tool_wait_ms = sum(s["tool_latency_ms"] for s in steps)

                speculative_attempts = sum(1 for s in steps if s["speculation_started"])
                speculative_hits = sum(1 for s in steps if s["hit_or_miss"] == "hit")
                speculative_misses = sum(1 for s in steps if s["hit_or_miss"] == "miss")
                hit_rate = (speculative_hits / speculative_attempts) if speculative_attempts > 0 else float("nan")
                # slots_used reaches 2 for a step's tool_wait exactly when that step's iteration
                # launched a speculative call for the NEXT step - equivalently, whenever any
                # LATER step's speculation_started is True (see bench/run_workload_c2.py).
                max_slots_used = 2 if any(s["speculation_started"] for s in steps) else 1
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
                "total_latency_ms": total_latency_ms,
                "total_tool_wait_ms": total_tool_wait_ms,
                "speculative_attempts": speculative_attempts,
                "speculative_hits": speculative_hits,
                "speculative_misses": speculative_misses,
                "hit_rate": hit_rate,
                "max_slots_used": max_slots_used,
                "success": success,
            })

            status = "OK" if success else "FAILED"
            latency_str = f"{total_latency_ms:.3f} ms" if total_latency_ms is not None else "n/a"
            spec_str = f"{speculative_hits}H/{speculative_misses}M" if success else "n/a"
            print(f"  {workload_id} rep {repetition}/{REPEAT_COUNT}: {status} "
                  f"({number_of_steps} steps, {latency_str}, spec={spec_str})")

    return pd.DataFrame(rows)


def verify(df: pd.DataFrame) -> None:
    """Structural self-check before declaring the run complete (see also bench/test_benchmark_c2_multistep.py)."""
    assert len(df) == 120, f"expected 120 rows, found {len(df)}"
    assert df["workload_id"].nunique() == 12, f"expected 12 workloads, found {df['workload_id'].nunique()}"
    counts = df.groupby("workload_id").size()
    assert (counts == REPEAT_COUNT).all(), f"not every workload has exactly {REPEAT_COUNT} repetitions: {counts.to_dict()}"
    assert int((~df["success"]).sum()) == 0, f"{int((~df['success']).sum())} failed executions found"
    assert df["run_id"].is_unique, "duplicate run_id values found"
    print("Self-check passed: 120 rows, 12 workloads, 10 repetitions each, zero failures, no duplicate run_id.")


def print_summary_by_complexity(df: pd.DataFrame) -> None:
    print()
    print("=" * 90)
    print("SUMMARY BY COMPLEXITY")
    print("=" * 90)
    agg = df.groupby("complexity").agg(
        n=("run_id", "count"),
        mean_latency_ms=("total_latency_ms", "mean"),
        median_latency_ms=("total_latency_ms", "median"),
        mean_speculative_attempts=("speculative_attempts", "mean"),
        mean_hit_rate=("hit_rate", "mean"),
        total_hits=("speculative_hits", "sum"),
        total_misses=("speculative_misses", "sum"),
    ).round(3)
    order = [c for c in ["simple", "medium", "complex"] if c in agg.index]
    print(agg.reindex(order).to_string())


def print_summary_by_workload(df: pd.DataFrame, workloads: List[Dict[str, Any]]) -> None:
    print()
    print("=" * 90)
    print("SUMMARY BY WORKLOAD")
    print("=" * 90)
    agg = df.groupby("workload_id").agg(
        n=("run_id", "count"),
        mean_latency_ms=("total_latency_ms", "mean"),
        median_latency_ms=("total_latency_ms", "median"),
        mean_speculative_attempts=("speculative_attempts", "mean"),
        mean_hit_rate=("hit_rate", "mean"),
        total_hits=("speculative_hits", "sum"),
        total_misses=("speculative_misses", "sum"),
    ).round(3)
    order = [w["workload_id"] for w in workloads]
    print(agg.reindex(order).to_string())


def main() -> None:
    parser = argparse.ArgumentParser(description="Run all 12 multi-step workloads x 10 repetitions through the C2 speculative runner.")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if OUTPUT_CSV.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing benchmark results at {OUTPUT_CSV}. "
            f"Move, rename, or delete it first if you intend to regenerate this dataset."
        )
    if not C0_OUTPUT_CSV.exists():
        print(f"NOTE: {C0_OUTPUT_CSV} not found - this script does not require it, "
              f"but a later formal comparison will.")

    _check_latency_profile(args.base_url)

    total_planned = len(WORKLOADS) * REPEAT_COUNT
    print(f"Running {len(WORKLOADS)} workloads x {REPEAT_COUNT} repetitions = {total_planned} total executions "
          f"through the C2 speculative runner...\n")

    df = run_benchmark(base_url=args.base_url)
    verify(df)
    df.to_csv(OUTPUT_CSV, index=False)

    total = len(df)
    successful = int(df["success"].sum())
    print()
    print("=" * 90)
    print("C2 MULTI-STEP BENCHMARK - OVERALL")
    print("=" * 90)
    print(f"Total executions:      {total}")
    print(f"Successful executions: {successful}")
    print(f"Failed executions:     {total - successful}")

    print_summary_by_complexity(df)
    print_summary_by_workload(df, WORKLOADS)

    print(f"\nResults saved to: {OUTPUT_CSV}")
    print("\nNOTE: this script only creates the C2 dataset. It makes no claim that C2 is faster or")
    print("slower than C0 - the mock server's tool latency is randomized per call, so comparing raw")
    print("means between two independent runs is not valid. A formal, matched (same workload + same")
    print("repetition index) comparison against bench/results/c0_multistep.csv is separate future work.")


if __name__ == "__main__":
    main()
