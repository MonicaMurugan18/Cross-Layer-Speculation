"""
Multi-step C0 benchmark.

Runs ALL 12 multi-step workloads from bench/workloads.py, 10 times
each (120 total executions), through the existing sequential C0-style
workload runner (bench/run_workload.py). Neither that runner nor
runtime/, tools/, spec/, or trace/logger.py is modified by this
script - it only calls run_workload() once per (workload, repetition)
pair and records the result.

This produces a NEW dataset (bench/results/c0_multistep.csv), entirely
separate from the earlier single-step C0 baseline
(trace/results/events.jsonl, analysis/results/c0_*.csv) and from every
prior benchmark round (analysis/results/benchmark_*.csv,
controlled_benchmark_*.csv) - none of those files is read or written
by this script.

Does not implement or exercise any speculation, concurrency,
prediction, or scheduling - every execution is exactly what
bench/run_workload.py already does: a fully sequential, blocking walk
through one workload's expected_tools.

Run:
    python bench/benchmark_c0_multistep.py
    python bench/benchmark_c0_multistep.py --base-url http://127.0.0.1:8000
"""

import argparse
import random
import sys
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from bench.run_workload import run_workload, DEFAULT_BASE_URL
from bench.workloads import WORKLOADS

# This script makes no random choices of its own - workload order and
# repetition count are both fixed and deterministic. The mock server's
# own tool latency is separately, deliberately unseeded (tools/server.py)
# and is not affected by this. This seed is set defensively, per the
# requirement to fix any randomness "used by the benchmark itself",
# and costs nothing since none is currently used.
random.seed(42)

REPEAT_COUNT = 10
RESULTS_DIR = Path(__file__).resolve().parent / "results"
OUTPUT_CSV = RESULTS_DIR / "c0_multistep.csv"

assert len(WORKLOADS) == 12, f"expected exactly 12 workloads in bench/workloads.py, found {len(WORKLOADS)}"


def run_benchmark(base_url: str = DEFAULT_BASE_URL) -> pd.DataFrame:
    """Execute every workload REPEAT_COUNT times, sequentially, and collect one row per execution."""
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

            try:
                report = run_workload(workload_id, base_url=base_url, verbose=False)
                run_id = report["req_id"]
                number_of_steps = len(report["steps"])
                total_latency_ms = report["total_latency_ms"]
                # Sum of each step's own reported tool latency (from
                # tools/client.py's response) - the time spent waiting
                # on the mock server across the whole workload.
                total_tool_wait_ms = sum(s["tool_latency_ms"] for s in report["steps"])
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
                "success": success,
            })

            status = "OK" if success else "FAILED"
            latency_str = f"{total_latency_ms:.3f} ms" if total_latency_ms is not None else "n/a"
            print(f"  {workload_id} rep {repetition}/{REPEAT_COUNT}: {status} ({number_of_steps} steps, {latency_str})")

    return pd.DataFrame(rows)


def print_summary(df: pd.DataFrame) -> None:
    total = len(df)
    successful = int(df["success"].sum())
    failed = total - successful

    print()
    print("=" * 70)
    print("C0 MULTI-STEP BENCHMARK SUMMARY")
    print("=" * 70)
    print(f"Total executions:      {total}")
    print(f"Successful executions: {successful}")
    print(f"Failed executions:     {failed}")
    print()

    ok = df[df["success"]]
    if ok.empty:
        print("No successful executions to summarize.")
        return

    print("Average / median total latency by complexity (ms):")
    stats = ok.groupby("complexity")["total_latency_ms"].agg(mean_latency_ms="mean", median_latency_ms="median", n="count").round(3)
    order = [c for c in ["simple", "medium", "complex"] if c in stats.index]
    print(stats.reindex(order).to_string())
    print()

    print("Average total latency by number of steps (ms):")
    by_steps = ok.groupby("number_of_steps")["total_latency_ms"].mean().round(3)
    print(by_steps.to_string())


def main() -> None:
    parser = argparse.ArgumentParser(description="Run all 12 multi-step workloads x 10 repetitions (C0-style, sequential).")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if OUTPUT_CSV.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing benchmark results at {OUTPUT_CSV}. "
            f"Move, rename, or delete it first if you intend to regenerate this dataset."
        )

    total_planned = len(WORKLOADS) * REPEAT_COUNT
    print(f"Running {len(WORKLOADS)} workloads x {REPEAT_COUNT} repetitions = {total_planned} total executions...\n")

    df = run_benchmark(base_url=args.base_url)
    df.to_csv(OUTPUT_CSV, index=False)

    print_summary(df)
    print(f"\nResults saved to: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
