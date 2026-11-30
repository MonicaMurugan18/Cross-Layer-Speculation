"""
Multi-step C3 (independent action + simulated token speculation) benchmark.

Runs the SAME 12 workloads from bench/workloads.py, 10 times each
(120 total executions), through bench/run_workload_c3.py, exactly
mirroring bench/benchmark_c0_multistep.py's and
bench/benchmark_c2_multistep.py's structure and repetition count so
all three datasets are collected under matching conditions.

IMPORTANT: every "token_*_simulated" field this script records comes
from spec/token_predictor.py's deterministic, template-based drafter -
NOT a real language model and NOT real speculative decoding. Real
token-level speculative decoding needs the later NVIDIA GPU
environment this local project does not have. These fields describe a
local SIMULATION only; do not read them as real LLM measurements.

This script ONLY produces the C3 dataset
(bench/results/c3_multistep.csv). It does NOT compare C3 against C0 or
C2 - that is separate, later work, once all three datasets exist under
matching conditions. The mock server's tool latency is randomized per
call (unseeded, by design), so any such comparison needs a proper
matched-pairs analysis (see analysis/analyze_c0_vs_c2.py for the
pattern used for the earlier C0-vs-C2 comparison), not a raw mean-vs-mean
read of independent runs.

Does not modify runtime/, tools/, spec/, trace/logger.py,
bench/run_workload.py, bench/run_workload_c2.py,
bench/run_workload_c3.py, any existing benchmark CSV, or
analysis/RESULTS.md - it only calls the existing, unmodified
run_workload_c3().

Run:
    python bench/benchmark_c3_multistep.py
    python bench/benchmark_c3_multistep.py --base-url http://127.0.0.1:8000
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

from bench.run_workload_c3 import run_workload_c3, DEFAULT_BASE_URL
from bench.workloads import WORKLOADS

# No random choices are made by this script itself - set defensively,
# same as the C0 and C2 multi-step benchmark scripts.
random.seed(42)

REPEAT_COUNT = 10
# The C0 and C2 multi-step benchmarks were both run against a server
# reporting this profile - matched here so all three datasets are
# collected under the same latency conditions.
EXPECTED_LATENCY_PROFILE = "slow"

RESULTS_DIR = Path(__file__).resolve().parent / "results"
OUTPUT_CSV = RESULTS_DIR / "c3_multistep.csv"
C0_REFERENCE_CSV = RESULTS_DIR / "c0_multistep.csv"  # read-only reference, never written here
C2_REFERENCE_CSV = RESULTS_DIR / "c2_multistep.csv"  # read-only reference, never written here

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
            f"Server at {base_url} is running latency_profile={actual!r}, but the C0 and C2 multi-step "
            f"benchmarks were both run under {EXPECTED_LATENCY_PROFILE!r}. Start a server with "
            f"--latency-profile {EXPECTED_LATENCY_PROFILE} so all three datasets are comparable."
        )
    print(f"Server latency_profile confirmed: {actual!r} (matches the C0 and C2 multi-step benchmarks)")


def run_benchmark(base_url: str = DEFAULT_BASE_URL) -> pd.DataFrame:
    """Execute every workload REPEAT_COUNT times through the C3 runner and collect one row per execution."""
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
            action_attempts = action_hits = action_misses = None
            action_hit_rate = None
            token_attempts_simulated = tokens_drafted_simulated = tokens_accepted_simulated = None
            token_acceptance_rate_simulated = None
            max_token_slots = max_action_slots = max_total_slots = None

            try:
                report = run_workload_c3(workload_id, base_url=base_url, verbose=False)
                run_id = report["req_id"]
                steps = report["steps"]
                number_of_steps = len(steps)
                total_latency_ms = report["total_latency_ms"]
                total_tool_wait_ms = sum(s["tool_latency_ms"] for s in steps)

                action_attempts = sum(1 for s in steps if s["action_speculation_started"])
                action_hits = sum(1 for s in steps if s["hit_or_miss"] == "hit")
                action_misses = sum(1 for s in steps if s["hit_or_miss"] == "miss")
                action_hit_rate = (action_hits / action_attempts) if action_attempts > 0 else float("nan")

                # SIMULATED token-speculation quantities (spec/token_predictor.py's deterministic
                # template drafter) - never real LLM measurements. See module docstring.
                token_attempts_simulated = sum(1 for s in steps if s["token_slots"] == 1)
                tokens_drafted_simulated = sum(s["tokens_drafted"] for s in steps)
                tokens_accepted_simulated = sum(s["tokens_accepted"] for s in steps)
                token_acceptance_rate_simulated = (
                    (tokens_accepted_simulated / tokens_drafted_simulated) if tokens_drafted_simulated > 0 else float("nan")
                )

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
                "total_latency_ms": total_latency_ms,
                "total_tool_wait_ms": total_tool_wait_ms,
                "action_attempts": action_attempts,
                "action_hits": action_hits,
                "action_misses": action_misses,
                "action_hit_rate": action_hit_rate,
                "token_attempts_simulated": token_attempts_simulated,
                "tokens_drafted_simulated": tokens_drafted_simulated,
                "tokens_accepted_simulated": tokens_accepted_simulated,
                "token_acceptance_rate_simulated": token_acceptance_rate_simulated,
                "max_token_slots": max_token_slots,
                "max_action_slots": max_action_slots,
                "max_total_slots": max_total_slots,
                "success": success,
            })

            status = "OK" if success else "FAILED"
            latency_str = f"{total_latency_ms:.3f} ms" if total_latency_ms is not None else "n/a"
            spec_str = f"action={action_hits}H/{action_misses}M tok(sim)={tokens_accepted_simulated}/{tokens_drafted_simulated}" if success else "n/a"
            print(f"  {workload_id} rep {repetition}/{REPEAT_COUNT}: {status} ({number_of_steps} steps, {latency_str}, {spec_str})")

    return pd.DataFrame(rows)


def verify(df: pd.DataFrame) -> None:
    """Structural self-check before declaring the run complete (see also bench/test_benchmark_c3_multistep.py)."""
    assert len(df) == 120, f"expected 120 rows, found {len(df)}"
    assert df["workload_id"].nunique() == 12, f"expected 12 workloads, found {df['workload_id'].nunique()}"
    counts = df.groupby("workload_id").size()
    assert (counts == REPEAT_COUNT).all(), f"not every workload has exactly {REPEAT_COUNT} repetitions: {counts.to_dict()}"
    assert int((~df["success"]).sum()) == 0, f"{int((~df['success']).sum())} failed executions found"
    assert df["run_id"].is_unique, "duplicate run_id values found"
    print("Self-check passed: 120 rows, 12 workloads, 10 repetitions each, zero failures, no duplicate run_id.")


def _fmt_pct(x: float) -> str:
    return "n/a" if pd.isna(x) else f"{x * 100:.1f}%"


def print_summary(df: pd.DataFrame, group_col: str, title: str) -> None:
    print()
    print("=" * 100)
    print(title)
    print("=" * 100)
    agg = df.groupby(group_col).agg(
        n=("run_id", "count"),
        mean_latency_ms=("total_latency_ms", "mean"),
        median_latency_ms=("total_latency_ms", "median"),
        mean_action_hit_rate=("action_hit_rate", "mean"),
        mean_token_acceptance_rate_simulated=("token_acceptance_rate_simulated", "mean"),
    ).round(3)
    print(agg.to_string())


def print_summary_by_action_status(df: pd.DataFrame) -> None:
    def status(row) -> str:
        if row["action_attempts"] == 0:
            return "no_attempts"
        if row["action_misses"] == 0:
            return "all_hits"
        if row["action_hits"] == 0:
            return "all_misses"
        return "mixed"

    df = df.copy()
    df["action_status"] = df.apply(status, axis=1)
    print_summary(df, "action_status", "SUMMARY BY ACTION HIT/MISS STATUS")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run all 12 multi-step workloads x 10 repetitions through the C3 runner (independent action + simulated token speculation).")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if OUTPUT_CSV.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing benchmark results at {OUTPUT_CSV}. "
            f"Move, rename, or delete it first if you intend to regenerate this dataset."
        )
    for ref in (C0_REFERENCE_CSV, C2_REFERENCE_CSV):
        if not ref.exists():
            print(f"NOTE: {ref} not found - this script does not require it, but a later formal comparison will.")

    _check_latency_profile(args.base_url)

    total_planned = len(WORKLOADS) * REPEAT_COUNT
    print(f"Running {len(WORKLOADS)} workloads x {REPEAT_COUNT} repetitions = {total_planned} total executions "
          f"through the C3 runner...\n")

    df = run_benchmark(base_url=args.base_url)
    verify(df)
    df.to_csv(OUTPUT_CSV, index=False)

    total = len(df)
    successful = int(df["success"].sum())
    print()
    print("=" * 100)
    print("C3 MULTI-STEP BENCHMARK - OVERALL")
    print("=" * 100)
    print(f"Total executions:      {total}")
    print(f"Successful executions: {successful}")
    print(f"Failed executions:     {total - successful}")

    print_summary(df, "complexity", "SUMMARY BY COMPLEXITY")
    print_summary(df, "workload_id", "SUMMARY BY WORKLOAD")
    print_summary_by_action_status(df)

    print(f"\nResults saved to: {OUTPUT_CSV}")
    print("\nNOTE: this script only creates the C3 dataset. It does not compare C3 against C0 or C2 -")
    print("that formal, matched comparison is separate future work. All token_*_simulated fields are")
    print("from a deterministic local SIMULATION (spec/token_predictor.py), never real LLM speculative")
    print("decoding measurements.")


if __name__ == "__main__":
    main()
