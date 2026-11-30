"""
Structural validation test for bench/results/c2_multistep.csv, the
output of bench/benchmark_c2_multistep.py.

Not a pytest suite - a plain script:

    python bench/test_benchmark_c2_multistep.py

Does NOT re-run the benchmark (that hits the live mock server and
would trip the "never overwrite" protection on the CSV it already
produced) - it only reads and validates the CSV file's structure and
counts:
  - exactly 120 rows (12 workloads x 10 repetitions)
  - all 12 workloads represented, each with exactly 10 repetitions
  - zero failed executions
  - no duplicate run_id
  - required columns present, consistent with bench/workloads.py
    (complexity, number_of_steps), and internally consistent
    (speculative_hits + speculative_misses == speculative_attempts;
    hit_rate matches hits/attempts; max_slots_used is 1 or 2, never
    more)

Does NOT compare this dataset against bench/results/c0_multistep.csv -
that comparison is separate, future work (see
bench/benchmark_c2_multistep.py's own note on this).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from bench.workloads import WORKLOADS

CSV_PATH = Path(__file__).resolve().parent / "results" / "c2_multistep.csv"
REQUIRED_COLUMNS = {
    "run_id", "workload_id", "complexity", "repetition", "number_of_steps",
    "total_latency_ms", "total_tool_wait_ms",
    "speculative_attempts", "speculative_hits", "speculative_misses", "hit_rate",
    "max_slots_used", "success",
}
EXPECTED_WORKLOAD_IDS = {w["workload_id"] for w in WORKLOADS}
REPEAT_COUNT = 10


def main() -> None:
    assert CSV_PATH.exists(), f"No benchmark results at {CSV_PATH}. Run bench/benchmark_c2_multistep.py first."
    df = pd.read_csv(CSV_PATH)
    checks_passed = 0

    assert REQUIRED_COLUMNS.issubset(set(df.columns)), f"missing columns: {REQUIRED_COLUMNS - set(df.columns)}"
    print(f"OK  all required columns present: {sorted(REQUIRED_COLUMNS)}")
    checks_passed += 1

    expected_total = len(WORKLOADS) * REPEAT_COUNT
    assert len(df) == expected_total, f"expected {expected_total} rows, found {len(df)}"
    print(f"OK  exactly {len(df)} rows ({len(WORKLOADS)} workloads x {REPEAT_COUNT} repetitions)")
    checks_passed += 1

    assert df["run_id"].is_unique, f"duplicate run_id values: {df['run_id'][df['run_id'].duplicated()].tolist()}"
    print("OK  no duplicate run_id values")
    checks_passed += 1

    n_failed = int((~df["success"]).sum())
    assert n_failed == 0, f"{n_failed} failed executions found"
    print("OK  no failed executions (success=True for every row)")
    checks_passed += 1

    present_ids = set(df["workload_id"])
    assert present_ids == EXPECTED_WORKLOAD_IDS, (
        f"workload_id mismatch: missing={EXPECTED_WORKLOAD_IDS - present_ids}, "
        f"unexpected={present_ids - EXPECTED_WORKLOAD_IDS}"
    )
    print(f"OK  all {len(EXPECTED_WORKLOAD_IDS)} workloads represented: {sorted(present_ids)}")
    checks_passed += 1

    counts = df.groupby("workload_id").size()
    bad = counts[counts != REPEAT_COUNT]
    assert bad.empty, f"workloads with != {REPEAT_COUNT} repetitions: {bad.to_dict()}"
    print(f"OK  every workload has exactly {REPEAT_COUNT} repetitions")
    checks_passed += 1

    for workload_id, group in df.groupby("workload_id"):
        reps = sorted(group["repetition"].tolist())
        assert reps == list(range(1, REPEAT_COUNT + 1)), f"{workload_id}: repetition values {reps} != 1..{REPEAT_COUNT}"
    print("OK  repetition values are exactly 1..10 for every workload, no gaps or duplicates")
    checks_passed += 1

    expected_complexity = {w["workload_id"]: w["complexity"] for w in WORKLOADS}
    for workload_id, group in df.groupby("workload_id"):
        complexities = set(group["complexity"])
        assert complexities == {expected_complexity[workload_id]}, (
            f"{workload_id}: inconsistent/wrong complexity values {complexities}"
        )
    print("OK  complexity values match bench/workloads.py for every row")
    checks_passed += 1

    expected_steps = {w["workload_id"]: len(w["expected_tools"]) for w in WORKLOADS}
    for workload_id, group in df.groupby("workload_id"):
        steps = set(group["number_of_steps"])
        assert steps == {expected_steps[workload_id]}, (
            f"{workload_id}: inconsistent/wrong number_of_steps {steps}, expected {expected_steps[workload_id]}"
        )
    print("OK  number_of_steps matches bench/workloads.py's expected_tools length for every row")
    checks_passed += 1

    assert (df["total_latency_ms"] > 0).all(), "found non-positive total_latency_ms"
    assert (df["total_tool_wait_ms"] > 0).all(), "found non-positive total_tool_wait_ms"
    assert df["total_latency_ms"].notna().all() and df["total_tool_wait_ms"].notna().all(), "found NaN latency values"
    print("OK  all latency values are positive and present")
    checks_passed += 1

    # speculation-specific consistency checks
    assert (df["speculative_hits"] + df["speculative_misses"] == df["speculative_attempts"]).all(), (
        "speculative_hits + speculative_misses must equal speculative_attempts for every row"
    )
    print("OK  speculative_hits + speculative_misses == speculative_attempts for every row")
    checks_passed += 1

    has_attempts = df["speculative_attempts"] > 0
    computed_hit_rate = df.loc[has_attempts, "speculative_hits"] / df.loc[has_attempts, "speculative_attempts"]
    assert (df.loc[has_attempts, "hit_rate"].round(6) == computed_hit_rate.round(6)).all(), (
        "hit_rate does not match speculative_hits / speculative_attempts"
    )
    assert df.loc[~has_attempts, "hit_rate"].isna().all(), "hit_rate should be NaN when speculative_attempts == 0"
    print("OK  hit_rate is consistent with speculative_hits / speculative_attempts (NaN when no attempts)")
    checks_passed += 1

    assert df["max_slots_used"].isin([1, 2]).all(), (
        f"max_slots_used must be 1 or 2 for every row, found values: {sorted(df['max_slots_used'].unique())}"
    )
    print("OK  max_slots_used is 1 or 2 for every row (never more - only one speculative tool at a time)")
    checks_passed += 1

    assert (df["speculative_attempts"] >= 0).all() and (df["speculative_attempts"] <= df["number_of_steps"]).all(), (
        "speculative_attempts must be between 0 and number_of_steps"
    )
    print("OK  speculative_attempts is within [0, number_of_steps] for every row")
    checks_passed += 1

    print(f"\n{checks_passed}/{checks_passed} checks passed.")


if __name__ == "__main__":
    main()
