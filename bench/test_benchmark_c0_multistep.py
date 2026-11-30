"""
Structural validation test for bench/results/c0_multistep.csv, the
output of bench/benchmark_c0_multistep.py.

Not a pytest suite - a plain script:

    python bench/test_benchmark_c0_multistep.py

Does NOT re-run the benchmark (that hits the live mock server, takes a
while, and would trip the "never overwrite" protection on the CSV it
already produced) - it only reads and validates the CSV file's
structure and counts:
  - exactly 120 rows (12 workloads x 10 repetitions)
  - no duplicate run_id
  - no failed executions
  - all 12 workloads represented
  - each workload has exactly 10 repetitions
  - required columns present, and their values consistent with
    bench/workloads.py (complexity, number_of_steps) and sane
    (positive, non-null latencies)
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from bench.workloads import WORKLOADS

CSV_PATH = Path(__file__).resolve().parent / "results" / "c0_multistep.csv"
REQUIRED_COLUMNS = {
    "run_id", "workload_id", "complexity", "repetition",
    "number_of_steps", "total_latency_ms", "total_tool_wait_ms", "success",
}
EXPECTED_WORKLOAD_IDS = {w["workload_id"] for w in WORKLOADS}
REPEAT_COUNT = 10


def main() -> None:
    assert CSV_PATH.exists(), f"No benchmark results at {CSV_PATH}. Run bench/benchmark_c0_multistep.py first."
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

    print(f"\n{checks_passed}/{checks_passed} checks passed.")


if __name__ == "__main__":
    main()
