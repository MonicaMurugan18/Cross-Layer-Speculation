"""
Structural validation test for bench/results/c3_multistep.csv, the
output of bench/benchmark_c3_multistep.py.

Not a pytest suite - a plain script:

    python bench/test_benchmark_c3_multistep.py

Does NOT re-run the benchmark (that hits the live mock server and
would trip the "never overwrite" protection on the CSV it already
produced) - it only reads and validates the CSV file's structure,
counts, and internal consistency:
  - exactly 120 rows (12 workloads x 10 repetitions)
  - all 12 workloads represented, each with exactly 10 repetitions
  - no duplicate run_id
  - zero failed executions
  - action_hits + action_misses == action_attempts
  - tokens_accepted_simulated <= tokens_drafted_simulated
  - action_hit_rate and token_acceptance_rate_simulated are
    mathematically correct given the raw counts (NaN when there were
    zero attempts/drafts)
  - slot values (max_token_slots, max_action_slots, max_total_slots)
    are each 0/1/2 as appropriate, and max_total_slots is consistent
    with the other two (never exceeds their sum, never below either)

Does NOT compare this dataset against C0 or C2 - that is separate,
future work.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from bench.workloads import WORKLOADS

CSV_PATH = Path(__file__).resolve().parent / "results" / "c3_multistep.csv"
REQUIRED_COLUMNS = {
    "run_id", "workload_id", "complexity", "repetition", "number_of_steps",
    "total_latency_ms", "total_tool_wait_ms",
    "action_attempts", "action_hits", "action_misses", "action_hit_rate",
    "token_attempts_simulated", "tokens_drafted_simulated", "tokens_accepted_simulated",
    "token_acceptance_rate_simulated",
    "max_token_slots", "max_action_slots", "max_total_slots",
    "success",
}
EXPECTED_WORKLOAD_IDS = {w["workload_id"] for w in WORKLOADS}
REPEAT_COUNT = 10


def main() -> None:
    assert CSV_PATH.exists(), f"No benchmark results at {CSV_PATH}. Run bench/benchmark_c3_multistep.py first."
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
        assert complexities == {expected_complexity[workload_id]}, f"{workload_id}: wrong complexity values {complexities}"
    print("OK  complexity values match bench/workloads.py for every row")
    checks_passed += 1

    expected_steps = {w["workload_id"]: len(w["expected_tools"]) for w in WORKLOADS}
    for workload_id, group in df.groupby("workload_id"):
        steps = set(group["number_of_steps"])
        assert steps == {expected_steps[workload_id]}, f"{workload_id}: wrong number_of_steps {steps}"
    print("OK  number_of_steps matches bench/workloads.py's expected_tools length for every row")
    checks_passed += 1

    assert (df["total_latency_ms"] > 0).all(), "found non-positive total_latency_ms"
    assert (df["total_tool_wait_ms"] > 0).all(), "found non-positive total_tool_wait_ms"
    assert df["total_latency_ms"].notna().all() and df["total_tool_wait_ms"].notna().all(), "found NaN latency values"
    print("OK  all latency values are positive and present")
    checks_passed += 1

    # ---- action speculation consistency ----
    assert (df["action_hits"] + df["action_misses"] == df["action_attempts"]).all(), (
        "action_hits + action_misses must equal action_attempts for every row"
    )
    print("OK  action_hits + action_misses == action_attempts for every row")
    checks_passed += 1

    has_action_attempts = df["action_attempts"] > 0
    computed_action_hit_rate = df.loc[has_action_attempts, "action_hits"] / df.loc[has_action_attempts, "action_attempts"]
    assert (df.loc[has_action_attempts, "action_hit_rate"].round(6) == computed_action_hit_rate.round(6)).all(), (
        "action_hit_rate does not match action_hits / action_attempts"
    )
    assert df.loc[~has_action_attempts, "action_hit_rate"].isna().all(), "action_hit_rate should be NaN when action_attempts == 0"
    print("OK  action_hit_rate is mathematically correct (matches action_hits / action_attempts; NaN when 0 attempts)")
    checks_passed += 1

    # ---- simulated token speculation consistency ----
    assert (df["tokens_accepted_simulated"] <= df["tokens_drafted_simulated"]).all(), (
        "tokens_accepted_simulated must never exceed tokens_drafted_simulated"
    )
    print("OK  tokens_accepted_simulated <= tokens_drafted_simulated for every row")
    checks_passed += 1

    has_drafted = df["tokens_drafted_simulated"] > 0
    computed_token_rate = df.loc[has_drafted, "tokens_accepted_simulated"] / df.loc[has_drafted, "tokens_drafted_simulated"]
    assert (df.loc[has_drafted, "token_acceptance_rate_simulated"].round(6) == computed_token_rate.round(6)).all(), (
        "token_acceptance_rate_simulated does not match tokens_accepted_simulated / tokens_drafted_simulated"
    )
    assert df.loc[~has_drafted, "token_acceptance_rate_simulated"].isna().all(), (
        "token_acceptance_rate_simulated should be NaN when tokens_drafted_simulated == 0"
    )
    print("OK  token_acceptance_rate_simulated is mathematically correct (NaN when nothing drafted)")
    checks_passed += 1

    # ---- resource slot validity and consistency ----
    for col in ("max_token_slots", "max_action_slots"):
        assert df[col].isin([0, 1]).all(), f"{col} must be 0 or 1 for every row, found {sorted(df[col].unique())}"
    assert df["max_total_slots"].isin([0, 1, 2]).all(), (
        f"max_total_slots must be 0, 1, or 2 for every row, found {sorted(df['max_total_slots'].unique())}"
    )
    print("OK  max_token_slots and max_action_slots are 0/1, max_total_slots is 0/1/2 for every row")
    checks_passed += 1

    assert (df["max_total_slots"] <= df["max_token_slots"] + df["max_action_slots"]).all(), (
        "max_total_slots must never exceed max_token_slots + max_action_slots"
    )
    assert (df["max_total_slots"] >= df[["max_token_slots", "max_action_slots"]].max(axis=1)).all(), (
        "max_total_slots must be at least as large as each of max_token_slots and max_action_slots"
    )
    print("OK  max_total_slots is consistent with max_token_slots and max_action_slots for every row")
    checks_passed += 1

    print(f"\n{checks_passed}/{checks_passed} checks passed.")


if __name__ == "__main__":
    main()
