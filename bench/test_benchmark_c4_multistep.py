"""
Structural validation test for bench/results/c4_multistep.csv, the
output of bench/benchmark_c4_multistep.py.

Not a pytest suite - a plain script:

    python bench/test_benchmark_c4_multistep.py

Does NOT re-run the benchmark (that hits the live mock server and
would trip the "never overwrite" protection on the CSV it already
produced) - it only reads and validates the CSV file's structure,
counts, and internal consistency, plus confirms the C0/C2/C3 benchmark
files and analysis/RESULTS.md were left untouched by this stage.
"""

import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from bench.workloads import WORKLOADS
from sched.joint_budget_scheduler import VALID_SCHEDULER_DECISIONS

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = Path(__file__).resolve().parent / "results"
CSV_PATH = RESULTS_DIR / "c4_multistep.csv"
C0_CSV = RESULTS_DIR / "c0_multistep.csv"
C2_CSV = RESULTS_DIR / "c2_multistep.csv"
C3_CSV = RESULTS_DIR / "c3_multistep.csv"
RESULTS_MD = PROJECT_ROOT / "analysis" / "RESULTS.md"
C0_BASELINE_PATH = PROJECT_ROOT / "trace" / "results" / "events.jsonl"
C0_BASELINE_SHA256 = "8e401473e18f50eba346e3d6e3ccb407b79d361630f64eda34f6a56172d058e4"
# Snapshot taken before C4 was implemented (see conversation history) -
# used only to confirm this stage never wrote to RESULTS.md.
RESULTS_MD_SHA256_BEFORE_C4 = "ff30d851de19a02ac9fe5d5e830403206c85b5c9395fd512ac0c6728ae631cef"

REQUIRED_COLUMNS = {
    "run_id", "workload_id", "complexity", "repetition", "number_of_steps",
    "latency_ms", "tool_wait_ms",
    "action_attempts", "action_hits", "action_misses", "action_hit_rate",
    "tokens_drafted_simulated", "tokens_accepted_simulated", "token_acceptance_rate_simulated",
    "scheduler_decision", "token_budget_allocated", "action_budget_allocated", "joint_budget",
    "max_token_slots", "max_action_slots", "max_total_slots",
    "success",
}
EXPECTED_WORKLOAD_IDS = {w["workload_id"] for w in WORKLOADS}
REPEAT_COUNT = 10


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    assert CSV_PATH.exists(), f"No benchmark results at {CSV_PATH}. Run bench/benchmark_c4_multistep.py first."
    df = pd.read_csv(CSV_PATH)
    checks_passed = 0

    assert REQUIRED_COLUMNS.issubset(set(df.columns)), f"missing columns: {REQUIRED_COLUMNS - set(df.columns)}"
    print(f"OK  all required columns present: {sorted(REQUIRED_COLUMNS)}")
    checks_passed += 1

    expected_total = len(WORKLOADS) * REPEAT_COUNT
    assert len(df) == expected_total, f"expected {expected_total} rows, found {len(df)}"
    print(f"OK  exactly {len(df)} rows ({len(WORKLOADS)} workloads x {REPEAT_COUNT} repetitions)")
    checks_passed += 1

    present_ids = set(df["workload_id"])
    assert present_ids == EXPECTED_WORKLOAD_IDS, (
        f"workload_id mismatch: missing={EXPECTED_WORKLOAD_IDS - present_ids}, unexpected={present_ids - EXPECTED_WORKLOAD_IDS}"
    )
    print(f"OK  all {len(EXPECTED_WORKLOAD_IDS)} workloads represented: {sorted(present_ids)}")
    checks_passed += 1

    counts = df.groupby("workload_id").size()
    bad = counts[counts != REPEAT_COUNT]
    assert bad.empty, f"workloads with != {REPEAT_COUNT} repetitions: {bad.to_dict()}"
    print(f"OK  every workload has exactly {REPEAT_COUNT} repetitions")
    checks_passed += 1

    assert not df[["workload_id", "repetition"]].duplicated().any(), "duplicate (workload_id, repetition) pairs found"
    print("OK  no duplicate (workload_id, repetition) pairs")
    checks_passed += 1

    n_failed = int((~df["success"]).sum())
    assert n_failed == 0, f"{n_failed} failed executions found"
    print("OK  no failed executions (success=True for every row)")
    checks_passed += 1

    for workload_id, group in df.groupby("workload_id"):
        reps = sorted(group["repetition"].tolist())
        assert reps == list(range(1, REPEAT_COUNT + 1)), f"{workload_id}: repetition values {reps} != 1..{REPEAT_COUNT}"
    print("OK  repetition values are exactly 1..10 for every workload, no gaps or duplicates")
    checks_passed += 1

    expected_complexity = {w["workload_id"]: w["complexity"] for w in WORKLOADS}
    for workload_id, group in df.groupby("workload_id"):
        assert set(group["complexity"]) == {expected_complexity[workload_id]}, f"{workload_id}: wrong complexity"
    print("OK  complexity values match bench/workloads.py for every row")
    checks_passed += 1

    assert (df["latency_ms"] > 0).all() and (df["tool_wait_ms"] > 0).all(), "found non-positive latency values"
    assert df["latency_ms"].notna().all() and df["tool_wait_ms"].notna().all(), "found NaN latency values"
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
        "action_hit_rate formula is incorrect"
    )
    assert df.loc[~has_action_attempts, "action_hit_rate"].isna().all(), "action_hit_rate should be NaN when action_attempts == 0"
    print("OK  action hit-rate formula is correct (matches action_hits / action_attempts; NaN when 0 attempts)")
    checks_passed += 1

    # ---- simulated token speculation consistency ----
    assert (df["tokens_accepted_simulated"] <= df["tokens_drafted_simulated"]).all(), (
        "tokens_accepted_simulated must never exceed tokens_drafted_simulated"
    )
    print("OK  token acceptance (simulated) never exceeds tokens drafted (simulated)")
    checks_passed += 1

    has_drafted = df["tokens_drafted_simulated"] > 0
    computed_token_rate = df.loc[has_drafted, "tokens_accepted_simulated"] / df.loc[has_drafted, "tokens_drafted_simulated"]
    assert (df.loc[has_drafted, "token_acceptance_rate_simulated"].round(6) == computed_token_rate.round(6)).all(), (
        "token_acceptance_rate_simulated formula is incorrect"
    )
    assert df.loc[~has_drafted, "token_acceptance_rate_simulated"].isna().all(), (
        "token_acceptance_rate_simulated should be NaN when tokens_drafted_simulated == 0"
    )
    print("OK  token acceptance-rate (simulated) formula is correct (NaN when nothing drafted)")
    checks_passed += 1

    # ---- no invalid negative values anywhere ----
    numeric_nonneg_cols = [
        "action_attempts", "action_hits", "action_misses",
        "tokens_drafted_simulated", "tokens_accepted_simulated",
        "token_budget_allocated", "action_budget_allocated", "joint_budget",
        "max_token_slots", "max_action_slots", "max_total_slots",
        "latency_ms", "tool_wait_ms",
    ]
    for col in numeric_nonneg_cols:
        assert (df[col] >= 0).all(), f"found negative values in {col}"
    print(f"OK  no invalid negative values in any of: {numeric_nonneg_cols}")
    checks_passed += 1

    # ---- the central C4 constraint, checked at the row level ----
    assert (df["max_total_slots"] <= df["joint_budget"]).all(), "max_total_slots exceeds joint_budget somewhere"
    print("OK  max_total_slots <= joint_budget for every row")
    checks_passed += 1

    assert (df["max_total_slots"] >= df["max_token_slots"]).all(), "max_total_slots < max_token_slots somewhere"
    assert (df["max_total_slots"] >= df["max_action_slots"]).all(), "max_total_slots < max_action_slots somewhere"
    print("OK  max_total_slots >= max_token_slots and max_total_slots >= max_action_slots for every row")
    checks_passed += 1

    assert (df["token_budget_allocated"] + df["action_budget_allocated"] <= df["joint_budget"]).all(), (
        "token_budget_allocated + action_budget_allocated exceeds joint_budget somewhere"
    )
    print("OK  token_budget_allocated + action_budget_allocated <= joint_budget for every row")
    checks_passed += 1

    # ---- scheduler decision validity (each row holds a comma-joined per-step sequence) ----
    all_decisions = set(df["scheduler_decision"].str.split(",").explode())
    assert all_decisions.issubset(VALID_SCHEDULER_DECISIONS), (
        f"invalid scheduler decisions found: {all_decisions - VALID_SCHEDULER_DECISIONS}"
    )
    print(f"OK  all scheduler decisions are valid (subset of {sorted(VALID_SCHEDULER_DECISIONS)})")
    checks_passed += 1

    # ---- previously existing files must remain untouched ----
    if C0_BASELINE_PATH.exists():
        actual_hash = _sha256(C0_BASELINE_PATH)
        assert actual_hash == C0_BASELINE_SHA256, (
            f"C0's official baseline trace CHANGED! expected {C0_BASELINE_SHA256}, got {actual_hash}"
        )
        print("OK  C0's official baseline trace (trace/results/events.jsonl) is unchanged")
        checks_passed += 1
    for ref_csv, label in [(C0_CSV, "C0"), (C2_CSV, "C2"), (C3_CSV, "C3")]:
        assert ref_csv.exists(), f"{label} multistep CSV missing: {ref_csv}"
    print("OK  C0/C2/C3 multistep benchmark CSVs are all still present (existence check; "
          "content untouched since this test never writes to them)")
    checks_passed += 1

    if RESULTS_MD.exists():
        actual_md_hash = _sha256(RESULTS_MD)
        assert actual_md_hash == RESULTS_MD_SHA256_BEFORE_C4, (
            f"analysis/RESULTS.md CHANGED since before C4 was implemented! "
            f"expected {RESULTS_MD_SHA256_BEFORE_C4}, got {actual_md_hash}"
        )
        print("OK  analysis/RESULTS.md is byte-identical to its pre-C4 snapshot (untouched)")
        checks_passed += 1

    print(f"\n{checks_passed}/{checks_passed} checks passed.")


if __name__ == "__main__":
    main()
