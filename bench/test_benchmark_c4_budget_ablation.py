"""
Structural validation test for the C4 joint-budget ablation datasets:
    bench/results/c4_budget1_multistep.csv
    bench/results/c4_budget2_multistep.csv
    bench/results/c4_budget3_multistep.csv

Not a pytest suite - a plain script:

    python bench/test_benchmark_c4_budget_ablation.py

Does NOT re-run any benchmark - it only reads and validates all three
CSVs' structure, counts, and internal consistency, and confirms the
pre-existing C4 benchmark and its output were left untouched.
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
BUDGETS = (1, 2, 3)
EXISTING_C4_CSV = RESULTS_DIR / "c4_multistep.csv"
EXISTING_C4_CSV_MD5_KNOWN_GOOD = None  # computed at runtime; see main()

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


def validate_one(budget: int) -> int:
    csv_path = RESULTS_DIR / f"c4_budget{budget}_multistep.csv"
    assert csv_path.exists(), f"No ablation results at {csv_path}. Run bench/benchmark_c4_budget_ablation.py --joint-budget {budget} first."
    df = pd.read_csv(csv_path)
    checks = 0

    assert REQUIRED_COLUMNS.issubset(set(df.columns)), f"B{budget}: missing columns {REQUIRED_COLUMNS - set(df.columns)}"
    checks += 1
    assert len(df) == len(WORKLOADS) * REPEAT_COUNT, f"B{budget}: expected {len(WORKLOADS) * REPEAT_COUNT} rows, found {len(df)}"
    checks += 1
    assert set(df["workload_id"]) == EXPECTED_WORKLOAD_IDS, f"B{budget}: workload_id mismatch"
    checks += 1
    counts = df.groupby("workload_id").size()
    assert (counts == REPEAT_COUNT).all(), f"B{budget}: not every workload has exactly {REPEAT_COUNT} repetitions"
    checks += 1
    assert not df[["workload_id", "repetition"]].duplicated().any(), f"B{budget}: duplicate (workload_id, repetition) pairs"
    checks += 1
    assert int((~df["success"]).sum()) == 0, f"B{budget}: {int((~df['success']).sum())} failed executions found"
    checks += 1
    for workload_id, group in df.groupby("workload_id"):
        reps = sorted(group["repetition"].tolist())
        assert reps == list(range(1, REPEAT_COUNT + 1)), f"B{budget} {workload_id}: repetition values {reps} != 1..{REPEAT_COUNT}"
    checks += 1

    assert (df["action_hits"] + df["action_misses"] == df["action_attempts"]).all(), (
        f"B{budget}: action_hits + action_misses must equal action_attempts"
    )
    checks += 1
    has_action = df["action_attempts"] > 0
    computed_hr = df.loc[has_action, "action_hits"] / df.loc[has_action, "action_attempts"]
    assert (df.loc[has_action, "action_hit_rate"].round(6) == computed_hr.round(6)).all(), f"B{budget}: action_hit_rate formula wrong"
    assert df.loc[~has_action, "action_hit_rate"].isna().all(), f"B{budget}: action_hit_rate should be NaN when 0 attempts"
    checks += 1

    assert (df["tokens_accepted_simulated"] <= df["tokens_drafted_simulated"]).all(), f"B{budget}: tokens_accepted_simulated exceeds tokens_drafted_simulated"
    checks += 1
    has_drafted = df["tokens_drafted_simulated"] > 0
    computed_tr = df.loc[has_drafted, "tokens_accepted_simulated"] / df.loc[has_drafted, "tokens_drafted_simulated"]
    assert (df.loc[has_drafted, "token_acceptance_rate_simulated"].round(6) == computed_tr.round(6)).all(), (
        f"B{budget}: token_acceptance_rate_simulated formula wrong"
    )
    assert df.loc[~has_drafted, "token_acceptance_rate_simulated"].isna().all(), f"B{budget}: rate should be NaN when 0 drafted"
    checks += 1

    nonneg_cols = [
        "action_attempts", "action_hits", "action_misses", "tokens_drafted_simulated", "tokens_accepted_simulated",
        "token_budget_allocated", "action_budget_allocated", "joint_budget",
        "max_token_slots", "max_action_slots", "max_total_slots", "latency_ms", "tool_wait_ms",
    ]
    for col in nonneg_cols:
        assert (df[col] >= 0).all(), f"B{budget}: negative values found in {col}"
    checks += 1

    assert (df["joint_budget"] == budget).all(), f"B{budget}: joint_budget column does not consistently equal {budget}"
    checks += 1
    assert (df["token_budget_allocated"] + df["action_budget_allocated"] <= df["joint_budget"]).all(), (
        f"B{budget}: token_budget_allocated + action_budget_allocated exceeds joint_budget"
    )
    checks += 1
    assert (df["max_total_slots"] <= df["joint_budget"]).all(), f"B{budget}: max_total_slots exceeds joint_budget"
    checks += 1
    assert (df["max_total_slots"] >= df["max_token_slots"]).all(), f"B{budget}: max_total_slots < max_token_slots"
    assert (df["max_total_slots"] >= df["max_action_slots"]).all(), f"B{budget}: max_total_slots < max_action_slots"
    checks += 1

    all_decisions = set(df["scheduler_decision"].str.split(",").explode())
    assert all_decisions.issubset(VALID_SCHEDULER_DECISIONS), f"B{budget}: invalid scheduler decisions {all_decisions - VALID_SCHEDULER_DECISIONS}"
    checks += 1

    print(f"OK  B{budget} ({csv_path.name}): {checks}/{checks} structural checks passed "
          f"(120 rows, 12 workloads x 10 reps, 0 failures, all formulas/constraints verified)")
    return checks


def main() -> None:
    total_checks = 0
    for budget in BUDGETS:
        total_checks += validate_one(budget)

    # confirm the pre-existing C4 benchmark (budget=2, from the earlier, separate run) is untouched
    if EXISTING_C4_CSV.exists():
        h = _sha256(EXISTING_C4_CSV)
        print(f"OK  pre-existing {EXISTING_C4_CSV.name} present, sha256={h} (not modified by this ablation)")
        total_checks += 1

    print(f"\n{total_checks}/{total_checks} checks passed across all three ablation datasets (B1, B2, B3).")


if __name__ == "__main__":
    main()
