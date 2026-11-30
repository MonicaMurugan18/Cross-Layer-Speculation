"""
Analysis for the controlled, blocked benchmark
(benchmark/run_controlled_benchmark.py) - strengthens (does not
replace) analysis/analyze_benchmark.py's earlier results.

Reads the "controlled_" prefixed trace + report files for C0-C4 across
fast/medium/slow, each with n=100 requests (10 controlled queries x 10
repetitions), including 20 genuine high-confidence action-MISS
observations per (config, profile) - the previous benchmark's query
set had none, so rollback cost and wasted-speculative-call behavior
were unmeasurable there.

Reports the same core metrics as before (latency, action hit rate,
token acceptance/full-accept, rollback counts, C4 budget utilization),
PLUS two things the previous benchmark could not measure or attempt:
  - rollback cost: the mean total-latency difference between MISS and
    HIT requests, within each configuration (uses the miss cases the
    controlled query set adds).
  - a PAIRED t-test alongside the earlier unpaired (Welch) one, using
    the block structure (every configuration ran the identical
    (profile, repetition, query) sequence) to remove per-query
    variance from the comparison - then reports directly whether this
    changes the statistical conclusion from the previous benchmark
    (which found no significant C4 vs. C3/C0 latency difference).

Run:
    python analysis/analyze_controlled_benchmark.py
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TRACE_DIR = PROJECT_ROOT / "trace" / "results"
RESULTS_DIR = PROJECT_ROOT / "analysis" / "results"
REQUESTS_CSV = RESULTS_DIR / "controlled_benchmark_requests.csv"
SUMMARY_CSV = RESULTS_DIR / "controlled_benchmark_summary.csv"
COMPARISON_CSV = RESULTS_DIR / "controlled_benchmark_comparison.csv"

C0_BASELINE_PATH = TRACE_DIR / "events.jsonl"
PROFILES = ["fast", "medium", "slow"]

# tag -> (label, kind). kind says which speculative outcomes that
# configuration's report dicts contain.
TAGS = {
    "c0": ("C0_controlled", "none"),
    "c1": ("C1_token_only", "token"),
    "c2": ("C2_action_only", "action"),
    "c3": ("C3_naive_both", "both"),
    "c4": ("C4_scheduled", "both"),
}
MISS_QUERY_INDICES = {8, 9}  # positions of the two validated high-confidence MISS queries in CONTROLLED_QUERIES


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_events(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"No trace file at {path}. Run benchmark/run_controlled_benchmark.py first.")
    return pd.read_json(path, lines=True)


def load_reports(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").strip().splitlines()]
    return pd.DataFrame(rows)


def build_timing_table(events_df: pd.DataFrame) -> pd.DataFrame:
    per_request = events_df.groupby("req_id").agg(t_start_ms=("t_start_ms", "min"), t_end_ms=("t_end_ms", "max"))
    per_request["total_latency_ms"] = per_request["t_end_ms"] - per_request["t_start_ms"]

    tool_wait_ms = events_df[events_df["phase"] == "tool_wait"].groupby("req_id")["duration_ms"].sum()
    per_request["tool_wait_ms"] = tool_wait_ms.reindex(per_request.index).fillna(0.0)

    spec_ms = events_df[events_df["phase"].isin(["draft", "verify", "rollback"])].groupby("req_id")["duration_ms"].sum()
    per_request["speculation_overhead_ms"] = spec_ms.reindex(per_request.index).fillna(0.0)

    return per_request.reset_index()


def build_per_request_table(tag: str, profile: str) -> pd.DataFrame:
    label, kind = TAGS[tag]
    events_df = load_events(TRACE_DIR / f"controlled_{tag}_{profile}_events.jsonl")
    reports_df = load_reports(TRACE_DIR / f"controlled_{tag}_reports_{profile}.jsonl")

    timing = build_timing_table(events_df)
    reports_df = reports_df.drop(columns=["total_latency_ms", "tool_latency_ms"], errors="ignore")
    per_request = timing.merge(reports_df, on="req_id", how="left", validate="one_to_one")

    if kind in ("action", "both"):
        per_request["action_hit"] = per_request["action_hit"].astype(bool)
    if kind in ("token", "both"):
        per_request["tokens_drafted"] = per_request["draft_tokens"].apply(len)
        per_request["token_full_accept"] = per_request["token_full_accept"].astype(bool)

    per_request["config"] = label
    per_request["profile"] = profile
    per_request["is_miss_query"] = per_request["_block_query_index"].isin(MISS_QUERY_INDICES)
    return per_request


def welch_t_test(sample_a: pd.Series, sample_b: pd.Series) -> dict:
    """Unpaired, unequal-variance two-sample t-test (see analyze_benchmark.py for the same helper)."""
    a, b = np.asarray(sample_a, dtype=float), np.asarray(sample_b, dtype=float)
    n_a, n_b = len(a), len(b)
    var_a, var_b = a.var(ddof=1), b.var(ddof=1)
    se = np.sqrt(var_a / n_a + var_b / n_b)
    delta = a.mean() - b.mean()
    t_stat = delta / se if se > 0 else float("nan")
    df_welch = (var_a / n_a + var_b / n_b) ** 2 / ((var_a / n_a) ** 2 / (n_a - 1) + (var_b / n_b) ** 2 / (n_b - 1))
    return {"n_a": n_a, "n_b": n_b, "delta_ms": delta, "se_ms": se, "t_stat": t_stat, "df": df_welch,
            "significant_at_p05": abs(t_stat) >= 2.0}


def paired_t_test(per_request_a: pd.DataFrame, per_request_b: pd.DataFrame, metric: str = "total_latency_ms") -> dict:
    """
    Paired t-test on per-block deltas: both configs ran the IDENTICAL
    (repetition, query) sequence (the blocked design), so matching on
    those two columns pairs each config's observation for the exact
    same query+repetition - removing per-query variance (some queries
    are inherently costlier, e.g. the miss cases) from the comparison,
    which an unpaired (Welch) test cannot do.
    """
    a = per_request_a.set_index(["_block_repeat", "_block_query_index"])[metric]
    b = per_request_b.set_index(["_block_repeat", "_block_query_index"])[metric]
    common = a.index.intersection(b.index)
    diffs = (a.loc[common] - b.loc[common]).to_numpy(dtype=float)
    n = len(diffs)
    mean_diff = diffs.mean()
    se = diffs.std(ddof=1) / np.sqrt(n)
    t_stat = mean_diff / se if se > 0 else float("nan")
    return {"n_pairs": n, "mean_diff_ms": mean_diff, "se_ms": se, "t_stat": t_stat, "significant_at_p05": abs(t_stat) >= 2.0}


def summarize(per_request: pd.DataFrame, tag: str, profile: str) -> dict:
    label, kind = TAGS[tag]
    total = per_request["total_latency_ms"]

    row = {
        "config": label, "profile": profile, "n_requests": len(per_request),
        "mean_total_latency_ms": total.mean(), "median_total_latency_ms": total.median(),
        "min_total_latency_ms": total.min(), "max_total_latency_ms": total.max(),
        "std_total_latency_ms": total.std(),
        "mean_tool_wait_ms": per_request["tool_wait_ms"].mean(),
        "tool_wait_pct_of_total": per_request["tool_wait_ms"].sum() / total.sum() * 100,
        "mean_speculation_overhead_ms": per_request["speculation_overhead_ms"].mean(),
    }

    if kind in ("action", "both"):
        row["action_hit_rate_pct"] = per_request["action_hit"].mean() * 100
        row["action_rollback_count"] = int((~per_request["action_hit"]).sum())
        hit_latency = per_request.loc[per_request["action_hit"], "total_latency_ms"]
        miss_latency = per_request.loc[~per_request["action_hit"], "total_latency_ms"]
        row["mean_latency_hit_ms"] = hit_latency.mean() if len(hit_latency) else float("nan")
        row["mean_latency_miss_ms"] = miss_latency.mean() if len(miss_latency) else float("nan")
        row["action_rollback_cost_ms"] = (
            miss_latency.mean() - hit_latency.mean() if len(hit_latency) and len(miss_latency) else float("nan")
        )
    else:
        row["action_hit_rate_pct"] = float("nan")
        row["action_rollback_count"] = 0
        row["mean_latency_hit_ms"] = float("nan")
        row["mean_latency_miss_ms"] = float("nan")
        row["action_rollback_cost_ms"] = float("nan")

    if kind in ("token", "both"):
        drafted_sum = per_request["tokens_drafted"].sum()
        accepted_sum = per_request["tokens_accepted"].sum()
        row["mean_tokens_drafted"] = per_request["tokens_drafted"].mean()
        row["mean_tokens_accepted"] = per_request["tokens_accepted"].mean()
        row["token_overall_acceptance_rate_pct"] = (accepted_sum / drafted_sum * 100) if drafted_sum else 0.0
        row["token_full_accept_rate_pct"] = per_request["token_full_accept"].mean() * 100
        row["token_rollback_count"] = int(((per_request["tokens_drafted"] > 0) & (~per_request["token_full_accept"])).sum())
    else:
        row["mean_tokens_drafted"] = float("nan")
        row["mean_tokens_accepted"] = float("nan")
        row["token_overall_acceptance_rate_pct"] = float("nan")
        row["token_full_accept_rate_pct"] = float("nan")
        row["token_rollback_count"] = 0

    if tag == "c4":
        issued = per_request["speculative_action_call_issued"].astype(bool)
        wasted = per_request["speculative_action_call_wasted"].astype(bool)
        reused = per_request["speculative_action_call_reused"].astype(bool)
        token_issued = per_request["speculative_token_draft_issued"].astype(bool)
        budget = per_request["budget"].iloc[0]
        slots_used = issued.astype(int) + token_issued.astype(int)

        row["budget"] = int(budget)
        row["speculative_action_calls_issued"] = int(issued.sum())
        row["speculative_action_calls_reused_hit"] = int(reused.sum())
        row["speculative_action_calls_wasted_miss"] = int(wasted.sum())
        row["speculative_token_drafts_issued"] = int(token_issued.sum())
        row["mean_slots_used"] = slots_used.mean()
        row["budget_utilization_pct"] = slots_used.mean() / budget * 100 if budget else 0.0
        row["mean_tool_calls_made"] = per_request["tool_calls_made"].mean()

    return row


def main() -> None:
    c0_hash_before = _sha256(C0_BASELINE_PATH)
    print(f"C0 official baseline SHA-256 (before): {c0_hash_before}")

    tables = {}  # (tag, profile) -> per_request DataFrame
    all_requests = []
    summaries = []

    for tag in ["c0", "c1", "c2", "c3", "c4"]:
        for profile in PROFILES:
            per_request = build_per_request_table(tag, profile)
            tables[(tag, profile)] = per_request
            all_requests.append(per_request)
            summaries.append(summarize(per_request, tag, profile))
            print(f"Loaded {len(per_request)} requests from controlled_{tag}_{profile}_events.jsonl "
                  f"({TAGS[tag][0]}, {profile})")

    requests_df = pd.concat(all_requests, ignore_index=True)
    summary_df = pd.DataFrame(summaries)

    numeric_cols = [c for c in summary_df.columns if c not in (
        "config", "profile", "n_requests", "action_rollback_count", "token_rollback_count", "budget",
        "speculative_action_calls_issued", "speculative_action_calls_reused_hit",
        "speculative_action_calls_wasted_miss", "speculative_token_drafts_issued",
    )]
    summary_df[numeric_cols] = summary_df[numeric_cols].round(3)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    keep_cols = [
        "config", "profile", "req_id", "_block_repeat", "_block_query_index", "is_miss_query",
        "total_latency_ms", "tool_wait_ms", "speculation_overhead_ms",
        "action_hit", "tokens_accepted", "token_full_accept",
        "speculative_action_call_issued", "speculative_action_call_wasted", "tool_calls_made",
    ]
    requests_df[[c for c in keep_cols if c in requests_df.columns]].to_csv(REQUESTS_CSV, index=False)
    summary_df.to_csv(SUMMARY_CSV, index=False)

    print()
    print("=" * 150)
    print("CONTROLLED BENCHMARK SUMMARY (n=100/config/profile: 10 queries x 10 reps, 8 HIT + 2 validated MISS)")
    print("=" * 150)
    display_cols = [
        "config", "profile", "n_requests",
        "mean_total_latency_ms", "median_total_latency_ms", "std_total_latency_ms",
        "mean_speculation_overhead_ms",
        "action_hit_rate_pct", "action_rollback_count", "action_rollback_cost_ms",
        "token_full_accept_rate_pct", "token_overall_acceptance_rate_pct", "token_rollback_count",
    ]
    print(summary_df[display_cols].to_string(index=False))
    print()

    print("-" * 150)
    print("ROLLBACK COST: mean total latency for MISS requests vs. HIT requests, within each config (action-level)")
    print("-" * 150)
    rc_cols = ["config", "profile", "mean_latency_hit_ms", "mean_latency_miss_ms", "action_rollback_cost_ms"]
    print(summary_df[summary_df["config"].isin(["C2_action_only", "C3_naive_both", "C4_scheduled"])][rc_cols].to_string(index=False))
    print()

    print("-" * 150)
    print("C4 BUDGET UTILIZATION AND WASTED SPECULATIVE CALLS (per profile)")
    print("-" * 150)
    c4_cols = [
        "profile", "n_requests", "budget", "speculative_action_calls_issued",
        "speculative_action_calls_reused_hit", "speculative_action_calls_wasted_miss",
        "speculative_token_drafts_issued", "mean_slots_used", "budget_utilization_pct", "mean_tool_calls_made",
    ]
    print(summary_df[summary_df["config"] == "C4_scheduled"][c4_cols].to_string(index=False))
    print()

    # ------------------------------------------------------------------
    # Paired vs. unpaired significance: does blocking change the answer?
    # ------------------------------------------------------------------
    print("-" * 150)
    print("C4 vs. C3 and C4 vs. C0: UNPAIRED (Welch) vs. PAIRED t-test, per profile")
    print("-" * 150)
    comparison_rows = []
    for profile in PROFILES:
        c3_pr, c4_pr = tables[("c3", profile)], tables[("c4", profile)]
        c0_pr = tables[("c0", profile)]

        unpaired_c3 = welch_t_test(c4_pr["total_latency_ms"], c3_pr["total_latency_ms"])
        paired_c3 = paired_t_test(c4_pr, c3_pr)
        unpaired_c0 = welch_t_test(c4_pr["total_latency_ms"], c0_pr["total_latency_ms"])
        paired_c0 = paired_t_test(c4_pr, c0_pr)

        row = {
            "profile": profile,
            "vs": "C3",
            "unpaired_delta_ms": unpaired_c3["delta_ms"], "unpaired_t": unpaired_c3["t_stat"],
            "unpaired_significant": unpaired_c3["significant_at_p05"],
            "paired_delta_ms": paired_c3["mean_diff_ms"], "paired_t": paired_c3["t_stat"],
            "paired_significant": paired_c3["significant_at_p05"], "n_pairs": paired_c3["n_pairs"],
        }
        comparison_rows.append(row)
        row0 = {
            "profile": profile,
            "vs": "C0",
            "unpaired_delta_ms": unpaired_c0["delta_ms"], "unpaired_t": unpaired_c0["t_stat"],
            "unpaired_significant": unpaired_c0["significant_at_p05"],
            "paired_delta_ms": paired_c0["mean_diff_ms"], "paired_t": paired_c0["t_stat"],
            "paired_significant": paired_c0["significant_at_p05"], "n_pairs": paired_c0["n_pairs"],
        }
        comparison_rows.append(row0)

    comparison_df = pd.DataFrame(comparison_rows).round(3)
    comparison_df.to_csv(COMPARISON_CSV, index=False)
    print(comparison_df.to_string(index=False))
    print()

    n_unpaired_sig = int(comparison_df["unpaired_significant"].sum())
    n_paired_sig = int(comparison_df["paired_significant"].sum())
    print(f"Significant comparisons (|t| >= 2.0, ~p<0.05) out of {len(comparison_df)}: "
          f"unpaired={n_unpaired_sig}, paired={n_paired_sig}")
    if n_paired_sig > n_unpaired_sig:
        print("=> Blocking/pairing changed the conclusion: at least one comparison that was NOT significant")
        print("   unpaired IS significant once paired by (repetition, query).")
    elif n_paired_sig == n_unpaired_sig == 0:
        print("=> The stronger (larger, blocked, paired) design does NOT change the conclusion from the")
        print("   previous benchmark: still no statistically significant C4 vs. C3/C0 latency difference.")
    else:
        print("=> Paired and unpaired analyses agree on which comparisons are significant.")
    print()

    print("Requests saved to:   ", REQUESTS_CSV)
    print("Summary saved to:    ", SUMMARY_CSV)
    print("Comparison saved to: ", COMPARISON_CSV)

    c0_hash_after = _sha256(C0_BASELINE_PATH)
    print(f"\nC0 official baseline SHA-256 (after):  {c0_hash_after}")
    if c0_hash_before != c0_hash_after:
        raise RuntimeError(
            f"C0's official baseline trace CHANGED while this analysis ran! "
            f"before={c0_hash_before} after={c0_hash_after}. Investigate immediately."
        )
    print("C0 official baseline verified unchanged.")


if __name__ == "__main__":
    main()
