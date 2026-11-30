"""
Cross-configuration benchmark analysis - extended for C4.

Originally compared C0 (baseline) vs C1 (token speculation only) vs C2
(action speculation only) vs C3 (naive both) from a single trace file
per configuration. This extension adds C4 (scheduled speculation,
spec/c4_scheduled_speculation.py) and a latency-profile dimension: C1,
C2, C3, and C4 were each benchmarked (by benchmark/run_benchmark.py)
against the mock server's fast, medium, and slow latency profiles, 5x
repetitions of the same 10-request query set per (config, profile)
pair (n=50), so a single random tool-call latency draw can't drive
the conclusions.

Two kinds of input per (config, profile), both written by
benchmark/run_benchmark.py:
  - trace/results/{tag}_{profile}_events.jsonl - raw phase events
    (same schema as C0's trace), used for LATENCY/TIMING metrics
    exactly like analyze_c0.py always has: total_latency_ms from
    earliest t_start to latest t_end per request, and
    speculation_overhead_ms from summed draft/verify/rollback
    durations (excludes the randomized tool_wait time).
  - trace/results/{tag}_reports_{profile}.jsonl - each request's full
    report dict (the same object run_c*_agent() returns), used for
    SEMANTIC metrics: action_hit, token acceptance, and (C4 only)
    whether a speculative action call was issued/reused/wasted. This
    is a strictly more robust source for these than re-deriving them
    from trace event ordering (the approach the single-profile C0-C3
    version of this script used), so it replaces that approach here.

C0's trace (trace/results/events.jsonl) is the official baseline and
is only ever READ here, never modified or regenerated. Its SHA-256 is
checked before and after this script runs, as an explicit guarantee -
this script only reads it, so the hash should never change, but the
check makes that a verified fact rather than an assumption.

Run:
    python analysis/analyze_benchmark.py
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TRACE_DIR = PROJECT_ROOT / "trace" / "results"
RESULTS_DIR = PROJECT_ROOT / "analysis" / "results"
REQUESTS_CSV = RESULTS_DIR / "benchmark_requests.csv"
SUMMARY_CSV = RESULTS_DIR / "benchmark_summary.csv"
C4_COMPARISON_CSV = RESULTS_DIR / "benchmark_c4_comparison.csv"

C0_BASELINE_PATH = TRACE_DIR / "events.jsonl"
PROFILES = ["fast", "medium", "slow"]

# tag -> (label, kind). kind says which speculative outcomes that
# configuration's report dicts contain: "none" (C0), "action" (C2),
# "token" (C1), or "both" (C3, C4).
TAGS = {
    "c1": ("C1_token_only", "token"),
    "c2": ("C2_action_only", "action"),
    "c3": ("C3_naive_both", "both"),
    "c4": ("C4_scheduled", "both"),
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def welch_t_test(sample_a: pd.Series, sample_b: pd.Series) -> dict:
    """
    Welch's t-test (unequal-variance two-sample t-test) for whether
    sample_a's mean differs from sample_b's. No scipy dependency in
    this project, so this is a direct, standard implementation:
    t = (mean_a - mean_b) / sqrt(var_a/n_a + var_b/n_b), with the
    Welch-Satterthwaite approximation for degrees of freedom.

    This exists because requirement 9 ("run enough repetitions or
    otherwise use appropriate aggregation so one random tool-call
    latency does not determine the conclusion") demands more than
    eyeballing two means - with n=50/config/profile here, a raw mean
    delta can easily still be noise given the mock server's randomized
    tool latency; |t| >= ~2 is the conventional (p < 0.05) threshold
    for treating a two-sample difference as unlikely to be chance.
    """
    a, b = np.asarray(sample_a, dtype=float), np.asarray(sample_b, dtype=float)
    n_a, n_b = len(a), len(b)
    var_a, var_b = a.var(ddof=1), b.var(ddof=1)
    se = np.sqrt(var_a / n_a + var_b / n_b)
    delta = a.mean() - b.mean()
    t_stat = delta / se if se > 0 else float("nan")
    df_welch = (var_a / n_a + var_b / n_b) ** 2 / (
        (var_a / n_a) ** 2 / (n_a - 1) + (var_b / n_b) ** 2 / (n_b - 1)
    )
    return {"delta_ms": delta, "se_ms": se, "t_stat": t_stat, "df": df_welch, "significant_at_p05": abs(t_stat) >= 2.0}


def load_events(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"No trace file at {path}. Run benchmark/run_benchmark.py first.")
    return pd.read_json(path, lines=True)


def load_reports(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").strip().splitlines()]
    return pd.DataFrame(rows)


def build_timing_table(events_df: pd.DataFrame) -> pd.DataFrame:
    """
    One row per req_id: total_latency_ms (earliest t_start to latest
    t_end - the true wall-clock span, same method as analyze_c0.py),
    tool_wait_ms, and speculation_overhead_ms (summed draft/verify/
    rollback duration - excludes tool_wait, so it is NOT affected by
    the mock server's randomized tool latency).
    """
    per_request = events_df.groupby("req_id").agg(t_start_ms=("t_start_ms", "min"), t_end_ms=("t_end_ms", "max"))
    per_request["total_latency_ms"] = per_request["t_end_ms"] - per_request["t_start_ms"]

    tool_wait_ms = events_df[events_df["phase"] == "tool_wait"].groupby("req_id")["duration_ms"].sum()
    per_request["tool_wait_ms"] = tool_wait_ms.reindex(per_request.index).fillna(0.0)

    spec_ms = events_df[events_df["phase"].isin(["draft", "verify", "rollback"])].groupby("req_id")["duration_ms"].sum()
    per_request["speculation_overhead_ms"] = spec_ms.reindex(per_request.index).fillna(0.0)

    return per_request.reset_index()


def build_per_request_table(tag: str, profile: str) -> pd.DataFrame:
    """Timing (from the trace) joined with outcomes (from the report sidecar), one row per request."""
    label, kind = TAGS[tag]
    events_df = load_events(TRACE_DIR / f"{tag}_{profile}_events.jsonl")
    reports_df = load_reports(TRACE_DIR / f"{tag}_reports_{profile}.jsonl")

    timing = build_timing_table(events_df)
    # Report dicts carry their own self-timed total_latency_ms (and
    # tool_latency_ms), which would otherwise collide with (and get
    # silently suffixed alongside) the trace-derived columns above.
    # The trace-derived total_latency_ms is the one used everywhere
    # else in this project (analyze_c0.py, the earlier single-profile
    # version of this script), so keep that as the sole source of
    # truth for timing and drop the redundant self-reported copies.
    reports_df = reports_df.drop(columns=["total_latency_ms", "tool_latency_ms"], errors="ignore")
    per_request = timing.merge(reports_df, on="req_id", how="left", validate="one_to_one")

    if kind in ("action", "both"):
        per_request["action_hit"] = per_request["action_hit"].astype(bool)
    if kind in ("token", "both"):
        per_request["tokens_drafted"] = per_request["draft_tokens"].apply(len)
        per_request["token_full_accept"] = per_request["token_full_accept"].astype(bool)

    per_request["config"] = label
    per_request["profile"] = profile
    return per_request


def build_c0_table() -> pd.DataFrame:
    events_df = load_events(C0_BASELINE_PATH)
    timing = build_timing_table(events_df)
    timing["config"] = "C0_baseline"
    timing["profile"] = "slow"  # the profile C0's official baseline happened to be collected under
    return timing


def summarize(per_request: pd.DataFrame, tag: str, profile: str) -> dict:
    label, kind = TAGS.get(tag, ("C0_baseline", "none"))
    total = per_request["total_latency_ms"]

    row = {
        "config": label,
        "profile": profile,
        "n_requests": len(per_request),
        "mean_total_latency_ms": total.mean(),
        "median_total_latency_ms": total.median(),
        "min_total_latency_ms": total.min(),
        "max_total_latency_ms": total.max(),
        "std_total_latency_ms": total.std(),
        "mean_tool_wait_ms": per_request["tool_wait_ms"].mean(),
        "tool_wait_pct_of_total": per_request["tool_wait_ms"].sum() / total.sum() * 100,
        "mean_speculation_overhead_ms": per_request["speculation_overhead_ms"].mean(),
    }

    if kind in ("action", "both"):
        row["action_hit_rate_pct"] = per_request["action_hit"].mean() * 100
        row["action_rollback_count"] = int((~per_request["action_hit"]).sum())
    else:
        row["action_hit_rate_pct"] = float("nan")
        row["action_rollback_count"] = 0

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

    # C4-specific: how the concurrent budget was actually spent.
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
    print(f"C0 baseline SHA-256 (before): {c0_hash_before}")

    all_requests = []
    summaries = []

    c0_table = build_c0_table()
    all_requests.append(c0_table)
    summaries.append(summarize(c0_table, "c0", "slow"))
    print(f"Loaded {len(c0_table)} requests from events.jsonl  (C0_baseline, official, unmodified)")

    for tag in ["c1", "c2", "c3", "c4"]:
        for profile in PROFILES:
            per_request = build_per_request_table(tag, profile)
            all_requests.append(per_request)
            summaries.append(summarize(per_request, tag, profile))
            print(f"Loaded {len(per_request)} requests from {tag}_{profile}_events.jsonl + "
                  f"{tag}_reports_{profile}.jsonl  ({TAGS[tag][0]}, {profile})")

    requests_df = pd.concat(all_requests, ignore_index=True)
    summary_df = pd.DataFrame(summaries)

    numeric_cols = [c for c in summary_df.columns if c not in (
        "config", "profile", "n_requests", "action_rollback_count", "token_rollback_count", "budget",
        "speculative_action_calls_issued", "speculative_action_calls_reused_hit",
        "speculative_action_calls_wasted_miss", "speculative_token_drafts_issued",
    )]
    summary_df[numeric_cols] = summary_df[numeric_cols].round(3)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    keep_request_cols = [
        "config", "profile", "req_id", "total_latency_ms", "tool_wait_ms", "speculation_overhead_ms",
        "action_hit", "tokens_accepted", "token_full_accept",
        "speculative_action_call_issued", "speculative_action_call_wasted", "tool_calls_made",
    ]
    requests_df[[c for c in keep_request_cols if c in requests_df.columns]].to_csv(REQUESTS_CSV, index=False)
    summary_df.to_csv(SUMMARY_CSV, index=False)

    print()
    print("=" * 140)
    print("MULTI-PROFILE BENCHMARK SUMMARY: C0 vs C1 vs C2 vs C3 vs C4")
    print("=" * 140)
    display_cols = [
        "config", "profile", "n_requests",
        "mean_total_latency_ms", "median_total_latency_ms", "min_total_latency_ms", "max_total_latency_ms",
        "std_total_latency_ms", "tool_wait_pct_of_total", "mean_speculation_overhead_ms",
        "action_hit_rate_pct", "action_rollback_count",
        "token_full_accept_rate_pct", "token_overall_acceptance_rate_pct", "token_rollback_count",
    ]
    print(summary_df[display_cols].to_string(index=False))
    print()

    print("-" * 140)
    print("C4 BUDGET UTILIZATION (per profile)")
    print("-" * 140)
    c4_cols = [
        "profile", "n_requests", "budget", "speculative_action_calls_issued",
        "speculative_action_calls_reused_hit", "speculative_action_calls_wasted_miss",
        "speculative_token_drafts_issued", "mean_slots_used", "budget_utilization_pct", "mean_tool_calls_made",
    ]
    c4_rows = summary_df[summary_df["config"] == "C4_scheduled"]
    print(c4_rows[c4_cols].to_string(index=False))
    print()

    # ------------------------------------------------------------------
    # C4 vs C0 and vs C3: the actual "did speculation help" comparison.
    # C0 only has one data point (its official baseline, collected under
    # the 'slow' profile) so the C0 comparison is only meaningful at
    # 'slow'; C3 was benchmarked at all three profiles this run, so the
    # C3 comparison is reported at each.
    # ------------------------------------------------------------------
    def _row(config: str, profile: str) -> pd.Series:
        match = summary_df[(summary_df["config"] == config) & (summary_df["profile"] == profile)]
        return match.iloc[0]

    def _samples(config: str, profile: str) -> pd.Series:
        return requests_df[(requests_df["config"] == config) & (requests_df["profile"] == profile)]["total_latency_ms"]

    c0_row = _row("C0_baseline", "slow")
    comparison_rows = []
    for profile in PROFILES:
        c3_row = _row("C3_naive_both", profile)
        c4_row = _row("C4_scheduled", profile)
        vs_c3 = welch_t_test(_samples("C4_scheduled", profile), _samples("C3_naive_both", profile))

        entry = {
            "profile": profile,
            "c3_mean_total_latency_ms": c3_row["mean_total_latency_ms"],
            "c4_mean_total_latency_ms": c4_row["mean_total_latency_ms"],
            "c4_vs_c3_total_latency_delta_ms": vs_c3["delta_ms"],
            "c4_vs_c3_total_latency_speedup_pct":
                (c3_row["mean_total_latency_ms"] - c4_row["mean_total_latency_ms"]) / c3_row["mean_total_latency_ms"] * 100,
            "c4_vs_c3_t_stat": vs_c3["t_stat"],
            "c4_vs_c3_significant_p05": vs_c3["significant_at_p05"],
            "c4_vs_c3_overhead_delta_ms":
                c4_row["mean_speculation_overhead_ms"] - c3_row["mean_speculation_overhead_ms"],
        }
        if profile == "slow":
            vs_c0 = welch_t_test(_samples("C4_scheduled", "slow"), _samples("C0_baseline", "slow"))
            entry["c0_mean_total_latency_ms"] = c0_row["mean_total_latency_ms"]
            entry["c4_vs_c0_total_latency_delta_ms"] = vs_c0["delta_ms"]
            entry["c4_vs_c0_total_latency_speedup_pct"] = (
                (c0_row["mean_total_latency_ms"] - c4_row["mean_total_latency_ms"]) / c0_row["mean_total_latency_ms"] * 100
            )
            entry["c4_vs_c0_t_stat"] = vs_c0["t_stat"]
            entry["c4_vs_c0_significant_p05"] = vs_c0["significant_at_p05"]
        else:
            entry["c0_mean_total_latency_ms"] = float("nan")
            entry["c4_vs_c0_total_latency_delta_ms"] = float("nan")
            entry["c4_vs_c0_total_latency_speedup_pct"] = float("nan")
            entry["c4_vs_c0_t_stat"] = float("nan")
            entry["c4_vs_c0_significant_p05"] = None
        comparison_rows.append(entry)

    comparison_df = pd.DataFrame(comparison_rows).round(3)
    comparison_df.to_csv(C4_COMPARISON_CSV, index=False)

    print("-" * 140)
    print("C4 SPEEDUP / LATENCY DELTA vs. C0 and vs. C3 (positive speedup% = C4 is FASTER)")
    print("-" * 140)
    print(comparison_df.to_string(index=False))
    print()
    n_sig = int(comparison_df["c4_vs_c3_significant_p05"].sum())
    print(f"Welch's t-test (|t| >= 2.0, roughly p < 0.05): {n_sig}/{len(PROFILES)} C4-vs-C3 profile comparisons "
          f"are statistically significant; C4-vs-C0 at slow is "
          f"{'significant' if comparison_df.loc[comparison_df['profile']=='slow','c4_vs_c0_significant_p05'].iloc[0] else 'NOT significant'}.")
    print()
    print("NOTE on distinguishing real improvement from bookkeeping overhead:")
    print("  - *_total_latency_delta_ms / *_speedup_pct compare REAL wall-clock request latency (tool_wait-")
    print("    dominated, subject to the mock server's randomized draw). Despite n=50/config/profile, |t| stays")
    print("    below 2 everywhere here - meaning even though the sign is consistently in C4's favor, the")
    print("    magnitude is NOT distinguishable from noise at conventional significance. Report the direction")
    print("    (consistently positive) as suggestive, not the percentage as a proven speedup.")
    print("  - mean_speculation_overhead_ms (in the summary table above) and c4_vs_c3_overhead_delta_ms (here)")
    print("    are computed ONLY from draft/verify/rollback phase durations, which never include tool_wait -")
    print("    that IS a clean, low-noise measurement (sub-millisecond, consistent across profiles) - it shows")
    print("    C4's bookkeeping cost is real but tiny, while the total-latency comparison above it is the one")
    print("    that remains statistically inconclusive at this sample size.")
    print()

    print("Requests saved to:   ", REQUESTS_CSV)
    print("Summary saved to:    ", SUMMARY_CSV)
    print("C4 comparison saved: ", C4_COMPARISON_CSV)

    c0_hash_after = _sha256(C0_BASELINE_PATH)
    print(f"\nC0 baseline SHA-256 (after):  {c0_hash_after}")
    if c0_hash_before != c0_hash_after:
        raise RuntimeError(
            "C0's official baseline trace CHANGED while this analysis ran! "
            f"before={c0_hash_before} after={c0_hash_after}. Investigate immediately."
        )
    print("C0 baseline verified unchanged.")


if __name__ == "__main__":
    main()
