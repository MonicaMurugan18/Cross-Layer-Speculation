"""
Stage 1 analysis for the C0 baseline agent.

Reads the JSONL trace produced by trace/logger.py (via runtime/agent.py)
and reports latency statistics per phase and per request. This script
is pure analysis - it does not implement or simulate any token/action
speculation or scheduling, it only summarizes what C0 already did.

Run:
    python analysis/analyze_c0.py
"""

from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EVENTS_PATH = PROJECT_ROOT / "trace" / "results" / "events.jsonl"
RESULTS_DIR = PROJECT_ROOT / "analysis" / "results"
REQUESTS_CSV = RESULTS_DIR / "c0_requests.csv"
SUMMARY_CSV = RESULTS_DIR / "c0_summary.csv"

# C0 only ever logs these three phases (no draft/verify/rollback - those
# belong to the speculative stages that come later).
C0_PHASES = ["prefill", "decode", "tool_wait"]


def load_events(path: Path) -> pd.DataFrame:
    """Load the JSONL trace file into a DataFrame, one row per event."""
    if not path.exists():
        raise FileNotFoundError(
            f"No trace file at {path}. Run runtime/agent.py first to generate events."
        )
    return pd.read_json(path, lines=True)


def build_per_request_table(df: pd.DataFrame) -> pd.DataFrame:
    """
    One row per req_id (i.e. per agent request).

    total_latency_ms = the request's latest t_end_ms minus its earliest
    t_start_ms, across ALL of that request's events. This is the true
    wall-clock span of the request - not just the sum of its phase
    durations, since there can be small untraced gaps between phases
    (e.g. the few lines of Python that build the tool_args dict between
    the "decode" and "tool_wait" events).
    """
    per_request = df.groupby("req_id").agg(
        t_start_ms=("t_start_ms", "min"),
        t_end_ms=("t_end_ms", "max"),
    )
    per_request["total_latency_ms"] = per_request["t_end_ms"] - per_request["t_start_ms"]

    # Turn each phase's duration into its own column (prefill_ms,
    # decode_ms, tool_wait_ms) so the CSV is easy to scan/pivot further.
    phase_durations = df.pivot_table(index="req_id", columns="phase", values="duration_ms", aggfunc="sum")
    for phase in C0_PHASES:
        per_request[f"{phase}_ms"] = phase_durations.get(phase, 0.0)

    # Per-request view of "how much of this request's time was tool wait".
    per_request["tool_wait_pct_of_request"] = (
        per_request["tool_wait_ms"] / per_request["total_latency_ms"] * 100
    )

    return per_request.sort_values("t_start_ms").reset_index()


def build_phase_stats(df: pd.DataFrame, total_latency_sum_ms: float) -> pd.DataFrame:
    """
    Per-phase latency stats: count / mean / median / min / max / sum,
    plus each phase's share of total request latency (that phase's
    summed duration divided by the summed total latency across all
    requests). Summing the three phases' shares approximates - but may
    be slightly under - 100%, because of the untraced inter-phase gaps
    described above.
    """
    phase_df = df[df["phase"].isin(C0_PHASES)]
    stats = phase_df.groupby("phase")["duration_ms"].agg(
        count="count", mean_ms="mean", median_ms="median", min_ms="min", max_ms="max", sum_ms="sum"
    )
    stats = stats.reindex(C0_PHASES)  # fixed, readable row order
    stats["pct_of_total_latency"] = stats["sum_ms"] / total_latency_sum_ms * 100
    stats.index.name = "phase"
    return stats.reset_index()


def build_total_latency_row(per_request: pd.DataFrame) -> pd.DataFrame:
    """One extra summary row for total request latency, in the same shape as build_phase_stats()."""
    total = per_request["total_latency_ms"]
    return pd.DataFrame([{
        "phase": "TOTAL_REQUEST_LATENCY",
        "count": total.count(),
        "mean_ms": total.mean(),
        "median_ms": total.median(),
        "min_ms": total.min(),
        "max_ms": total.max(),
        "sum_ms": total.sum(),
        "pct_of_total_latency": 100.0,
    }])


def main() -> None:
    df = load_events(EVENTS_PATH)

    per_request = build_per_request_table(df)
    total_latency_sum_ms = per_request["total_latency_ms"].sum()

    phase_stats = build_phase_stats(df, total_latency_sum_ms)
    total_row = build_total_latency_row(per_request)
    summary = pd.concat([phase_stats, total_row], ignore_index=True)

    # Round for a human-readable table/CSV; sub-millisecond precision
    # from the underlying monotonic clock isn't meaningful to read.
    summary_numeric_cols = ["mean_ms", "median_ms", "min_ms", "max_ms", "sum_ms", "pct_of_total_latency"]
    summary[summary_numeric_cols] = summary[summary_numeric_cols].round(3)

    per_request_numeric_cols = [
        "t_start_ms", "t_end_ms", "total_latency_ms",
        "prefill_ms", "decode_ms", "tool_wait_ms", "tool_wait_pct_of_request",
    ]
    per_request[per_request_numeric_cols] = per_request[per_request_numeric_cols].round(3)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    per_request.to_csv(REQUESTS_CSV, index=False)
    summary.to_csv(SUMMARY_CSV, index=False)

    # ---- console report -------------------------------------------------
    print(f"Loaded {len(df)} events from {EVENTS_PATH}")
    print(f"Number of requests (unique req_id): {len(per_request)}\n")

    print("Per-phase latency statistics, plus total request latency (ms):")
    print(summary.to_string(index=False))
    print()

    total = per_request["total_latency_ms"]
    print("Total request latency (ms):")
    print(f"  mean:   {total.mean():.3f}")
    print(f"  median: {total.median():.3f}")
    print(f"  min:    {total.min():.3f}")
    print(f"  max:    {total.max():.3f}")
    print()

    # "How much of total latency is spent waiting for tools" = the sum
    # of every request's tool_wait duration, divided by the sum of
    # every request's total latency.
    tool_wait_sum_ms = per_request["tool_wait_ms"].sum()
    tool_wait_share_pct = tool_wait_sum_ms / total_latency_sum_ms * 100
    print("Time spent waiting for tools:")
    print(
        f"  {tool_wait_sum_ms:.3f} ms out of {total_latency_sum_ms:.3f} ms total "
        f"request latency ({tool_wait_share_pct:.1f}%)"
    )
    print()

    print(f"Per-request results saved to: {REQUESTS_CSV}")
    print(f"Summary saved to:             {SUMMARY_CSV}")


if __name__ == "__main__":
    main()
