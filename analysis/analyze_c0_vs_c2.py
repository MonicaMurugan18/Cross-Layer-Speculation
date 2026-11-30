"""
Matched C0-vs-C2 multi-step analysis.

Reads the two EXISTING, already-generated multi-step benchmark
datasets:
    bench/results/c0_multistep.csv  (sequential baseline, no speculation)
    bench/results/c2_multistep.csv  (action-level speculation, C2)

and produces a matched-pair comparison: for every (workload_id,
repetition) combination - the same 12 workloads x 10 repetitions in
both datasets - it pairs the two runs and computes the latency
difference, then runs a paired statistical test across all 120 pairs.

This script does not run any benchmark, does not modify either input
CSV, and does not touch C0, C1, C2, C3, C4, the scheduler, or
analysis/RESULTS.md - it only reads the two CSVs above and writes
three new files:
    analysis/results/c0_vs_c2_matched.csv
    analysis/results/c0_vs_c2_summary.csv
    analysis/results/c0_vs_c2_report.md

Statistical test: a paired t-test on the 120 (c2 - c0) latency
differences, using an EXACT two-tailed p-value (via the regularized
incomplete beta function - see t_two_tailed_pvalue - no scipy
dependency, validated against standard t-table reference values), plus
an exact binomial sign test as a distribution-free robustness check
(does not assume the differences are normally distributed).

This is a LOCAL, MOCK-TOOL benchmark. See the report's Limitations
section (and the printed output below) for what this analysis does
NOT claim - no causal claim, and no claim of generalizing to real LLM
serving.

Run:
    python analysis/analyze_c0_vs_c2.py
"""

import math
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BENCH_RESULTS_DIR = PROJECT_ROOT / "bench" / "results"
C0_CSV = BENCH_RESULTS_DIR / "c0_multistep.csv"
C2_CSV = BENCH_RESULTS_DIR / "c2_multistep.csv"

RESULTS_DIR = PROJECT_ROOT / "analysis" / "results"
MATCHED_CSV = RESULTS_DIR / "c0_vs_c2_matched.csv"
SUMMARY_CSV = RESULTS_DIR / "c0_vs_c2_summary.csv"
REPORT_MD = RESULTS_DIR / "c0_vs_c2_report.md"

REPEAT_COUNT = 10
EXPECTED_WORKLOADS = 12
EXPECTED_PAIRS = EXPECTED_WORKLOADS * REPEAT_COUNT


# ---------------------------------------------------------------------------
# Exact Student's t-distribution two-tailed p-value (no scipy dependency).
# Standard numerical-recipes implementation of the regularized incomplete
# beta function; validated (see conversation/dev notes) against known
# t-table reference values, e.g. t=2.228,df=10 -> p=0.0500; t=1.98,df=119
# -> p=0.0500 - accurate well beyond what matters for reporting here.
# ---------------------------------------------------------------------------

def _betacf(a: float, b: float, x: float, max_iter: int = 200, eps: float = 3e-12) -> float:
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < 1e-300:
        d = 1e-300
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < 1e-300:
            d = 1e-300
        c = 1.0 + aa / c
        if abs(c) < 1e-300:
            c = 1e-300
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < 1e-300:
            d = 1e-300
        c = 1.0 + aa / c
        if abs(c) < 1e-300:
            c = 1e-300
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _betai(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    ln_beta = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    bt = math.exp(ln_beta + a * math.log(x) + b * math.log(1.0 - x))
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def t_two_tailed_pvalue(t_stat: float, df: float) -> float:
    """Exact two-tailed p-value for Student's t-distribution with `df` degrees of freedom."""
    x = df / (df + t_stat * t_stat)
    return _betai(df / 2.0, 0.5, x)


def paired_t_test(diffs: pd.Series) -> dict:
    d = diffs.to_numpy(dtype=float)
    n = len(d)
    df = n - 1
    mean_diff = d.mean()
    se = d.std(ddof=1) / math.sqrt(n)
    t_stat = mean_diff / se if se > 0 else float("nan")
    p_value = t_two_tailed_pvalue(t_stat, df) if se > 0 else 1.0
    return {"n": n, "df": df, "mean_diff": mean_diff, "se": se, "t_stat": t_stat, "p_value": p_value}


def exact_sign_test(n_pos: int, n_neg: int) -> dict:
    """
    Exact two-tailed binomial sign test: under H0, each pair is equally
    likely to favor either side (p=0.5), regardless of how large the
    difference is. A distribution-free robustness check alongside the
    paired t-test - it does not assume the latency differences are
    normally distributed.
    """
    n = n_pos + n_neg
    if n == 0:
        return {"n": 0, "n_pos": n_pos, "n_neg": n_neg, "p_value": 1.0}
    k = min(n_pos, n_neg)
    p_one_tail = sum(math.comb(n, i) for i in range(0, k + 1)) / (2 ** n)
    p_value = min(1.0, p_one_tail * 2)
    return {"n": n, "n_pos": n_pos, "n_neg": n_neg, "p_value": p_value}


def load_and_verify() -> tuple:
    if not C0_CSV.exists():
        raise FileNotFoundError(f"Missing {C0_CSV}. Run bench/benchmark_c0_multistep.py first.")
    if not C2_CSV.exists():
        raise FileNotFoundError(f"Missing {C2_CSV}. Run bench/benchmark_c2_multistep.py first.")

    c0 = pd.read_csv(C0_CSV)
    c2 = pd.read_csv(C2_CSV)

    # no failed runs in either input dataset
    assert (c0["success"] == True).all(), f"{C0_CSV} contains failed runs"  # noqa: E712
    assert (c2["success"] == True).all(), f"{C2_CSV} contains failed runs"  # noqa: E712

    # no duplicate (workload_id, repetition) keys in either dataset
    assert not c0[["workload_id", "repetition"]].duplicated().any(), f"{C0_CSV} has duplicate (workload_id, repetition) pairs"
    assert not c2[["workload_id", "repetition"]].duplicated().any(), f"{C2_CSV} has duplicate (workload_id, repetition) pairs"

    # both datasets cover the same key set - no missing matches on either side
    c0_keys = set(zip(c0["workload_id"], c0["repetition"]))
    c2_keys = set(zip(c2["workload_id"], c2["repetition"]))
    assert c0_keys == c2_keys, (
        f"key sets differ between datasets: only in C0={c0_keys - c2_keys}, only in C2={c2_keys - c0_keys}"
    )

    assert c0["workload_id"].nunique() == EXPECTED_WORKLOADS, f"C0 has {c0['workload_id'].nunique()} workloads, expected {EXPECTED_WORKLOADS}"
    assert c2["workload_id"].nunique() == EXPECTED_WORKLOADS, f"C2 has {c2['workload_id'].nunique()} workloads, expected {EXPECTED_WORKLOADS}"

    return c0, c2


def build_matched(c0: pd.DataFrame, c2: pd.DataFrame) -> pd.DataFrame:
    merged = c0.merge(
        c2, on=["workload_id", "repetition"], suffixes=("_c0", "_c2"), how="inner", validate="one_to_one"
    )
    assert len(merged) == EXPECTED_PAIRS, f"expected {EXPECTED_PAIRS} matched pairs, got {len(merged)}"

    # sanity: workload metadata that should be identical in both datasets (both were
    # built from the same, unmodified bench/workloads.py) actually IS identical.
    assert (merged["complexity_c0"] == merged["complexity_c2"]).all(), "complexity mismatch between C0 and C2 rows"
    assert (merged["number_of_steps_c0"] == merged["number_of_steps_c2"]).all(), "number_of_steps mismatch between C0 and C2 rows"

    matched = pd.DataFrame({
        "workload_id": merged["workload_id"],
        "repetition": merged["repetition"],
        "complexity": merged["complexity_c0"],
        "number_of_steps": merged["number_of_steps_c0"],
        "c0_run_id": merged["run_id_c0"],
        "c2_run_id": merged["run_id_c2"],
        "c0_latency_ms": merged["total_latency_ms_c0"],
        "c2_latency_ms": merged["total_latency_ms_c2"],
        "speculative_attempts": merged["speculative_attempts"],
        "speculative_hits": merged["speculative_hits"],
        "speculative_misses": merged["speculative_misses"],
        "hit_rate": merged["hit_rate"],
        "max_slots_used": merged["max_slots_used"],
    })
    matched["delta_ms"] = matched["c2_latency_ms"] - matched["c0_latency_ms"]
    matched["improvement_pct"] = (matched["c0_latency_ms"] - matched["c2_latency_ms"]) / matched["c0_latency_ms"] * 100

    def spec_status(row) -> str:
        if row["speculative_attempts"] == 0:
            return "no_speculation"
        if row["speculative_misses"] == 0:
            return "all_hits"
        if row["speculative_hits"] == 0:
            return "all_misses"
        return "mixed"

    matched["spec_status"] = matched.apply(spec_status, axis=1)
    return matched.sort_values(["workload_id", "repetition"]).reset_index(drop=True)


def _df_to_markdown(df: pd.DataFrame) -> str:
    """Minimal dependency-free markdown pipe-table (the `tabulate` package,
    which pandas.to_markdown() needs, is not installed in this project)."""
    headers = list(df.columns)
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for _, row in df.iterrows():
        cells = [f"{v:.3f}" if isinstance(v, float) else str(v) for v in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def group_stats(matched: pd.DataFrame, group_col: str = None) -> pd.DataFrame:
    """One summary row (or one per group value) with the overall-stats fields from requirement 5/6."""
    def _row(df: pd.DataFrame) -> dict:
        n_faster = int((df["delta_ms"] < 0).sum())
        n_slower = int((df["delta_ms"] > 0).sum())
        n_tied = int((df["delta_ms"] == 0).sum())
        return {
            "n": len(df),
            "c0_mean_latency_ms": df["c0_latency_ms"].mean(),
            "c2_mean_latency_ms": df["c2_latency_ms"].mean(),
            "mean_delta_ms": df["delta_ms"].mean(),
            "median_delta_ms": df["delta_ms"].median(),
            "mean_improvement_pct": df["improvement_pct"].mean(),
            "median_improvement_pct": df["improvement_pct"].median(),
            "n_c2_faster": n_faster,
            "n_c2_slower": n_slower,
            "n_tied": n_tied,
        }

    if group_col is None:
        return pd.DataFrame([{"group_type": "overall", "group_value": "all", **_row(matched)}])

    rows = []
    for value, df in matched.groupby(group_col):
        rows.append({"group_type": group_col, "group_value": value, **_row(df)})
    return pd.DataFrame(rows)


def main() -> None:
    c0, c2 = load_and_verify()
    print(f"Loaded {len(c0)} rows from {C0_CSV.relative_to(PROJECT_ROOT)}")
    print(f"Loaded {len(c2)} rows from {C2_CSV.relative_to(PROJECT_ROOT)}")
    print("Verified: no failed runs, no duplicate (workload_id, repetition) keys, "
          "matching key sets, 12 workloads in each dataset.\n")

    matched = build_matched(c0, c2)
    print(f"Matched {len(matched)} pairs by (workload_id, repetition) - expected {EXPECTED_PAIRS}. OK.\n")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    matched.to_csv(MATCHED_CSV, index=False)

    overall = group_stats(matched)
    by_complexity = group_stats(matched, "complexity")
    by_workload = group_stats(matched, "workload_id")
    by_spec_status = group_stats(matched, "spec_status")
    summary = pd.concat([overall, by_complexity, by_workload, by_spec_status], ignore_index=True)
    numeric_cols = [c for c in summary.columns if c not in ("group_type", "group_value", "n", "n_c2_faster", "n_c2_slower", "n_tied")]
    summary[numeric_cols] = summary[numeric_cols].round(3)
    summary.to_csv(SUMMARY_CSV, index=False)

    t_result = paired_t_test(matched["delta_ms"])
    n_faster = int((matched["delta_ms"] < 0).sum())
    n_slower = int((matched["delta_ms"] > 0).sum())
    n_tied = int((matched["delta_ms"] == 0).sum())
    sign_result = exact_sign_test(n_faster, n_slower)

    t_significant = t_result["p_value"] < 0.05
    sign_significant = sign_result["p_value"] < 0.05
    direction = "C2 faster on average" if t_result["mean_diff"] < 0 else ("C0 faster on average" if t_result["mean_diff"] > 0 else "no difference")

    # ---- console report -------------------------------------------------
    print("=" * 100)
    print("OVERALL")
    print("=" * 100)
    print(overall.to_string(index=False))
    print()
    print(f"Pairs where C2 is faster: {n_faster}   C2 is slower: {n_slower}   tied: {n_tied}")
    print()

    print("=" * 100)
    print("BY COMPLEXITY")
    print("=" * 100)
    print(by_complexity.to_string(index=False))
    print()

    print("=" * 100)
    print("BY WORKLOAD")
    print("=" * 100)
    print(by_workload.to_string(index=False))
    print()

    print("=" * 100)
    print("BY C2 HIT/MISS STATUS")
    print("=" * 100)
    print(by_spec_status.to_string(index=False))
    print()

    print("=" * 100)
    print("PAIRED STATISTICAL TEST (120 matched latency differences, c2_latency_ms - c0_latency_ms)")
    print("=" * 100)
    print(f"Paired t-test:  n={t_result['n']}  df={t_result['df']}  mean diff={t_result['mean_diff']:.3f} ms  "
          f"t-statistic={t_result['t_stat']:.4f}  p-value={t_result['p_value']:.6f}")
    print(f"  Significant at alpha=0.05? {'YES' if t_significant else 'NO'}")
    print(f"  Effect direction (if significant): {direction}")
    print()
    print(f"Sign test (robustness check, distribution-free): n_faster={sign_result['n_pos']} "
          f"n_slower={sign_result['n_neg']}  p-value={sign_result['p_value']:.6f}  "
          f"significant at alpha=0.05? {'YES' if sign_significant else 'NO'}")
    print()

    print(f"Matched pairs saved to: {MATCHED_CSV}")
    print(f"Summary saved to:       {SUMMARY_CSV}")

    write_report(matched, overall, by_complexity, by_workload, by_spec_status, t_result, sign_result,
                 n_faster, n_slower, n_tied, t_significant, sign_significant, direction)
    print(f"Report saved to:        {REPORT_MD}")


def write_report(matched, overall, by_complexity, by_workload, by_spec_status,
                  t_result, sign_result, n_faster, n_slower, n_tied,
                  t_significant, sign_significant, direction) -> None:
    o = overall.iloc[0]
    lines = []
    lines.append("# Matched C0 vs. C2 Multi-Step Latency Analysis\n")
    lines.append(
        "**This is a LOCAL, MOCK-TOOL benchmark.** All tool calls are answered by "
        "`tools/server.py`, a deterministic mock server with randomized (unseeded) latency. "
        "There is no real LLM, no real network, and no real serving infrastructure involved "
        "anywhere in this comparison. No claim in this report should be read as extending "
        "beyond this local benchmark - see Section C.\n"
    )
    lines.append(
        f"Data: `bench/results/c0_multistep.csv` (sequential C0 baseline) vs. "
        f"`bench/results/c2_multistep.csv` (C2 action-level speculation), matched by "
        f"`(workload_id, repetition)` - {len(matched)} pairs, all 12 workloads, 10 repetitions "
        f"each. Both datasets were collected previously and are read-only inputs to this "
        f"analysis; neither was modified or re-run to produce this report.\n"
    )

    lines.append("## A. Observed latency difference\n")
    lines.append(
        f"- C0 mean latency: **{o['c0_mean_latency_ms']:.3f} ms**\n"
        f"- C2 mean latency: **{o['c2_mean_latency_ms']:.3f} ms**\n"
        f"- Mean paired delta (C2 - C0): **{o['mean_delta_ms']:.3f} ms** "
        f"(median: {o['median_delta_ms']:.3f} ms)\n"
        f"- Mean improvement (positive = C2 faster): **{o['mean_improvement_pct']:.3f}%** "
        f"(median: {o['median_improvement_pct']:.3f}%)\n"
        f"- Of {len(matched)} matched pairs: **{n_faster} favor C2** (faster), "
        f"**{n_slower} favor C0** (C2 slower), **{n_tied} tied**.\n"
    )
    lines.append(
        "This part of the finding is purely descriptive - it does not depend on any "
        "significance test and is a direct summary of the collected data.\n"
    )

    lines.append("### By complexity\n")
    lines.append(_df_to_markdown(by_complexity) + "\n")
    lines.append("### By workload\n")
    lines.append(_df_to_markdown(by_workload) + "\n")
    lines.append("### By C2 hit/miss status\n")
    lines.append(
        "`no_speculation` = confidence never reached the threshold for this workload; "
        "`all_hits`/`all_misses` = every speculation attempt in that run agreed/disagreed with "
        "the real next step; `mixed` = at least one of each.\n"
    )
    lines.append(_df_to_markdown(by_spec_status) + "\n")

    lines.append("## B. Statistical evidence\n")
    lines.append(
        f"**Paired t-test** on the 120 (C2 - C0) latency differences: "
        f"n={t_result['n']}, df={t_result['df']}, mean difference={t_result['mean_diff']:.3f} ms, "
        f"**t-statistic = {t_result['t_stat']:.4f}**, **p-value = {t_result['p_value']:.6f}** "
        f"(exact, via the regularized incomplete beta function - not a normal approximation).\n"
        f"- Significant at α=0.05? **{'YES' if t_significant else 'NO'}**\n"
        f"- Effect direction: **{direction}**\n"
    )
    lines.append(
        f"**Sign test** (exact binomial, distribution-free robustness check - does not assume "
        f"the differences are normally distributed): {sign_result['n_pos']} pairs favor C2, "
        f"{sign_result['n_neg']} favor C0, **p-value = {sign_result['p_value']:.6f}**. "
        f"Significant at α=0.05? **{'YES' if sign_significant else 'NO'}**.\n"
    )
    if t_significant == sign_significant:
        lines.append("The two tests **agree** on significance, which strengthens confidence in whichever conclusion they reach.\n")
    else:
        lines.append(
            "The two tests **disagree** on significance - treat the result as inconclusive rather "
            "than picking whichever test supports a preferred narrative.\n"
        )

    lines.append("## C. Limitations\n")
    lines.append(
        "- **No causal claim.** This analysis reports an association (a latency difference "
        "between two datasets) under a specific, matched experimental design. It does not, by "
        "itself, establish that C2's speculation mechanism is the sole or even primary cause of "
        "any observed difference - only that the difference exists in this collected data.\n"
        "- **Does not generalize to real LLM agent serving.** Every component in this comparison "
        "is a local mock: `tools/server.py` is a deterministic, hand-written mock tool server with "
        "randomized (unseeded) per-call latency, not a real backend; `spec/action_predictor.py` is "
        "a fixed regex/keyword rule set, not a learned or real speculative-decoding model; there is "
        "no real GPU, no real network, and no real multi-tenant serving load anywhere in this "
        "pipeline. Nothing here should be read as a claim about vLLM-, GPU-, or real-model-based "
        "agent serving.\n"
        "- **This is a local benchmark, not a controlled scientific trial with external validity "
        "claims.** Findings describe the behavior of this specific mock system, this specific "
        "12-workload set, and this specific predictor - not speculative decoding or action "
        "prediction in general.\n"
        "- The mock server's tool latency is randomized and unseeded per call; matching by "
        "`(workload_id, repetition)` controls for *which query* was run, but each side of a pair "
        "still drew its own independent random latency - the paired design reduces, but does not "
        "eliminate, this noise (see the two datasets' own generation scripts for details).\n"
        "- No correction for multiple comparisons was applied to the by-complexity / by-workload / "
        "by-hit-miss-status breakdowns above (only the two overall tests, t-test and sign test, are "
        "the primary result) - those breakdowns are descriptive context, not independently "
        "significance-tested claims.\n"
    )

    REPORT_MD.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
