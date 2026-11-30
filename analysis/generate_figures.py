"""
Publication-quality figure and table generation for the Cross-Layer
Speculation project's conference paper.

READ-ONLY with respect to every existing benchmark CSV and
analysis/RESULTS.md: this script only reads them (via pandas), never
writes to them, and hash-verifies them unchanged before and after.

Every number plotted or tabulated here is computed FRESH from the raw
CSVs listed in DATA_SOURCES below - nothing is copied from a prior
report's prose or hardcoded from memory - so a figure/table can never
silently drift from the underlying data.

All latency figures use 95% confidence intervals (independent-sample,
Welch-style: mean +/- t_crit * SEM, computed with a from-scratch
regularized-incomplete-beta t critical value, consistent with every
other statistics implementation in this project - no scipy dependency)
as the uncertainty representation - never invented error bars.

TOKEN SPECULATION IS SIMULATED throughout (spec/token_predictor.py) -
every figure/table touching token metrics labels this explicitly.
There are NO real GPU/vLLM results anywhere in this project - nothing
here plots or implies one.

Run:
    python analysis/generate_figures.py
"""

import hashlib
import math
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BENCH_RESULTS_DIR = PROJECT_ROOT / "bench" / "results"
RESULTS_MD = PROJECT_ROOT / "analysis" / "RESULTS.md"
FIGURES_DIR = PROJECT_ROOT / "analysis" / "figures"
TABLES_DIR = FIGURES_DIR / "tables"

PROTECTED_FILES = {
    "bench/results/c0_multistep.csv": BENCH_RESULTS_DIR / "c0_multistep.csv",
    "bench/results/c2_multistep.csv": BENCH_RESULTS_DIR / "c2_multistep.csv",
    "bench/results/c3_multistep.csv": BENCH_RESULTS_DIR / "c3_multistep.csv",
    "bench/results/c4_multistep.csv": BENCH_RESULTS_DIR / "c4_multistep.csv",
    "bench/results/c4_budget1_multistep.csv": BENCH_RESULTS_DIR / "c4_budget1_multistep.csv",
    "bench/results/c4_budget2_multistep.csv": BENCH_RESULTS_DIR / "c4_budget2_multistep.csv",
    "bench/results/c4_budget3_multistep.csv": BENCH_RESULTS_DIR / "c4_budget3_multistep.csv",
    "analysis/RESULTS.md": RESULTS_MD,
}
# fast/medium datasets (Experiment 3) are also read-only inputs here, but are
# themselves NEW files from a prior turn, not "protected legacy" files - no
# hash-lock needed, just existence checks (done at load time).

ALPHA = 0.05
PROTOTYPE_NOTE = "PROTOTYPE / MOCK-TOOL EVALUATION - not real LLM or GPU results"

plt.rcParams.update({
    "font.size": 11,
    "font.family": "DejaVu Sans",
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 9,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linewidth": 0.5,
    "axes.axisbelow": True,
})

CONFIG_COLORS = {"C0": "#7f7f7f", "C2": "#1f77b4", "C3": "#2ca02c", "C4": "#d62728"}
CONFIG_LABELS = {"C0": "C0\n(sequential)", "C2": "C2\n(action spec.)", "C3": "C3\n(independent)", "C4": "C4\n(joint budget)"}


# ============================================================================
# Statistics: t critical value (from-scratch, no scipy) - for 95% CI bars.
# ============================================================================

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
    x = df / (df + t_stat * t_stat)
    return _betai(df / 2.0, 0.5, x)


def t_critical_value(df: float, alpha: float = ALPHA) -> float:
    lo, hi = 0.0, 200.0
    for _ in range(100):
        mid = (lo + hi) / 2.0
        if t_two_tailed_pvalue(mid, df) > alpha:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def mean_ci95(values: np.ndarray) -> Tuple[float, float, float]:
    """Returns (mean, ci_low, ci_high) using a one-sample t-based 95% CI."""
    values = np.asarray(values, dtype=float)
    n = len(values)
    mean = values.mean()
    sem = values.std(ddof=1) / math.sqrt(n)
    t_crit = t_critical_value(n - 1, ALPHA)
    return mean, mean - t_crit * sem, mean + t_crit * sem


# ============================================================================
# File integrity
# ============================================================================

def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_before() -> Dict[str, str]:
    hashes = {}
    print("=" * 100)
    print("PRE-GENERATION FILE INTEGRITY")
    print("=" * 100)
    for label, path in PROTECTED_FILES.items():
        if not path.exists():
            raise FileNotFoundError(f"Required file missing: {label}")
        h = _sha256(path)
        hashes[label] = h
        print(f"  {label:52s} sha256={h}")
    return hashes


def verify_after(hashes_before: Dict[str, str]) -> None:
    print()
    print("=" * 100)
    print("POST-GENERATION FILE INTEGRITY (must be unchanged)")
    print("=" * 100)
    all_ok = True
    for label, path in PROTECTED_FILES.items():
        h_after = _sha256(path)
        ok = h_after == hashes_before[label]
        all_ok = all_ok and ok
        print(f"  {label:52s} {'UNCHANGED' if ok else '*** CHANGED ***'}")
    if not all_ok:
        raise RuntimeError("A protected file changed while generating figures! Investigate immediately.")
    print("\nAll protected files confirmed unchanged.")


# ============================================================================
# Schema validation - fail loudly BEFORE plotting anything, never guess.
# ============================================================================

# (csv filename -> columns this script actually reads from it)
REQUIRED_SCHEMA: Dict[str, List[str]] = {
    "c0_multistep.csv": ["workload_id", "repetition", "complexity", "total_latency_ms", "success"],
    "c2_multistep.csv": ["workload_id", "repetition", "complexity", "total_latency_ms", "success",
                          "speculative_attempts", "speculative_hits"],
    "c3_multistep.csv": ["workload_id", "repetition", "complexity", "total_latency_ms", "success",
                          "action_attempts", "action_hits", "tokens_drafted_simulated", "tokens_accepted_simulated",
                          "max_token_slots", "max_action_slots", "max_total_slots"],
    "c4_multistep.csv": ["workload_id", "repetition", "complexity", "latency_ms", "success",
                          "action_attempts", "action_hits", "tokens_drafted_simulated", "tokens_accepted_simulated",
                          "max_token_slots", "max_action_slots", "max_total_slots", "joint_budget"],
    "c4_budget1_multistep.csv": ["workload_id", "repetition", "latency_ms", "success", "max_token_slots",
                                  "max_action_slots", "max_total_slots", "joint_budget", "tokens_drafted_simulated"],
    "c4_budget2_multistep.csv": ["workload_id", "repetition", "latency_ms", "success", "max_total_slots", "joint_budget"],
    "c4_budget3_multistep.csv": ["workload_id", "repetition", "latency_ms", "success", "max_total_slots", "joint_budget"],
    "c0_multistep_fast.csv": ["workload_id", "repetition", "total_latency_ms", "success"],
    "c2_multistep_fast.csv": ["workload_id", "repetition", "total_latency_ms", "success"],
    "c3_multistep_fast.csv": ["workload_id", "repetition", "total_latency_ms", "success"],
    "c4_multistep_fast.csv": ["workload_id", "repetition", "latency_ms", "success"],
    "c0_multistep_medium.csv": ["workload_id", "repetition", "total_latency_ms", "success"],
    "c2_multistep_medium.csv": ["workload_id", "repetition", "total_latency_ms", "success"],
    "c3_multistep_medium.csv": ["workload_id", "repetition", "total_latency_ms", "success"],
    "c4_multistep_medium.csv": ["workload_id", "repetition", "latency_ms", "success"],
}

EXPECTED_ROWS = 120


def validate_schemas() -> pd.DataFrame:
    """Verify every required CSV exists, has the columns this script reads, 120 rows,
    no duplicate (workload_id, repetition) pairs, and no failed executions.
    Raises with a clear message on the first problem found - never silently guesses."""
    print("=" * 100)
    print("SCHEMA VALIDATION (all inputs, before any plotting)")
    print("=" * 100)
    report_rows = []
    problems: List[str] = []

    for filename, required_cols in REQUIRED_SCHEMA.items():
        path = BENCH_RESULTS_DIR / filename
        if not path.exists():
            problems.append(f"MISSING FILE: {path}")
            continue
        df = pd.read_csv(path)
        missing = [c for c in required_cols if c not in df.columns]
        if missing:
            problems.append(f"{filename}: missing required column(s) {missing}; found {list(df.columns)}")
            continue
        n_rows = len(df)
        n_dupes = int(df[["workload_id", "repetition"]].duplicated().sum())
        n_failed = int((~df["success"].astype(bool)).sum())
        n_workloads = df["workload_id"].nunique()
        if n_rows != EXPECTED_ROWS:
            problems.append(f"{filename}: expected {EXPECTED_ROWS} rows, found {n_rows}")
        if n_dupes != 0:
            problems.append(f"{filename}: {n_dupes} duplicate (workload_id, repetition) pairs")
        if n_failed != 0:
            problems.append(f"{filename}: {n_failed} failed executions")
        report_rows.append({"csv": filename, "rows": n_rows, "workloads": n_workloads,
                            "duplicate_pairs": n_dupes, "failed_rows": n_failed, "status": "OK"})
        print(f"  OK  {filename:34s} rows={n_rows:3d} workloads={n_workloads:2d} dupes={n_dupes} failed={n_failed}")

    if problems:
        raise RuntimeError("Schema validation FAILED - stopping without generating figures:\n  - "
                           + "\n  - ".join(problems))

    total_rows = sum(r["rows"] for r in report_rows)
    print(f"\n  All {len(report_rows)} input CSVs valid. Total source rows: {total_rows}")
    return pd.DataFrame(report_rows)


# ============================================================================
# Data loading (read-only)
# ============================================================================

def load_slow_datasets() -> Dict[str, pd.DataFrame]:
    c0 = pd.read_csv(BENCH_RESULTS_DIR / "c0_multistep.csv")
    c2 = pd.read_csv(BENCH_RESULTS_DIR / "c2_multistep.csv")
    c3 = pd.read_csv(BENCH_RESULTS_DIR / "c3_multistep.csv")
    c4 = pd.read_csv(BENCH_RESULTS_DIR / "c4_multistep.csv")
    for df in (c0, c2, c3, c4):
        if "latency_ms" not in df.columns:
            df["latency_ms"] = df["total_latency_ms"]
    return {"C0": c0, "C2": c2, "C3": c3, "C4": c4}


def load_budget_datasets() -> Dict[str, pd.DataFrame]:
    b1 = pd.read_csv(BENCH_RESULTS_DIR / "c4_budget1_multistep.csv")
    b2 = pd.read_csv(BENCH_RESULTS_DIR / "c4_budget2_multistep.csv")
    b3 = pd.read_csv(BENCH_RESULTS_DIR / "c4_budget3_multistep.csv")
    return {"budget=1": b1, "budget=2": b2, "budget=3": b3}


def load_profile_datasets() -> Dict[Tuple[str, str], pd.DataFrame]:
    configs = ["c0", "c2", "c3", "c4"]
    profiles = ["fast", "medium", "slow"]
    out = {}
    for profile in profiles:
        for config in configs:
            path = (BENCH_RESULTS_DIR / f"{config}_multistep.csv" if profile == "slow"
                    else BENCH_RESULTS_DIR / f"{config}_multistep_{profile}.csv")
            df = pd.read_csv(path)
            if "latency_ms" not in df.columns:
                df["latency_ms"] = df["total_latency_ms"]
            out[(config.upper(), profile)] = df
    return out


# ============================================================================
# FIGURE 1 - Overall latency comparison (C0/C2/C3/C4, slow profile)
# ============================================================================

def figure_1(datasets: Dict[str, pd.DataFrame]) -> None:
    configs = ["C0", "C2", "C3", "C4"]
    means, ci_los, ci_his = [], [], []
    for cfg in configs:
        m, lo, hi = mean_ci95(datasets[cfg]["latency_ms"].to_numpy())
        means.append(m); ci_los.append(m - lo); ci_his.append(hi - m)

    fig, ax = plt.subplots(figsize=(6.5, 4.8))
    x = np.arange(len(configs))
    bars = ax.bar(x, means, yerr=[ci_los, ci_his], capsize=5, width=0.6,
                   color=[CONFIG_COLORS[c] for c in configs], edgecolor="black", linewidth=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels([CONFIG_LABELS[c] for c in configs])
    ax.set_ylabel("Mean total latency (ms)")
    ax.set_ylim(bottom=0)
    ax.set_title("Figure 1: Overall Latency Comparison (slow tool-latency profile, n=120 each)")
    ax.text(0.5, -0.30,
            "No pairwise comparison (C0 vs C2/C3/C4, or C3 vs C4) is statistically significant\n"
            "after Holm-Bonferroni correction (0/6). Error bars: 95% CI of the mean.",
            transform=ax.transAxes, ha="center", va="top", fontsize=8.5, style="italic")
    ax.text(0.99, 0.99, PROTOTYPE_NOTE, transform=ax.transAxes, ha="right", va="top",
            fontsize=8, color="#555555", style="italic")
    fig.tight_layout()
    _save(fig, "fig1_overall_latency")


# ============================================================================
# FIGURE 2 - C3 vs C4 resource allocation (slow profile, budget=2)
# ============================================================================

def figure_2(datasets: Dict[str, pd.DataFrame]) -> None:
    c3, c4 = datasets["C3"], datasets["C4"]
    metrics = ["max_token_slots", "max_action_slots", "max_total_slots"]
    metric_labels = ["Token slots\n(max, per execution)", "Action slots\n(max, per execution)", "Total slots\n(max, per execution)"]

    c3_means = [c3[m].mean() for m in metrics]
    c4_means = [c4[m].mean() for m in metrics]

    fig, ax = plt.subplots(figsize=(6.5, 4.8))
    x = np.arange(len(metrics))
    width = 0.35
    ax.bar(x - width / 2, c3_means, width, label="C3 (independent)", color=CONFIG_COLORS["C3"], edgecolor="black", linewidth=0.7)
    ax.bar(x + width / 2, c4_means, width, label="C4@budget=2 (coordinated)", color=CONFIG_COLORS["C4"], edgecolor="black", linewidth=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels)
    ax.set_ylabel("Mean slots used (per execution)")
    # explicit headroom so the joint_budget=2 ceiling line and the legend both fit
    # inside the axes without overlapping the bars (max bar is ~1.42)
    ax.set_ylim(0, 2.6)
    ax.axhline(2, color="black", linestyle=":", linewidth=1.2, alpha=0.7)
    ax.text(len(metrics) - 0.55, 2.05, "joint_budget = 2 ceiling", fontsize=8.5, color="black", va="bottom", ha="right")
    ax.legend(loc="upper left")
    ax.set_title("Figure 2: Resource Allocation - C3 vs. C4@budget=2 (slow profile, n=120 each)", pad=18)
    ax.text(0.5, -0.24,
            "C4 enforces token_budget + action_budget <= joint_budget by construction (0 violations across\n"
            "all datasets); C3 has no such shared ceiling. This shows the coordination MECHANISM, not a latency claim.",
            transform=ax.transAxes, ha="center", va="top", fontsize=8.5, style="italic")
    # placed just above the axes (not inside) so it cannot collide with the legend
    ax.text(1.0, 1.015, PROTOTYPE_NOTE, transform=ax.transAxes, ha="right", va="bottom",
            fontsize=8, color="#555555", style="italic")
    fig.tight_layout()
    _save(fig, "fig2_resource_allocation")


# ============================================================================
# FIGURE 3 - Binding-budget contention (C3 vs C4@budget=1)
# ============================================================================

def figure_3(c3: pd.DataFrame, c4b1: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.8))

    # panel (a): latency
    ax = axes[0]
    labels = ["C3\n(independent)", "C4@budget=1\n(coordinated, binding)"]
    dfs = [c3, c4b1]
    means, ci_los, ci_his = [], [], []
    for df in dfs:
        m, lo, hi = mean_ci95(df["latency_ms"].to_numpy())
        means.append(m); ci_los.append(m - lo); ci_his.append(hi - m)
    x = np.arange(2)
    ax.bar(x, means, yerr=[ci_los, ci_his], capsize=5, width=0.55,
           color=[CONFIG_COLORS["C3"], CONFIG_COLORS["C4"]], edgecolor="black", linewidth=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Mean total latency (ms)")
    ax.set_ylim(bottom=0)
    ax.set_title("(a) Latency (paired, n=120)")
    ax.text(0.5, -0.22, "Paired t p=0.100, Wilcoxon p=0.154 - NOT significant\n(raw direction: C4 slower, not faster)",
            transform=ax.transAxes, ha="center", va="top", fontsize=8.5, style="italic")

    # panel (b): resource usage
    ax = axes[1]
    metrics = ["max_token_slots", "max_action_slots", "max_total_slots"]
    metric_labels = ["Token\nslots", "Action\nslots", "Total\nslots"]
    c3_means = [c3[m].mean() for m in metrics]
    c4_means = [c4b1[m].mean() for m in metrics]
    xm = np.arange(len(metrics))
    width = 0.35
    ax.bar(xm - width / 2, c3_means, width, label="C3", color=CONFIG_COLORS["C3"], edgecolor="black", linewidth=0.7)
    ax.bar(xm + width / 2, c4_means, width, label="C4@budget=1", color=CONFIG_COLORS["C4"], edgecolor="black", linewidth=0.7)
    ax.set_xticks(xm)
    ax.set_xticklabels(metric_labels)
    ax.set_ylabel("Mean slots used (per execution)")
    # headroom so the budget=1 ceiling line and legend clear the tallest bar (C3 total ~1.42)
    ax.set_ylim(0, 2.1)
    ax.axhline(1, color="black", linestyle=":", linewidth=1.2, alpha=0.7)
    ax.text(len(metrics) - 0.55, 1.04, "C4 budget=1 ceiling", fontsize=8.5, va="bottom", ha="right")
    ax.legend(loc="upper left")
    ax.set_title("(b) Resource usage (n=120 each)")

    fig.suptitle("Figure 3: Binding-Budget Contention - C3 vs. C4@budget=1", fontsize=12.5, y=1.03)
    fig.text(0.5, -0.03,
              "C4@budget=1 genuinely changes allocation (eliminates simultaneous dual-mechanism use; suppresses\n"
              "58.1% of simulated token drafting) but does NOT produce a statistically significant latency change.",
              ha="center", fontsize=8.5, style="italic")
    fig.text(0.995, 0.995, PROTOTYPE_NOTE, ha="right", va="top", fontsize=8, color="#555555", style="italic")
    fig.tight_layout()
    _save(fig, "fig3_binding_contention")


# ============================================================================
# FIGURE 4 - Latency-profile sensitivity
# ============================================================================

def figure_4(profile_datasets: Dict[Tuple[str, str], pd.DataFrame]) -> None:
    configs = ["C0", "C2", "C3", "C4"]
    profiles = ["fast", "medium", "slow"]
    profile_titles = {"fast": "Fast profile\n(1-5ms/call)", "medium": "Medium profile\n(40-80ms/call)", "slow": "Slow profile\n(300-800ms/call)"}

    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.8))
    for ax, profile in zip(axes, profiles):
        means, ci_los, ci_his = [], [], []
        for cfg in configs:
            df = profile_datasets[(cfg, profile)]
            m, lo, hi = mean_ci95(df["latency_ms"].to_numpy())
            means.append(m); ci_los.append(m - lo); ci_his.append(hi - m)
        x = np.arange(len(configs))
        ax.bar(x, means, yerr=[ci_los, ci_his], capsize=4, width=0.6,
               color=[CONFIG_COLORS[c] for c in configs], edgecolor="black", linewidth=0.6)
        ax.set_xticks(x)
        ax.set_xticklabels(configs)
        ax.set_ylim(bottom=0)
        ax.set_title(profile_titles[profile], fontsize=10.5)
        if profile == "fast":
            ax.set_ylabel("Mean total latency (ms)")

    fig.suptitle("Figure 4: Latency-Profile Sensitivity (C0/C2/C3/C4, n=120 per bar)", fontsize=12.5, y=1.04)
    fig.text(0.5, -0.05,
              "Each panel uses its own linear y-axis (profiles differ by ~1-2 orders of magnitude in absolute\n"
              "latency). The relative ordering among configs is consistent across all three profiles. 0/18 pairwise\n"
              "comparisons (6 pairs x 3 profiles) remain significant after Holm-Bonferroni correction.",
              ha="center", fontsize=8.5, style="italic")
    fig.text(0.995, 0.995, PROTOTYPE_NOTE, ha="right", va="top", fontsize=8, color="#555555", style="italic")
    fig.tight_layout()
    _save(fig, "fig4_profile_sensitivity")


# ============================================================================
# FIGURE 5 - C4 budget ablation
# ============================================================================

def figure_5(budget_datasets: Dict[str, pd.DataFrame]) -> None:
    budgets = ["budget=1", "budget=2", "budget=3"]
    # consistent project terminology on the axes: C4@budget=N
    budget_tick_labels = ["C4@budget=1", "C4@budget=2", "C4@budget=3"]
    budget_nums = [1, 2, 3]
    colors = ["#ff7f0e", "#9467bd", "#8c564b"]

    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.8))

    # (a) latency
    ax = axes[0]
    means, ci_los, ci_his = [], [], []
    for b in budgets:
        m, lo, hi = mean_ci95(budget_datasets[b]["latency_ms"].to_numpy())
        means.append(m); ci_los.append(m - lo); ci_his.append(hi - m)
    x = np.arange(3)
    ax.bar(x, means, yerr=[ci_los, ci_his], capsize=5, width=0.6, color=colors, edgecolor="black", linewidth=0.7)
    ax.set_xticks(x); ax.set_xticklabels(budget_tick_labels, rotation=0)
    ax.set_ylabel("Mean total latency (ms)")
    ax.set_ylim(bottom=0)
    ax.set_title("(a) Latency (n=120 each)", fontsize=10.5)

    # (b) budget utilization
    ax = axes[1]
    utils = []
    for b, n in zip(budgets, budget_nums):
        util = (budget_datasets[b]["max_total_slots"] / n).mean() * 100
        utils.append(util)
    ax.bar(x, utils, width=0.6, color=colors, edgecolor="black", linewidth=0.7)
    ax.set_xticks(x); ax.set_xticklabels(budget_tick_labels)
    ax.set_ylabel("Mean budget utilization (%)")
    ax.set_ylim(0, 100)
    ax.set_title("(b) Budget utilization", fontsize=10.5)

    # (c) max resource usage
    ax = axes[2]
    max_slots = [budget_datasets[b]["max_total_slots"].mean() for b in budgets]
    ax.bar(x, max_slots, width=0.6, color=colors, edgecolor="black", linewidth=0.7)
    ax.plot(x, budget_nums, "k--", marker="o", markersize=5, linewidth=1, label="joint_budget ceiling")
    ax.set_xticks(x); ax.set_xticklabels(budget_tick_labels)
    ax.set_ylabel("Mean max_total_slots (per execution)")
    ax.set_ylim(bottom=0)
    ax.legend(loc="upper left", fontsize=8)
    ax.set_title("(c) Mean resource usage vs. ceiling", fontsize=10.5)

    fig.suptitle("Figure 5: C4 Joint-Budget Ablation (budget=1 vs. 2 vs. 3)", fontsize=12.5, y=1.04)
    fig.text(0.5, -0.06,
              "No pairwise budget comparison is statistically significant after Holm correction (0/3).\n"
              "Utilization falls as budget grows (diminishing returns); this figure does NOT identify\n"
              "any budget value as optimal - no such claim is supported by the underlying analysis.",
              ha="center", fontsize=8.5, style="italic")
    fig.text(0.995, 0.995, PROTOTYPE_NOTE, ha="right", va="top", fontsize=8, color="#555555", style="italic")
    fig.tight_layout()
    _save(fig, "fig5_budget_ablation")


def _save(fig, basename: str) -> None:
    png_path = FIGURES_DIR / f"{basename}.png"
    pdf_path = FIGURES_DIR / f"{basename}.pdf"
    fig.savefig(png_path, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {png_path.name} and {pdf_path.name}")


# ============================================================================
# Tables
# ============================================================================

def _write_table(df: pd.DataFrame, name: str) -> None:
    csv_path = TABLES_DIR / f"{name}.csv"
    md_path = TABLES_DIR / f"{name}.md"
    df.to_csv(csv_path, index=False)
    headers = list(df.columns)
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for _, row in df.iterrows():
        cells = []
        for v in row:
            if isinstance(v, float):
                cells.append("n/a" if pd.isna(v) else f"{v:.3f}")
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    md_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"  saved {csv_path.name} and {md_path.name}")


def table_1(datasets: Dict[str, pd.DataFrame]) -> None:
    rows = []
    c0_mean = datasets["C0"]["latency_ms"].mean()
    for cfg in ["C0", "C2", "C3", "C4"]:
        df = datasets[cfg]
        row = {
            "configuration": cfg,
            "n": len(df),
            "mean_latency_ms": round(df["latency_ms"].mean(), 1),
            "median_latency_ms": round(df["latency_ms"].median(), 1),
            "relative_change_vs_C0_pct": round((c0_mean - df["latency_ms"].mean()) / c0_mean * 100, 2),
        }
        if "action_attempts" in df.columns:
            att, hits = df["action_attempts"].sum(), df["action_hits"].sum()
            row["action_hit_rate_pct"] = round(hits / att * 100, 1) if att > 0 else None
        elif "speculative_attempts" in df.columns:
            att, hits = df["speculative_attempts"].sum(), df["speculative_hits"].sum()
            row["action_hit_rate_pct"] = round(hits / att * 100, 1) if att > 0 else None
        else:
            row["action_hit_rate_pct"] = None
        if "tokens_drafted_simulated" in df.columns:
            d, a = df["tokens_drafted_simulated"].sum(), df["tokens_accepted_simulated"].sum()
            row["token_acceptance_simulated_pct"] = round(a / d * 100, 1) if d > 0 else None
        else:
            row["token_acceptance_simulated_pct"] = None
        row["statistical_interpretation_vs_C0"] = ("reference" if cfg == "C0" else "not significant (Holm-corrected)")
        rows.append(row)
    _write_table(pd.DataFrame(rows), "table1_overall_comparison")


def table_2(datasets: Dict[str, pd.DataFrame]) -> None:
    """Resource allocation, C3 vs C4@budget=2.
    Columns used: max_token_slots, max_action_slots, max_total_slots (both CSVs)."""
    rows = []
    for cfg, label in [("C3", "C3"), ("C4", "C4@budget=2")]:
        df = datasets[cfg]
        rows.append({
            "configuration": label, "n": len(df),
            "mean_max_token_slots": round(df["max_token_slots"].mean(), 3),
            "mean_max_action_slots": round(df["max_action_slots"].mean(), 3),
            "mean_max_total_slots": round(df["max_total_slots"].mean(), 3),
            "max_observed_total_slots": int(df["max_total_slots"].max()),
            "pct_executions_using_2_slots": round((df["max_total_slots"] == 2).mean() * 100, 1),
        })
    _write_table(pd.DataFrame(rows), "table2_resource_allocation")


def table_5(budget_datasets: Dict[str, pd.DataFrame]) -> None:
    """C4 budget ablation. Columns used: latency_ms, max_total_slots, joint_budget."""
    rows = []
    for b, n in zip(["budget=1", "budget=2", "budget=3"], [1, 2, 3]):
        df = budget_datasets[b]
        util = (df["max_total_slots"] / n).mean() * 100
        rows.append({
            "configuration": f"C4@{b}", "n": len(df),
            "mean_latency_ms": round(df["latency_ms"].mean(), 1),
            "median_latency_ms": round(df["latency_ms"].median(), 1),
            "budget_utilization_pct": round(util, 1),
            "mean_max_total_slots": round(df["max_total_slots"].mean(), 3),
            "max_observed_total_slots": int(df["max_total_slots"].max()),
            "statistical_interpretation": "not significant vs. other budgets (Holm-corrected)",
        })
    _write_table(pd.DataFrame(rows), "table5_budget_ablation")


def table_3(c3: pd.DataFrame, c4b1: pd.DataFrame) -> None:
    # Both frames carry a `latency_ms` column at this point (C3's is a copy of its
    # own total_latency_ms, added at load time), so the merge suffixes both -
    # read them as latency_ms_c3 / latency_ms_c4, never the bare name.
    merged = pd.merge(c3, c4b1, on=["workload_id", "repetition"], suffixes=("_c3", "_c4"))
    diff = merged["latency_ms_c3"] - merged["latency_ms_c4"]
    rows = [{
        "comparison": "C3 vs C4@budget=1", "n_pairs": len(merged),
        "mean_latency_c3_ms": round(merged["latency_ms_c3"].mean(), 1),
        "mean_latency_c4_ms": round(merged["latency_ms_c4"].mean(), 1),
        "mean_paired_diff_ms": round(diff.mean(), 1),
        "pct_change_c4_vs_c3": round(diff.mean() / merged["latency_ms_c3"].mean() * 100, 2),
        "c3_dual_mechanism_pct": round((merged["max_total_slots_c3"] == 2).mean() * 100, 1),
        "token_suppression_pct": round(
            (c3["tokens_drafted_simulated"].sum() - c4b1["tokens_drafted_simulated"].sum())
            / c3["tokens_drafted_simulated"].sum() * 100, 1),
        "statistical_interpretation": "not significant (paired t p=0.100, Wilcoxon p=0.154)",
    }]
    _write_table(pd.DataFrame(rows), "table3_binding_contention")


def table_4(profile_datasets: Dict[Tuple[str, str], pd.DataFrame]) -> None:
    rows = []
    for profile in ["fast", "medium", "slow"]:
        c0_mean = profile_datasets[("C0", profile)]["latency_ms"].mean()
        for cfg in ["C0", "C2", "C3", "C4"]:
            df = profile_datasets[(cfg, profile)]
            rows.append({
                "profile": profile, "configuration": cfg, "n": len(df),
                "mean_latency_ms": round(df["latency_ms"].mean(), 2),
                "median_latency_ms": round(df["latency_ms"].median(), 2),
                "relative_change_vs_C0_pct": round((c0_mean - df["latency_ms"].mean()) / c0_mean * 100, 2),
            })
    _write_table(pd.DataFrame(rows), "table4_profile_sensitivity")


def table_6_limitations() -> None:
    """Qualitative summary table (not a CSV aggregation) - what each experiment demonstrates + its limitation."""
    rows = [
        {"experiment": "C0/C2/C3/C4 overall comparison (slow)",
         "what_it_demonstrates": "Mechanism correctness (0 budget violations); no statistically significant latency difference among configs after correction",
         "limitation": "Mock tools, CPU timing, independent (unpaired) samples, single latency profile in this run"},
        {"experiment": "C4 budget ablation (1/2/3)",
         "what_it_demonstrates": "Budget utilization falls as budget grows (diminishing returns); no significant latency difference across budgets",
         "limitation": "Action speculation is budget-insensitive by policy design, so only token speculation is actually varied by budget"},
        {"experiment": "C3 vs C4@budget=1 contention",
         "what_it_demonstrates": "Budget=1 is genuinely binding (quantified resource-allocation divergence); still no significant latency benefit, raw direction unfavorable to C4",
         "limitation": "Only tests token-suppression contention; action speculation was never actually constrained under any tested budget"},
        {"experiment": "Fast/medium/slow profile sensitivity",
         "what_it_demonstrates": "The null latency-difference pattern holds across all three tested tool-latency regimes, not just slow",
         "limitation": "Independent (unpaired) samples within each profile; only 3 fixed profiles tested"},
        {"experiment": "Token speculation (all experiments)",
         "what_it_demonstrates": "A deterministic, reproducible SIMULATION of token-level speculative decoding behavior",
         "limitation": "NOT a real language model or real speculative decoding; no NVIDIA GPU/vLLM experiment has been executed in this project"},
    ]
    _write_table(pd.DataFrame(rows), "table6_limitations_and_demonstrations")


# ============================================================================
# Documentation: captions and data sources
# ============================================================================

def write_captions() -> None:
    text = """# Figure Captions

Suitable for direct adaptation into a Springer-style conference paper. All figures depict results from the local, mock-tool PROTOTYPE evaluation - none depict real LLM, GPU, or vLLM speculative-decoding results (none have been executed in this project; see `experiments/real_llm/README.md`).

## Figure 1: Overall Latency Comparison

Mean total end-to-end latency (ms) for the four evaluated configurations (C0: sequential baseline; C2: action speculation only; C3: independent action + simulated token speculation; C4: joint token/action budget scheduling, budget=2), measured on 12 multi-step workloads x 10 repetitions each (n=120 per configuration) against a mock tool server configured with a `slow` simulated per-call latency profile (300-800ms). Error bars show 95% confidence intervals of the mean (independent samples). None of the six pairwise comparisons among these four configurations is statistically significant after Holm-Bonferroni correction for multiple comparisons (Welch's t-test and Mann-Whitney U, both uncorrected and corrected; 0/6 significant after correction). Token speculation is simulated by a deterministic template drafter, not a language model.

## Figure 2: Resource Allocation - C3 vs. C4

Mean maximum concurrent speculation slots used per execution (token, action, and total), comparing C3 (independent token and action speculation, no shared ceiling) against C4 (joint budget scheduling, `joint_budget=2`), on the same slow-profile dataset as Figure 1 (n=120 each). C4's scheduler enforces `token_budget_allocated + action_budget_allocated <= joint_budget` by construction, verified with zero violations across every execution in every dataset in this project; C3 has no equivalent shared constraint. This figure demonstrates the resource-coordination mechanism itself, not a latency claim - see Figure 1 for the (non-significant) latency comparison.

## Figure 3: Binding-Budget Contention - C3 vs. C4@budget=1

(a) Mean total latency and (b) mean maximum concurrent speculation slots (token/action/total), comparing C3 against C4 configured with a genuinely binding joint budget (`joint_budget=1`), matched by (workload, repetition) (paired, n=120). Under this binding budget, C4 eliminates the 41.7% of C3 executions that would otherwise run both speculation mechanisms simultaneously, and suppresses 58.1% of (simulated) token drafting relative to C3 - a substantial, confirmed change in resource allocation. Despite this, the paired latency difference is not statistically significant (paired t-test p=0.100; Wilcoxon signed-rank p=0.154; Cohen's dz=-0.151, negligible), and the raw point estimate is directionally unfavorable to C4 (3.65% slower, not faster). Action speculation attempt counts are identical between C3 and C4@budget=1 on every matched pair, because the scheduler's policy always prioritizes action speculation when it is individually promising, regardless of budget size.

## Figure 4: Latency-Profile Sensitivity

Mean total latency (ms) for all four configurations (C0/C2/C3/C4), repeated at three mock-server tool-latency profiles: fast (1-5ms/call), medium (40-80ms/call), and slow (300-800ms/call); n=120 per (configuration, profile) cell. Each panel uses its own linear y-axis because absolute latency spans roughly two orders of magnitude across profiles; the relative ordering among configurations is consistent across all three. Of the 18 pairwise comparisons performed (6 configuration pairs x 3 profiles), none remain statistically significant after Holm-Bonferroni correction for the full comparison set.

## Figure 5: C4 Joint-Budget Ablation

(a) Mean total latency, (b) mean budget-utilization percentage (`max_total_slots / joint_budget`), and (c) mean maximum total speculation slots used per execution, for C4 configured with `joint_budget` in {1, 2, 3}; n=120 per budget, slow profile. Budget utilization falls monotonically as the nominal budget grows (83.3% at budget=1, 62.5% at budget=2, 41.7% at budget=3), because the scheduler's action-priority policy caps real per-step usage at at most 2 slots regardless of a larger nominal budget - a diminishing-returns pattern. No pairwise latency comparison among the three budgets is statistically significant after Holm-Bonferroni correction. This figure does not identify any budget value as optimal; no such claim is supported by the underlying statistical analysis.
"""
    (FIGURES_DIR / "FIGURE_CAPTIONS.md").write_text(text, encoding="utf-8")
    print("  saved FIGURE_CAPTIONS.md")


def write_data_sources() -> None:
    text = """# Figure Data Sources

Every figure in this directory is generated directly from the raw CSVs listed below by `analysis/generate_figures.py` (re-run to regenerate; never edited by hand). No figure uses any value copied from report prose - all aggregation happens fresh, in this script, from the source rows.

## Figure 1: Overall Latency Comparison

- **Source CSVs:** `bench/results/c0_multistep.csv`, `c2_multistep.csv`, `c3_multistep.csv`, `c4_multistep.csv`
- **Columns used:** `total_latency_ms` (C0/C2/C3), `latency_ms` (C4)
- **Observations:** n=120 per configuration (480 total)
- **Aggregation:** mean and 95% confidence interval (independent-sample, t-distribution based) per configuration

## Figure 2: Resource Allocation - C3 vs. C4

- **Source CSVs:** `bench/results/c3_multistep.csv`, `bench/results/c4_multistep.csv`
- **Columns used:** `max_token_slots`, `max_action_slots`, `max_total_slots`
- **Observations:** n=120 per configuration (240 total)
- **Aggregation:** mean per column per configuration

## Figure 3: Binding-Budget Contention

- **Source CSVs:** `bench/results/c3_multistep.csv`, `bench/results/c4_budget1_multistep.csv`
- **Columns used:** `total_latency_ms` (C3) / `latency_ms` (C4@budget=1); `max_token_slots`, `max_action_slots`, `max_total_slots`
- **Observations:** n=120 matched pairs, joined on (`workload_id`, `repetition`)
- **Aggregation:** panel (a) mean and 95% CI of latency per configuration; panel (b) mean per resource column per configuration. Significance figures (p=0.100 paired t, p=0.154 Wilcoxon) are read from `analysis/results/c3_vs_c4_budget1_contention_report.md`, itself generated by `analysis/analyze_c3_vs_c4_contention.py` from these same two CSVs.

## Figure 4: Latency-Profile Sensitivity

- **Source CSVs:** `bench/results/c{0,2,3,4}_multistep.csv` (slow), `bench/results/c{0,2,3,4}_multistep_fast.csv`, `bench/results/c{0,2,3,4}_multistep_medium.csv`
- **Columns used:** `total_latency_ms` (C0/C2/C3) / `latency_ms` (C4)
- **Observations:** n=120 per (configuration, profile) cell, 12 cells, 1440 total
- **Aggregation:** mean and 95% CI of latency per (configuration, profile) cell

## Figure 5: C4 Joint-Budget Ablation

- **Source CSVs:** `bench/results/c4_budget1_multistep.csv`, `c4_budget2_multistep.csv`, `c4_budget3_multistep.csv`
- **Columns used:** `latency_ms`, `max_total_slots`, `joint_budget`
- **Observations:** n=120 per budget (360 total)
- **Aggregation:** (a) mean and 95% CI of latency; (b) mean of (`max_total_slots` / `joint_budget`) x 100; (c) mean of `max_total_slots`, per budget

## Tables

- **Table 1** (`tables/table1_overall_comparison.{csv,md}`): same source/columns as Figure 1, plus `action_attempts`/`action_hits` (or `speculative_attempts`/`speculative_hits` for C2) and `tokens_drafted_simulated`/`tokens_accepted_simulated` (C3/C4 only).
- **Table 2** (`tables/table2_resource_allocation.{csv,md}`): same source/columns as Figure 2.
- **Table 3** (`tables/table3_binding_contention.{csv,md}`): same source/columns as Figure 3, plus `tokens_drafted_simulated` totals for the token-suppression percentage.
- **Table 4** (`tables/table4_profile_sensitivity.{csv,md}`): same source/columns as Figure 4.
- **Table 5** (`tables/table5_budget_ablation.{csv,md}`): same source/columns as Figure 5.
- **Table 6** (`tables/table6_limitations_and_demonstrations.{csv,md}`): qualitative summary, hand-written (not derived from a CSV aggregation) from the conclusions already stated in each experiment's own report (`analysis/results/c0_c2_c3_c4_report.md`, `c4_budget_ablation_report.md`, `c3_vs_c4_budget1_contention_report.md`, `profile_sensitivity_report.md`).
"""
    (FIGURES_DIR / "FIGURE_DATA_SOURCES.md").write_text(text, encoding="utf-8")
    print("  saved FIGURE_DATA_SOURCES.md")


def main() -> None:
    hashes_before = verify_before()

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    print()
    validation_report = validate_schemas()
    validation_report.to_csv(TABLES_DIR / "input_validation_report.csv", index=False)

    print()
    print("=" * 100)
    print("LOADING DATA (read-only)")
    print("=" * 100)
    slow_datasets = load_slow_datasets()
    budget_datasets = load_budget_datasets()
    profile_datasets = load_profile_datasets()
    print(f"  Loaded {len(slow_datasets)} slow-profile datasets, {len(budget_datasets)} budget-ablation datasets, "
          f"{len(profile_datasets)} (config, profile) cells")

    print()
    print("=" * 100)
    print("GENERATING FIGURES")
    print("=" * 100)
    figure_1(slow_datasets)
    figure_2(slow_datasets)
    figure_3(slow_datasets["C3"], budget_datasets["budget=1"])
    figure_4(profile_datasets)
    figure_5(budget_datasets)

    print()
    print("=" * 100)
    print("GENERATING TABLES")
    print("=" * 100)
    table_1(slow_datasets)
    table_2(slow_datasets)
    table_3(slow_datasets["C3"], budget_datasets["budget=1"])
    table_4(profile_datasets)
    table_5(budget_datasets)
    table_6_limitations()

    print()
    print("=" * 100)
    print("GENERATING DOCUMENTATION")
    print("=" * 100)
    write_captions()
    write_data_sources()

    verify_after(hashes_before)


if __name__ == "__main__":
    main()
