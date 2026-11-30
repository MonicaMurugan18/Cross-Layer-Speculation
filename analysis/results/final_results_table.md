# Final Results Table (Conference-Paper-Ready)

**ALL figures on this page are from the local, mock-tool PROTOTYPE.** Tool calls are deterministic, CPU-timed HTTP requests to `tools/server.py` with randomized simulated latency; `ActionPredictor`/`TokenPredictor` are fixed regex/template rule sets, not learned models; **token speculation is SIMULATED** (`spec/token_predictor.py` - never a real language model, never real speculative decoding). No NVIDIA GPU, vLLM, or real LLM was used to produce any number below. See `experiments/real_llm/README.md`/`ENVIRONMENT.md` for the (not-yet-executed) real-LLM validation plan.

## Table 1 — Primary Comparison (slow tool-latency profile, n=120 per configuration)

12 workloads × 10 repetitions, independent samples per configuration, Welch's t-test + Mann-Whitney U with Holm-Bonferroni correction across the 6 pairwise comparisons.

| Configuration | Mean latency (ms) | Median latency (ms) | Relative change vs. C0 | Action hit rate | Token acceptance (SIMULATED) | Resource usage (mean / max total slots) | Statistical interpretation |
|---|---|---|---|---|---|---|---|
| C0 (sequential baseline) | 1570.3 | 1462.8 | — (reference) | n/a (no speculation) | n/a | n/a | reference condition |
| C2 (action speculation only) | 1411.4 | 1328.1 | +10.1% | 28.6% | n/a | 1.500 / 2 | not significant vs. C0 after Holm correction (p=1.000) |
| C3 (independent action + simulated token speculation) | 1374.8 | 1219.2 | +12.4% | 28.6% | 95.3% | 1.417 / 2 | not significant vs. C0 after Holm correction (p=1.000) |
| C4 (joint budget scheduling, budget=2) | 1393.3 | 1197.9 | +11.3% | 28.6% | 94.7% | 1.250 / 2 | not significant vs. C0 or vs. C3 after Holm correction (p=1.000 both) |

**Headline result:** none of the 6 pairwise comparisons (C0/C2/C3/C4) are statistically significant after Holm-Bonferroni correction (0/6 corrected, 0/6 uncorrected). All effect sizes for C2/C3/C4 vs. C0 are negligible-to-small (Cohen's d 0.19–0.24); C3-vs-C4 is negligible (d=-0.02). Source: `analysis/results/c0_c2_c3_c4_report.md`, `analysis/results/c0_c2_c3_c4_summary.csv`, `analysis/results/c0_c2_c3_c4_comparison.csv`.

## Table 2 — C4 Joint-Budget Ablation (slow profile, n=120 per budget)

| Budget | Mean latency (ms) | Budget utilization | Statistical interpretation |
|---|---|---|---|
| C4, budget=1 | 1424.9 | 83.3% | — |
| C4, budget=2 | 1414.9 | 62.5% | not significant vs. budget=1 (p=1.000 Holm) |
| C4, budget=3 | 1375.5 | 41.7% | not significant vs. budget=1 or budget=2 (p=1.000 Holm both) |

Budget utilization falls monotonically as budget grows — the scheduler's action-priority policy caps real usage at ≤2 slots regardless of a larger nominal budget, so budget=3's extra capacity goes largely unused (classic diminishing returns). Source: `analysis/results/c4_budget_ablation_report.md`.

## Table 3 — Resource-Contention Experiment (C3 vs. C4@budget=1, paired, n=120)

| Comparison | Mean paired difference (C3−C4) | % change (C4 vs. C3) | Statistical interpretation |
|---|---|---|---|
| C3 vs. C4@budget=1 | −50.1 ms | −3.65% (C4 slower) | not significant (paired t p=0.100, Wilcoxon p=0.154), negligible effect (dz=−0.151) |

Manipulation check confirms budget=1 is genuinely binding: it eliminates the 41.7% of C3 executions that run both mechanisms simultaneously, and suppresses 58.1% of (simulated) token drafting — but action speculation is completely budget-insensitive (identical attempts on every matched row) because the scheduler always prioritizes action when promising, regardless of budget size. Source: `analysis/results/c3_vs_c4_budget1_contention_report.md`.

## Table 4 — Latency-Profile Sensitivity (fast / medium / slow, n=120 per cell)

| Configuration | fast (ms) | medium (ms) | slow (ms) |
|---|---|---|---|
| C0 | 67.3 | 230.7 | 1570.3 |
| C2 | 60.1 | 193.8 | 1411.4 |
| C3 | 56.4 | 191.6 | 1374.8 |
| C4 | 57.2 | 197.6 | 1393.3 |

0/18 comparisons (6 pairs × 3 profiles) remain significant after Holm-Bonferroni correction. The relative ordering and the C4 scheduler's per-step decision distribution are identical across all three profiles — the "no detectable difference" pattern is not specific to `slow`. Source: `analysis/results/profile_sensitivity_report.md`.

## Notes on interpretation

- "Relative change vs. C0" and all percentage figures are **observed differences in the collected data**, not claims of statistical significance unless explicitly stated otherwise.
- "Token acceptance" is **always SIMULATED** — from `spec/token_predictor.py`'s deterministic template drafter, never a real model.
- "Resource usage" (mean/max total slots) reflects concurrent action+token speculation slots actually used per execution, capped by `joint_budget` for C4.
- Every comparison in this document is reported with its correction status; **no comparison anywhere in this table survives multiple-comparison correction.**
