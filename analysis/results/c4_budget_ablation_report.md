# C4 Joint-Budget Ablation: B1 (budget=1) vs B2 (budget=2) vs B3 (budget=3)

**This is a local, mock-tool, prototype-evaluation ablation.** Same deterministic mock tools, the same deterministic/rule-based `ActionPredictor`/`TokenPredictor`, and CPU-based timing as every other stage of this project. Token speculation is a deterministic SIMULATION (`spec/token_predictor.py`) - not a real language model, not real speculative decoding. Nothing here establishes real GPU/vLLM/production performance.

**This ablation is not designed to prove C4 works.** The prior controlled comparison (`analysis/analyze_c0_c2_c3_c4.py`) found C4 was not statistically faster than C3 at budget=2. This ablation asks a narrower question: does changing the shared budget produce a useful latency/resource trade-off - and reports a null result plainly if that is what the data shows.

**Methodological note:** the three budget runs are SEPARATE, independent benchmark invocations - `(workload_id, repetition)` is a matched design key, not a paired random-draw key. All statistics below use independent-sample tests (Welch's t-test, Mann-Whitney U), not a paired test.

## 1-3. Latency: Overall, By Complexity, By Workload

### Overall

| config | joint_budget | n | mean_latency_ms | median_latency_ms | std_latency_ms | min_latency_ms | max_latency_ms | mean_tool_wait_ms | B2_vs_B1_pct | B3_vs_B1_pct | B3_vs_B2_pct |
|---|---|---|---|---|---|---|---|---|---|---|---|
| B1 | 1 | 120 | 1424.890 | 1245.385 | 873.467 | 317.721 | 3511.900 | 1539.211 | 0.700 | 3.464 | 2.783 |
| B2 | 2 | 120 | 1414.920 | 1320.563 | 846.535 | 330.130 | 3433.285 | 1523.968 | 0.700 | 3.464 | 2.783 |
| B3 | 3 | 120 | 1375.538 | 1270.508 | 769.239 | 334.722 | 3406.561 | 1490.363 | 0.700 | 3.464 | 2.783 |

### By complexity

| complexity | config | n | mean_latency_ms | median_latency_ms | std_latency_ms | min_latency_ms | max_latency_ms | mean_tool_wait_ms | B2_vs_B1_pct | B3_vs_B1_pct | B3_vs_B2_pct |
|---|---|---|---|---|---|---|---|---|---|---|---|
| simple | B1 | 30 | 540.147 | 527.196 | 144.276 | 317.721 | 819.243 | 521.736 | 3.257 | -4.499 | -8.017 |
| simple | B2 | 30 | 522.553 | 509.212 | 152.727 | 330.130 | 812.949 | 505.427 | 3.257 | -4.499 | -8.017 |
| simple | B3 | 30 | 564.447 | 568.305 | 127.141 | 334.722 | 796.895 | 547.549 | 3.257 | -4.499 | -8.017 |
| medium | B1 | 50 | 1167.054 | 1177.274 | 383.293 | 452.397 | 2163.881 | 1314.000 | -1.651 | -2.752 | -1.084 |
| medium | B2 | 50 | 1186.321 | 1149.982 | 414.922 | 371.416 | 2175.025 | 1336.049 | -1.651 | -2.752 | -1.084 |
| medium | B3 | 50 | 1199.176 | 1218.755 | 359.998 | 564.279 | 2137.274 | 1356.172 | -1.651 | -2.752 | -1.084 |
| complex | B1 | 40 | 2410.743 | 2416.288 | 666.116 | 1368.668 | 3511.900 | 2583.831 | 1.692 | 8.563 | 6.989 |
| complex | B2 | 40 | 2369.943 | 2318.812 | 581.343 | 1534.030 | 3433.285 | 2522.775 | 1.692 | 8.563 | 6.989 |
| complex | B3 | 40 | 2204.309 | 2139.173 | 616.667 | 1360.324 | 3406.561 | 2365.213 | 1.692 | 8.563 | 6.989 |

### By workload

| workload_id | B1_mean_latency_ms | B2_mean_latency_ms | B3_mean_latency_ms | B2_vs_B1_pct | B3_vs_B1_pct | B3_vs_B2_pct |
|---|---|---|---|---|---|---|
| W01 | 584.659 | 475.280 | 565.317 | 18.708 | 3.308 | -18.944 |
| W02 | 550.484 | 491.919 | 530.806 | 10.639 | 3.575 | -7.905 |
| W03 | 485.299 | 600.459 | 597.218 | -23.730 | -23.062 | 0.540 |
| W04 | 1177.917 | 1186.514 | 1216.727 | -0.730 | -3.295 | -2.546 |
| W05 | 584.417 | 614.418 | 705.113 | -5.133 | -20.652 | -14.761 |
| W06 | 1579.540 | 1751.805 | 1626.095 | -10.906 | -2.947 | 7.176 |
| W07 | 1260.424 | 1170.992 | 1201.526 | 7.095 | 4.673 | -2.608 |
| W08 | 1232.972 | 1207.878 | 1246.417 | 2.035 | -1.090 | -3.191 |
| W09 | 1761.465 | 1805.196 | 1578.755 | -2.483 | 10.373 | 12.544 |
| W10 | 1837.590 | 1892.145 | 1776.756 | -2.969 | 3.311 | 6.098 |
| W11 | 2876.232 | 2865.248 | 2762.419 | 0.382 | 3.957 | 3.589 |
| W12 | 3167.685 | 2917.182 | 2699.304 | 7.908 | 14.786 | 7.469 |

Largest B3-vs-B1 improvement: **W12** (14.8%). Largest B3-vs-B1 regression: **W03** (-23.1%). Reported without cherry-picking - see the full table above.

## 4-5. Action Speculation: Attempts/Hits/Misses/Hit Rate

| config | joint_budget | total_action_attempts | total_action_hits | total_action_misses | overall_action_hit_rate_pct | mean_per_run_action_hit_rate |
|---|---|---|---|---|---|---|
| B1 | 1 | 140 | 40 | 100 | 28.571 | 0.361 |
| B2 | 2 | 140 | 40 | 100 | 28.571 | 0.361 |
| B3 | 3 | 140 | 40 | 100 | 28.571 | 0.361 |

Action attempts, hits, and misses are driven by the same deterministic `ActionPredictor` and workload set at every budget - only whether the scheduler ALLOCATES budget to act on a prediction changes with `joint_budget`; the underlying prediction accuracy does not.

## 6-7. Simulated Token Drafting and Acceptance

**All figures below are SIMULATED (`spec/token_predictor.py`) - not real LLM token measurements.**

| config | joint_budget | total_tokens_drafted_simulated | total_tokens_accepted_simulated | overall_token_acceptance_rate_simulated_pct | mean_per_run_tokens_drafted_simulated | mean_per_run_token_acceptance_rate_simulated |
|---|---|---|---|---|---|---|
| B1 | 1 | 360 | 340 | 94.444 | 3.000 | 0.968 |
| B2 | 2 | 750 | 710 | 94.667 | 6.250 | 0.958 |
| B3 | 3 | 750 | 710 | 94.667 | 6.250 | 0.958 |

## 8. Scheduler Decision Distribution

| config | joint_budget | scheduler_decision | step_count | pct_of_all_steps |
|---|---|---|---|---|
| B1 | 1 | action_only | 50 | 15.152 |
| B1 | 1 | both | 90 | 27.273 |
| B1 | 1 | none | 110 | 33.333 |
| B1 | 1 | token_only | 80 | 24.242 |
| B2 | 2 | action_only | 50 | 15.152 |
| B2 | 2 | both | 90 | 27.273 |
| B2 | 2 | none | 110 | 33.333 |
| B2 | 2 | token_only | 80 | 24.242 |
| B3 | 3 | action_only | 50 | 15.152 |
| B3 | 3 | both | 90 | 27.273 |
| B3 | 3 | none | 110 | 33.333 |
| B3 | 3 | token_only | 80 | 24.242 |

## 9. Maximum Resource Usage

| config | joint_budget | mean_max_token_slots | mean_max_action_slots | mean_max_total_slots | max_of_max_total_slots |
|---|---|---|---|---|---|
| B1 | 1 | 0.583 | 0.500 | 0.833 | 1 |
| B2 | 2 | 0.750 | 0.500 | 1.250 | 2 |
| B3 | 3 | 0.750 | 0.500 | 1.250 | 2 |

## 10. Budget Utilization

| config | joint_budget | mean_budget_utilization_pct | pct_runs_at_full_budget | pct_runs_at_zero_usage |
|---|---|---|---|---|
| B1 | 1 | 83.333 | 83.333 | 16.667 |
| B2 | 2 | 62.500 | 41.667 | 16.667 |
| B3 | 3 | 41.667 | 0.000 | 16.667 |

`mean_budget_utilization_pct` = mean(max_total_slots / joint_budget) across all 120 runs at that budget - a falling utilization percentage as the budget grows would indicate the extra budget mostly goes unused (diminishing returns); a stable or rising percentage would indicate the larger budget keeps getting used.

## Statistical Comparisons (B1 vs B2 vs B3, independent samples, n=120 each)

| comparison | n1 | n2 | mean_diff_ms | pct_diff_pct | t_stat | df | p_value_uncorrected | ci95_low_ms | ci95_high_ms | mann_whitney_u1 | mann_whitney_z | mann_whitney_p_value | cohens_d | effect_size | p_value_holm_corrected | significant_uncorrected | significant_holm_corrected |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B1_vs_B2 | 120 | 120 | 9.971 | 0.705 | 0.090 | 237.767 | 0.928 | -208.776 | 228.717 | 7207.000 | 0.012 | 0.990 | 0.012 | negligible | 1.000 | False | False |
| B1_vs_B3 | 120 | 120 | 49.352 | 3.588 | 0.465 | 234.258 | 0.643 | -159.974 | 258.679 | 7259.000 | 0.109 | 0.913 | 0.060 | negligible | 1.000 | False | False |
| B2_vs_B3 | 120 | 120 | 39.382 | 2.863 | 0.377 | 235.851 | 0.706 | -166.327 | 245.091 | 7269.000 | 0.127 | 0.899 | 0.049 | negligible | 1.000 | False | False |

0/3 comparisons nominally significant (p<0.05, uncorrected); 0/3 remain significant after Holm-Bonferroni correction for the 3 comparisons performed. No comparison is described as significant unless it survives correction.

### Key Findings

1. Overall mean latency is directionally lowest at B3 (budget=3): B1=1424.9ms, B2=1414.9ms, B3=1375.5ms - but NONE of the three pairwise comparisons remain significant after Holm correction (0/3), so this ordering should be read as directional, not established.
2. Budget utilization falls as the budget grows (B1=83.3%, B2=62.5%, B3=41.7%) - a larger joint budget is progressively LESS fully used, the classic signature of diminishing returns: extra budget capacity sits idle rather than being consumed by additional speculative work, because at most one action call and one token draft are ever attempted per step regardless of how much budget is available (see bench/run_workload_c4.py).
3. Action hit/miss counts are identical (or near-identical) across all three budgets - the scheduler's budget size changes whether action speculation is ALLOWED to fire on a given step, not the underlying predictor's accuracy when it does fire.
4. Per-workload results are mixed, not uniform (see the by-workload table) - some workloads improve moving from B1 to B3, others regress, so there is no single workload-independent direction of effect from raising the budget.
5. `max_total_slots` never exceeded its `joint_budget` in any of the 360 executions across all three datasets (validated in `bench/test_benchmark_c4_budget_ablation.py`) - the budget constraint itself holds correctly at every tested size, independent of whether it helps latency.

### Best Budget Choice

**No budget is clearly, statistically better than the others on this dataset.** All three pairwise latency comparisons are non-significant after correction, so no budget can be declared a proven latency winner. Weighing the available evidence (not a significance claim): B3 shows the lowest mean latency directionally but the lowest budget utilization (41.7%, meaning most of its extra capacity over B1/B2 goes unused), while B1 achieves comparable action/token behavior with the least resource headroom. **Budget=2 remains a reasonable, defensible default**: it uses its allocated capacity more fully than B3 (62.5% vs 41.7%) without the latency ordering providing statistical grounds to prefer B3's larger, less-utilized budget instead. This is a resource-efficiency argument, not a latency-superiority claim - treat it as a tentative default pending real GPU/LLM validation, not a settled result.

### Limitations

- Mock tools, simulated token speculation, deterministic/rule-based predictors, and CPU-based timing throughout - not a real model-serving environment.
- The three budget datasets are independent samples (separate benchmark invocations), not paired/blocked - noise from the mock server's randomized per-call latency is not controlled across budgets the way a blocked design would control it.
- A limited, fixed 12-workload set (bench/workloads.py) drives every number in this report - results are properties of this specific workload set and these specific rule-based predictors, not general claims about budget scheduling.
- Mann-Whitney U uses a normal approximation with tie/continuity correction (standard, but an approximation) rather than an exact small-sample computation.
- Only budget=1/2/3 were tested; no claim is made about budgets outside this range, and the scheduler's confidence thresholds (fixed in sched/joint_budget_scheduler.py) were not separately varied in this ablation.

### Next Step

After this ablation, the next major step will be **real LLM + NVIDIA GPU/vLLM validation** - replacing the deterministic mock tool server and simulated token predictor with a real model-serving stack under real GPU compute, to determine whether the budget-utilization pattern observed here (diminishing marginal use of a larger joint budget) and the coordination mechanism itself (verified correct and constraint-respecting throughout C4) produce a measurable latency effect once the dominant noise source is real model/GPU latency rather than a mock server's randomized per-call delay. This is the appropriate next experiment, not another local feature or another local ablation.
