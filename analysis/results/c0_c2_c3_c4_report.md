# C0 vs C2 vs C3 vs C4 - Controlled Comparative Analysis

**This is a local, mock-tool, prototype-evaluation benchmark.** `tools/server.py` is a deterministic mock server with randomized (unseeded) per-call latency; there is no real LLM, no real GPU, no real vLLM/CUDA speculative decoding, and no real network anywhere in this pipeline. Token speculation in C3 and C4 is a deterministic SIMULATION (`spec/token_predictor.py`), not a real language model. Nothing in this report should be read as establishing real-world LLM serving performance, real GPU speedup, or generalization to production agent systems - see Analysis 11 / Limitations below.

**Methodological note on the comparison design:** the four datasets were collected in SEPARATE benchmark runs, each drawing its own independent random per-call tool latency. `(workload_id, repetition)` is a matched *design* key (the same query, at the same position in each run's sequence) but NOT a paired *random-draw* key - unlike the earlier, deliberately blocked/interleaved C0-vs-C2 comparison (`analysis/analyze_c0_vs_c2.py`), these four runs do not share matched random draws. All primary statistical comparisons below therefore use INDEPENDENT-SAMPLE tests (Welch's t-test, Mann-Whitney U), not a paired test.

## Analysis 1: Overall Latency

| config | n | mean_latency_ms | median_latency_ms | std_latency_ms | min_latency_ms | max_latency_ms | mean_tool_wait_ms | improvement_vs_C0_pct | improvement_C4_vs_C2_pct | improvement_C4_vs_C3_pct |
|---|---|---|---|---|---|---|---|---|---|---|
| C0 | 120 | 1570.257 | 1462.833 | 856.892 | 346.444 | 3548.041 | 1539.317 | 0.000 | n/a | n/a |
| C2 | 120 | 1411.367 | 1328.073 | 781.198 | 329.276 | 3384.223 | 1546.077 | 10.119 | n/a | n/a |
| C3 | 120 | 1374.775 | 1219.176 | 804.283 | 357.983 | 3517.632 | 1502.058 | 12.449 | n/a | n/a |
| C4 | 120 | 1393.264 | 1197.928 | 815.745 | 326.785 | 3294.303 | 1517.757 | 11.272 | 1.283 | -1.345 |

*No result in this table is claimed as statistically significant - see Analysis 8.*

## Analysis 2: By Complexity

| complexity | config | n | mean_latency_ms | median_latency_ms | std_latency_ms | min_latency_ms | max_latency_ms | mean_tool_wait_ms | improvement_vs_C0_pct |
|---|---|---|---|---|---|---|---|---|---|
| simple | C0 | 30 | 570.923 | 557.433 | 116.054 | 346.444 | 783.088 | 558.178 | 0.000 |
| simple | C2 | 30 | 596.941 | 615.206 | 125.060 | 329.276 | 776.386 | 583.218 | -4.557 |
| simple | C3 | 30 | 541.326 | 515.234 | 148.460 | 357.983 | 798.418 | 527.324 | 5.184 |
| simple | C4 | 30 | 564.417 | 544.350 | 167.830 | 326.785 | 802.654 | 549.641 | 1.140 |
| medium | C0 | 50 | 1385.478 | 1271.084 | 400.895 | 733.771 | 2394.249 | 1358.954 | 0.000 |
| medium | C2 | 50 | 1211.450 | 1213.063 | 396.464 | 497.699 | 2344.638 | 1393.790 | 12.561 |
| medium | C3 | 50 | 1142.330 | 1155.254 | 367.104 | 441.430 | 1849.905 | 1305.476 | 17.550 |
| medium | C4 | 50 | 1158.578 | 1139.540 | 381.795 | 408.207 | 2040.244 | 1322.065 | 16.377 |
| complex | C0 | 40 | 2550.730 | 2382.948 | 480.151 | 1778.990 | 3548.041 | 2500.626 | 0.000 |
| complex | C2 | 40 | 2272.083 | 2292.809 | 575.931 | 1444.867 | 3384.223 | 2458.581 | 10.924 |
| complex | C3 | 40 | 2290.418 | 2135.956 | 569.710 | 1451.943 | 3517.632 | 2478.836 | 10.205 |
| complex | C4 | 40 | 2308.256 | 2352.464 | 607.134 | 1158.894 | 3294.303 | 2488.460 | 9.506 |

## Analysis 3: By Workload

| workload_id | C0_mean_latency_ms | C2_mean_latency_ms | C3_mean_latency_ms | C4_mean_latency_ms | C2_vs_C0_improvement_pct | C3_vs_C0_improvement_pct | C4_vs_C0_improvement_pct | C4_vs_C2_improvement_pct | C4_vs_C3_improvement_pct |
|---|---|---|---|---|---|---|---|---|---|
| W01 | 512.333 | 611.619 | 521.090 | 551.289 | -19.379 | -1.709 | -7.604 | 9.864 | -5.795 |
| W02 | 600.455 | 585.599 | 512.684 | 593.391 | 2.474 | 14.617 | 1.176 | -1.331 | -15.742 |
| W03 | 599.980 | 593.604 | 590.204 | 548.570 | 1.063 | 1.629 | 8.569 | 7.587 | 7.054 |
| W04 | 1200.512 | 1209.233 | 1172.685 | 1043.293 | -0.726 | 2.318 | 13.096 | 13.723 | 11.034 |
| W05 | 1163.267 | 719.506 | 666.494 | 674.423 | 38.148 | 42.705 | 42.023 | 6.266 | -1.190 |
| W06 | 1602.058 | 1713.742 | 1640.143 | 1667.789 | -6.971 | -2.377 | -4.103 | 2.681 | -1.686 |
| W07 | 1065.670 | 1146.572 | 1175.032 | 1249.428 | -7.592 | -10.262 | -17.243 | -8.971 | -6.331 |
| W08 | 1895.881 | 1268.197 | 1057.297 | 1157.957 | 33.108 | 44.232 | 38.922 | 8.693 | -9.520 |
| W09 | 2286.125 | 1745.481 | 1751.338 | 1726.369 | 23.649 | 23.393 | 24.485 | 1.095 | 1.426 |
| W10 | 2218.782 | 1798.171 | 1871.360 | 1857.760 | 18.957 | 15.658 | 16.271 | -3.314 | 0.727 |
| W11 | 2818.914 | 2841.965 | 2869.350 | 2765.519 | -0.818 | -1.789 | 1.894 | 2.690 | 3.619 |
| W12 | 2879.100 | 2702.717 | 2669.623 | 2883.378 | 6.126 | 7.276 | -0.149 | -6.684 | -8.007 |

Largest C4-vs-C0 improvement: **W05** (42.0%). Largest C4-vs-C0 regression: **W07** (-17.2%). Both are reported here without cherry-picking - see the full table above for every workload, favorable and unfavorable alike.

## Analysis 4: Action Speculation

| config | total_action_attempts | total_action_hits | total_action_misses | overall_action_hit_rate_pct | mean_per_run_action_hit_rate |
|---|---|---|---|---|---|
| C2 | 140 | 40 | 100 | 28.571 | 0.361 |
| C3 | 140 | 40 | 100 | 28.571 | 0.361 |
| C4 | 140 | 40 | 100 | 28.571 | 0.361 |

### By hit/miss status

| config | spec_status | n | mean_latency_ms |
|---|---|---|---|
| C2 | all_hits | 10 | 719.506 |
| C2 | all_misses | 20 | 1924.644 |
| C2 | mixed | 30 | 1603.950 |
| C2 | no_speculation | 60 | 1259.294 |
| C3 | all_hits | 10 | 666.494 |
| C3 | all_misses | 20 | 1922.327 |
| C3 | mixed | 30 | 1559.998 |
| C3 | no_speculation | 60 | 1217.693 |
| C4 | all_hits | 10 | 674.423 |
| C4 | all_misses | 20 | 2066.403 |
| C4 | mixed | 30 | 1580.695 |
| C4 | no_speculation | 60 | 1194.975 |

## Analysis 5: C4 Scheduler Behavior

Per-step decision distribution (the CSV's `scheduler_decision` column holds a comma-joined sequence of every step's decision for that execution - expanded here into individual per-step counts, not treated as one decision per row):

| scheduler_decision | step_count | pct_of_all_steps |
|---|---|---|
| action_only | 50 | 15.152 |
| both | 90 | 27.273 |
| none | 110 | 33.333 |
| token_only | 80 | 24.242 |

Joint budget constraint check:

| n_rows_checked | n_budget_violations | n_max_total_slots_violations | joint_budget_value |
|---|---|---|---|
| 120 | 0 | 0 | 2 |

## Analysis 6: Resource Usage (C3 vs C4)

| config | mean_max_token_slots | mean_max_action_slots | mean_max_total_slots | max_of_max_total_slots | max_token_slots_pct_change_vs_C3 | max_action_slots_pct_change_vs_C3 | max_total_slots_pct_change_vs_C3 |
|---|---|---|---|---|---|---|---|
| C3 | 1.000 | 0.500 | 1.417 | 2 | n/a | n/a | n/a |
| C4 | 0.750 | 0.500 | 1.250 | 2 | -25.000 | 0.000 | -11.785 |

Resource usage and latency are reported as separate metrics here - a lower slot count does not, by itself, imply better or worse latency; see Analysis 1/3 for the latency numbers.

## Analysis 7: Token Speculation (SIMULATED)

**All figures below come from `spec/token_predictor.py`, a deterministic template drafter - NOT Qwen, vLLM, CUDA, or any real speculative-decoding system.**

| config | total_tokens_drafted_simulated | total_tokens_accepted_simulated | overall_token_acceptance_rate_simulated_pct | mean_per_run_tokens_drafted_simulated | mean_per_run_token_acceptance_rate_simulated |
|---|---|---|---|---|---|
| C3 | 860 | 820 | 95.349 | 7.167 | 0.972 |
| C4 | 750 | 710 | 94.667 | 6.250 | 0.958 |

## Analysis 8 & 9: Statistical Testing and Effect Size

| comparison | n1 | n2 | mean_diff_ms | pct_diff_pct | t_stat | df | p_value_uncorrected | ci95_low_ms | ci95_high_ms | mann_whitney_u1 | mann_whitney_z | mann_whitney_p_value | cohens_d | effect_size | p_value_holm_corrected | significant_uncorrected | significant_holm_corrected |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| C0_vs_C2 | 120 | 120 | 158.889 | 11.258 | 1.501 | 235.993 | 0.135 | -49.644 | 367.423 | 7865.000 | 1.236 | 0.217 | 0.194 | negligible | 0.539 | False | False |
| C0_vs_C3 | 120 | 120 | 195.482 | 14.219 | 1.822 | 237.051 | 0.070 | -15.866 | 406.830 | 8155.000 | 1.775 | 0.076 | 0.235 | small | 0.418 | False | False |
| C0_vs_C4 | 120 | 120 | 176.993 | 12.704 | 1.639 | 237.426 | 0.103 | -35.770 | 389.755 | 8051.000 | 1.581 | 0.114 | 0.212 | small | 0.513 | False | False |
| C2_vs_C3 | 120 | 120 | 36.592 | 2.662 | 0.357 | 237.798 | 0.721 | -165.042 | 238.227 | 7439.000 | 0.444 | 0.657 | 0.046 | negligible | 1.000 | False | False |
| C2_vs_C4 | 120 | 120 | 18.103 | 1.299 | 0.176 | 237.556 | 0.861 | -185.016 | 221.223 | 7332.000 | 0.244 | 0.807 | 0.023 | negligible | 1.000 | False | False |
| C3_vs_C4 | 120 | 120 | -18.489 | -1.327 | -0.177 | 237.952 | 0.860 | -224.500 | 187.522 | 7138.000 | -0.114 | 0.909 | -0.023 | negligible | 1.000 | False | False |

0/6 comparisons are nominally significant (p<0.05, uncorrected). 0/6 remain significant after Holm-Bonferroni correction for the 6 comparisons performed. No comparison is described as significant unless it survives correction.

## Analysis 10: C4 vs C3 - Key Research Comparison

**Does joint budget scheduling improve over independent speculation?** Based on this dataset: **not established - and the raw direction is unfavorable to C4.** C4's mean latency (1393.3ms) was **slower** than C3's (1374.8ms) by 1.34% (-18.5ms, where mean_diff = C3 mean - C4 mean; negative means C3 was lower/faster than C4). t=-0.177, p=0.8598 (uncorrected), Holm-corrected p=1.0000 - **NOT significant** after correction, effect size -0.023 (negligible). The magnitude is well within noise (negligible effect size, p far from significant even uncorrected), so this should be read as **no detectable overall latency difference**, not as C3 beating C4 - but it certainly does not support a claim that C4 is faster overall.

- **Action hit rate**: C3 28.6% vs. C4 28.6% - the underlying ActionPredictor and workload set are identical, so any difference reflects which steps the SCHEDULER chose to attempt action speculation on, not a change in the predictor's own accuracy.
- **Simulated token acceptance**: C3 95.3% vs. C4 94.7%, drafted 860 (C3) vs. 750 (C4) tokens in total - C4's scheduler visibly withholds token-drafting budget on some steps where C3 would always attempt it (see Analysis 7), which is exactly the coordination C4 was built to add.
- **Resource usage**: mean max_total_slots C3=1.417 vs. C4=1.250. This is the clearest, most directly demonstrable effect of coordination: C3's two mechanisms decide independently and can both fire at once with no ceiling beyond 2 (1 token + 1 action) by construction of the runner itself, while C4 explicitly enforces `token_budget_allocated + action_budget_allocated <= joint_budget` through a real scheduling decision - a mechanism difference confirmed to hold on every row (Analysis 5), whether or not it moves the latency numbers.

**Summary**: this dataset shows clear evidence that C4 changes *what gets speculated on* (reduced, budget-gated token attempts relative to C3's unconditional attempts) and *enforces* a real joint constraint C3 does not have - but it does **not** show a statistically established latency improvement from that coordination at this sample size. Do not claim reduced contention translates to a latency win here; the data does not support that specific causal claim.

## Analysis 11: Scope and Causal Limits

This is a **prototype evaluation**, not a production or real-model benchmark. It cannot establish real-world LLM serving performance. Specifically, this analysis does **not** claim: real GPU speedup; real vLLM speedup; production-level performance; real token speculative decoding (C3/C4's token layer is a deterministic simulation); or generalization to real LLM agents. Every tool call is a local, mock, CPU-timed HTTP request; every prediction (`ActionPredictor`, `TokenPredictor`) is a fixed regex/template rule set, not a learned model.

## Key Findings

1. Across all four configurations, `tool_wait_ms` dominates total latency (mean 1526ms of 1437ms overall) - the mock server's randomized per-call latency is the largest single source of variance in every comparison in this report.
2. None of the 6 primary overall latency comparisons (C0/C2/C3/C4, pairwise) remain significant after Holm-Bonferroni correction for the 6 comparisons performed (0/6 nominal, 0/6 corrected).
3. C4's scheduler measurably changes *what* gets speculated on relative to C3: it withholds token-drafting budget on steps C3 would always attempt (Analysis 7), and enforces `token_budget_allocated + action_budget_allocated <= joint_budget` with zero violations across all 120 executions (Analysis 5).
4. Action speculation's own hit/miss behavior (driven entirely by the deterministic, unmodified `ActionPredictor` and the fixed workload set) is essentially unchanged in *rate* between C2, C3, and C4 - coordination changes *when* action speculation is attempted, not how accurate the underlying predictor is.
5. Per-workload results are mixed, not uniform: some workloads show a C4-vs-C0 latency improvement, others show a regression (Analysis 3) - there is no single workload-independent direction of effect in this dataset.
6. C3's resource usage (`max_total_slots`) can independently reach 2 (one token + one action slot) purely because its two mechanisms never check each other; C4's scheduler produces comparable peak usage but arrives at it through an explicit, auditable per-step decision rather than incidental independence.
7. Complexity-stratified results (Analysis 2) show the same pattern as the overall comparison: directionally interesting but not independently significance-tested here, and should not be read as a confirmed complexity-dependent effect without dedicated testing.

## Limitations

- Mock tools, simulated token speculation, deterministic/rule-based predictors, and CPU-based timing throughout (see Analysis 11).
- The four datasets are independent samples, not paired/blocked - per-comparison noise is larger than a matched design would produce, and this analysis deliberately does not use a paired test to compensate (see the methodological note above).
- Mann-Whitney U here uses a normal approximation with tie and continuity correction, which is standard but is an approximation, most accurate at the larger sample sizes used for the overall (n=120) comparisons in Analysis 8/9 - it was not separately re-derived for the smaller by-workload (n=10) breakdowns in Analysis 3, which are descriptive only.
- No correction for multiple comparisons was applied to the by-complexity or by-workload breakdowns (Analyses 2, 3) - only the 6 primary overall comparisons (Analysis 8) carry a Holm-Bonferroni correction.
- `ActionPredictor` and `TokenPredictor` are fixed, deterministic rule sets tuned to this project's specific 12-workload set - hit rates and acceptance rates here are properties of these exact rules and this exact workload set, not general claims about speculative accuracy.

## What the Results Suggest for C4

The joint scheduler works as designed: it enforces a real, auditable shared-budget constraint that C3 structurally cannot (independent mechanisms, no shared ceiling by construction), and it visibly changes which steps get speculative resources. What this dataset does NOT yet show is a statistically established latency benefit from that coordination - the mock server's latency noise, combined with independent (not paired) sampling across runs, leaves the overall C3-vs-C4 latency difference well within what could be chance at this sample size. The coordination mechanism is demonstrably real and correct; its performance payoff, if any, is not yet demonstrated here.

## Next Experimental Step

The appropriate next step is **real LLM/GPU validation** - replacing the deterministic mock tool server and simulated token predictor with a real model-serving stack (e.g. a real small model under vLLM on an NVIDIA GPU, with real speculative decoding) to determine whether the joint-budget coordination C4 implements here produces a measurable effect once the dominant noise source is real model/GPU latency rather than a mock server's randomized per-call delay. This is explicitly NOT another local feature addition - the local, mock-tool prototype has now been built out (C0 through C4) and validated; the next informative experiment requires leaving the local CPU/mock environment.
