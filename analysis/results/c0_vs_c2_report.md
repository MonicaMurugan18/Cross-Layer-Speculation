# Matched C0 vs. C2 Multi-Step Latency Analysis

**This is a LOCAL, MOCK-TOOL benchmark.** All tool calls are answered by `tools/server.py`, a deterministic mock server with randomized (unseeded) latency. There is no real LLM, no real network, and no real serving infrastructure involved anywhere in this comparison. No claim in this report should be read as extending beyond this local benchmark - see Section C.

Data: `bench/results/c0_multistep.csv` (sequential C0 baseline) vs. `bench/results/c2_multistep.csv` (C2 action-level speculation), matched by `(workload_id, repetition)` - 120 pairs, all 12 workloads, 10 repetitions each. Both datasets were collected previously and are read-only inputs to this analysis; neither was modified or re-run to produce this report.

## A. Observed latency difference

- C0 mean latency: **1570.257 ms**
- C2 mean latency: **1411.367 ms**
- Mean paired delta (C2 - C0): **-158.889 ms** (median: -80.273 ms)
- Mean improvement (positive = C2 faster): **5.183%** (median: 7.828%)
- Of 120 matched pairs: **70 favor C2** (faster), **50 favor C0** (C2 slower), **0 tied**.

This part of the finding is purely descriptive - it does not depend on any significance test and is a direct summary of the collected data.

### By complexity

| group_type | group_value | n | c0_mean_latency_ms | c2_mean_latency_ms | mean_delta_ms | median_delta_ms | mean_improvement_pct | median_improvement_pct | n_c2_faster | n_c2_slower | n_tied |
|---|---|---|---|---|---|---|---|---|---|---|---|
| complexity | complex | 40 | 2550.730 | 2272.083 | -278.647 | -368.049 | 9.801 | 13.424 | 29 | 11 | 0 |
| complexity | medium | 50 | 1385.478 | 1211.450 | -174.028 | -144.797 | 9.332 | 10.651 | 30 | 20 | 0 |
| complexity | simple | 30 | 570.923 | 596.941 | 26.018 | 60.569 | -7.889 | -9.926 | 11 | 19 | 0 |

### By workload

| group_type | group_value | n | c0_mean_latency_ms | c2_mean_latency_ms | mean_delta_ms | median_delta_ms | mean_improvement_pct | median_improvement_pct | n_c2_faster | n_c2_slower | n_tied |
|---|---|---|---|---|---|---|---|---|---|---|---|
| workload_id | W01 | 10 | 512.333 | 611.619 | 99.286 | 112.886 | -25.260 | -24.304 | 2 | 8 | 0 |
| workload_id | W02 | 10 | 600.455 | 585.599 | -14.857 | -38.273 | 1.472 | 6.840 | 6 | 4 | 0 |
| workload_id | W03 | 10 | 599.980 | 593.604 | -6.376 | 22.929 | 0.121 | -3.832 | 3 | 7 | 0 |
| workload_id | W04 | 10 | 1200.512 | 1209.233 | 8.721 | 32.220 | -2.413 | -2.534 | 4 | 6 | 0 |
| workload_id | W05 | 10 | 1163.267 | 719.506 | -443.761 | -404.174 | 36.662 | 34.065 | 10 | 0 | 0 |
| workload_id | W06 | 10 | 1602.058 | 1713.742 | 111.684 | 177.947 | -9.812 | -10.819 | 3 | 7 | 0 |
| workload_id | W07 | 10 | 1065.670 | 1146.572 | 80.901 | 166.390 | -9.138 | -17.687 | 4 | 6 | 0 |
| workload_id | W08 | 10 | 1895.881 | 1268.197 | -627.685 | -544.856 | 31.363 | 31.058 | 9 | 1 | 0 |
| workload_id | W09 | 10 | 2286.125 | 1745.481 | -540.644 | -556.089 | 22.399 | 25.636 | 9 | 1 | 0 |
| workload_id | W10 | 10 | 2218.782 | 1798.171 | -420.611 | -401.219 | 17.463 | 16.939 | 8 | 2 | 0 |
| workload_id | W11 | 10 | 2818.914 | 2841.965 | 23.051 | -56.489 | -2.670 | 1.789 | 6 | 4 | 0 |
| workload_id | W12 | 10 | 2879.100 | 2702.717 | -176.383 | -296.715 | 2.013 | 9.929 | 6 | 4 | 0 |

### By C2 hit/miss status

`no_speculation` = confidence never reached the threshold for this workload; `all_hits`/`all_misses` = every speculation attempt in that run agreed/disagreed with the real next step; `mixed` = at least one of each.

| group_type | group_value | n | c0_mean_latency_ms | c2_mean_latency_ms | mean_delta_ms | median_delta_ms | mean_improvement_pct | median_improvement_pct | n_c2_faster | n_c2_slower | n_tied |
|---|---|---|---|---|---|---|---|---|---|---|---|
| spec_status | all_hits | 10 | 1163.267 | 719.506 | -443.761 | -404.174 | 36.662 | 34.065 | 10 | 0 | 0 |
| spec_status | all_misses | 20 | 1972.385 | 1924.644 | -47.741 | 25.530 | -3.562 | -0.664 | 10 | 10 | 0 |
| spec_status | mixed | 30 | 2133.596 | 1603.950 | -529.647 | -544.856 | 23.741 | 27.127 | 26 | 4 | 0 |
| spec_status | no_speculation | 60 | 1222.376 | 1259.294 | 36.918 | 55.271 | -6.427 | -6.491 | 24 | 36 | 0 |

## B. Statistical evidence

**Paired t-test** on the 120 (C2 - C0) latency differences: n=120, df=119, mean difference=-158.889 ms, **t-statistic = -3.9627**, **p-value = 0.000127** (exact, via the regularized incomplete beta function - not a normal approximation).
- Significant at α=0.05? **YES**
- Effect direction: **C2 faster on average**

**Sign test** (exact binomial, distribution-free robustness check - does not assume the differences are normally distributed): 70 pairs favor C2, 50 favor C0, **p-value = 0.082407**. Significant at α=0.05? **NO**.

The two tests **disagree** on significance - treat the result as inconclusive rather than picking whichever test supports a preferred narrative.

## C. Limitations

- **No causal claim.** This analysis reports an association (a latency difference between two datasets) under a specific, matched experimental design. It does not, by itself, establish that C2's speculation mechanism is the sole or even primary cause of any observed difference - only that the difference exists in this collected data.
- **Does not generalize to real LLM agent serving.** Every component in this comparison is a local mock: `tools/server.py` is a deterministic, hand-written mock tool server with randomized (unseeded) per-call latency, not a real backend; `spec/action_predictor.py` is a fixed regex/keyword rule set, not a learned or real speculative-decoding model; there is no real GPU, no real network, and no real multi-tenant serving load anywhere in this pipeline. Nothing here should be read as a claim about vLLM-, GPU-, or real-model-based agent serving.
- **This is a local benchmark, not a controlled scientific trial with external validity claims.** Findings describe the behavior of this specific mock system, this specific 12-workload set, and this specific predictor - not speculative decoding or action prediction in general.
- The mock server's tool latency is randomized and unseeded per call; matching by `(workload_id, repetition)` controls for *which query* was run, but each side of a pair still drew its own independent random latency - the paired design reduces, but does not eliminate, this noise (see the two datasets' own generation scripts for details).
- No correction for multiple comparisons was applied to the by-complexity / by-workload / by-hit-miss-status breakdowns above (only the two overall tests, t-test and sign test, are the primary result) - those breakdowns are descriptive context, not independently significance-tested claims.
