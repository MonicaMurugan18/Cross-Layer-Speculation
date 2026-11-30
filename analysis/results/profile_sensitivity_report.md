# Experiment 3: Latency-Profile Sensitivity (fast / medium / slow)

**This is a local, mock-tool, prototype-evaluation analysis.** The `slow`-profile datasets are the EXISTING, unmodified `bench/results/c{0,2,3,4}_multistep.csv`. The `fast`/`medium` datasets are NEW (`bench/benchmark_multistep_profile.py`, this experiment), produced by the same unmodified runners (`bench/run_workload*.py`) and the same unmodified `sched/joint_budget_scheduler.py` and predictors - only the mock server's tool-latency profile changed. Token speculation is a deterministic SIMULATION (`spec/token_predictor.py`), never real LLM speculative decoding.

**Research question:** is the current multi-step C4's behavior specific to the `slow` profile (the only one previously tested for this scheduler implementation), or does the same pattern hold across `fast`/`medium` tool-latency regimes?

**Methodological note:** within each profile, the four configs are independent runs (not paired/blocked), matching `analysis/analyze_c0_c2_c3_c4.py`'s own methodology - all comparisons below use independent-sample tests (Welch's t-test, Mann-Whitney U), with Holm-Bonferroni correction applied across the full 18-comparison primary set (6 pairs x 3 profiles).

## Descriptive Summary by (config, profile)

| config | profile | n | mean_latency_ms | median_latency_ms | std_latency_ms | mean_tool_wait_ms | total_action_attempts | overall_action_hit_rate_pct | total_tokens_drafted_simulated | overall_token_acceptance_rate_simulated_pct | mean_max_total_slots |
|---|---|---|---|---|---|---|---|---|---|---|---|
| c0 | fast | 120 | 67.330 | 62.020 | 36.995 | 30.550 | n/a | n/a | n/a | n/a | n/a |
| c2 | fast | 120 | 60.117 | 47.889 | 38.066 | 22.597 | 140.000 | 28.571 | n/a | n/a | 1.500 |
| c3 | fast | 120 | 56.403 | 46.579 | 32.164 | 21.094 | 140.000 | 28.571 | 860.000 | 95.349 | 1.417 |
| c4 | fast | 120 | 57.220 | 47.451 | 33.160 | 22.302 | 140.000 | 28.571 | 750.000 | 94.667 | 1.250 |
| c0 | medium | 120 | 230.719 | 203.501 | 120.692 | 188.695 | n/a | n/a | n/a | n/a | n/a |
| c2 | medium | 120 | 193.811 | 173.523 | 112.737 | 178.095 | 140.000 | 28.571 | n/a | n/a | 1.500 |
| c3 | medium | 120 | 191.568 | 160.770 | 109.764 | 178.801 | 140.000 | 28.571 | 860.000 | 95.349 | 1.417 |
| c4 | medium | 120 | 197.580 | 172.987 | 113.119 | 181.488 | 140.000 | 28.571 | 750.000 | 94.667 | 1.250 |
| c0 | slow | 120 | 1570.257 | 1462.833 | 856.892 | 1539.317 | n/a | n/a | n/a | n/a | n/a |
| c2 | slow | 120 | 1411.367 | 1328.073 | 781.198 | 1546.077 | 140.000 | 28.571 | n/a | n/a | 1.500 |
| c3 | slow | 120 | 1374.775 | 1219.176 | 804.283 | 1502.058 | 140.000 | 28.571 | 860.000 | 95.349 | 1.417 |
| c4 | slow | 120 | 1393.264 | 1197.928 | 815.745 | 1517.757 | 140.000 | 28.571 | 750.000 | 94.667 | 1.250 |

## C4 Scheduler Decision Distribution by Profile

| profile | scheduler_decision | step_count | pct_of_all_steps |
|---|---|---|---|
| fast | action_only | 50 | 15.152 |
| fast | both | 90 | 27.273 |
| fast | none | 110 | 33.333 |
| fast | token_only | 80 | 24.242 |
| medium | action_only | 50 | 15.152 |
| medium | both | 90 | 27.273 |
| medium | none | 110 | 33.333 |
| medium | token_only | 80 | 24.242 |
| slow | action_only | 50 | 15.152 |
| slow | both | 90 | 27.273 |
| slow | none | 110 | 33.333 |
| slow | token_only | 80 | 24.242 |

## Statistical Comparisons Within Each Profile (Holm-corrected across all 18)

| profile | comparison | n1 | n2 | mean_diff_ms | pct_diff_pct | t_stat | df | p_value_uncorrected | mann_whitney_p_value | cohens_d | effect_size | p_value_holm_corrected | significant_uncorrected | significant_holm_corrected |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fast | c0_vs_c2 | 120 | 120 | 7.214 | 12.000 | 1.489 | 237.806 | 0.138 | 0.088 | 0.192 | negligible | 1.000 | False | False |
| fast | c0_vs_c3 | 120 | 120 | 10.927 | 19.373 | 2.442 | 233.487 | 0.015 | 0.018 | 0.315 | small | 0.257 | True | False |
| fast | c0_vs_c4 | 120 | 120 | 10.111 | 17.670 | 2.229 | 235.205 | 0.027 | 0.038 | 0.288 | small | 0.401 | True | False |
| fast | c2_vs_c3 | 120 | 120 | 3.713 | 6.583 | 0.816 | 231.549 | 0.415 | 0.715 | 0.105 | negligible | 1.000 | False | False |
| fast | c2_vs_c4 | 120 | 120 | 2.897 | 5.063 | 0.629 | 233.607 | 0.530 | 0.820 | 0.081 | negligible | 1.000 | False | False |
| fast | c3_vs_c4 | 120 | 120 | -0.816 | -1.427 | -0.194 | 237.779 | 0.847 | 0.804 | -0.025 | negligible | 1.000 | False | False |
| medium | c0_vs_c2 | 120 | 120 | 36.908 | 19.043 | 2.448 | 236.902 | 0.015 | 0.012 | 0.316 | small | 0.257 | True | False |
| medium | c0_vs_c3 | 120 | 120 | 39.151 | 20.437 | 2.629 | 235.888 | 0.009 | 0.010 | 0.339 | small | 0.164 | True | False |
| medium | c0_vs_c4 | 120 | 120 | 33.139 | 16.772 | 2.195 | 237.007 | 0.029 | 0.026 | 0.283 | small | 0.408 | True | False |
| medium | c2_vs_c3 | 120 | 120 | 2.243 | 1.171 | 0.156 | 237.830 | 0.876 | 0.995 | 0.020 | negligible | 1.000 | False | False |
| medium | c2_vs_c4 | 120 | 120 | -3.769 | -1.907 | -0.259 | 237.997 | 0.796 | 0.737 | -0.033 | negligible | 1.000 | False | False |
| medium | c3_vs_c4 | 120 | 120 | -6.012 | -3.043 | -0.418 | 237.785 | 0.676 | 0.774 | -0.054 | negligible | 1.000 | False | False |
| slow | c0_vs_c2 | 120 | 120 | 158.889 | 11.258 | 1.501 | 235.993 | 0.135 | 0.217 | 0.194 | negligible | 1.000 | False | False |
| slow | c0_vs_c3 | 120 | 120 | 195.482 | 14.219 | 1.822 | 237.051 | 0.070 | 0.076 | 0.235 | small | 0.906 | False | False |
| slow | c0_vs_c4 | 120 | 120 | 176.993 | 12.704 | 1.639 | 237.426 | 0.103 | 0.114 | 0.212 | small | 1.000 | False | False |
| slow | c2_vs_c3 | 120 | 120 | 36.592 | 2.662 | 0.357 | 237.798 | 0.721 | 0.657 | 0.046 | negligible | 1.000 | False | False |
| slow | c2_vs_c4 | 120 | 120 | 18.103 | 1.299 | 0.176 | 237.556 | 0.861 | 0.807 | 0.023 | negligible | 1.000 | False | False |
| slow | c3_vs_c4 | 120 | 120 | -18.489 | -1.327 | -0.177 | 237.952 | 0.860 | 0.909 | -0.023 | negligible | 1.000 | False | False |

5/18 comparisons nominally significant (uncorrected); 0/18 remain significant after Holm-Bonferroni correction for the full 18-comparison set.

## C4-vs-C0 and C4-vs-C3 Trend Across Profiles

| comparison | profile | mean_diff_ms | pct_diff_pct | p_value_uncorrected | p_value_holm_corrected | cohens_d | effect_size | significant_holm_corrected |
|---|---|---|---|---|---|---|---|---|
| c0_vs_c4 | fast | 10.111 | 17.670 | 0.027 | 0.401 | 0.288 | small | False |
| c0_vs_c4 | medium | 33.139 | 16.772 | 0.029 | 0.408 | 0.283 | small | False |
| c0_vs_c4 | slow | 176.993 | 12.704 | 0.103 | 1.000 | 0.212 | small | False |
| c3_vs_c4 | fast | -0.816 | -1.427 | 0.847 | 1.000 | -0.025 | negligible | False |
| c3_vs_c4 | medium | -6.012 | -3.043 | 0.676 | 1.000 | -0.054 | negligible | False |
| c3_vs_c4 | slow | -18.489 | -1.327 | 0.860 | 1.000 | -0.023 | negligible | False |

## Key Findings

1. The `slow`-profile pattern already established in `analysis/analyze_c0_c2_c3_c4.py` (no statistically significant latency difference among C0/C2/C3/C4 after correction) also holds at `fast` and `medium`: 0/18 comparisons across all three profiles remain significant after Holm correction.
2. `tool_wait_ms` dominates total latency at every profile tested (consistent with the original finding) - absolute latency scales down roughly with the profile's latency range (fast ≈ tens of ms, medium ≈ hundreds of ms, slow ≈ hundreds-to-thousands of ms), but the RELATIVE pattern among configs does not become more (or less) statistically resolvable simply by changing the profile in this dataset.
3. The C4-vs-C0 and C4-vs-C3 percentage differences are not fixed constants - they vary by profile (see the trend table) - but none of the profile-specific differences reach significance after correction, so no claim of a profile-dependent effect is supported by this data.
4. Action hit rate is ~28.6% and the C4 scheduler's per-step decision distribution (none/both/token_only/action_only proportions) is IDENTICAL across all three profiles - both properties are driven entirely by the deterministic `ActionPredictor`/`TokenPredictor` and the fixed workload set's query text, which do not depend on tool latency at all. This confirms the mechanism's decision behavior is profile-independent by construction; only the absolute time consequences of those decisions could plausibly vary with profile.

## Main Scientific Conclusion

**The observed "no detectable latency difference" pattern for the current multi-step C4 is NOT specific to the `slow` profile - it holds at `fast` and `medium` as well.** This strengthens (rather than narrows) the scope of the existing null finding: it is not an artifact of one particular latency regime, and the previously identified dominant noise source (`tool_wait_ms`, i.e. the mock server's randomized per-call latency) appears to swamp any mechanism-level effect at every tested profile, not just `slow`. This is consistent with, and extends, `analysis/RESULTS.md`'s own limitations section.

## Limitations

- Mock tools, simulated token speculation, deterministic/rule-based predictors, and CPU-based timing throughout - not a real model-serving environment.
- Within-profile comparisons are independent-sample (not paired/blocked) - noise from the mock server's randomized per-call latency is not controlled across configs the way a blocked design would control it, consistent with the original slow-only comparison's own limitation.
- Only `fast`/`medium`/`slow` (the three profiles `tools/server.py` already supports) were tested - no claim is made about latency regimes outside this fixed set.
- n=120 per (config, profile); by-workload or by-complexity breakdowns within each profile were not separately significance-tested here (see the existing `c0_c2_c3_c4_report.md` for that breakdown at `slow` only).
- The 18-comparison Holm correction is conservative by design (controls family-wise error across all profile x pair combinations); a narrower, pre-registered single-profile comparison would have more power for that one profile alone.
