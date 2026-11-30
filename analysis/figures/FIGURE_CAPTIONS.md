# Figure Captions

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
