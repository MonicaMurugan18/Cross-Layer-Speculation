# Final Research Summary

**Project:** Cross-Layer Speculation: Joint Token- and Action-Level Budget Scheduling for LLM Agent Serving

**Status of this document:** a consolidation of already-completed, already-verified experiments. No new benchmark was run to produce this summary. Every figure cited traces to a specific existing report/CSV, listed inline.

---

## 1. Problem

LLM agent serving involves two largely-studied-separately speculative mechanisms: **token-level speculative decoding** (drafting future output tokens ahead of the target model) and **action-level speculation** (pre-issuing a predicted tool call before the agent has finished deciding). When both run concurrently in the same agent loop, they compete for the same underlying resources (compute, concurrency slots, wasted work on misprediction) but prior work treats them independently. This project asks whether **explicitly coordinating** these two layers under a single shared resource budget - rather than letting each speculate independently and uncoordinated - is a mechanism worth building, and characterizes empirically when (if ever) it helps.

## 2. Proposed Mechanism

**C4: a joint token/action budget scheduler** (`sched/joint_budget_scheduler.py`). A single shared `joint_budget` (default 2) is allocated once per agent step by a deterministic, confidence-threshold policy: if both action and token predictions are promising, split the budget between them (action prioritized); if only one is promising, give it the whole budget; otherwise allocate nothing. The invariant `token_budget_allocated + action_budget_allocated <= joint_budget` holds by construction and was verified with zero violations across every dataset produced in this project. This is deliberately the simplest possible coordinating policy - the goal was to establish whether coordination itself has any measurable effect, not to find an optimal policy.

## 3. Experimental Configurations

| Config | Token layer | Action layer | Coordination |
|---|---|---|---|
| C0 | none (sequential baseline) | none | n/a |
| C2 | none | speculation, real concurrency | n/a |
| C3 | simulated speculation | speculation, real concurrency | none (independent) |
| C4 | simulated speculation | speculation, real concurrency | `JointBudgetScheduler` |

All four share the same 12-workload set (`bench/workloads.py`, simple/medium/complex), the same deterministic `ActionPredictor`/`TokenPredictor`, and the same mock tool server (`tools/server.py`). Four experiment rounds were run on this platform: (1) the original C0-C4 comparison at the `slow` profile, (2) a C4 joint-budget ablation (budget=1/2/3), (3) a resource-contention test (C3 vs. C4@budget=1, testing a genuinely binding budget), and (4) a latency-profile sensitivity extension (fast/medium, alongside the existing slow).

## 4. Main Findings

- The joint-budget invariant holds with **zero violations** across every one of the ~2400 executions collected across all four experiment rounds - the mechanism is implemented correctly, deterministically, not just "usually."
- At the original test condition (`joint_budget=2`, `slow` profile), **no pairwise comparison among C0/C2/C3/C4 is statistically significant** after Holm-Bonferroni correction (0/6). All effect sizes are negligible-to-small.
- C4 measurably changes **what gets speculated on** relative to C3 (withholds token-drafting budget C3 would always use, enforces the shared ceiling C3 structurally lacks) without a corresponding statistically detectable latency change.

## 5. Contention Finding

At `joint_budget=2`, C3's own independent maximum (1 action + 1 token slot = 2) never actually exceeds the joint budget - so there was rarely anything for the scheduler to arbitrate. Re-testing at `joint_budget=1` (genuinely binding) confirmed real behavioral divergence: C4@budget=1 eliminates the 41.7% of C3 executions that ran both mechanisms at once, and suppresses 58.1% of (simulated) token drafting overall - but action speculation is **completely unaffected by budget size** (identical attempts on every matched row), because the policy always prioritizes action when it's promising, regardless of budget. Despite this confirmed, substantial resource-allocation change, the paired latency difference was **not statistically significant** (paired t p=0.100, Wilcoxon p=0.154), and the raw point estimate leaned *unfavorable* to C4 (−3.65%, i.e. slower, not faster). This rules out "the budget wasn't really binding" as an explanation for the earlier null result. Source: `analysis/results/c3_vs_c4_budget1_contention_report.md`.

## 6. Profile-Sensitivity Finding

Extending the C0-C4 comparison to `fast` and `medium` tool-latency profiles (previously only `slow` had been tested for the current multi-step C4 implementation) found the same pattern at every profile: 0/18 comparisons (6 pairs × 3 profiles) survive Holm correction. The relative ordering among configs and the C4 scheduler's per-step decision distribution are identical across all three profiles. This **strengthens** (broadens the scope of) the null finding rather than narrowing it - the absence of a detectable effect is not an artifact of one particular latency regime. Source: `analysis/results/profile_sensitivity_report.md`.

## 7. What Is Statistically Supported

- The mechanism's correctness properties (no-leak guarantee, exact budget enforcement, deterministic hit/miss detection) - established by construction and repeated verification, not sampling, so these need no p-value qualification.
- C4's speculative bookkeeping overhead is small (sub-millisecond in the original single-step study).
- C4 changes resource allocation relative to C3 in a real, quantifiable, and reproducible way (token suppression under binding budget, elimination of simultaneous dual-mechanism usage) - this is a direct count from the data, not an inference.
- Action speculation is budget-insensitive under the current scheduler policy (identical attempt counts across all tested budgets and against C3) - a direct, deterministic consequence of the policy's action-priority rule, confirmed empirically.

## 8. What Is NOT Supported

- **"C4 improves latency."** No comparison, at any tested budget or latency profile, survives multiple-comparison correction. The one comparison with the most favorable raw direction (C4 vs. C0/C3 at `slow`, from the earlier single-step study) was previously shown by `analysis/AUDIT.md` not to survive its own Bonferroni correction either.
- **"C4 is faster under genuine contention."** The contention experiment's point estimate is directionally unfavorable to C4 (not favorable), and not significant either way.
- Any claim about real LLM agent serving, real speculative decoding, real GPU/vLLM performance, or production systems - nothing in this codebase has executed a real language model. `experiments/real_llm/README.md`/`ENVIRONMENT.md` document this gap explicitly; no NVIDIA GPU has been available to this project.
- Any claim that the current scheduler policy (confidence thresholds 0.8/0.5, action-priority, budget=2) is optimal or even good - only this one static policy was ever implemented or tested.
- Any claim generalizing beyond the fixed 12-workload set and its ~28.6% action hit rate.

## 9. Main Limitations

- **Mock tool environment**: `tools/server.py` is a deterministic mock server with randomized (unseeded) per-call latency - the dominant source of variance in every comparison in this project.
- **Simulated token speculation**: `spec/token_predictor.py` is a deterministic template drafter, not a language model - every `*_simulated` metric describes this simulation only.
- **Rule-based predictors**: `ActionPredictor`/`TokenPredictor` are fixed regex/keyword rule sets with hardcoded confidence tiers (0.5/0.75/0.95), not learned or calibrated models.
- **CPU timing**: all latency figures are CPU wall-clock time on one local machine, single process tree, no GPU/real serving infrastructure.
- **No real GPU/vLLM experiment has been executed** - confirmed by hardware validation (`experiments/real_llm/ENVIRONMENT.md`): this project's development machine has no NVIDIA GPU, no CUDA, no `nvidia-smi`.
- **Limited workload diversity**: 12 hand-written workloads, one underlying action-predictor mismatch type, one query set - hit rates and behaviors are properties of this specific set, not general claims.
- **Statistical power**: n=120 per configuration was sufficient to detect the effect sizes actually present in the single-step Round 2 study but is not powerful enough to rule out smaller real effects in the multi-step studies; this was explicitly *not* extended via the (deferred) Experiment 2 power study.
- **Latency noise**: `tool_wait_ms` dominates total latency at every profile tested (91%+ of total even at `fast`), leaving comparatively little absolute time for any mechanism-level effect to be resolved against.
- **Scheduler policy constraints**: one static, non-adaptive, non-learning policy; no memory of past outcomes; "budget" here means concurrent operations within one request, not allocation across concurrently-arriving requests (a plausible alternate reading of "budget scheduling" that was explicitly out of scope).
- **Action speculation is budget-insensitive in the current policy**: because action is always prioritized when promising, the joint budget in practice only ever constrains token speculation, not action speculation - so this project's "joint" coordination is asymmetric in effect, not a symmetric trade-off between the two layers.

## 10. Defensible Contribution

The strongest defensible contribution from this project is **(3) demonstration of binding-budget behavior**, closely followed by **(1) the joint token/action budget mechanism itself**:

- The mechanism (a real, working, deterministic joint scheduler enforcing a shared budget across two independently-implemented speculative layers) is built, correct, and verified with zero constraint violations across ~2400 executions.
- The project empirically demonstrates *when* the budget is and is not actually binding (structurally non-binding at budget=2 given the runner's own per-mechanism caps; genuinely binding, and quantifiably so, at budget=1), and characterizes the asymmetric way the current policy responds to a binding budget (suppresses token speculation, leaves action speculation untouched).
- **(4) Empirical characterization of when coordination does and does not help** is also earned: the honest answer, across every condition tested (three budgets, three latency profiles, one contention-forcing condition), is "not yet shown to help, and the one condition designed to force it to matter still didn't."
- **(2) "Cross-layer resource arbitration"** as a general contribution is weaker than the above - only one arbitration policy was tested, and its principal behavioral effect turned out to be one-sided (token-only suppression), not true two-sided arbitration.

**What should NOT be claimed:** that joint coordination improves latency (unsupported at every tested condition); that this generalizes to real LLM serving (no real model was ever run); that the specific policy/thresholds/budget values are well-chosen or optimal (never varied against a search space); that the mock-tool noise floor has been overcome (it dominates every result).

## 11. Future Work

The appropriate next step, consistent with every report produced in this project, is **real LLM + NVIDIA GPU/vLLM speculative-decoding validation** - not yet performed. This would replace `spec/token_predictor.py`'s deterministic simulation with a real draft-model/target-model pair under vLLM (`experiments/real_llm/README.md` documents a provisional Qwen2.5-0.5B/7B-Instruct pair and the required validation stages, none of which have been executed - `experiments/real_llm/ENVIRONMENT.md` records that this project's development environment has no NVIDIA GPU). Real speculative decoding would replace the mock server's randomized latency (currently the dominant noise source in every comparison) with real model/GPU latency, which may be the condition under which the coordination mechanism's effect - if any exists - finally becomes resolvable against the noise floor. Secondary future work, deferred but designed (`analysis/analyze_c0_c2_c3_c4.py`'s companion research-design review): a statistical-power extension (more repetitions) and an engineered high-contention workload set, both still within the mock-tool prototype, to further stress-test the mechanism before committing to the GPU validation effort.

**This section describes a plan, not a result.** No real GPU/vLLM experiment has been run as of this document.
