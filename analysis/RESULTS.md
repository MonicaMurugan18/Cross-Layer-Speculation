# Cross-Layer Speculation — Consolidated Results (C0–C4)

Final synthesis of all experimental results produced so far: the C0 baseline, C1 (token
speculation only), C2 (action speculation only), C3 (naive combination), and C4 (scheduled,
genuinely concurrent speculation), across two benchmark rounds. No implementation was changed to
produce this document — it consolidates existing, already-run experiments.

**Corrections to prior verbal summaries:** an earlier turn in this project's history described the
Round 2 finding at the `slow` profile as "C4 significantly slower." That was a sign error in the
prose, not in the code or the CSVs. The verified direction, checked three independent ways, is the
opposite: C4's mean latency was lower (faster) than both C3's and C0's at `slow`. A second issue,
found by a subsequent audit (`analysis/AUDIT.md`), affects how that direction should be described
*statistically*: treated as an isolated, single comparison it is significant at the conventional
threshold (uncorrected, |t| ≥ ~2.0) — but it does **not** survive a Bonferroni correction for the
six comparisons Round 2 actually performed (see Section 4.1 for the full observed-effect /
uncorrected / corrected breakdown). This document uses the corrected direction and the corrected
statistical framing throughout.

---

## 1. What was built and measured

| Stage | Mechanism | Trace phases it logs |
|---|---|---|
| C0 | Sequential baseline: decode (rule-based parser) → blocking tool call | `prefill`, `decode`, `tool_wait` |
| C1 | + token drafting (leading answer tokens, drafted from the tool's args, before the tool call resolves), measured only | + `draft`/`verify`/`rollback` (token) |
| C2 | + action drafting (guess the tool before the real parser runs), measured only | + `draft`/`verify`/`rollback` (action) |
| C3 | Both C1 + C2 combined, but still fully sequential — the predicted action is never used to actually call a tool ("naive") | both sets, action always before token |
| C4 | Both, with **genuine concurrency**: a `ThreadPoolExecutor` races a speculative tool call for the *predicted* action against real verification; a `BudgetScheduler` (deterministic, confidence-threshold policy, budget=2) decides per-request whether to spend a concurrent slot on the action call, on token drafting, both, or neither | both sets; `tool_wait`'s `slots_used` records 1 or 2 real tool calls made |

Correctness of the mechanism itself (not its performance) was established deterministically, not
statistically: C4's own test suite (`spec/test_c4_scheduled_speculation.py`) passed 11/11,
including running a known high-confidence misprediction 15 times under real concurrency and
verifying the returned answer *never* deviated from ground truth (`tool_result` and
`real_final_answer` compared byte-for-byte against a direct, non-speculative computation on every
run). This is a hard guarantee, not a sampled one — it does not need a p-value.

## 2. Two benchmark rounds

| | Round 1: ablation | Round 2: controlled |
|---|---|---|
| Script | `benchmark/run_benchmark.py` | `benchmark/run_controlled_benchmark.py` |
| Analysis | `analysis/analyze_benchmark.py` | `analysis/analyze_controlled_benchmark.py` |
| Query set | 8 example queries + 2 repeats (10 total) — **zero action mispredictions** | 8 known-HIT + 2 validated high-confidence **MISS** queries (10 total) — 20% miss rate by construction |
| C0 sample | Official baseline only, n=10, one profile (`slow`) | Freshly run (unmodified `run_agent()`, redirected trace) at n=100, all 3 profiles — same queries/reps as C1–C4 |
| C1–C4 sample | n=50 per (config, profile) | n=100 per (config, profile) |
| Design | Each config runs its full batch, one after another | **Blocked**: for every (profile, repetition, query), all 5 configs run back-to-back, enabling a **paired** t-test alongside the unpaired one |
| Total requests | 600 (C1–C4 only; C0 was **not** re-run this round — its n=10 official baseline is reused as-is) | 1500 (all 5 configs, including a freshly-run C0 at n=100 per profile) |

Because C0 is excluded from Round 1's total and included in Round 2's, these two totals are not
directly comparable as a "how much more data" ratio — the difference reflects both one more
configuration being run (C0) and 2x the repetitions per (config, profile), not a single scaling
factor.

The official baseline file `trace/results/events.jsonl` was never re-run or modified by either
round — verified by SHA-256 before and after every run (`8e401473e18f50eba346e3d6e3ccb407b79d361630f64eda34f6a56172d058e4`),
confirmed identical at every one of those checkpoints (11+ independent checks across both rounds
and the subsequent audit, including one performed just for this document), always identical.

## 3. Round 1 results (no mispredictions possible)

Mean total latency (ms), n=50 except C0 (n=10):

| config | fast | medium | slow |
|---|---|---|---|
| C0_baseline | — | — | 572.2 |
| C1_token_only | 30.4 | 82.7 | 564.5 |
| C2_action_only | 26.8 | 79.6 | 563.7 |
| C3_naive_both | 19.6 | 82.0 | 572.4 |
| C4_scheduled | 19.6 | 77.4 | 555.2 |

C4 vs. C3 / C0 (unpaired Welch t-test):

| profile | Δ vs C3 (ms) | t | significant? | Δ vs C0 (ms, slow only) | t | significant? |
|---|---|---|---|---|---|---|
| fast | −0.06 | −0.03 | No | — | — | — |
| medium | −4.58 | −1.32 | No | — | — | — |
| slow | −17.27 | −0.62 | No | −17.01 | −0.33 | No |

Action hit rate: 100% for C2/C3/C4 at every profile (query set had no mismatches — this is why
`speculative_action_calls_wasted_miss = 0` everywhere in this round; it is a property of the query
set, not evidence the scheduler avoids waste). Token full-accept: 90% for C1/C3/C4 uniformly (the
one known partial-accept case, "Calculate shipping cost to New York" / multi-word "New York"
argument). Bookkeeping overhead (`mean_speculation_overhead_ms`, from `draft`/`verify`/`rollback`
durations only, excludes the randomized `tool_wait`): 0.024–0.127ms across all configs/profiles —
consistently sub-millisecond.

**Conclusion of Round 1:** direction consistently favored C4 (faster at every profile vs. C3, and
at `slow` vs. C0), but **none of it was statistically significant** at n=50. Rollback cost and
wasted-speculative-call behavior were **unmeasurable** in this round — there were no misses to
measure them from.

## 4. Round 2 results (realistic 20% high-confidence miss rate, blocked, n=100)

Mean total latency (ms), n=100 for all 5 configs:

| config | fast | medium | slow |
|---|---|---|---|
| C0_controlled | 27.9 | 78.1 | 607.4 |
| C1_token_only | 27.6 | 79.4 | 565.5 |
| C2_action_only | 26.2 | 78.9 | 569.2 |
| C3_naive_both | 27.6 | 80.1 | 597.1 |
| C4_scheduled | 27.0 | 80.2 | **558.0** |

### 4.1 The observed slow-profile latency difference

| profile | vs | Δ (unpaired) | t (unpaired) | sig? (uncorrected) | Δ (paired) | t (paired) | sig? (uncorrected) |
|---|---|---|---|---|---|---|---|
| fast | C3 | −0.56 | −0.45 | No | −0.56 | −0.52 | No |
| fast | C0 | −0.86 | −0.68 | No | −0.86 | −0.68 | No |
| medium | C3 | +0.12 | +0.05 | No | +0.12 | +0.05 | No |
| medium | C0 | +2.07 | +0.97 | No | +2.07 | +1.10 | No |
| **slow** | **C3** | −39.13 | −1.95 | No | **−39.13** | **−2.03** | **Yes** |
| **slow** | **C0** | −49.37 | **−2.38** | **Yes** | **−49.37** | **−2.56** | **Yes** |

Sign convention: Δ = C4 mean − comparator mean. **Negative means C4 is faster.** "sig?" columns in
this table reflect only the uncorrected, single-comparison threshold (|t| ≥ ~2.0) — see C below
before treating any "Yes" here as an established result.

This finding requires three separate statements, not one, because "significant" answers a
narrower question than it looks like it does here:

**A. Observed effect (not a statistical claim):** at `slow`, C4's mean total latency (558.0ms) was
lower than both C3's (597.1ms) and C0's (607.4ms) in the data actually collected. This part of the
finding does not depend on any significance test, is not disputed by anything below, and is not
being removed or softened by this correction.

**B. Uncorrected statistical result:** treated as a single, isolated two-sample comparison, this
difference reaches the conventional α≈0.05 threshold (|t| ≥ ~2.0) for three of the four `slow`
comparisons: paired C4-vs-C3 (**t = −2.03**), unpaired C4-vs-C0 (t = −2.38), and paired C4-vs-C0
(**t = −2.56**). Blocking/pairing is what surfaces the C3 result specifically — the unpaired
version narrowly misses the threshold (t = −1.95) because it cannot remove the per-query variance
(whether a given query happens to be a hit or a miss) that pairing controls for.

**C. Corrected statistical interpretation:** Round 2 examined **six** comparisons in total (3
profiles × 2 comparators, C3 and C0), not just the one shown as significant above. A standard
Bonferroni correction for six comparisons (α/6 ≈ 0.0083, two-tailed) raises the critical value to
approximately **|t| ≥ 2.64** at these sample sizes. **None of the reported findings survive that
correction** — −2.03, −2.38, and −2.56 are all below 2.64 in magnitude. Under a corrected
framework, this benchmark did not establish a statistically significant latency difference between
C4 and C3/C0 at any profile.

**Net statement:** the `slow`-profile latency improvement is a real, observed difference in the
collected data (A); it is statistically significant under an uncorrected, single-comparison test
(B); but it is **not significant after Bonferroni correction for the six comparisons performed**
(C). The direction should be read as a real, repeatable observation in this benchmark; the
significance should be read as suggestive rather than statistically established, and should not be
reported as a proven speedup without this caveat attached. See also Section 7's Statistical
limitations, and `analysis/AUDIT.md` for the independent verification of this correction.

**Why the observed effect happens** (decomposition, not a separately significance-tested claim —
hit/miss subgroups are only n=80/n=20, noisier than the full n=100 comparison):

| config (slow) | mean latency, HIT cases | mean latency, MISS cases | rollback cost (miss − hit) |
|---|---|---|---|
| C2_action_only | 566.7 | 579.4 | +12.7 |
| C3_naive_both | 591.7 | 618.8 | +27.1 |
| C4_scheduled | 550.7 | 587.2 | **+36.4** |

C4 has the *largest* rollback cost of the three (misses hurt C4 proportionally more than C3,
because a miss wastes both the concurrent action call and — see below — usually the concurrent
token draft too). But C4's HIT-case latency (550.7ms) is ~41ms faster than C3's HIT-case latency
(591.7ms) — the direct payoff of reusing an already-in-flight speculative tool call instead of
starting one after verification. At an 80/20 hit/miss ratio, the hit-side saving outweighs the
miss-side cost, producing the net latency difference described above (A) — see B/C for how much
statistical weight that difference can currently bear.

### 4.2 Budget utilization and wasted speculative calls (first time measurable)

| profile | issued | reused (hit) | wasted (miss) | token drafts issued | mean slots used | budget utilization | mean tool calls/request |
|---|---|---|---|---|---|---|---|
| fast/medium/slow (identical — query-driven, not latency-driven) | 80/100 | 60 | **20** | 100/100 | 1.8 / 2 | 90.0% | 1.2 |

80 issued matches exactly the 8 high-confidence-per-10 (confidence ≥ 0.8) queries × 10 reps. 20
wasted matches exactly the 2 miss queries × 10 reps — the scheduler correctly attempted
speculation on every high-confidence case, including the ones that turned out wrong, and never
speculated on the confidence-0.75 queries (below its 0.8 threshold) regardless of whether those
would have hit or missed. This is deterministic behavior, directly verifiable from the counts, not
a statistical claim.

### 4.3 A cost Round 1 could not reveal: token drafting from an unverified prediction

| config | token full-accept rate | token rollback count (/100) |
|---|---|---|
| C1_token_only | 90.0% | 10 |
| C3_naive_both | 90.0% | 10 |
| **C4_scheduled** | **70.0%** | **30** |

C1 and C3 always draft tokens from the **real, verified** action (available only after `decode`).
C4 drafts tokens from the **predicted** action, submitted concurrently *before* verification, to
maximize overlap. On the 20 miss requests, C4's token draft is built from the wrong tool's
template entirely and is (almost) always rejected on verification against the real answer — this
adds 20 token rollbacks on top of the 10 that C1/C3 also have (the pre-existing "New York"
multi-word-argument case), landing at 30/100. This is a direct, deterministic count from the
report data, not inferred — and it is a genuine design tradeoff of C4's "speculate before
verification" choice that Round 1's mismatch-free query set could not expose at all.

## 5. Scientifically defensible conclusions

**Established with certainty (deterministic, not statistical):**
- The C1–C4 mechanisms are implemented correctly: action/token hit-vs-miss detection, budget
  enforcement (0/1/2 slots exactly matching the scheduler's stated policy), and the no-leak
  guarantee (a speculative miss never returns a wrong answer — verified over 15 repeated runs of a
  known miss case, plus the deterministic 20/100 wasted-call count in Round 2) all hold.
- C4's bookkeeping overhead (time spent in `draft`/`verify`/`rollback`, excluding the randomized
  tool call) is real but small: 0.021–0.127ms across every config, profile, and round. This never
  needed statistics — it's a direct, low-variance sum from the trace.
- Token drafting from an unverified (rather than verified) action prediction is a real, quantified
  cost specific to C4's design: full-accept rate drops from 90% to 70% specifically because of the
  20 miss cases' wasted drafts.

**Significant under an uncorrected single-comparison test, but NOT significant after correcting
for the six comparisons performed (n=100, blocked/paired design; see Section 4.1 for the full A/B/C
breakdown):**
- At the `slow` profile, with a realistic 20% high-confidence miss rate, C4's mean latency was
  lower (faster) than both C0 (paired Δ=−49.4ms) and C3 (paired Δ=−39.1ms) — a real, observed
  difference (effect A). Treated as an isolated comparison, this reaches conventional significance
  (paired t=−2.56 and t=−2.03 respectively, |t|≥~2.0 — effect B). It does **not** survive a
  Bonferroni correction for the six comparisons Round 2 performed (corrected threshold |t|≥2.64 —
  effect C). Report this as a directionally consistent, suggestive finding under the stronger
  (blocked, larger-n) design — not as a statistically established speedup.
- At `fast` and `medium`, no comparison (C4 vs. C0 or vs. C3, Round 1 or Round 2, paired or
  unpaired) reached significance even before correction.
- Round 1 (no misses) found no significant difference anywhere, before or after correction —
  nothing there approached the uncorrected threshold closely enough for correction to matter. The
  two rounds do **not** contradict each other — Round 1's small, positive, non-significant trend is
  consistent with, and reinforced (though not statistically confirmed) by, Round 2's larger sample
  and better-controlled design.

**Suggestive, not established:**
- Non-`slow` comparisons are mixed, not uniformly favorable: of the 6 non-`slow` comparisons across
  both rounds (2 in Round 1, both vs. C3; 4 in Round 2, vs. C3 and C0), 4 have C4 nominally faster
  (fast/C3 both rounds, fast/C0, medium/C3 in Round 1) and 2 have C4 nominally slower (medium/C3 and
  medium/C0 in Round 2, by +0.12ms and +2.07ms respectively — both tiny). None of the 6 are
  statistically significant. This is best read as "no detectable effect either direction outside
  `slow`," not as a consistent trend — don't report a percentage speedup for `fast`/`medium` as a
  finding.
- Whether C4's net benefit holds at miss rates other than 20%, or at budgets other than 2, or with
  a confidence threshold other than 0.8 — none of these were varied, so extrapolating the `slow`
  finding to other settings is not supported by the data collected.

**Not supported by this data:**
- Any claim about real LLM agent serving systems. Every prediction, decode, and "token" in this
  project is deterministic and rule-based (regex matching); there is no real language model, no
  real GPU/compute contention, and no real network variance anywhere in the pipeline.
- Any claim comparing C4 to a smarter or adaptive scheduling policy — only one static,
  confidence-threshold policy was ever implemented or tested.

## 6. Fast / medium / slow behavior, synthesized

- **fast** (1–5ms tool calls): total latency ~15–50ms. `tool_wait` is a smaller share of the total
  (91–99% vs. 99.7%+ at slow) because the sub-millisecond bookkeeping overhead is proportionally
  more visible — but in absolute terms, every C4-vs-baseline delta here is under 1ms and never
  significant. There isn't enough absolute time on the table at this profile for speculation's
  effect (in either direction) to be distinguishable from noise.
- **medium** (40–80ms): same pattern, deltas a few ms, never significant either round.
- **slow** (300–800ms): `tool_wait` is 99.7–99.96% of total latency in every config. This is the
  only regime where a wasted extra tool call (the concrete cost of a misprediction) or a reused
  in-flight call (the concrete benefit of a hit) is large enough in absolute terms to be
  statistically detectable at all — which is exactly where Round 2 found its one
  uncorrected-significant result (it does not survive correction for the multiple comparisons
  made; see Section 4.1). The takeaway is not "C4 only helps when things are slow" so much as "this benchmark can
  only currently detect an effect when things are slow" — a sample-size/effect-size observation,
  not necessarily a property of the mechanism itself.

## 7. Limitations

**Mock server / experimental infrastructure:**
- Tool latency is drawn from `random.uniform(lo, hi)` **per call, unseeded**. This is the dominant
  source of variance in every comparison (std ≈ 130–153ms at `slow`, against effect sizes of
  10–50ms) and is why large samples and paired designs were needed to detect anything. A real
  system's latency distribution (and any correlation structure between calls) would differ.
- Tool *data* is deterministic (seeded by request content) but tool *timing* is not tied to
  data — there was no way to increase statistical power by controlling the random draw (e.g.
  common random numbers across configs) without modifying `tools/server.py`, which was explicitly
  out of scope for every benchmarking turn in this project.
- Single machine, single process tree, no real resource contention (CPU/GPU/memory) beyond a
  generously-sized `ThreadPoolExecutor`. Nothing here models what happens under genuine compute
  scarcity, which is presumably central to "budget" scheduling in a real serving system.
- No queueing, no multi-tenant traffic, no batching — every request in every benchmark ran to
  completion before conceptually "starting" the next in the same config's sequence (concurrency
  exists *within* a C4 request, not *across* concurrently-arriving requests).

**The rule-based predictors:**
- `ActionPredictor` and `TokenPredictor` are deterministic regex/keyword rule sets, not learned or
  probabilistic models. Their "confidence" values (0.5/0.75/0.95) are fixed constants tied to which
  rule fired, not calibrated probabilities — hit rate, miss rate, and token-acceptance numbers in
  this document are properties of these specific rule sets and the specific query set, not
  general statements about speculative decoding accuracy.
- Only one underlying tool-pair mismatch was ever found or used as a miss case (`get_order_status`
  vs. `check_delivery`, from the "track" keyword's differing treatment) — the 20% miss rate is
  real but not diverse; a query set with a different mismatch's error mode might show a different
  rollback-cost profile.

**The C4 scheduler:**
- One static policy was implemented and tested: speculate the action call above a fixed 0.8
  confidence threshold, prioritize it over token drafting, and use whatever budget remains for
  token drafting. Neither the threshold nor the priority ordering nor the budget size (fixed at 2)
  was varied — there is no sensitivity analysis, and no claim here should be read as "budget=2,
  threshold=0.8 is optimal."
- Token drafting is submitted from the *predicted*, unverified action, not the real one (a
  deliberate choice to maximize concurrency overlap) — Section 4.3 shows this measurably increases
  wasted token-drafting work on misses. A variant that deferred token drafting until after action
  verification would trade away some overlap for less wasted work; that tradeoff was never built
  or measured.
- The scheduler operates purely per-request; it has no memory of past hit/miss outcomes and no way
  to adapt its threshold or budget based on observed accuracy over time.
- "Budget" here means concurrent operations *within one request*. The project title's "budget
  scheduling" plausibly also encompasses allocating a shared resource *across many concurrent
  requests* (a serving-system scheduling problem) — that scope was explicitly deferred when C4 was
  designed and has not been touched by any experiment in this document.

**Statistical:**
- n=100 per (config, profile) in Round 2 is enough to detect the effect sizes actually observed
  at `slow`, but effect sizes at `fast`/`medium` (if any exist) are apparently smaller than what
  this sample size can resolve against the mock server's latency variance — a "no significant
  difference" finding at those profiles is not evidence of no effect, only evidence of no effect
  large enough to detect here.
- **Multiple comparisons were made without correction, and this materially changes how the
  findings should be read.** Round 2 examined six profile×comparator combinations (3 profiles ×
  {C3, C0}), and no multiple-comparisons correction was applied in the original analysis. A
  standard Bonferroni correction for six comparisons (α/6 ≈ 0.0083, two-tailed critical value ≈
  |t| ≥ 2.64 at these sample sizes) shows that **none** of the three nominally-significant `slow`
  results survive: paired C4-vs-C3 (t=−2.03), unpaired C4-vs-C0 (t=−2.38), and paired C4-vs-C0
  (t=−2.56) are all below the corrected threshold. **The statistical findings in this document
  should therefore be interpreted cautiously**: the `slow`-profile latency difference is a real,
  observed effect under a stronger experimental design, and it is significant under an
  uncorrected, single-comparison test — but it should not be reported as a statistically
  established result without this correction noted. See Section 4.1 for the full observed-effect /
  uncorrected / corrected breakdown, and `analysis/AUDIT.md` for the independent verification.

## 8. Data and reproducibility index

| Artifact | Path |
|---|---|
| Official C0 baseline (protected, untouched) | `trace/results/events.jsonl` (SHA-256 `8e401473e18f50eba346e3d6e3ccb407b79d361630f64eda34f6a56172d058e4`) |
| Round 1 runner / analysis | `benchmark/run_benchmark.py` / `analysis/analyze_benchmark.py` |
| Round 1 results | `analysis/results/benchmark_summary.csv`, `benchmark_requests.csv`, `benchmark_c4_comparison.csv` |
| Round 2 runner / analysis | `benchmark/run_controlled_benchmark.py` / `analysis/analyze_controlled_benchmark.py` |
| Round 2 results | `analysis/results/controlled_benchmark_summary.csv`, `controlled_benchmark_requests.csv`, `controlled_benchmark_comparison.csv` |
| C4 implementation | `spec/c4_scheduled_speculation.py`, `spec/budget_scheduler.py` |
| C4 correctness tests (11/11 passing) | `spec/test_c4_scheduled_speculation.py` |
| C1/C2/C3 implementations | `spec/naive_token_speculation.py`, `spec/naive_action_speculation.py`, `spec/naive_both_speculation.py` |
| C1/C2 predictors | `spec/token_predictor.py`, `spec/action_predictor.py` |
| C0 baseline agent | `runtime/agent.py`, `runtime/parser.py` |
| Trace schema / instrumentation | `trace/logger.py` |
| Mock tool server / client | `tools/server.py`, `tools/client.py` |
