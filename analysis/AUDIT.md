# Final Research Experiment Audit

**Project:** Cross-Layer Speculation: Joint Token- and Action-Level Budget Scheduling for LLM Agent Serving
**Scope:** independent, read-only verification of C0–C4, both benchmark rounds, the statistical
analysis, `analysis/RESULTS.md`, and every CSV that document cites. No code, data, or results were
modified to produce this audit. Two pure, side-effect-free unit tests were re-run for confirmation
(see G); nothing else was re-executed.

---

## A. Overall status: **PASS WITH LIMITATIONS**

Every number checked in `RESULTS.md` traces exactly to its source CSV (recomputed independently
from raw per-request data in every case, not just re-read from the summary files) — the document
is numerically sound. The implementation's correctness properties (no-leak guarantee, budget
enforcement, hit/miss detection) are verified deterministically and hold without qualification.
However, this audit found that **the project's one "statistically significant" claim does not
survive a standard multiple-comparisons correction** — a materially important caveat that
`RESULTS.md` alludes to but does not state plainly enough for paper use. Combined with several
smaller documentation-clarity and reproducibility gaps (below), the result is not a clean PASS.
Nothing found here indicates fabricated, cherry-picked, or corrupted data.

---

## B. Verified components

| # | Component | Verified | Method |
|---|---|---|---|
| 1 | C0 baseline | ✅ | SHA-256 of `trace/results/events.jsonl` = `8e401473e18f...058e4`, independently recomputed just now, matches every prior checkpoint. 30 events / 10 unique `req_id`, only `prefill`/`decode`/`tool_wait` phases present (no contamination from speculative phases). |
| 2 | C1 token speculation | ✅ | `spec/test_token_predictor.py` re-run: 11/11 passed (pure function, no I/O — safe to re-run). `spec/naive_token_speculation.py` code inspected: always drafts from the *real* verified action. |
| 3 | C2 action speculation | ✅ | `spec/test_action_predictor.py` re-run: 10/10 passed. `spec/naive_action_speculation.py` code inspected: predicted action is measured, never used to actually call a tool. |
| 4 | C3 naive combination | ✅ | Not re-run (would write to shared trace files; not necessary — no inconsistency found). Code inspected; Round 1/2 numbers cross-checked against C1/C2's independently to confirm C3's token-drafting-from-real-action behavior matches C1's, and its action-measurement-only behavior matches C2's (see Section 4.3 of RESULTS.md, itself verified below). |
| 5 | C4 coordinated/joint policy | ✅ | `spec/budget_scheduler.py` logic read in full: `budget<=0`→0 slots; action call prioritized only if `confidence>=0.8`; remaining budget (if any) goes to token drafting — matches every claim made about it in RESULTS.md and matches the empirically observed 80/60/20 issued/reused/wasted counts exactly (Section C). `spec/test_c4_scheduled_speculation.py` was **not** re-run this session (hits the live server, writes to `trace/results/c4_events.jsonl`) — instead, its source was read and the `checks_passed += 1` sites counted: exactly 11, and the miss-case loop is exactly `for i in range(15):` — both match the "11/11" and "15 repeated runs" claims in RESULTS.md as-coded. This was last actually executed (11/11 pass) in the turn that implemented C4; the file is unchanged since. |
| 6 | Benchmark scripts | ✅ | `benchmark/run_benchmark.py` and `run_controlled_benchmark.py` read in full. Both correctly guard the official baseline (never import/touch `get_logger()`'s default path for anything but C0 in Round 2, and never touch it at all in Round 1), redirect via runtime attribute reassignment (not source edits) for C1–C4 and (Round 2 only) C0, and hash-check the baseline before/after. |
| 7 | Statistical analysis | ⚠️ see D | Both `welch_t_test` and `paired_t_test` formulas independently reimplemented from scratch (not by calling the project's functions) and cross-checked against every reported t-statistic for the `slow` profile — **exact match** in all cases (t=-1.954, -2.034, -2.379, -2.563 all reproduced to 3 decimals). The math is correct. The *interpretation* has a gap — see D. |
| 8 | `analysis/RESULTS.md` | ✅ numbers / ⚠️ 2 prose issues | See Section C for the two prose-level issues found (both already partially self-corrected in the document; see below). No numeric table entry was found to be wrong. |
| 9 | CSV files | ✅ | See Section C for full counts. No duplicate `req_id` in any (config, profile) group, in either round. No `NaN`/orphaned `total_latency_ms` rows (which would indicate a partially-failed request contaminating the sample). Round 2's block keys (`_block_repeat`, `_block_query_index`) form exactly 100 unique pairs per (config, profile) with zero gaps or repeats, in every one of the 15 groups — confirming the paired t-test's `n_pairs=100` claim is fully valid, not silently truncated. |

---

## C. Numerical inconsistencies

**None found in the data or the CSV-to-document number mapping.** Every latency mean, t-statistic,
hit-rate, token-acceptance figure, rollback count, and budget-utilization number in `RESULTS.md`
was recomputed independently from the underlying per-request CSVs (not merely re-read from the
summary CSVs) and matched exactly (see the worked checks in Sections B.7 and B.9, and the
recomputed tables below).

Two **presentational** (not numerical-error) issues were found:

1. **"Total requests" row conflates different scopes.** `RESULTS.md` Section 2's table shows
   "Total requests | 600 | 1500." The 600 (Round 1) counts only C1–C4 (4 configs × 3 profiles ×
   50) — C0 is excluded because it was not re-run. The 1500 (Round 2) counts all 5 configs
   including a freshly-run C0 (5 × 3 × 100). Both numbers are individually correct and both are
   traceable to the scripts' own printed output, but placing them in the same row without noting
   the scope difference invites an apples-to-oranges read ("Round 2 has 2.5× more data") when the
   real difference is "one more config, plus 2× the repetitions." Recommend a footnote if this
   document is reused verbatim in a paper.
2. **"6 separate checkpoints" undercounts the actual SHA-256 verifications performed.** Counting
   precisely: 2 (Round 1 runner, before/after) + 2 (Round 1 analysis) + 2 (Round 2 runner) + 2
   (Round 2 analysis) + at least 3 additional manual/interactive checks across the conversation
   (including one for this audit) = 11+, not 6. This is not a data-integrity problem — if
   anything the true number is higher, meaning the claim is conservative — but it is an imprecise
   claim as written and should be corrected to "verified at every run/analysis checkpoint (11+
   independent checks across both rounds), always identical" or similar, rather than a specific
   undercount.

---

## D. Statistical issues

**The one significant finding does not survive a multiple-comparisons correction.** This is the
most important finding of this audit.

`RESULTS.md` Section 4.1 correctly reports, and this audit independently reproduced, three
uncorrected significant results in Round 2 at the `slow` profile (all against the |t|≥2.0,
α≈0.05, single-comparison threshold): paired C4-vs-C3 (t=−2.034), paired C4-vs-C0 (t=−2.563), and
unpaired C4-vs-C0 (t=−2.379). But Round 2 made **6** comparisons in total (3 profiles × 2
comparators), and no correction for multiple comparisons was applied anywhere in the analysis
code or the document. Applying a standard Bonferroni correction (α/6 ≈ 0.0083, two-tailed critical
value ≈ 2.64 at these sample sizes, computed independently for this audit using a normal
approximation valid at n≈100–200):

| Finding | t-stat | Survives uncorrected (\|t\|≥1.96–2.0)? | Survives Bonferroni-corrected (\|t\|≥2.64)? |
|---|---|---|---|
| slow, C4 vs C3, paired | −2.034 | Yes | **No** |
| slow, C4 vs C0, paired | −2.563 | Yes | **No** |
| slow, C4 vs C0, unpaired | −2.379 | Yes | **No** |

**None of the three would be called significant under a corrected framework.** `RESULTS.md`'s
Limitations section (§7, "Statistical") mentions that no correction was applied and correctly
flags the C3 comparison as "closer to the boundary" than the C0 one, but it stops short of
computing or stating that correction would eliminate *all three* significant results, including
the strongest one (C0, paired, t=−2.563). This is understating the caveat's severity relative to
what the numbers actually show. See Sections E/F for how this should change what gets claimed.

**Minor, non-material statistical notes:**
- The fixed `|t| ≥ 2.0` threshold used throughout is an approximation of the exact two-tailed
  t-distribution critical value at α=0.05, which varies with degrees of freedom: ≈1.972–1.986 at
  the df's used in Round 2 (n≈100–198, i.e. the flat 2.0 threshold is marginally *conservative*
  here — doesn't change any conclusion), but ≈2.16 for Round 1's C0 comparison specifically (n=10
  vs n=50, df≈13, i.e. marginally *lenient* there). This never changed a reported conclusion in
  practice (Round 1's actual t-stats were all far from either threshold, max |t|=1.32), but the
  document's blanket "|t|≥2.0 ≈ p<0.05" framing should ideally note the threshold is
  df-dependent and only approximate.
- No effect-size / confidence-interval reporting alongside the t-statistics (only point deltas and
  t-stats are given). Not wrong, but a reviewer will likely ask for CIs.

---

## E. Claims that are safe to make in the paper

- The C1–C4 speculative mechanisms (action/token drafting, verification, rollback, budget
  enforcement) are implemented correctly and never return an incorrect result on a misprediction —
  this is a deterministic guarantee (verified over repeated runs of a known miss case, and by the
  exact-match wasted/reused call counts), not a sampled/statistical claim, and needs no p-value
  qualification.
- The speculative bookkeeping overhead (`draft`/`verify`/`rollback` time, excluding the tool call
  itself) is small — sub-millisecond (0.021–0.127ms) in every configuration, profile, and round
  measured. This is a direct summed measurement, not an inferential one.
- Token drafting from an *unverified* prediction (C4's design choice, vs. C1/C3 which always draft
  from the verified action) measurably increases wasted token-drafting work specifically on
  mispredictions: full-accept rate 70% vs. 90%, a direct count from 100 requests, not an estimate.
- In Round 1's mismatch-free query set, C4 showed a consistent directional latency advantage over
  C3 at every profile (this is data, not a significance claim) with no statistically detectable
  difference at n=50.
- Budget enforcement behaves exactly as specified: at budget=2 with a 0.8 confidence threshold,
  the scheduler speculates the action call on precisely the queries whose predicted confidence
  meets the threshold, regardless of whether that guess later proves correct — shown by exact
  count matches (80 issued = 8 high-confidence queries × 10 reps; 20 wasted = 2 miss queries × 10
  reps), not inference.

## F. Claims that should NOT be made

- **"C4 provides a statistically significant speedup over C0/C3"** should not be stated without
  the multiple-comparisons caveat attached (Section D) — as an unqualified headline claim it
  overstates what the data supports once 6 comparisons are accounted for. If this result is used
  in the paper, it should be framed as *"a directionally consistent effect, nominally significant
  under an uncorrected single-comparison test, that does not survive a Bonferroni correction for
  the 6 comparisons made — treat as suggestive, and confirm with a pre-registered, single planned
  comparison or a larger sample before treating as established."*
- Any claim that C4's benefit generalizes beyond the `slow` profile — no comparison at `fast` or
  `medium`, in either round, was significant even before correction.
- Any claim that the 20%-miss-rate query set's rollback-cost numbers generalize to other miss
  rates, other tool-pair mismatches, or a real LLM's misprediction distribution — only one
  underlying mismatch type was ever exercised.
- Any claim framed as being about real LLM agent serving, speculative decoding on real hardware,
  or GPU/vLLM-class systems. Nothing in this codebase involves a real language model, real
  token-level speculative decoding, real GPU compute, or a real serving stack — see the
  MOCK vs. REAL distinction below.
- Any claim that budget=2 / confidence-threshold=0.8 is a good or optimal configuration — these
  were never varied, only used as the sole tested setting.
- "This is the project's one statistically supported speedup claim" (RESULTS.md §5) is technically
  true only under the uncorrected framing; recommend softening this specific sentence if the
  document is carried into the paper, per the Bonferroni finding above.

## Mock vs. real: distinction check

`RESULTS.md` maintains this distinction consistently and explicitly (its "Not supported by this
data" and "Limitations" sections state plainly that there is no real LLM, no real GPU, no real
network variance, and that `ActionPredictor`/`TokenPredictor` are fixed regex rules, not learned
models). This audit found no place in the document, the CSVs, or the code comments where mock
results are described in language that could be mistaken for a real-deployment claim. Recommend
carrying this exact framing (mock/local vs. real/future table below) forward verbatim into any
paper section that presents these numbers, to keep the distinction equally explicit there:

| LOCAL/MOCK (what was actually run) | REAL DEPLOYMENT (not run, not claimed) |
|---|---|
| `tools/server.py`, deterministic mock tool data | A real backend/tool-calling API |
| `ActionPredictor`/`TokenPredictor`, fixed regex rules | A real (learned) draft model / real speculative decoding |
| Single machine, `ThreadPoolExecutor`, CPU-only | Real GPU serving infrastructure (e.g. vLLM, NVIDIA GPUs) |
| Randomized-but-unseeded `tool_wait` timing | Real network/queueing/compute latency distributions |

## G. Reproducibility issues

- **No dependency manifest.** No `requirements.txt`, `pyproject.toml`, or `environment.yml`
  exists anywhere in the project. A reader reproducing this from scratch must infer dependencies
  (`fastapi`, `uvicorn`, `pandas`, `numpy`, `pydantic`) from import statements. Currently installed
  versions (for the record): fastapi 0.141.1, uvicorn 0.52.4, pandas 3.0.5, numpy 2.4.6, pydantic
  2.13.5 — none of these are pinned anywhere in the repo.
- **Server setup instructions are accurate and complete.** Both benchmark scripts' docstrings
  correctly document the exact three commands needed (`python tools/server.py --latency-profile
  {fast,medium,slow} --port {8001,8002,8003}`) — verified by re-reading the docstrings against what
  was actually used to produce the results. A reader following these instructions exactly would be
  able to re-run both benchmarks.
- **Exact numeric reproduction is impossible by design, and this is disclosed.** `tools/server.py`
  draws tool latency from `random.uniform()`, unseeded, per call. Re-running either benchmark
  script will not reproduce the same numbers, only (assuming no regression) similar ones. This is
  already stated in RESULTS.md's limitations. Worth being explicit that "reproducible" here means
  *procedurally* reproducible (same code, same method, statistically similar results), not
  *bit-for-bit* reproducible.
- **Round 1/2 result files are not protected against being overwritten by a future re-run**, unlike
  C0. Both `benchmark/run_benchmark.py` and `run_controlled_benchmark.py` delete and regenerate
  their own output files (`c1_*_events.jsonl` etc., `controlled_c1_*_events.jsonl` etc.) every time
  they run, by design (this is how they guarantee a clean sample each run) — but there is no
  hash-lock or archival step protecting the *current* Round 1/2 results the way C0's official
  baseline is protected. If either script is re-run in a future session before the current CSVs
  are archived/copied elsewhere, the results this audit just verified will be silently replaced by
  a new (statistically similar, but not identical) sample. This was not a problem during this
  audit (nothing was re-run), but is a real risk going forward and worth flagging before treating
  the current CSVs as a permanent record.

## H. Exact files that support each major result

| Result | Supporting files |
|---|---|
| C0 baseline correctness/integrity | `trace/results/events.jsonl` (hash `8e401473e18f...058e4`), `analysis/results/c0_summary.csv`, `c0_requests.csv` |
| Round 1 latency/hit-rate/token tables (§3) | `analysis/results/benchmark_summary.csv`, `benchmark_requests.csv` |
| Round 1 significance table (§3) | `analysis/results/benchmark_c4_comparison.csv` |
| Round 2 latency table (§4) | `analysis/results/controlled_benchmark_summary.csv`, `controlled_benchmark_requests.csv` |
| Round 2 significance table (§4.1) | `analysis/results/controlled_benchmark_comparison.csv` |
| Rollback cost / hit-vs-miss decomposition (§4.1) | `analysis/results/controlled_benchmark_summary.csv` (`mean_latency_hit_ms`, `mean_latency_miss_ms`, `action_rollback_cost_ms` columns) |
| Budget utilization (§4.2) | `analysis/results/controlled_benchmark_summary.csv` (C4 rows, `speculative_action_calls_*`, `mean_slots_used`, `budget_utilization_pct` columns) |
| Token full-accept drop for C4 (§4.3) | `analysis/results/controlled_benchmark_summary.csv` (`token_full_accept_rate_pct`, `token_rollback_count` columns) |
| C4 mechanism correctness (no-leak, budget enforcement) | `spec/test_c4_scheduled_speculation.py` (11/11, last executed when C4 was implemented) |
| C1/C2 predictor correctness | `spec/test_token_predictor.py` (11/11), `spec/test_action_predictor.py` (10/10) — both re-run for this audit |
| Statistical formulas | `analysis/analyze_benchmark.py::welch_t_test`, `analysis/analyze_controlled_benchmark.py::welch_t_test` / `paired_t_test` — independently reimplemented and cross-checked for this audit, exact match |

---

## I. Final recommendation

**The experimental results are usable in the conference paper, but not as currently framed in
`RESULTS.md`'s strongest sentence.** The correctness claims (Section E) are solid and can be
stated without hedging. The performance/speedup claim is real, directionally consistent, and
carefully measured — but its significance is fragile under standard multiple-comparisons scrutiny,
and a reviewer who checks (as this audit did) will find it doesn't survive correction. Before
submission: (1) either re-run Round 2 as a single pre-registered comparison (e.g., only `slow`
profile, only vs. one comparator, decided in advance) to get an honestly-uncorrected significant
result, or explicitly report the corrected (non-significant) result and reframe the finding as
suggestive/directional rather than proven; (2) add a dependency manifest; (3) archive the current
Round 1/2 CSVs (e.g., copy them out of `trace/results/`) before anyone re-runs the benchmark
scripts, since nothing currently protects them from being overwritten.

---

## Checklist

**READY:**
- C0 baseline integrity (SHA-256 verified unchanged across every checkpoint, including this audit)
- C1–C4 mechanism correctness (deterministic no-leak guarantee, budget enforcement, hit/miss detection — all verified, some by direct re-run)
- Every numeric table in `RESULTS.md` (independently recomputed from raw CSVs, exact match, no discrepancies found)
- Data cleanliness (no duplicate requests, no failed/orphaned requests contaminating either round, full block-key coverage for the paired test)
- Bookkeeping-overhead claims (sub-millisecond, low-noise, directly measured)
- Mock-vs-real distinction (clearly and consistently maintained throughout RESULTS.md)
- Server-setup / procedural reproducibility instructions (accurate and complete, verified against what was actually run)

**NOT READY:**
- The Round 2 "significant speedup" claim, as currently worded — needs the multiple-comparisons caveat stated explicitly (it does not survive Bonferroni correction) before appearing in the paper as a headline result
- Dependency manifest (none exists — add `requirements.txt` before claiming full reproducibility)
- Archival protection for Round 1/2 result CSVs (currently unprotected against a future accidental re-run, unlike C0)
- Two minor prose-precision issues in `RESULTS.md` (the "Total requests 600/1500" scope conflation, and the "6 checkpoints" undercount) — cosmetic, but should be tightened before external circulation
