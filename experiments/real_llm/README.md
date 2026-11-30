# Real LLM Speculative Decoding: Implementation Guide

**Status: PLANNING / SCAFFOLD ONLY.** No real LLM has been loaded or
run on any machine as part of this project. This document is a guide
for the future NVIDIA CUDA machine this experiment actually needs -
see `ENVIRONMENT.md` for the hardware check that established this
machine cannot run it.

---

## A. Purpose

The current research prototype (C0-C4, `analysis/RESULTS.md`, the
React/FastAPI demo) uses `spec/token_predictor.py`: a deterministic,
rule-based template drafter that SIMULATES token-level speculative
decoding without running any language model. It was always documented
as a simulation, never as real speculative decoding.

This experiment's purpose is to build a **separate, parallel**
implementation that replaces only the token-speculation layer with
genuine LLM speculative decoding - a real draft model and a real
target model, verified with a real serving engine (vLLM), with real
acceptance-rate and latency measurements. It does not modify or
replace the existing simulated prototype. Both will continue to exist
side by side, clearly labeled.

## B. Current status

- **GPU experiment is blocked on this machine.** Hardware check
  (`ENVIRONMENT.md`) found only an integrated Intel Iris Xe GPU - no
  NVIDIA GPU, no CUDA, no `nvidia-smi`, no `nvcc`.
- **No real LLM generation has been executed** - not on CPU, not on
  GPU, not anywhere - as part of this project.
- **No acceptance-rate or GPU latency result exists yet.** Every
  number in `analysis/RESULTS.md` and the ablation report is from the
  simulated/mock-tool prototype, not from this experiment.
- Nothing beyond planning/scaffold files exists under
  `experiments/real_llm/` at this time.

## C. Proposed model pair (PROVISIONAL)

| Role | Model | Params |
|---|---|---|
| Draft | Qwen2.5-0.5B-Instruct | 0.5B |
| Target | Qwen2.5-7B-Instruct | 7B |

**This pair is PROVISIONAL and unverified.** It has not been checked
against any real GPU's VRAM, and it has not been checked against the
speculative-decoding requirements of any specific installed vLLM
version. Before this pair is used for real:

1. Confirm the target GPU's actual VRAM via `nvidia-smi` on that
   machine.
2. Confirm both models (+ KV cache at the chosen dtype and context
   length) actually fit.
3. Confirm the installed vLLM version's speculative-decoding feature
   supports this draft/target combination (tokenizer compatibility,
   supported speculation method, etc. - see Stage 5 below).

If any of these checks fail, a different pair must be selected and
re-documented here - this table must be updated to match reality, not
kept as an aspirational placeholder.

## D. Future experiment stages

These are the stages that must happen, in order, once an NVIDIA CUDA
machine is available. None of them have started.

1. **GPU environment validation** - re-run `ENVIRONMENT.md`'s hardware
   check for real on the target machine (`nvidia-smi`, driver version,
   CUDA version, VRAM) and record actual output, not expectations.
2. **Create isolated `.venv_llm`** - a virtual environment separate
   from this project's existing `.venv`, so the GPU experiment cannot
   break the working mock-tool prototype or its FastAPI backend.
3. **Install CUDA-compatible PyTorch** - version selected to match the
   target machine's actual CUDA driver (checked in Stage 1), not
   guessed in advance.
4. **Install vLLM** - a version compatible with the installed PyTorch/
   CUDA combination.
5. **Verify the installed vLLM's speculative-decoding API from its
   actual documentation/`--help` output.** Speculative-decoding
   configuration syntax has changed across vLLM releases (e.g. how a
   draft model and `num_speculative_tokens` are specified, which
   speculation methods are supported). Do **not** assume an API
   parameter from memory or from an older vLLM version's docs - read
   the installed version's own source/docs/`--help` first, and record
   findings in `ENVIRONMENT.md`.
6. **Download/load draft and target models** - only after Stages 1-5
   confirm the environment can actually support them.
7. **Run a standalone speculative-decoding benchmark** - independent
   of the agent/frontend, using a fixed, version-controlled prompt set
   (simple / medium / reasoning-tool-oriented), comparing normal
   decoding vs. real speculative decoding.
8. **Measure** (real numbers only, never fabricated):
   - request latency, generation latency, TTFT
   - tokens/sec
   - drafted tokens, accepted tokens, acceptance rate
   - speedup vs. normal decoding
   - GPU memory usage, peak VRAM
   - batch size, if applicable
9. **Compare normal decoding against speculative decoding** on the
   standalone benchmark, with proper repetitions and statistics, before
   touching the agent at all.
10. **Integrate the real token layer with the existing action
    speculation and joint scheduler** - reusing
    `sched/joint_budget_scheduler.py` unmodified (no second scheduler),
    following the same "reuse the scheduler, reimplement the runner"
    pattern already established by `bench/run_workload_c4.py` and
    `backend/services/agent_service.py`.

## E. Experimental configurations (conceptual - not yet implemented)

Named in parallel to the existing C0-C4 series, but explicitly a
**separate** experiment track:

| Config | Token layer | Action layer | Coordination |
|---|---|---|---|
| REAL-C0 | Normal LLM generation (no speculation) | Sequential tools (none) | none |
| REAL-C1 | Real token speculative decoding | Sequential tools (none) | none |
| REAL-C2 | Normal token generation | Action speculation | none |
| REAL-C3 | Real token speculation | Action speculation | independent (uncoordinated) |
| REAL-C4 | Real token speculation | Action speculation | `JointBudgetScheduler` (reused, unmodified) |

**REAL-C4 is the eventual research configuration** - the real-LLM
counterpart to the existing C4, and the one that actually answers
whether joint coordination helps once token speculation is genuine
rather than simulated. REAL-C0 through REAL-C3 exist to isolate each
mechanism's real contribution first, the same reasoning that motivated
building C0-C3 before C4 in the original (simulated) prototype.

## F. Important distinction

| | Current prototype (C0-C4) | Future experiment (REAL-C0-C4) |
|---|---|---|
| Token speculation | **Simulated** - `spec/token_predictor.py`, a deterministic rule-based template drafter | **Real** - an actual draft model + target model + vLLM verification |
| Action speculation | Real - `spec/action_predictor.py` + real concurrent tool calls (unchanged in both tracks) | Same real mechanism, reused unmodified |
| Scheduler | Real - `sched/joint_budget_scheduler.py` (unchanged in both tracks) | Same real scheduler, reused unmodified |
| Tools | Mock (`tools/server.py`), deterministic, simulated latency | Mock tools initially (Step 8 of the integration plan), for controlled comparison; real/controlled tools may follow later |
| Timing | CPU wall-clock | GPU-inclusive wall-clock, plus GPU memory/utilization where reliably measurable |

**These two tracks' results must never be combined or compared as if
equivalent.** `tokens_drafted_simulated` / `tokens_accepted_simulated`
(existing prototype) and `tokens_drafted_real` / `tokens_accepted_real`
(future experiment) are different measurements of different
mechanisms - a real acceptance rate is not a replacement value for a
simulated one, and vice versa. Any report that touches both must state
explicitly which numbers come from which track.

## G. Reproducibility requirements

Once the future experiment actually runs, every result must record:

- GPU model, VRAM, NVIDIA driver version, CUDA version
- Python version, PyTorch version, vLLM version
- Model names, and model revisions/commit hashes if available
- Generation parameters (temperature, top_p, max_new_tokens, etc.)
- Workload IDs (reusing `bench/workloads.py`'s ids/categories where
  the conceptual workload matches, so results stay traceable to a
  known query - not necessarily statistically comparable to the mock
  prototype's numbers, since tool/model conditions differ)
- Random seeds, where generation is configured to be deterministic
- Batch size
- Number of repetitions per condition

## H. Safety / integrity rules

- **No result may be labeled "real" unless it was produced by
  actually running the real GPU experiment.** A simulated or
  CPU-only number is never relabeled as real.
- **Failed runs must not be silently removed** - log them (status,
  error) rather than dropping them from the record.
- **Raw results must be preserved** - no in-place editing of a result
  file after the fact; corrections go in a new file or a clearly
  marked addendum.
- **Existing benchmark results remain immutable** -
  `bench/results/c0_multistep.csv`, `c2_multistep.csv`,
  `c3_multistep.csv`, `c4_multistep.csv`, `c4_budget{1,2,3}_multistep.csv`,
  and `analysis/RESULTS.md` are never modified by this experiment
  track, at any stage.
- **New experiments use separate output files** - everything from this
  track is written under `experiments/real_llm/results/`, never into
  `bench/results/` or `analysis/results/`.
