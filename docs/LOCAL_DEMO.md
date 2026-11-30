# Local Demo: React + FastAPI + C4 Agent Runtime

This document explains how to run the web-application demo built on
top of the Cross-Layer Speculation research prototype. **This is an
application-integration layer only** - it does not change, and is not
part of, the research experiments (C0/C2/C3/C4 benchmarks, the budget
ablation, or `analysis/RESULTS.md`). See the research paper and
`analysis/RESULTS.md` for the actual experimental results.

## Architecture

```
React (Vite dev server, :5173)
      | HTTP/JSON
      v
FastAPI backend (backend/main.py, :8001)
      v
Agent Runtime (backend/services/agent_service.py)
      v
C4 Joint Budget Scheduler (sched/joint_budget_scheduler.py - REUSED, unmodified)
      v
Action / Token Speculation (spec/action_predictor.py, spec/token_predictor.py - REUSED, unmodified)
      v
Mock Tools (tools/server.py, :8000)
```

The frontend never talks to the scheduler or tools directly - every
request goes React -> FastAPI -> Agent Runtime -> C4 Scheduler -> Tools.

The Agent Runtime reuses the same scheduler, predictor, and tool-client
classes the C4 benchmark (`bench/run_workload_c4.py`) already uses. It
does not implement a second scheduler. It logs its own trace events to
`trace/results/application_events.jsonl` - a separate file from every
benchmark trace, so live demo traffic never contaminates a benchmark
dataset.

## 1. Python environment

From the project root, using the existing `.venv`:

```
.venv\Scripts\activate          # Windows
pip install httpx               # only needed once, for the backend test suite
```

(`fastapi` and `uvicorn` were already installed in this project's
`.venv`.)

## 2. Backend installation

No separate install step beyond the Python environment above - the
backend only imports packages already used elsewhere in this project
(`fastapi`, `uvicorn`, `pydantic`) plus the project's own existing
modules (`tools`, `runtime`, `spec`, `sched`, `bench`, `trace`).

## 3. Starting FastAPI

First, start the mock tool server (same as every other stage of this
project) - **note it uses port 8000**, so the backend below uses a
different port:

```
python tools/server.py --latency-profile fast --port 8000
```

Then, in a second terminal, start the backend API on port 8001:

```
uvicorn backend.main:app --reload --port 8001
```

Check it's up:

```
curl http://127.0.0.1:8001/api/health
curl http://127.0.0.1:8001/api/config
```

## 4. Frontend installation

```
cd frontend
npm install
copy .env.example .env        # sets VITE_API_BASE_URL=http://localhost:8001
```

## 5. Starting React

```
cd frontend
npm run dev
```

Open the URL Vite prints (default `http://localhost:5173`).

## 6. API endpoint

```
POST /api/agent/query
Content-Type: application/json

{ "query": "Is the laptop available?" }
```

Also available:
- `GET /api/health` - liveness check
- `GET /api/config` - safe, non-secret configuration (joint_budget, token_speculation, environment)

## 7. Example query

```
curl -X POST http://127.0.0.1:8001/api/agent/query \
  -H "Content-Type: application/json" \
  -d "{\"query\": \"Find the price, inventory, availability, and reviews for product P1A2B3C4.\"}"
```

This particular query is one of the project's 12 canonical multi-step
workloads (W09), so it exercises real, multi-step action + token
speculation end to end - the response will show a `"both"` scheduler
decision on at least one step and a genuine action-speculation hit.

A genuinely free-form query not in that set (e.g. `"What's the weather
in Berlin?"`) is also supported - it resolves to a single real tool
call via the same deterministic parser C0 uses
(`runtime/parser.py:parse_query`), and is always single-step (no
fabricated "next step" to speculate on).

## 8. Architecture notes

- The Agent Runtime (`backend/services/agent_service.py`) is a
  reimplementation of `bench/run_workload_c4.py`'s per-step loop,
  generalized to run over any ordered list of tool calls instead of
  only a fixed `bench/workloads.py` id, and pointed at its own trace
  file. It reuses the actual `JointBudgetScheduler`,
  `ActionPredictor`, `TokenPredictor`, and `MockToolClient` classes
  unmodified - it does not duplicate the scheduling policy.
- The demo runs the scheduler with `JOINT_BUDGET = 2` (see
  `backend/config.py`), matching the budget the ablation study
  (`analysis/results/c4_budget_ablation_report.md`) found to be the
  current defensible default - not proven fastest, but the most
  resource-efficient of the tested budgets. Override with the
  `JOINT_BUDGET` environment variable if you want to experiment with a
  different value locally; this does not change any benchmark script's
  behavior.

## 9. Important: token speculation is SIMULATED

Every `*_simulated` field in the API response (`token_drafted_simulated`,
`token_accepted_simulated`) comes from `spec/token_predictor.py`, a
deterministic, rule-based template drafter - **not a real language
model and not real speculative decoding**. Likewise, all tool
execution is against `tools/server.py`'s deterministic mock tools with
simulated latency, and all timing is CPU wall-clock, not GPU/model
inference latency. Nothing in this demo should be described as, or
compared against, real LLM-serving or real vLLM speculative decoding
performance. See `analysis/RESULTS.md` and the research paper for what
has (and has not) actually been measured.
