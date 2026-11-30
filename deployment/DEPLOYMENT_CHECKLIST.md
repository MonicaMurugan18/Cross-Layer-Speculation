# Deployment Checklist

Work top to bottom. **Nothing in this checklist has been executed against a
real deployment** — items marked ✅ were verified locally during deployment
preparation; everything else is pending and must be done by whoever deploys.

---

## A. Pre-flight (verified locally during preparation)

- [x] ✅ Frontend production build succeeds (`npm run build`).
- [x] ✅ Backend imports cleanly and its routes/CORS resolve under
      production-style environment variables.
- [x] ✅ No secrets, API keys, passwords, or tokens anywhere in source
      (`backend/`, `frontend/src/`, `deployment/`) — this application has none.
- [x] ✅ `.gitignore` covers `.env`, `.env.*`, `node_modules/`, `__pycache__/`,
      `logs/`, with `!*.env.example` exceptions so templates stay tracked.
- [x] ✅ CORS is an explicit allow-list (never `*`) and is environment-driven.
- [x] ✅ Frontend production bundle carries no hardcoded `localhost` dependency.
- [x] ✅ Research results unchanged (SHA-256 verified before/after preparation).

## B. Configuration

- [ ] Copy `deployment/.env.example` → `deployment/.env` and fill in real values.
- [ ] Set `APP_ENV=production`.
- [ ] Set `CORS_ORIGINS` to the exact deployed frontend origin
      (scheme + host + port; no trailing slash; never `*`).
- [ ] Set `MOCK_SERVER_URL` to the backend's **internal** route to the tool
      server (e.g. `http://tools:8000` under compose).
- [ ] Decide the frontend API strategy and set `VITE_API_BASE_URL` accordingly:
      - same-origin behind a reverse proxy → leave **empty** (recommended)
      - separate backend host → set to `<BACKEND_URL>`
- [ ] Confirm `JOINT_BUDGET=2` (the demo's documented default) unless
      deliberately experimenting.

## C. Build

- [ ] Build the frontend **with** the intended `VITE_API_BASE_URL` — it is
      inlined at build time and cannot be changed afterwards without rebuilding.
- [ ] Build the backend image from the **repository root** context
      (`docker build -f deployment/backend.Dockerfile . `) — building from
      `deployment/` will fail, because the backend needs the project's root
      modules (`sched/`, `spec/`, `runtime/`, `tools/`, `bench/workloads.py`).
- [ ] Confirm `.dockerignore` kept `bench/results/`, `analysis/`, and
      `trace/results/` out of the image.

## D. Runtime

- [ ] Start the mock tool server with `--host 0.0.0.0` **only** if the backend
      runs in a different container/host; keep it on the internal network.
- [ ] Start the backend with `--host 0.0.0.0 --port $PORT` and **without**
      `--reload` (development-only flag).
- [ ] Confirm the mock tool server is **not** publicly reachable.
- [ ] Confirm the backend is either internal-only (behind the frontend proxy)
      or intentionally public, matching your `CORS_ORIGINS`.

## E. Post-deployment verification

- [ ] `GET <BACKEND_URL>/api/health` → `{"status":"ok","service":"agent-serving-api"}`
- [ ] `GET <BACKEND_URL>/api/config` → `environment` reads `production`, and
      `token_speculation` still reads `"simulated"` (this label must never be
      removed or altered — see below).
- [ ] `POST /api/agent/query` with `{"query":"Is the laptop available?"}`
      returns a populated `scheduler` / `execution` / `speculation` block.
- [ ] Load the frontend in a browser; submit a query; confirm results render
      and no CORS error appears in the browser console.
- [ ] Confirm the UI still displays the **SIMULATED** label on token
      speculation metrics.
- [ ] Trigger an error path (stop the tool server, submit a query) and confirm
      the UI shows a friendly message and **no Python traceback**.

## F. Research-integrity guardrails (must remain true after deployment)

- [ ] No deployment step wrote to `bench/results/*.csv`, `analysis/RESULTS.md`,
      `analysis/AUDIT.md`, `analysis/results/`, or `analysis/figures/`.
- [ ] No benchmark was executed as part of deploying.
- [ ] The deployed demo is never described as real LLM / GPU / vLLM
      speculative-decoding performance. Token metrics remain labelled
      `*_simulated` in the API and UI.

## G. Operational notes

- **No database, no auth, no sessions.** The app is stateless; a restart loses
  nothing but the local trace log.
- **FastAPI's `/docs` and `/redoc` are enabled by default.** Harmless for a
  public research demo (the API has no secrets and no write surface), but
  disable them via `FastAPI(docs_url=None, redoc_url=None)` if you prefer not
  to expose the schema.
- **Cost control:** if deploying to a paid platform, use its smallest instance
  tier and set a spending limit before the first deploy. This demo is CPU-only
  and needs no GPU.
