# Deployment Guide — Cross-Layer Speculation Web Demo

**Status: PREPARATION ONLY. Nothing has been deployed.** No cloud resources
have been created, no services provisioned, nothing purchased. This directory
contains configuration and documentation for a future deployment.

**What is being deployed:** the interactive web demo (React + FastAPI) that
exposes the C4 joint-budget agent runtime. **Not** the research experiments —
`bench/`, `analysis/`, and every recorded result stay local and unchanged, and
are explicitly excluded from container images (see `.dockerignore`).

**Research-honesty note that must survive deployment:** this demo runs
deterministic **mock tools** and **simulated** token speculation
(`spec/token_predictor.py`) — not a real language model and not real
speculative decoding. The UI and `GET /api/config` already label this
(`token_speculation: "simulated"`); do not remove those labels when deploying.

---

## 1. Production architecture

```
                    Browser
                       |
                       v
        +------------------------------+
        |  Frontend (static build)     |   nginx serving frontend/dist
        |  React + Vite -> dist/       |   port 80 (published)
        +------------------------------+
                       |  /api/*  (reverse proxy, same origin)
                       v
        +------------------------------+
        |  Backend (FastAPI)           |   uvicorn backend.main:app
        |  backend/main.py             |   port 8001 (internal)
        +------------------------------+
                       |
                       v
        +------------------------------+
        |  Agent Runtime               |   backend/services/agent_service.py
        |  -> C4 JointBudgetScheduler  |   (reuses sched/, spec/, runtime/)
        +------------------------------+
                       |
                       v
        +------------------------------+
        |  Mock tool server            |   tools/server.py
        |  tools/server.py             |   port 8000 (INTERNAL ONLY)
        +------------------------------+
```

Three processes, no database, no authentication, no message queue, no
Kubernetes. The application is stateless: it stores nothing between requests
(the only file it writes is an append-only local trace log,
`trace/results/application_events.jsonl`, which is ephemeral and non-essential).

### Why the mock tool server must stay internal

`tools/server.py` has no authentication and is a research fixture. Only the
backend needs to reach it. In the compose file it is deliberately declared with
`expose:` (internal network) and **not** `ports:` (host/internet).

---

## 2. Docker decision: **yes, Docker is used here** — with a documented reason

Docker files were created (`backend.Dockerfile`, `frontend.Dockerfile`,
`docker-compose.yml`, `nginx.conf`) because this application has two properties
that make manual deployment error-prone:

1. **The backend imports from the repository root.**
   `backend/services/agent_service.py` deliberately reuses the *real* C4
   scheduler and predictors (`sched/`, `spec/`, `runtime/`, `tools/`,
   `bench/workloads.py`) rather than duplicating them. A deployment that copies
   only `backend/` silently breaks. The Dockerfile encodes exactly which paths
   are required, so this cannot be got wrong.
   It also pins the two stdlib-shadowing package names (`sched`, `trace`) to
   resolve correctly by fixing the working directory.

2. **Three coordinated processes with URLs pointing at each other.**
   The backend must find the mock tool server; the frontend must find the
   backend (at *build* time, because Vite inlines the URL). Compose expresses
   this wiring declaratively instead of as a README instruction that drifts.

Docker is **not** used to add infrastructure — there is still no database, no
orchestrator, no service mesh. If you prefer no containers, section 4 documents
an equivalent container-free path.

---

## 3. Deploying with Docker

All commands run from the **repository root** (build contexts are the repo root):

```bash
docker compose -f deployment/docker-compose.yml up --build
```

Then open <http://localhost:8080>.

To point the frontend at a backend on a *different* origin instead of using the
built-in `/api` proxy, rebuild with the build arg:

```bash
docker build -f deployment/frontend.Dockerfile \
  --build-arg VITE_API_BASE_URL=<BACKEND_URL> -t clspec-frontend .
```

and set `CORS_ORIGINS=<FRONTEND_URL>` on the backend.

---

## 4. Deploying without Docker

Equally valid for a small demo; typical split is a static host for the frontend
and a small PaaS instance for the backend.

**Backend + mock tool server** (both need the repository present):

```bash
pip install -r deployment/requirements-backend.txt

# process 1 - mock tool server (bind 0.0.0.0 only if the backend is on another host)
python tools/server.py --latency-profile fast --port 8000

# process 2 - API
export APP_ENV=production
export MOCK_SERVER_URL=http://127.0.0.1:8000
export CORS_ORIGINS=<FRONTEND_URL>
uvicorn backend.main:app --host 0.0.0.0 --port $PORT
```

The `--host 0.0.0.0 --port $PORT` form works because `backend/main.py` exposes a
module-level `app` object and reads all of its configuration from environment
variables (`backend/config.py`). **Verified locally**: the app imports and its
routes/CORS resolve correctly under production-style environment variables (see
the validation notes in `DEPLOYMENT_CHECKLIST.md`). Note `--reload` is a
development-only flag and must not be used in production.

**Frontend** (static files, built once):

```bash
cd frontend
npm ci
VITE_API_BASE_URL=<BACKEND_URL> npm run build   # or leave empty for same-origin
# deploy the resulting frontend/dist/ directory to any static host
```

Remember: `VITE_API_BASE_URL` is applied at **build** time. Changing it later
requires a rebuild — setting it as a runtime variable on a static host does
nothing.

---

## 5. URL configuration summary

| Component | Local | Production |
|---|---|---|
| Frontend | `http://localhost:5173` (dev server) | `<FRONTEND_URL>` |
| Backend | `http://localhost:8001` | `<BACKEND_URL>` |
| Mock tools | `http://localhost:8000` | `<TOOLS_URL>` — internal only, not public |

No real domains are assumed or hardcoded anywhere. Every value above comes from
an environment variable — see `deployment/.env.example` for the full list.

---

## 6. Files in this directory

| File | Purpose |
|---|---|
| `README.md` | This document — architecture, Docker decision, deployment paths |
| `DEPLOYMENT_CHECKLIST.md` | Step-by-step pre-deployment checklist |
| `.env.example` | Every environment variable, with placeholders |
| `requirements-backend.txt` | Pinned backend/mock-server Python dependencies |
| `backend.Dockerfile` | FastAPI backend + mock tool server image |
| `frontend.Dockerfile` | Vite build -> nginx static serving |
| `nginx.conf` | SPA routing + `/api` reverse proxy |
| `docker-compose.yml` | Wires the three services together |

`.dockerignore` lives at the repository root (Docker requires it there) and
keeps research data out of images.
