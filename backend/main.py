"""
FastAPI application entrypoint for the Cross-Layer Speculation web demo.

    React (http://localhost:5173)
        -> HTTP/JSON
    FastAPI (this app)
        -> backend/services/agent_service.py  (Agent Runtime)
        -> sched/joint_budget_scheduler.py     (the real C4 scheduler)
        -> tools/server.py                     (mock tools, must be running separately)

This is an application-integration layer only. It does not modify
bench/, analysis/, spec/, sched/, runtime/, or tools/ - see
docs/LOCAL_DEMO.md for how to run everything together.

Run:
    uvicorn backend.main:app --reload --port 8001
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.api.routes import router
from backend.config import CORS_ORIGINS

app = FastAPI(
    title="Cross-Layer Speculation Agent Serving API",
    description="Research-prototype demo API exposing the existing C4 joint-budget scheduler.",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    # Explicit origin allow-list from CORS_ORIGINS (never "*"): defaults to the
    # Vite dev server, set to the deployed frontend's origin in production.
    allow_origins=CORS_ORIGINS,
    # This API has no authentication, no cookies, and no session state, so
    # credentialed cross-origin requests are never needed - keeping this False
    # avoids granting more than the app actually uses.
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)

app.include_router(router, prefix="/api")
