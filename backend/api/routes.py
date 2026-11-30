"""
API routes for the Cross-Layer Speculation web demo.

Thin HTTP layer only - all agent/scheduler logic lives in
backend/services/agent_service.py, which calls the REAL C4 scheduler
(sched/joint_budget_scheduler.py). No scheduling or speculation
decisions are made in this file.
"""

import logging
import urllib.error

from fastapi import APIRouter, HTTPException

from backend.config import ENVIRONMENT, JOINT_BUDGET
from backend.schemas.request import QueryRequest
from backend.schemas.response import AgentQueryResponse, ConfigResponse, HealthResponse
from backend.services.agent_service import run_agent_query

logger = logging.getLogger("agent_serving_api")

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
def get_health() -> HealthResponse:
    return HealthResponse(status="ok", service="agent-serving-api")


@router.get("/config", response_model=ConfigResponse)
def get_config() -> ConfigResponse:
    return ConfigResponse(
        joint_budget=JOINT_BUDGET,
        token_speculation="simulated",
        environment=ENVIRONMENT,
    )


@router.post("/agent/query", response_model=AgentQueryResponse)
def post_agent_query(payload: QueryRequest) -> AgentQueryResponse:
    try:
        result = run_agent_query(payload.query)
    except (RuntimeError, urllib.error.URLError) as exc:
        logger.error("Mock tool server unavailable: %s", exc)
        raise HTTPException(
            status_code=502,
            detail="The agent's tool server is unavailable. Is 'python tools/server.py' running?",
        )
    except Exception:
        logger.exception("Unexpected error while handling an agent query")
        raise HTTPException(status_code=500, detail="Internal error while processing the query.")

    return AgentQueryResponse(success=True, **result)
