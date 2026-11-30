from typing import List, Optional

from pydantic import BaseModel


class HealthResponse(BaseModel):
    status: str
    service: str


class ConfigResponse(BaseModel):
    joint_budget: int
    token_speculation: str
    environment: str


class SchedulerInfo(BaseModel):
    decision: str
    token_budget: int
    action_budget: int
    joint_budget: int


class ExecutionInfo(BaseModel):
    latency_ms: float
    tool_wait_ms: float


class SpeculationInfo(BaseModel):
    action_attempts: int
    action_hits: int
    action_misses: int
    token_drafted_simulated: int
    token_accepted_simulated: int


class ToolInfo(BaseModel):
    step: int
    name: str
    status: str  # "hit" | "miss" | "executed"


class AgentQueryResponse(BaseModel):
    success: bool
    query: str
    workload_id: Optional[str] = None
    complexity: Optional[str] = None
    answer: Optional[str] = None
    scheduler: SchedulerInfo
    execution: ExecutionInfo
    speculation: SpeculationInfo
    tools: List[ToolInfo]


class ErrorResponse(BaseModel):
    success: bool = False
    detail: str
