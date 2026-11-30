"""
C4: joint token/action budget scheduler.

A deterministic, swappable decision function - the FIRST joint
coordination point in this project. Every prior stage kept token and
action speculation separate:
    C1 - token speculation only, measured only
    C2 - action speculation only, real concurrency
    C3 - BOTH, but running fully independently: each mechanism decides
         for itself whether to speculate, with its own fixed budget,
         and never checks what the other mechanism is doing.

C4 changes exactly this: the two mechanisms no longer independently
consume resources. A single shared budget (JOINT_BUDGET, default 2)
is allocated, once per step, by this scheduler - and the constraint

    token_budget_allocated + action_budget_allocated <= joint_budget

always holds. This is a simple, deterministic, explainable baseline
policy (no ML model, no learned weights, no adaptive tuning) - the
whole point of C4 is to establish that coordination itself has an
effect, not to find an optimal policy yet.

Policy (see JointBudgetScheduler.decide):
  1. If the joint budget is exhausted (<=0), decide "none".
  2. If BOTH action and token predictions look promising (each above
     its own confidence threshold), split the budget between them
     roughly evenly ("both") - explicitly NOT unlimited: the two
     halves still sum to at most joint_budget.
  3. Else if only the action prediction is promising, give it the
     WHOLE joint budget ("action_only") - action speculation is
     prioritized when it alone looks worthwhile, since it is the
     mechanism with the larger latency payoff (it overlaps the real
     tool call itself - see spec/action_predictor.py and
     bench/run_workload_c2.py).
  4. Else if only the token prediction is promising, give IT the whole
     joint budget ("token_only").
  5. Otherwise ("neither looks promising"), decide "none": 0 budget to
     either side.

This module is a pure decision function: given two confidence scores,
it returns a decision. It never executes anything, never imports
tools/client.py, spec/action_predictor.py, or spec/token_predictor.py,
and never touches the trace log - see bench/run_workload_c4.py for the
runner that actually acts on its decisions.
"""

import math
from typing import NamedTuple, Optional

DEFAULT_JOINT_BUDGET = 2
DEFAULT_ACTION_CONFIDENCE_THRESHOLD = 0.8  # same value used by C2/C3, for consistency
DEFAULT_TOKEN_CONFIDENCE_THRESHOLD = 0.5   # "at least half of this tool's answer template is pre-fillable"

VALID_SCHEDULER_DECISIONS = {"token_only", "action_only", "both", "none"}


class SchedulerDecision(NamedTuple):
    scheduler_decision: str      # one of VALID_SCHEDULER_DECISIONS
    token_budget_allocated: int
    action_budget_allocated: int
    joint_budget: int


class JointBudgetScheduler:
    """
    Deterministic joint token/action scheduling policy.

    decide(action_confidence, token_confidence) always satisfies:
        token_budget_allocated + action_budget_allocated <= joint_budget
    and returns the SAME decision for the same two confidence inputs
    every time (no hidden state, no randomness, no learning).
    """

    def __init__(
        self,
        joint_budget: int = DEFAULT_JOINT_BUDGET,
        action_confidence_threshold: float = DEFAULT_ACTION_CONFIDENCE_THRESHOLD,
        token_confidence_threshold: float = DEFAULT_TOKEN_CONFIDENCE_THRESHOLD,
    ):
        self.joint_budget = joint_budget
        self.action_confidence_threshold = action_confidence_threshold
        self.token_confidence_threshold = token_confidence_threshold

    def decide(self, action_confidence: Optional[float], token_confidence: Optional[float]) -> SchedulerDecision:
        """
        `action_confidence` should be None when there is no next step to
        speculate on (e.g. the last step of a workload); `token_confidence`
        is spec/token_predictor.py's own confidence for the current step's
        answer template. Either may be None/0 - both are treated as "not
        promising" in that case.
        """
        if self.joint_budget <= 0:
            return SchedulerDecision("none", 0, 0, self.joint_budget)

        action_promising = action_confidence is not None and action_confidence >= self.action_confidence_threshold
        token_promising = token_confidence is not None and token_confidence >= self.token_confidence_threshold

        if action_promising and token_promising:
            # Split the shared budget rather than let either side act as
            # if it had the whole thing - action is prioritized (gets the
            # larger/equal half) per this policy's stated priority order.
            action_alloc = math.ceil(self.joint_budget / 2)
            token_alloc = self.joint_budget - action_alloc
            decision = "both"
        elif action_promising:
            action_alloc = self.joint_budget
            token_alloc = 0
            decision = "action_only"
        elif token_promising:
            action_alloc = 0
            token_alloc = self.joint_budget
            decision = "token_only"
        else:
            action_alloc = 0
            token_alloc = 0
            decision = "none"

        assert token_alloc + action_alloc <= self.joint_budget  # the central C4 constraint, enforced by construction
        return SchedulerDecision(decision, token_alloc, action_alloc, self.joint_budget)
