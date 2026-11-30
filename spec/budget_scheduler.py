"""
C4: joint token/action budget scheduling policy.

A deterministic, swappable decision function: given how confident the
action prediction is (spec/action_predictor.py) and a fixed
concurrent "budget" (max number of speculative operations allowed to
run at once for one request), decide how to spend that budget across:

  - speculative ACTION execution: concurrently issue the REAL tool
    call for the PREDICTED action, racing it against real
    verification (runtime.parser.parse_query). This is the only
    speculative operation with a meaningful latency payoff in this
    system, since it overlaps the mock tool's ~1-800ms call - see
    spec/c4_scheduled_speculation.py, which is what actually executes
    according to this policy's decisions.
  - speculative TOKEN drafting: draft leading answer tokens ahead of
    time. Cheap on its own, but still modeled as consuming a budget
    slot, consistent with the "joint" framing (both layers compete for
    the same limited resource) and with the trace schema's
    `slots_used` field.

This module is a pure decision function - it never executes anything,
never imports tools/client.py, and never touches the trace log. That
separation is what makes the policy swappable: a different policy
(e.g. a learned one, or one that also weighs the token predictor's own
confidence) can replace BudgetScheduler without touching the agent
loop that calls it, as long as it exposes the same `schedule()` shape.
"""

from typing import NamedTuple


class SchedulingDecision(NamedTuple):
    speculative_action_call: bool  # issue the predicted action's tool call concurrently
    speculative_token_draft: bool  # draft answer tokens concurrently
    slots_used: int                 # how many of the budget's slots this decision actually consumes


class BudgetScheduler:
    """
    Deterministic joint token/action scheduling policy.

    Rule (simple and explainable, by design - this is a baseline
    policy, not the paper's final contribution):
      1. budget <= 0 -> no speculation at all (0 slots used). This is
         what "enforcing the budget" means in the simplest case.
      2. The speculative ACTION call is only worth a slot if the
         action predictor is reasonably confident
         (>= action_confidence_threshold) - a low-confidence guess
         risks wasting a real tool call (and a whole concurrent slot)
         on a prediction unlikely to be reused.
      3. Budget is spent on the action call FIRST (it has the larger
         potential payoff - it can overlap the tool call itself, the
         dominant cost in this system), then on token drafting with
         whatever budget is left over.
    """

    def __init__(self, action_confidence_threshold: float = 0.8):
        self.action_confidence_threshold = action_confidence_threshold

    def schedule(self, action_confidence: float, budget: int) -> SchedulingDecision:
        """Deterministic: the same (action_confidence, budget) always yields the same decision."""
        if budget <= 0:
            return SchedulingDecision(speculative_action_call=False, speculative_token_draft=False, slots_used=0)

        remaining = budget
        want_action_call = action_confidence >= self.action_confidence_threshold

        speculative_action_call = False
        if want_action_call and remaining > 0:
            speculative_action_call = True
            remaining -= 1

        speculative_token_draft = False
        if remaining > 0:
            speculative_token_draft = True
            remaining -= 1

        return SchedulingDecision(
            speculative_action_call=speculative_action_call,
            speculative_token_draft=speculative_token_draft,
            slots_used=budget - remaining,
        )
