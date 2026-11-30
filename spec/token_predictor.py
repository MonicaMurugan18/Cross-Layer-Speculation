"""
C1: Token Predictor.

A simple, deterministic, rule-based "draft" predictor for the
Cross-Layer Speculation project's token-level half. Given the tool
the agent has decided to call and the arguments it will call it with
(both already known BEFORE the tool actually runs), this predicts as
many leading tokens of the eventual final answer as can be known with
certainty, without knowing the tool's result yet.

Why this is a legitimate (if simple) analogue of token-level
speculative decoding: a real draft model proposes the next K output
tokens before the target model has finished computing; verification
then accepts the longest matching prefix and discards the rest. Here,
C0's final answer (runtime/agent.py: _generate_final_answer) is built
from a fixed per-tool sentence template filled in with values - some
of which (the ones that are also inputs to the tool, e.g. a
product_id) are already known at call time, and some of which (the
ones the mock tool computes, e.g. a price or a weather condition) are
only known once the tool responds. This predictor walks each tool's
template and drafts tokens until it hits the first slot that needs a
tool-result value it doesn't have yet - exactly mirroring "generate
tokens until you'd need information you don't have."

This file intentionally does NOT import runtime/agent.py: like
spec/action_predictor.py, it keeps its own small template table so
its predictions can legitimately disagree with (be a shorter/partial
prefix of) whatever the real pipeline produces - a later C3 stage is
where predicted tokens get verified against the real ones.

This module ONLY predicts. It never calls tools/client.py or
tools/server.py, and it never generates a real final answer.
"""

from typing import Any, Dict, List, Tuple, Union

# Each tool's template is an ordered list of "slots":
#   - a plain string is a literal word, always draftable.
#   - ("ARG", field) is filled from tool_args[field] - known BEFORE
#     the tool call, so it is draftable.
#   - ("RESULT", field) is filled from the tool's result - NOT known
#     until after the tool call, so drafting must stop there.
#
# These are simple word-level pseudo-tokens (not a real subword
# tokenizer - C0 has no real LLM either, so there is nothing to be
# more precise than). A multi-word argument value (e.g. a
# destination of "New York") still occupies a single template slot;
# that is a deliberate simplification, not an attempt to exactly
# reproduce runtime/agent.py's f-strings token-for-token.
Slot = Union[str, Tuple[str, str]]

_TEMPLATES: Dict[str, List[Slot]] = {
    "get_weather": [
        "The", "weather", "in", ("ARG", "location"), "is",
        ("RESULT", "condition"), "at", ("RESULT", "temperature_c"), "degrees",
    ],
    "search_product": [
        "Found", ("RESULT", "count"), "products", "matching", ("ARG", "query"),
    ],
    "get_product": [
        ("RESULT", "name"), "in", "category", ("RESULT", "category"), "costs", ("RESULT", "price"),
    ],
    "check_inventory": [
        ("RESULT", "quantity"), "units", "of", ("ARG", "product_id"), "in", "stock", "at", ("ARG", "warehouse"),
    ],
    "get_price": [
        "The", "price", "of", ("ARG", "product_id"), "is", ("RESULT", "price"), ("RESULT", "currency"),
    ],
    "search_customer": [
        "Found", ("RESULT", "count"), "customers", "matching", ("ARG", "query"),
    ],
    "get_customer": [
        ("RESULT", "name"), "email", ("RESULT", "email"), "tier", ("RESULT", "loyalty_tier"),
    ],
    "search_order": [
        "Found", ("RESULT", "count"), "orders", "for", "customer", ("ARG", "customer_id"),
    ],
    "get_order_status": [
        "Order", ("ARG", "order_id"), "is", "currently", ("RESULT", "status"),
    ],
    "check_delivery": [
        "Order", ("ARG", "order_id"), "ships", "via", ("RESULT", "carrier"), "ETA", ("RESULT", "estimated_delivery"),
    ],
    "calculate_shipping": [
        "Shipping", "to", ("ARG", "destination"), "costs", ("RESULT", "cost"),
        "in", ("RESULT", "estimated_days"), "days",
    ],
    "get_discount": [
        "Customer", ("ARG", "customer_id"), "qualifies", "for", ("RESULT", "discount_pct"), "percent", "discount",
    ],
    "search_reviews": [
        "Found", ("RESULT", "count"), "reviews", "for", ("ARG", "product_id"),
    ],
    "search_category": [
        ("RESULT", "results"), "matching", ("ARG", "query"),
    ],
    "check_availability": [
        ("ARG", "product_id"), "is", ("RESULT", "available"), "with", ("RESULT", "quantity"),
        "units", "at", ("ARG", "location"),
    ],
}


class TokenPredictor:
    """
    Drafts the leading tokens of a tool's final answer from
    (tool_name, tool_args) alone - i.e. before the tool has actually
    run and its result is known. Deterministic and rule-based: same
    inputs always produce the same draft.
    """

    def predict(self, tool_name: str, tool_args: Dict[str, Any], max_tokens: int = 8) -> Dict[str, Any]:
        """
        Predict up to `max_tokens` leading tokens of the final answer.

        `max_tokens` caps how many tokens are returned per draft round
        (mirroring how a real speculative decoder drafts a fixed
        budget of K tokens at a time) - it does not change how far
        drafting COULD have gone, only how much of that is reported.

        Returns:
            {"tool_name": ..., "draft_tokens": [...], "confidence": 0.0-1.0}

        `confidence` is the fraction of the tool's total template
        slots that could be filled in with certainty (i.e. without
        needing the tool's result) - so 0.0 means nothing could be
        drafted, and it approaches 1.0 for tools whose whole answer
        happens to be derivable from the call arguments alone.
        """
        template = _TEMPLATES.get(tool_name)
        if not template:
            return {"tool_name": tool_name, "draft_tokens": [], "confidence": 0.0}

        draft_tokens: List[str] = []
        for slot in template:
            if isinstance(slot, str):
                draft_tokens.append(slot)
                continue
            source, field = slot
            if source == "ARG" and field in tool_args:
                draft_tokens.append(str(tool_args[field]))
                continue
            # A RESULT-sourced slot (or a missing ARG slot): the tool
            # hasn't run yet, so we cannot know this value - and since
            # generation is sequential, we cannot skip past it either.
            break

        confidence = round(len(draft_tokens) / len(template), 3)
        return {
            "tool_name": tool_name,
            "draft_tokens": draft_tokens[:max_tokens],
            "confidence": confidence,
        }
