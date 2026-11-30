"""
C2, part 1: Action Predictor.

A simple, deterministic, rule-based "draft" predictor for the
Cross-Layer Speculation project. Given a raw user query, it predicts
which tool the agent will likely call and with what arguments -
BEFORE the query is actually parsed/decoded (runtime/parser.py) and
BEFORE any real tool call happens.

This file intentionally does NOT import runtime/parser.py. The whole
point of a predictor in a speculative pipeline is that it runs ahead
of, and independently from, the real decision, so a later C2 stage
can compare "predicted action" vs. "actual action" to measure
hit/miss rates. Sharing code with the real parser would make every
prediction correct by construction and defeat that purpose - so the
rules below are a separate (structurally similar, but standalone)
keyword table.

This module ONLY predicts. It never calls tools/client.py or
tools/server.py, and it never executes the tool it predicts.
"""

import re
from typing import Any, Dict, List, Optional

# Mock catalog IDs look like PREFIX + 6+ uppercase hex chars, e.g.
# "P1A2B3C4" (see tools/server.py). Requiring uppercase hex (not just
# any letters) avoids misfiring on ordinary capitalized words.
_ID_RE = re.compile(r"\b([PCO][0-9A-F]{6,})\b")

# Fixed confidence levels. The predictor is entirely rule-based (no
# learned model), so "confidence" here just encodes how much evidence
# a rule had: HIGH when both the tool AND its argument were explicit
# and unambiguous (e.g. an exact ID was present), MEDIUM when the tool
# is clear but the argument had to be guessed from free text, LOW when
# even the tool match itself was weak.
HIGH_CONFIDENCE = 0.95
MEDIUM_CONFIDENCE = 0.75
LOW_CONFIDENCE = 0.5


def _find_explicit_id(query: str) -> Optional[str]:
    match = _ID_RE.search(query)
    return match.group(1) if match else None


def _after_keyword(query: str, keywords: List[str]) -> Optional[str]:
    """Return the phrase following the first matching keyword, e.g. 'in Paris' -> 'Paris'."""
    for kw in keywords:
        match = re.search(rf"\b{kw}\b\s+(.+)", query, re.IGNORECASE)
        if match:
            return match.group(1).strip(" ?.!")
    return None


def _slugify(text: str) -> str:
    """Turn free text into a stable pseudo-ID/query token, e.g. 'the laptop' -> 'laptop'."""
    text = re.sub(r"^(the|a|an|my)\s+", "", text.strip(), flags=re.IGNORECASE)
    return re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_").lower() or "unknown"


def _no_prediction() -> Dict[str, Any]:
    """The required shape for 'cannot confidently map this query to a tool'."""
    return {"tool_name": None, "confidence": 0.0, "args": {}}


class ActionPredictor:
    """
    Predicts a (tool_name, args, confidence) result for a raw query
    WITHOUT executing anything. Rules are tried in order; the first
    one that matches wins. If no rule matches, predict() returns
    {"tool_name": None, "confidence": 0.0, "args": {}} rather than
    guessing.
    """

    def __init__(self) -> None:
        # Order matters: more specific keywords are checked before
        # more general ones (e.g. "delivery" before generic "order").
        self._rules = [
            self._rule_weather,
            self._rule_availability,
            self._rule_inventory,
            self._rule_price,
            self._rule_delivery,
            self._rule_order_status,
            self._rule_shipping,
            self._rule_discount,
            self._rule_reviews,
            self._rule_customer_search,
            self._rule_category,
            self._rule_product_search,
        ]

    def predict(self, query: str) -> Dict[str, Any]:
        """Predict the tool + args the agent will likely call for `query`."""
        for rule in self._rules:
            result = rule(query)
            if result is not None:
                return result
        return _no_prediction()

    # -- rules, one per tool family --------------------------------------

    def _rule_weather(self, q: str) -> Optional[Dict[str, Any]]:
        if not re.search(r"\bweather\b", q, re.IGNORECASE):
            return None
        location = _after_keyword(q, ["in", "for", "at"])
        if location:
            return {"tool_name": "get_weather", "confidence": HIGH_CONFIDENCE, "args": {"location": location.title()}}
        return {"tool_name": "get_weather", "confidence": LOW_CONFIDENCE, "args": {"location": "unknown"}}

    def _rule_availability(self, q: str) -> Optional[Dict[str, Any]]:
        if not re.search(r"\bavailab", q, re.IGNORECASE):
            return None
        explicit_id = _find_explicit_id(q)
        if explicit_id:
            return {"tool_name": "check_availability", "confidence": HIGH_CONFIDENCE, "args": {"product_id": explicit_id}}
        match = re.search(r"\bthe\s+(.+?)\s+availab", q, re.IGNORECASE)
        product_id = _slugify(match.group(1)) if match else "unknown_product"
        return {"tool_name": "check_availability", "confidence": MEDIUM_CONFIDENCE, "args": {"product_id": product_id}}

    def _rule_inventory(self, q: str) -> Optional[Dict[str, Any]]:
        if not re.search(r"\b(inventory|stock)\b", q, re.IGNORECASE):
            return None
        explicit_id = _find_explicit_id(q)
        if explicit_id:
            return {"tool_name": "check_inventory", "confidence": HIGH_CONFIDENCE, "args": {"product_id": explicit_id}}
        # e.g. "How many laptops are in stock?" -> grab the noun before "are"/"is".
        match = re.search(r"\bhow many\s+(.+?)\s+(?:are|is)\b", q, re.IGNORECASE)
        if match:
            product_id = _slugify(match.group(1))
        else:
            after = _after_keyword(q, ["for", "of"])
            product_id = _slugify(after) if after else "unknown_product"
        return {"tool_name": "check_inventory", "confidence": MEDIUM_CONFIDENCE, "args": {"product_id": product_id}}

    def _rule_price(self, q: str) -> Optional[Dict[str, Any]]:
        if not re.search(r"\bprice\b", q, re.IGNORECASE):
            return None
        explicit_id = _find_explicit_id(q)
        if explicit_id:
            return {"tool_name": "get_price", "confidence": HIGH_CONFIDENCE, "args": {"product_id": explicit_id}}
        after = _after_keyword(q, ["of", "for"])
        product_id = _slugify(after) if after else "unknown_product"
        return {"tool_name": "get_price", "confidence": MEDIUM_CONFIDENCE, "args": {"product_id": product_id}}

    def _rule_delivery(self, q: str) -> Optional[Dict[str, Any]]:
        # Checked before _rule_order_status so "delivery" wins over the
        # more generic "order"/"track" keywords when both could apply.
        if not re.search(r"\bdeliver\w*\b", q, re.IGNORECASE):
            return None
        explicit_id = _find_explicit_id(q)
        order_id = explicit_id or _slugify(_after_keyword(q, ["order"]) or "order")
        confidence = HIGH_CONFIDENCE if explicit_id else MEDIUM_CONFIDENCE
        return {"tool_name": "check_delivery", "confidence": confidence, "args": {"order_id": order_id}}

    def _rule_order_status(self, q: str) -> Optional[Dict[str, Any]]:
        if not re.search(r"\b(track\w*|order)\b", q, re.IGNORECASE):
            return None
        explicit_id = _find_explicit_id(q)
        order_id = explicit_id or _slugify(_after_keyword(q, ["order"]) or "order")
        confidence = HIGH_CONFIDENCE if explicit_id else MEDIUM_CONFIDENCE
        return {"tool_name": "get_order_status", "confidence": confidence, "args": {"order_id": order_id}}

    def _rule_shipping(self, q: str) -> Optional[Dict[str, Any]]:
        if not re.search(r"\bshipping\b", q, re.IGNORECASE):
            return None
        destination = _after_keyword(q, ["to"])
        if destination:
            return {"tool_name": "calculate_shipping", "confidence": HIGH_CONFIDENCE, "args": {"destination": destination.title()}}
        return {"tool_name": "calculate_shipping", "confidence": LOW_CONFIDENCE, "args": {"destination": "unknown"}}

    def _rule_discount(self, q: str) -> Optional[Dict[str, Any]]:
        if not re.search(r"\bdiscount\b", q, re.IGNORECASE):
            return None
        explicit_id = _find_explicit_id(q)
        customer_id = explicit_id or _slugify(_after_keyword(q, ["customer"]) or "customer")
        confidence = HIGH_CONFIDENCE if explicit_id else MEDIUM_CONFIDENCE
        return {"tool_name": "get_discount", "confidence": confidence, "args": {"customer_id": customer_id}}

    def _rule_reviews(self, q: str) -> Optional[Dict[str, Any]]:
        if not re.search(r"\breview", q, re.IGNORECASE):
            return None
        explicit_id = _find_explicit_id(q)
        product_id = explicit_id or _slugify(_after_keyword(q, ["for", "of"]) or "product")
        confidence = HIGH_CONFIDENCE if explicit_id else MEDIUM_CONFIDENCE
        return {"tool_name": "search_reviews", "confidence": confidence, "args": {"product_id": product_id}}

    def _rule_customer_search(self, q: str) -> Optional[Dict[str, Any]]:
        if not re.search(r"\bcustomer\b", q, re.IGNORECASE):
            return None
        name = _after_keyword(q, ["named", "called", "for"])
        confidence = HIGH_CONFIDENCE if name else LOW_CONFIDENCE
        return {"tool_name": "search_customer", "confidence": confidence, "args": {"query": name or "unknown"}}

    def _rule_category(self, q: str) -> Optional[Dict[str, Any]]:
        if not re.search(r"\bcategor", q, re.IGNORECASE):
            return None
        query = _after_keyword(q, ["for", "of"]) or q
        return {"tool_name": "search_category", "confidence": MEDIUM_CONFIDENCE, "args": {"query": query}}

    def _rule_product_search(self, q: str) -> Optional[Dict[str, Any]]:
        if not re.search(r"\b(search|find)\b", q, re.IGNORECASE):
            return None
        query = _after_keyword(q, ["for", "search"]) or q
        return {"tool_name": "search_product", "confidence": MEDIUM_CONFIDENCE, "args": {"query": query}}
