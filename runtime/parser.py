"""
Deterministic, rule-based query parser for the C0 baseline agent.

C0 is the "no speculation, no scheduler" baseline for the Cross-Layer
Speculation project: every user query maps to exactly ONE deterministic
tool call, chosen by simple keyword rules. There is no LLM and no
learned model here - just regexes - so the baseline is fully
reproducible and easy to read line-by-line.

To add support for a new phrasing/tool, add one more `_rule_*` function
and register it in `_RULES`. Rules are tried in order; the first one
whose keyword(s) match the query wins.
"""

import re
from typing import Any, Dict, List, NamedTuple, Optional


class ParsedAction(NamedTuple):
    """The single action the agent decided to take for a query."""
    tool_name: str
    tool_args: Dict[str, Any]


# ---------------------------------------------------------------------------
# Small text-extraction helpers shared by the rules below.
# ---------------------------------------------------------------------------

# Mock catalog IDs are printed by tools/server.py as PREFIX + 6+ uppercase
# hex characters (e.g. "P1A2B3C4"). Requiring uppercase hex (not just any
# letters) keeps this from misfiring on ordinary capitalized words like
# "Check" or "Paris".
_ID_RE = re.compile(r"\b([PCO][0-9A-F]{6,})\b")


def _find_explicit_id(query: str) -> Optional[str]:
    """Look for an explicit mock-catalog ID such as 'P1A2B3C4', 'C55AA33B', 'O9F8E7D6'."""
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
    text = re.sub(r"^(the|a|an)\s+", "", text.strip(), flags=re.IGNORECASE)
    return re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_").lower() or "unknown"


# ---------------------------------------------------------------------------
# Rules: each takes the raw query and returns a ParsedAction, or None if
# its keyword(s) are not present. Order matters - see `_RULES` below.
# ---------------------------------------------------------------------------

def _rule_weather(q: str) -> Optional[ParsedAction]:
    if not re.search(r"\bweather\b", q, re.IGNORECASE):
        return None
    location = _after_keyword(q, ["in", "for", "at"]) or "unknown"
    return ParsedAction("get_weather", {"location": location.title()})


def _rule_availability(q: str) -> Optional[ParsedAction]:
    if not re.search(r"\bavailab", q, re.IGNORECASE):
        return None
    explicit_id = _find_explicit_id(q)
    if explicit_id:
        product_id = explicit_id
    else:
        match = re.search(r"\bthe\s+(.+?)\s+availab", q, re.IGNORECASE)
        product_id = _slugify(match.group(1)) if match else "unknown_product"
    return ParsedAction("check_availability", {"product_id": product_id})


def _rule_inventory(q: str) -> Optional[ParsedAction]:
    if not re.search(r"\b(inventory|stock)\b", q, re.IGNORECASE):
        return None
    product_id = _find_explicit_id(q) or _slugify(_after_keyword(q, ["for", "of"]) or "product")
    return ParsedAction("check_inventory", {"product_id": product_id})


def _rule_shipping(q: str) -> Optional[ParsedAction]:
    if not re.search(r"\bshipping\b", q, re.IGNORECASE):
        return None
    destination = _after_keyword(q, ["to"]) or "unknown"
    return ParsedAction("calculate_shipping", {"destination": destination.title()})


def _rule_delivery(q: str) -> Optional[ParsedAction]:
    if not re.search(r"\b(deliver\w*|track\w*)\b", q, re.IGNORECASE):
        return None
    order_id = _find_explicit_id(q) or _slugify(_after_keyword(q, ["order"]) or "order")
    return ParsedAction("check_delivery", {"order_id": order_id})


def _rule_order_status(q: str) -> Optional[ParsedAction]:
    if not (re.search(r"\border\b", q, re.IGNORECASE) and re.search(r"\bstatus\b", q, re.IGNORECASE)):
        return None
    order_id = _find_explicit_id(q) or _slugify(_after_keyword(q, ["order"]) or "order")
    return ParsedAction("get_order_status", {"order_id": order_id})


def _rule_reviews(q: str) -> Optional[ParsedAction]:
    if not re.search(r"\breview", q, re.IGNORECASE):
        return None
    product_id = _find_explicit_id(q) or _slugify(_after_keyword(q, ["for", "of"]) or "product")
    return ParsedAction("search_reviews", {"product_id": product_id})


def _rule_price(q: str) -> Optional[ParsedAction]:
    if not re.search(r"\bprice\b", q, re.IGNORECASE):
        return None
    product_id = _find_explicit_id(q) or _slugify(_after_keyword(q, ["of", "for"]) or "product")
    return ParsedAction("get_price", {"product_id": product_id})


def _rule_discount(q: str) -> Optional[ParsedAction]:
    if not re.search(r"\bdiscount\b", q, re.IGNORECASE):
        return None
    customer_id = _find_explicit_id(q) or _slugify(_after_keyword(q, ["customer"]) or "customer")
    return ParsedAction("get_discount", {"customer_id": customer_id})


def _rule_customer_search(q: str) -> Optional[ParsedAction]:
    if not re.search(r"\bcustomer\b", q, re.IGNORECASE):
        return None
    name = _after_keyword(q, ["named", "called", "for"]) or "unknown"
    return ParsedAction("search_customer", {"query": name})


def _rule_category(q: str) -> Optional[ParsedAction]:
    if not re.search(r"\bcategor", q, re.IGNORECASE):
        return None
    query = _after_keyword(q, ["for", "of"]) or q
    return ParsedAction("search_category", {"query": query})


def _rule_product_search(q: str) -> Optional[ParsedAction]:
    if not re.search(r"\b(search|find)\b", q, re.IGNORECASE):
        return None
    query = _after_keyword(q, ["for", "search"]) or q
    return ParsedAction("search_product", {"query": query})


# Fallback: if no rule above matched, treat the whole query as a product
# search. This guarantees the parser ALWAYS returns exactly one action -
# required for C0, since "no action-level speculation" means the agent
# never has more than one candidate action to weigh.
def _rule_fallback(q: str) -> ParsedAction:
    return ParsedAction("search_product", {"query": q})


_RULES = [
    _rule_weather,
    _rule_availability,
    _rule_inventory,
    _rule_shipping,
    _rule_delivery,
    _rule_order_status,
    _rule_reviews,
    _rule_price,
    _rule_discount,
    _rule_customer_search,
    _rule_category,
    _rule_product_search,
]


def parse_query(query: str) -> ParsedAction:
    """
    *** ACTION DECISION POINT ***
    Deterministically map a natural-language query to a single tool call.
    Rules are tried in order; the first one that matches wins. If none
    match, fall back to a generic product search so the agent always
    resolves to exactly one action.
    """
    for rule in _RULES:
        action = rule(query)
        if action is not None:
            return action
    return _rule_fallback(query)
