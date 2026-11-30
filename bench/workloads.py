"""
Multi-step agent workload definitions.

This module defines a fixed, hand-written set of realistic multi-step
"workloads" - a user query paired with the ordered sequence of mock
tool calls (tools/server.py's existing 15 tools) a correct agent would
need to make to answer it, and the exact arguments for each step.

This is DATA ONLY. It does not call any tool, does not run any agent
(C0-C4), does not implement a scheduler, and does not use an LLM to
generate or resolve anything - every workload is a plain, hand-written
Python dict, fully deterministic and readable top to bottom. This is
the first step toward benchmarking multi-step requests (where one user
query needs several sequential tool actions instead of just one, as
every prior C0-C4 example query did) - actually *executing* these
workloads is explicitly out of scope for this file (see
bench/test_workloads.py for the validation-only test suite that goes
with it).

Each workload is a dict with exactly these keys:
    workload_id     - short unique id, e.g. "W01"
    query            - the natural-language user request
    complexity       - "simple" (1 tool call), "medium" (2-3), or
                        "complex" (4-5), matching COMPLEXITY_STEP_RANGES
    expected_tools   - ordered list of tool names (must all exist in
                        tools/server.py's TOOL_REGISTRY)
    expected_args    - ordered list of argument dicts, one per tool in
                        expected_tools (same length, same order). Only
                        arguments the query actually specifies are
                        included; anything omitted is left to that
                        tool's own default (see tools/server.py).

Product/order/customer identifiers reused across workloads
(P1A2B3C4, O9F8E7D6, C55AA33B) are the same example IDs used
throughout the rest of this project (runtime/, spec/, benchmark/), for
consistency. Informal references ("the laptop", "my order") use the
same slugified-pseudo-id convention the project's own rule-based
parser (runtime/parser.py) and predictors (spec/action_predictor.py)
already use for such phrasing.
"""

from typing import Any, Dict, List

VALID_COMPLEXITIES = {"simple", "medium", "complex"}

# Inclusive (min_steps, max_steps) each complexity label is expected to cover.
COMPLEXITY_STEP_RANGES = {
    "simple": (1, 1),
    "medium": (2, 3),
    "complex": (4, 5),
}

REQUIRED_FIELDS = {"workload_id", "query", "complexity", "expected_tools", "expected_args"}


WORKLOADS: List[Dict[str, Any]] = [
    # -------------------------------------------------------------
    # simple: 1 tool call
    # -------------------------------------------------------------
    {
        "workload_id": "W01",
        "query": "What's the weather in Tokyo?",
        "complexity": "simple",
        "expected_tools": ["get_weather"],
        "expected_args": [{"location": "Tokyo"}],
    },
    {
        "workload_id": "W02",
        "query": "Is the laptop available?",
        "complexity": "simple",
        "expected_tools": ["check_availability"],
        "expected_args": [{"product_id": "laptop"}],
    },
    {
        "workload_id": "W03",
        "query": "What discount can customer C55AA33B get?",
        "complexity": "simple",
        "expected_tools": ["get_discount"],
        "expected_args": [{"customer_id": "C55AA33B"}],
    },

    # -------------------------------------------------------------
    # medium: 2-3 tool calls
    # -------------------------------------------------------------
    {
        "workload_id": "W04",
        "query": "Find the laptop price and check its inventory.",
        "complexity": "medium",
        "expected_tools": ["get_price", "check_inventory"],
        "expected_args": [{"product_id": "laptop"}, {"product_id": "laptop"}],
    },
    {
        "workload_id": "W05",
        "query": "Check the status and delivery details for order O9F8E7D6.",
        "complexity": "medium",
        "expected_tools": ["get_order_status", "check_delivery"],
        "expected_args": [{"order_id": "O9F8E7D6"}, {"order_id": "O9F8E7D6"}],
    },
    {
        "workload_id": "W06",
        "query": "Search for wireless headphones, get their product details, and show reviews.",
        "complexity": "medium",
        "expected_tools": ["search_product", "get_product", "search_reviews"],
        "expected_args": [
            {"query": "wireless headphones"},
            {"product_id": "wireless_headphones"},
            {"product_id": "wireless_headphones"},
        ],
    },
    {
        "workload_id": "W07",
        "query": "Look up customer C55AA33B and check their order history.",
        "complexity": "medium",
        "expected_tools": ["get_customer", "search_order"],
        "expected_args": [{"customer_id": "C55AA33B"}, {"customer_id": "C55AA33B"}],
    },
    {
        "workload_id": "W08",
        "query": "Calculate shipping to New York, then check the discount and price for product P1A2B3C4 for customer C55AA33B.",
        "complexity": "medium",
        "expected_tools": ["calculate_shipping", "get_discount", "get_price"],
        "expected_args": [
            {"destination": "New York"},
            {"customer_id": "C55AA33B", "product_id": "P1A2B3C4"},
            {"product_id": "P1A2B3C4"},
        ],
    },

    # -------------------------------------------------------------
    # complex: 4-5 tool calls
    # -------------------------------------------------------------
    {
        "workload_id": "W09",
        "query": "Find the price, inventory, availability, and reviews for product P1A2B3C4.",
        "complexity": "complex",
        "expected_tools": ["get_price", "check_inventory", "check_availability", "search_reviews"],
        "expected_args": [
            {"product_id": "P1A2B3C4"},
            {"product_id": "P1A2B3C4"},
            {"product_id": "P1A2B3C4"},
            {"product_id": "P1A2B3C4"},
        ],
    },
    {
        "workload_id": "W10",
        "query": "Look up order O9F8E7D6's status and delivery, then check customer C55AA33B's discount and order history.",
        "complexity": "complex",
        "expected_tools": ["get_order_status", "check_delivery", "get_discount", "search_order"],
        "expected_args": [
            {"order_id": "O9F8E7D6"},
            {"order_id": "O9F8E7D6"},
            {"customer_id": "C55AA33B"},
            {"customer_id": "C55AA33B"},
        ],
    },
    {
        "workload_id": "W11",
        "query": "Search for wireless headphones, get their price, check inventory, read reviews, and calculate shipping to New York.",
        "complexity": "complex",
        "expected_tools": ["search_product", "get_price", "check_inventory", "search_reviews", "calculate_shipping"],
        "expected_args": [
            {"query": "wireless headphones"},
            {"product_id": "wireless_headphones"},
            {"product_id": "wireless_headphones"},
            {"product_id": "wireless_headphones"},
            {"destination": "New York"},
        ],
    },
    {
        "workload_id": "W12",
        "query": "Check the weather in Paris, search the umbrellas category, check stock, get the price, and check customer C55AA33B's discount.",
        "complexity": "complex",
        "expected_tools": ["get_weather", "search_category", "check_inventory", "get_price", "get_discount"],
        "expected_args": [
            {"location": "Paris"},
            {"query": "umbrellas"},
            {"product_id": "umbrellas"},
            {"product_id": "umbrellas"},
            {"customer_id": "C55AA33B", "product_id": "umbrellas"},
        ],
    },
]


def get_workload(workload_id: str) -> Dict[str, Any]:
    """Look up a single workload by its id. Raises KeyError if not found."""
    for workload in WORKLOADS:
        if workload["workload_id"] == workload_id:
            return workload
    raise KeyError(f"No workload with id {workload_id!r}")


def get_workloads_by_complexity(complexity: str) -> List[Dict[str, Any]]:
    """Return every workload matching the given complexity label."""
    return [w for w in WORKLOADS if w["complexity"] == complexity]
