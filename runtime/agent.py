"""
C0 baseline agent for the Cross-Layer Speculation project.

C0 definition (this file implements exactly this and nothing more):
  - No token-level speculative decoding.
  - No action-level speculation.
  - No scheduler.
  - Tool calls are strictly sequential.
  - The agent waits for a tool result before continuing.

This is the reference baseline that later stages (token speculation,
action speculation, joint token/action budget scheduling) will be
compared against, so the loop below is deliberately as simple and
linear as possible: decide one action -> call one tool -> wait -> answer.

Run:
    python runtime/agent.py --query "Is the laptop available?"
    python runtime/agent.py                # runs the built-in example queries
"""

import argparse
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Dict

# Put the project root on sys.path so `tools`, `runtime`, and `trace`
# can be imported as packages no matter what directory this script is
# run from (e.g. `python runtime/agent.py` from the project root).
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tools.client import MockToolClient  # existing client, unmodified
from runtime.parser import parse_query   # deterministic rule-based parser
from trace.logger import get_logger      # Stage 1 JSONL trace instrumentation

DEFAULT_BASE_URL = "http://127.0.0.1:8000"

# A handful of example queries that each exercise a different mock tool.
# Useful as a smoke test for the server + agent, and as a fixed input
# set that later (speculative / scheduled) agent versions can be
# compared against on equal footing.
EXAMPLE_QUERIES = [
    "What's the weather in Paris?",
    "Is the laptop available?",
    "Search for wireless headphones",
    "What is the price of product P1A2B3C4?",
    "What is the status of order O9F8E7D6?",
    "Calculate shipping cost to New York",
    "Show me reviews for product P1A2B3C4",
    "What discount can customer C55AA33B get?",
]


def run_agent(query: str, base_url: str = DEFAULT_BASE_URL) -> Dict[str, Any]:
    """
    Run the full C0 agent loop for a single user query and return a
    report dict with everything needed to print or analyze the run.

    Steps (see inline comments): decide action -> call tool -> wait
    for the result -> generate the final answer. Each step happens
    strictly after the previous one finishes - that is the entire
    point of the C0 baseline.

    Every request also gets a unique `req_id` and emits trace events
    (Stage 1 instrumentation, trace/logger.py) to
    trace/results/events.jsonl for the "prefill", "decode", and
    "tool_wait" phases. C0 does no speculation, so "draft", "verify",
    and "rollback" are never logged here.
    """
    total_start = time.perf_counter()
    tracer = get_logger()

    # Unique per-request trace ID (distinct from the mock server's own
    # per-tool-call request_id, which doesn't exist yet at this point).
    req_id = uuid.uuid4().hex
    step = 1  # step numbers count up from 1, once per traced phase.

    # -----------------------------------------------------------------
    # PREFILL (trace phase): the agent receiving the raw user query.
    # C0 has no real LLM, so there is no prompt/context to actually
    # prefill - this phase just brackets query receipt/normalization
    # so later stages (which DO run a real prefill pass) sit in the
    # same slot of the trace.
    # -----------------------------------------------------------------
    with tracer.event(req_id, step=step, phase="prefill", slots_used=1):
        query = query.strip()
    step += 1

    # -----------------------------------------------------------------
    # STEP 1 - ACTION DECISION (trace phase: "decode")
    # C0 has no action-level speculation: the agent commits to exactly
    # one tool call up front, instead of exploring/pre-issuing several
    # candidate actions the way a speculative agent would.
    #
    # This stands in for the token-generation step a real LLM-driven
    # agent would use to pick an action, but C0 uses a deterministic
    # rule-based parser instead of an LLM - no tokens are generated,
    # so tokens_drafted and tokens_accepted are both 0. Do not fake
    # these numbers just to fill in the trace.
    # -----------------------------------------------------------------
    with tracer.event(req_id, step=step, phase="decode", tokens_drafted=0, tokens_accepted=0, slots_used=1):
        action = parse_query(query)
    tool_name, tool_args = action.tool_name, action.tool_args
    step += 1

    client = MockToolClient(base_url)

    # -----------------------------------------------------------------
    # STEP 2 - TOOL CALL, and STEP 3 - SYNCHRONOUS WAIT (trace phase: "tool_wait")
    # `client.call(...)` sends the HTTP request to tools/server.py and
    # blocks until the response arrives. Because C0 has no scheduler
    # and no token-level speculative decoding running in the
    # background, this call is the entire critical path: nothing else
    # happens while we wait for the tool result. The trace event
    # brackets the whole blocking call, so its duration includes the
    # mock server's simulated latency.
    # -----------------------------------------------------------------
    with tracer.event(req_id, step=step, phase="tool_wait", slots_used=1):
        response, wall_clock_ms = client.call(tool_name, **tool_args)
    step += 1

    request_id = response["request_id"]
    tool_result = response["result"]
    tool_latency_ms = response["latency_ms"]

    # -----------------------------------------------------------------
    # STEP 4 - FINAL RESPONSE GENERATION
    # A small deterministic template turns the raw tool result into a
    # short final answer. No LLM is used and no tokens are generated
    # here either, so this step is not traced.
    # -----------------------------------------------------------------
    final_answer = _generate_final_answer(tool_name, tool_result)

    total_latency_ms = (time.perf_counter() - total_start) * 1000.0

    return {
        "query": query,
        "req_id": req_id,
        "request_id": request_id,
        "tool_name": tool_name,
        "tool_args": tool_args,
        "tool_result": tool_result,
        "tool_latency_ms": tool_latency_ms,
        "total_latency_ms": total_latency_ms,
        "final_answer": final_answer,
    }


def _generate_final_answer(tool_name: str, result: Dict[str, Any]) -> str:
    """Tiny template library: raw tool result -> one-sentence final answer."""
    templates = {
        "get_weather": lambda r: f"The weather in {r['location']} is {r['condition']} at {r['temperature_c']} degC.",
        "search_product": lambda r: f"Found {r['count']} product(s) matching '{r['query']}'.",
        "get_product": lambda r: f"{r['name']} ({r['category']}) costs ${r['price']}.",
        "check_inventory": lambda r: f"{r['quantity']} unit(s) of {r['product_id']} in stock at {r['warehouse']}.",
        "get_price": lambda r: f"The price of {r['product_id']} is ${r['price']} {r['currency']}.",
        "search_customer": lambda r: f"Found {r['count']} customer(s) matching '{r['query']}'.",
        "get_customer": lambda r: f"{r['name']} <{r['email']}>, loyalty tier: {r['loyalty_tier']}.",
        "search_order": lambda r: f"Found {r['count']} order(s) for customer {r['customer_id']}.",
        "get_order_status": lambda r: f"Order {r['order_id']} is currently '{r['status']}'.",
        "check_delivery": lambda r: f"Order {r['order_id']} ships via {r['carrier']}, ETA {r['estimated_delivery']}.",
        "calculate_shipping": lambda r: f"Shipping to {r['destination']} costs ${r['cost']} ({r['estimated_days']} day(s)).",
        "get_discount": lambda r: (
            f"Customer {r['customer_id']} qualifies for a {r['discount_pct']}% discount"
            + (f" (code: {r['code']})." if r["code"] else ".")
        ),
        "search_reviews": lambda r: f"Found {r['count']} review(s) for {r['product_id']}.",
        "search_category": lambda r: f"Matching categories: {', '.join(r['results'])}.",
        "check_availability": lambda r: (
            f"{r['product_id']} is "
            + ("available" if r["available"] else "NOT available")
            + f" ({r['quantity']} unit(s)) at {r['location']}."
        ),
    }
    template = templates.get(tool_name)
    if template is None:
        return f"Tool '{tool_name}' returned: {result}"
    return template(result)


def _print_report(report: Dict[str, Any]) -> None:
    print(f"query:            {report['query']}")
    print(f"trace req_id:     {report['req_id']}")
    print(f"request id:       {report['request_id']}")
    print(f"selected tool:    {report['tool_name']}")
    print(f"tool arguments:   {report['tool_args']}")
    print(f"tool result:      {report['tool_result']}")
    print(f"tool latency:     {report['tool_latency_ms']:.3f} ms")
    print(f"total latency:    {report['total_latency_ms']:.3f} ms")
    print(f"final answer:     {report['final_answer']}")
    print("-" * 70)


def main() -> None:
    parser = argparse.ArgumentParser(description="C0 baseline agent (no speculation, no scheduler).")
    parser.add_argument("--query", default=None, help="A single user query to run.")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL, help=f"Mock tool server URL (default: {DEFAULT_BASE_URL})")
    args = parser.parse_args()

    queries = [args.query] if args.query else EXAMPLE_QUERIES

    for query in queries:
        try:
            report = run_agent(query, base_url=args.base_url)
        except Exception as exc:
            print(f"query:  {query}")
            print(f"ERROR:  {exc}")
            print("-" * 70)
            continue
        _print_report(report)


if __name__ == "__main__":
    main()
