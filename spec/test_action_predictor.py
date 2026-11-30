"""
Small sanity test for spec/action_predictor.py.

Not a pytest suite - a plain script:

    python spec/test_action_predictor.py

Checks that ActionPredictor.predict() picks the correct tool_name for
a set of example queries (including the ones required by the C2
research plan), that every result matches the required schema, and
that an unrecognized query correctly reports "no confident prediction"
instead of guessing.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from spec.action_predictor import ActionPredictor

# (query, expected_tool_name)
CASES = [
    ("What is the weather in Chennai?", "get_weather"),
    ("Is the laptop available?", "check_availability"),
    ("How many laptops are in stock?", "check_inventory"),
    ("What is the price of the laptop?", "get_price"),
    ("Track my order", "get_order_status"),
    ("Check delivery status", "check_delivery"),
    ("Search for wireless headphones", "search_product"),
    ("What discount can customer C55AA33B get?", "get_discount"),
]

REQUIRED_KEYS = {"tool_name", "confidence", "args"}


def main() -> None:
    predictor = ActionPredictor()
    checks_passed = 0

    for query, expected_tool in CASES:
        result = predictor.predict(query)

        assert set(result.keys()) == REQUIRED_KEYS, f"bad schema for {query!r}: {result}"
        assert isinstance(result["args"], dict), f"args must be a dict for {query!r}: {result}"
        assert 0.0 <= result["confidence"] <= 1.0, f"confidence out of [0, 1] for {query!r}: {result}"
        assert result["tool_name"] == expected_tool, (
            f"{query!r} -> expected tool '{expected_tool}', got '{result['tool_name']}'"
        )

        print(f"OK  {query!r:45} -> tool={result['tool_name']!r:22} "
              f"confidence={result['confidence']:.2f}  args={result['args']}")
        checks_passed += 1

    # An unrecognized query must NOT guess - it should report "no
    # confident prediction", per requirement 8 of the spec.
    unknown_query = "Tell me a joke about pandas"
    unknown_result = predictor.predict(unknown_query)
    assert unknown_result == {"tool_name": None, "confidence": 0.0, "args": {}}, unknown_result
    print(f"OK  {unknown_query!r:45} -> no confident prediction: {unknown_result}")
    checks_passed += 1

    # The predictor is rule-based and deterministic, not probabilistic -
    # the same query must always produce the exact same prediction.
    repeat_query = "What is the weather in Chennai?"
    first, second = predictor.predict(repeat_query), predictor.predict(repeat_query)
    assert first == second, "predictor is not deterministic"
    print(f"OK  determinism check passed for {repeat_query!r}")
    checks_passed += 1

    print(f"\n{checks_passed}/{checks_passed} checks passed.")


if __name__ == "__main__":
    main()
