"""
Small sanity test for spec/token_predictor.py.

Not a pytest suite - a plain script:

    python spec/test_token_predictor.py

Checks that TokenPredictor.predict() drafts the expected leading
tokens (and stops exactly where a tool-result-only value is needed)
for a set of example (tool_name, tool_args) pairs, that every result
matches the required schema, that an unsupported tool_name reports no
draft at all, and that predictions are deterministic.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from spec.token_predictor import TokenPredictor

# (tool_name, tool_args, expected_draft_tokens)
# A mix of tools where the arguments let us draft several tokens ahead,
# and tools where the very first template slot needs the tool's result
# (so nothing at all can be drafted).
CASES = [
    ("get_weather", {"location": "Paris"}, ["The", "weather", "in", "Paris", "is"]),
    ("get_price", {"product_id": "P1A2B3C4"}, ["The", "price", "of", "P1A2B3C4", "is"]),
    ("get_order_status", {"order_id": "O9F8E7D6"}, ["Order", "O9F8E7D6", "is", "currently"]),
    ("check_delivery", {"order_id": "O9F8E7D6"}, ["Order", "O9F8E7D6", "ships", "via"]),
    ("check_availability", {"product_id": "laptop", "location": "default"}, ["laptop", "is"]),
    ("get_discount", {"customer_id": "C55AA33B"}, ["Customer", "C55AA33B", "qualifies", "for"]),
    ("get_product", {"product_id": "P1A2B3C4"}, []),          # first slot is result-only
    ("check_inventory", {"product_id": "P1A2B3C4"}, []),      # first slot is result-only
]

REQUIRED_KEYS = {"tool_name", "draft_tokens", "confidence"}


def main() -> None:
    predictor = TokenPredictor()
    checks_passed = 0

    for tool_name, tool_args, expected_tokens in CASES:
        result = predictor.predict(tool_name, tool_args)

        assert set(result.keys()) == REQUIRED_KEYS, f"bad schema for {tool_name}: {result}"
        assert isinstance(result["draft_tokens"], list), f"draft_tokens must be a list: {result}"
        assert 0.0 <= result["confidence"] <= 1.0, f"confidence out of [0, 1] for {tool_name}: {result}"
        assert result["draft_tokens"] == expected_tokens, (
            f"{tool_name}({tool_args}) -> expected {expected_tokens}, got {result['draft_tokens']}"
        )

        print(f"OK  {tool_name:20} args={tool_args!s:45} -> "
              f"draft={result['draft_tokens']}  confidence={result['confidence']:.3f}")
        checks_passed += 1

    # An unsupported tool name must not guess - zero tokens, zero confidence.
    unknown = predictor.predict("not_a_real_tool", {"foo": "bar"})
    assert unknown == {"tool_name": "not_a_real_tool", "draft_tokens": [], "confidence": 0.0}, unknown
    print(f"OK  {'not_a_real_tool':20} -> no draft possible: {unknown}")
    checks_passed += 1

    # max_tokens should cap the returned draft without changing confidence
    # (confidence reflects how far drafting COULD go, not how much we asked for).
    capped = predictor.predict("get_weather", {"location": "Paris"}, max_tokens=2)
    assert capped["draft_tokens"] == ["The", "weather"], capped
    full = predictor.predict("get_weather", {"location": "Paris"})
    assert capped["confidence"] == full["confidence"], "max_tokens should not change confidence"
    print(f"OK  max_tokens=2 caps the draft to {capped['draft_tokens']} "
          f"while confidence stays {capped['confidence']:.3f}")
    checks_passed += 1

    # Same inputs predicted twice must give the identical result -
    # the predictor is deterministic, not probabilistic.
    r1 = predictor.predict("get_weather", {"location": "Paris"})
    r2 = predictor.predict("get_weather", {"location": "Paris"})
    assert r1 == r2, "predictor is not deterministic"
    print("OK  determinism check passed for get_weather")
    checks_passed += 1

    print(f"\n{checks_passed}/{checks_passed} checks passed.")


if __name__ == "__main__":
    main()
