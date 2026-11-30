"""
Validation tests for bench/workloads.py.

Not a pytest suite - a plain script:

    python bench/test_workloads.py

Pure, no I/O beyond importing tools/server.py for its tool registry
(importing that module only builds the FastAPI app object and its
route table in memory - it does not start a server, make network
calls, or touch any trace/benchmark file). No workload is executed.

Checks:
  - at least 10 workloads are defined
  - every workload has exactly the required fields
  - every tool named in expected_tools exists in tools/server.py's
    live TOOL_REGISTRY (checked against the actual registry, not a
    hardcoded copy of it, so this catches drift if the tool set ever
    changes)
  - expected_tools is never empty
  - complexity labels are valid, and match the actual step count
    (simple=1, medium=2-3, complex=4-5)
  - expected_args has exactly one entry per expected_tools entry, in
    the same order
  - workload_id values are unique
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bench.workloads import WORKLOADS, VALID_COMPLEXITIES, COMPLEXITY_STEP_RANGES, REQUIRED_FIELDS
from tools.server import TOOL_REGISTRY


def main() -> None:
    checks_passed = 0

    # 1. at least 10 workloads exist
    assert len(WORKLOADS) >= 10, f"expected at least 10 workloads, found {len(WORKLOADS)}"
    print(f"OK  {len(WORKLOADS)} workloads defined (>= 10 required)")
    checks_passed += 1

    seen_ids = set()
    complexity_counts = {"simple": 0, "medium": 0, "complex": 0}

    for w in WORKLOADS:
        wid = w.get("workload_id", "<missing id>")

        # 2. every workload has the required fields (and no unexpected ones)
        assert set(w.keys()) == REQUIRED_FIELDS, f"{wid}: bad field set {set(w.keys())}"

        # workload_id uniqueness
        assert wid not in seen_ids, f"duplicate workload_id: {wid}"
        seen_ids.add(wid)

        # 3. expected tool sequences are non-empty
        tools = w["expected_tools"]
        assert isinstance(tools, list) and len(tools) > 0, f"{wid}: expected_tools must be a non-empty list"

        # every referenced tool exists in the current tool list
        for tool_name in tools:
            assert tool_name in TOOL_REGISTRY, f"{wid}: unknown tool {tool_name!r} (not in tools/server.py TOOL_REGISTRY)"

        # 4. complexity labels are valid, and match the actual step count
        complexity = w["complexity"]
        assert complexity in VALID_COMPLEXITIES, f"{wid}: invalid complexity {complexity!r}"
        lo, hi = COMPLEXITY_STEP_RANGES[complexity]
        assert lo <= len(tools) <= hi, (
            f"{wid}: complexity {complexity!r} expects {lo}-{hi} steps, but has {len(tools)}"
        )
        complexity_counts[complexity] += 1

        # expected_args: one entry per tool, same order, each a dict
        args = w["expected_args"]
        assert isinstance(args, list) and len(args) == len(tools), (
            f"{wid}: expected_args length ({len(args)}) must match expected_tools length ({len(tools)})"
        )
        for step_args in args:
            assert isinstance(step_args, dict), f"{wid}: each expected_args entry must be a dict"

    print(f"OK  every workload has exactly the required fields: {sorted(REQUIRED_FIELDS)}")
    checks_passed += 1
    print("OK  every workload_id is unique")
    checks_passed += 1
    print("OK  every expected_tools list is non-empty")
    checks_passed += 1
    print("OK  every referenced tool exists in tools/server.py's TOOL_REGISTRY")
    checks_passed += 1
    print("OK  every complexity label is valid and matches its step count "
          "(simple=1, medium=2-3, complex=4-5)")
    checks_passed += 1
    print("OK  every expected_args list matches its expected_tools list in length and order")
    checks_passed += 1

    print()
    print(f"Complexity breakdown: simple={complexity_counts['simple']}, "
          f"medium={complexity_counts['medium']}, complex={complexity_counts['complex']}")

    print(f"\n{checks_passed}/{checks_passed} checks passed.")


if __name__ == "__main__":
    main()
