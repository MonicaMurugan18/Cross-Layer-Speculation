"""
Controlled, blocked benchmark - strengthens (does not replace) the
earlier benchmark/run_benchmark.py run.

Two gaps in the previous benchmark this addresses:

  1. Its query set (the 8 C0 example queries + 2 repeats) contained
     ZERO action-level mispredictions, so "rollback cost" and "wasted
     speculative calls" were entirely unmeasurable - C4 always showed
     0 wasted calls simply because nothing in the query set could ever
     miss. This run's CONTROLLED_QUERIES adds two validated
     high-confidence miss cases (same underlying ActionPredictor vs.
     runtime/parser.py disagreement first found in
     spec/test_c4_scheduled_speculation.py: "track" alone maps to
     get_order_status in ActionPredictor but to check_delivery in the
     real parser), alongside 8 known-agreement cases.

  2. C0 was only ever compared via its frozen, n=10 official baseline,
     collected under a different (uncontrolled) query set and only one
     profile - not a fair apples-to-apples sample against C1-C4's
     n=50, 3-profile runs. This run executes C0's own unmodified
     runtime.agent.run_agent() against the SAME controlled query set,
     same repetitions, same profiles as C1-C4, into a NEW trace file -
     never touching trace/results/events.jsonl, the official baseline.

It also BLOCKS execution: for every (profile, repetition, query), all
five configurations (C0, C1, C2, C3, C4) run back-to-back, in that
order, immediately after one another - rather than each configuration
running its full 100-request batch before the next one starts (which
is what the previous benchmark did). The mock server's tool latency is
still an independent random draw per call (this doesn't change that -
doing so would mean modifying tools/server.py, which is out of scope:
"strengthen the benchmark rather than changing the implementation").
What blocking DOES buy: it removes any time-drift confound (say, if
system load or anything else drifted over the course of a multi-minute
run) between configurations, since every configuration samples evenly
across the ENTIRE run's duration instead of occupying its own
contiguous time window. It also enables a genuinely PAIRED analysis in
analysis/analyze_controlled_benchmark.py: because every configuration
sees the identical (profile, repetition, query) sequence, per-block
deltas (e.g. C4's latency minus C3's latency for the SAME query and
repetition) can be compared with a paired t-test, which removes
per-query variance (some queries are inherently costlier than others -
e.g. the 2 miss queries) that an unpaired comparison cannot.

Does NOT modify runtime/agent.py, runtime/parser.py, tools/server.py,
tools/client.py, trace/logger.py, or any spec/*.py file. C0 runs via
its existing, unmodified runtime.agent.run_agent(), with its trace
destination redirected by reassigning trace.logger._default_logger
(the module-level singleton get_logger() returns) to a fresh
EventLogger - a runtime attribute reassignment, not a source change;
C1-C4 are redirected the same way as the previous benchmark script,
by reassigning each spec/ module's own `_tracer` attribute.

Does NOT touch trace/results/events.jsonl, nor any file produced by
the earlier benchmark/run_benchmark.py run - every file here uses a
"controlled_" prefix, so the earlier results remain fully intact.

Requires the same three dedicated mock server instances as before:
    python tools/server.py --latency-profile fast   --port 8001
    python tools/server.py --latency-profile medium --port 8002
    python tools/server.py --latency-profile slow   --port 8003

Run:
    python benchmark/run_controlled_benchmark.py
"""

import hashlib
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TRACE_RESULTS_DIR = PROJECT_ROOT / "trace" / "results"
C0_BASELINE_PATH = TRACE_RESULTS_DIR / "events.jsonl"

PROFILES = ["fast", "medium", "slow"]
PROFILE_PORTS = {"fast": 8001, "medium": 8002, "slow": 8003}
REPEAT_COUNT = 10  # 10-query controlled set x 10 = 100 requests per (config, profile) - up from 50 before
C4_BUDGET = 2

# 8 known action-HITs (spanning most tools, mixing high/medium
# ActionPredictor confidence) + 2 validated high-confidence action-
# MISSes (same tool-pair mismatch, two different phrasings).
CONTROLLED_QUERIES = [
    "What's the weather in Paris?",              # HIT, confidence 0.95
    "Is the laptop available?",                   # HIT, confidence 0.75 (below C4's 0.8 speculation threshold)
    "What is the price of product P1A2B3C4?",     # HIT, confidence 0.95
    "What is the status of order O9F8E7D6?",       # HIT, confidence 0.95
    "Calculate shipping cost to New York",         # HIT (action), but known PARTIAL token accept
    "Show me reviews for product P1A2B3C4",        # HIT, confidence 0.95
    "What discount can customer C55AA33B get?",    # HIT, confidence 0.95
    "Search for wireless headphones",              # HIT, confidence 0.75
    "Track my order O9F8E7D6",                     # MISS, confidence 0.95 (validated in C4's own test suite)
    "Can you track order O9F8E7D6?",               # MISS, confidence 0.95 (same mismatch, different wording)
]

from trace.logger import EventLogger
import trace.logger as trace_logger_mod
import runtime.agent as c0_mod
import spec.naive_token_speculation as c1_mod
import spec.naive_action_speculation as c2_mod
import spec.naive_both_speculation as c3_mod
import spec.c4_scheduled_speculation as c4_mod


def _redirect_c0(path: Path) -> None:
    trace_logger_mod._default_logger = EventLogger(path=path)


def _redirect_module(module):
    def _redirect(path: Path) -> None:
        module._tracer = EventLogger(path=path)
    return _redirect


# (tag, label, run_fn, extra kwargs for run_fn, redirect(path) function)
CONFIGS = [
    ("c0", "C0 (baseline)", c0_mod.run_agent, {}, _redirect_c0),
    ("c1", "C1 (token speculation only)", c1_mod.run_c1_agent, {}, _redirect_module(c1_mod)),
    ("c2", "C2 (action speculation only)", c2_mod.run_c2_agent, {}, _redirect_module(c2_mod)),
    ("c3", "C3 (naive both)", c3_mod.run_c3_agent, {}, _redirect_module(c3_mod)),
    ("c4", f"C4 (scheduled, budget={C4_BUDGET})", c4_mod.run_c4_agent, {"budget": C4_BUDGET}, _redirect_module(c4_mod)),
]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _assert_server_running(base_url: str, profile: str, port: int) -> None:
    try:
        with urllib.request.urlopen(f"{base_url}/health", timeout=3) as resp:
            health = json.loads(resp.read())
    except urllib.error.URLError as exc:
        raise RuntimeError(
            f"No mock tool server reachable at {base_url} for the '{profile}' profile.\n"
            f"Start it first: python tools/server.py --latency-profile {profile} --port {port}\n"
            f"(underlying error: {exc})"
        )
    actual = health.get("latency_profile")
    if actual != profile:
        raise RuntimeError(f"Server at {base_url} is running latency_profile={actual!r}, expected {profile!r}.")


def _trace_path(tag: str, profile: str) -> Path:
    return TRACE_RESULTS_DIR / f"controlled_{tag}_{profile}_events.jsonl"


def _reports_path(tag: str, profile: str) -> Path:
    return TRACE_RESULTS_DIR / f"controlled_{tag}_reports_{profile}.jsonl"


def main() -> None:
    c0_hash_before = _sha256(C0_BASELINE_PATH)
    print(f"C0 official baseline SHA-256 (before): {c0_hash_before}")

    for profile in PROFILES:
        _assert_server_running(f"http://127.0.0.1:{PROFILE_PORTS[profile]}", profile, PROFILE_PORTS[profile])

    n_per_config_profile = len(CONTROLLED_QUERIES) * REPEAT_COUNT
    total_requests = len(CONFIGS) * len(PROFILES) * n_per_config_profile
    print(f"\nControlled query set: {len(CONTROLLED_QUERIES)} queries (8 known HIT, 2 validated high-confidence MISS)")
    print(f"Repetitions: {REPEAT_COUNT}  ->  {n_per_config_profile} requests per (config, profile)")
    print("Blocked/interleaved design: for every (profile, repetition, query), all 5 configs run back-to-back")
    print(f"Total requests this run: {total_requests}\n")

    for profile in PROFILES:
        base_url = f"http://127.0.0.1:{PROFILE_PORTS[profile]}"
        print(f"=== profile: {profile} ({base_url}) ===")

        for tag, label, run_fn, extra_kwargs, redirect in CONFIGS:
            redirect(_trace_path(tag, profile))

        reports = {tag: [] for tag, *_ in CONFIGS}
        errors = {tag: 0 for tag, *_ in CONFIGS}

        for rep in range(REPEAT_COUNT):
            for q_idx, query in enumerate(CONTROLLED_QUERIES):
                for tag, label, run_fn, extra_kwargs, redirect in CONFIGS:
                    try:
                        report = run_fn(query, base_url=base_url, **extra_kwargs)
                        report["_block_repeat"] = rep
                        report["_block_query_index"] = q_idx
                        reports[tag].append(report)
                    except Exception as exc:
                        errors[tag] += 1
                        print(f"  [{label}/{profile}] ERROR on {query!r} (rep {rep}): {exc}")

        for tag, label, run_fn, extra_kwargs, redirect in CONFIGS:
            with open(_reports_path(tag, profile), "w", encoding="utf-8") as f:
                for r in reports[tag]:
                    f.write(json.dumps(r, default=str) + "\n")
            status = "OK" if errors[tag] == 0 else f"{errors[tag]} error(s)"
            print(f"  {label}: {len(reports[tag])}/{n_per_config_profile} requests -> "
                  f"{_trace_path(tag, profile).name} + {_reports_path(tag, profile).name}  [{status}]")
        print()

    c0_hash_after = _sha256(C0_BASELINE_PATH)
    print(f"C0 official baseline SHA-256 (after):  {c0_hash_after}")
    if c0_hash_before != c0_hash_after:
        raise RuntimeError(
            "C0's official baseline trace CHANGED during this benchmark run! "
            f"before={c0_hash_before} after={c0_hash_after}. Investigate immediately."
        )
    print("C0 official baseline verified unchanged.")

    prior_files = list(TRACE_RESULTS_DIR.glob("c[1-4]_*_events.jsonl")) + list(TRACE_RESULTS_DIR.glob("c[1-4]_reports_*.jsonl"))
    print(f"\n{len(prior_files)} files from the earlier (non-controlled) benchmark run left untouched "
          f"(this run only wrote 'controlled_'-prefixed files).")

    print("\nNext: python analysis/analyze_controlled_benchmark.py")


if __name__ == "__main__":
    main()
