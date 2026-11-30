"""
Benchmark runner - extended for C4.

Originally this produced fresh, isolated traces for C1, C2, and C3
against whatever single mock server happened to be running. This
extension adds C4 and turns the sweep into a proper multi-profile,
multi-repetition benchmark:

  - C1, C2, C3, and C4 are each run against all three of the mock
    server's latency profiles (fast/medium/slow), not just one, so
    C4's concurrency benefit (and C1-C3's lack of one) can be compared
    across how large tool_wait is relative to decode/verify.
  - The same 10-request query sequence used for the official C0
    baseline (all 8 example queries, then a repeat of the first two)
    is run REPEAT_COUNT times per (configuration, profile) pair, since
    the mock server's tool latency is random and unseeded - a single
    10-request sample isn't enough to draw conclusions from.
  - Alongside each configuration's raw JSONL trace (for latency/timing,
    read the same way analyze_c0.py always has), this now also saves
    each request's full report dict (the rich object run_c*_agent()
    already returns - action_hit, speculative_action_call_issued/
    wasted/reused, tool_calls_made, token acceptance, etc.) to a
    sidecar JSONL file. That is a strictly more robust source for
    "did this request speculate/hit/miss" than re-deriving it from
    trace event ordering, and needs no changes to trace/logger.py or
    any spec/*.py file's speculation logic - see _redirect_tracer.

What this script does NOT do:
  - It never touches trace/results/events.jsonl (the official C0
    baseline). C0 is not re-run here; analysis/analyze_benchmark.py
    reads that existing file as-is. Its SHA-256 is checked before and
    after this script runs, as an explicit guarantee.
  - It does not implement any new speculation logic - it only calls
    the existing run_c1_agent / run_c2_agent / run_c3_agent /
    run_c4_agent pipelines once per query.
  - It does not modify runtime/agent.py, runtime/parser.py,
    tools/server.py, tools/client.py, trace/logger.py, or any
    spec/*.py file. Each configuration's trace destination is
    redirected by reassigning that module's `_tracer` attribute from
    here at runtime (see _redirect_tracer) - this changes where THIS
    PROCESS writes its trace events, not the module's source code.

Requires three mock tool server instances running simultaneously, one
per latency profile (this script does NOT start them for you):
    python tools/server.py --latency-profile fast   --port 8001
    python tools/server.py --latency-profile medium --port 8002
    python tools/server.py --latency-profile slow   --port 8003

Run:
    python benchmark/run_benchmark.py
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
REPEAT_COUNT = 5  # 10-query sequence x 5 = 50 requests per (config, profile)
C4_BUDGET = 2

# Delete stale per-(config,profile) trace/report files from any earlier
# run of THIS sweep BEFORE importing the spec/ modules below, since
# each opens a trace file (in append mode) as soon as it's imported -
# deleting first (then redirecting via _redirect_tracer) guarantees a
# clean start, and avoids deleting a file a live handle still has open
# (unsafe, and generally not even possible on Windows).
for _pattern in ["c1_*_events.jsonl", "c2_*_events.jsonl", "c3_*_events.jsonl", "c4_*_events.jsonl",
                  "c1_reports_*.jsonl", "c2_reports_*.jsonl", "c3_reports_*.jsonl", "c4_reports_*.jsonl"]:
    for _f in TRACE_RESULTS_DIR.glob(_pattern):
        _f.unlink()

from runtime.agent import EXAMPLE_QUERIES
from trace.logger import EventLogger
import spec.naive_token_speculation as c1_mod
import spec.naive_action_speculation as c2_mod
import spec.naive_both_speculation as c3_mod
import spec.c4_scheduled_speculation as c4_mod

BENCHMARK_QUERIES = list(EXAMPLE_QUERIES) + [EXAMPLE_QUERIES[0], EXAMPLE_QUERIES[1]]  # same 10 as C0's baseline
FULL_QUERY_SEQUENCE = BENCHMARK_QUERIES * REPEAT_COUNT

# (tag, label, module, run_fn, extra kwargs for run_fn)
CONFIGS = [
    ("c1", "C1 (token speculation only)", c1_mod, c1_mod.run_c1_agent, {}),
    ("c2", "C2 (action speculation only)", c2_mod, c2_mod.run_c2_agent, {}),
    ("c3", "C3 (naive both)", c3_mod, c3_mod.run_c3_agent, {}),
    ("c4", "C4 (scheduled, budget={})".format(C4_BUDGET), c4_mod, c4_mod.run_c4_agent, {"budget": C4_BUDGET}),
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
        raise RuntimeError(
            f"Server at {base_url} is running latency_profile={actual!r}, expected {profile!r}. "
            f"Start a dedicated instance for this profile - see this file's docstring."
        )


def _trace_path(tag: str, profile: str) -> Path:
    return TRACE_RESULTS_DIR / f"{tag}_{profile}_events.jsonl"


def _reports_path(tag: str, profile: str) -> Path:
    return TRACE_RESULTS_DIR / f"{tag}_reports_{profile}.jsonl"


def main() -> None:
    if not C0_BASELINE_PATH.exists():
        raise FileNotFoundError(f"Official C0 baseline missing at {C0_BASELINE_PATH} - nothing to compare against.")
    c0_hash_before = _sha256(C0_BASELINE_PATH)
    print(f"C0 baseline SHA-256 (before): {c0_hash_before}")

    for profile in PROFILES:
        _assert_server_running(f"http://127.0.0.1:{PROFILE_PORTS[profile]}", profile, PROFILE_PORTS[profile])

    print(f"\nRunning {len(FULL_QUERY_SEQUENCE)} requests ({len(BENCHMARK_QUERIES)} queries x {REPEAT_COUNT} "
          f"repeats) per configuration per profile ({len(CONFIGS)} configs x {len(PROFILES)} profiles = "
          f"{len(CONFIGS) * len(PROFILES) * len(FULL_QUERY_SEQUENCE)} total requests)...\n")

    for profile in PROFILES:
        base_url = f"http://127.0.0.1:{PROFILE_PORTS[profile]}"
        print(f"=== profile: {profile} ({base_url}) ===")
        for tag, label, module, run_fn, extra_kwargs in CONFIGS:
            # Redirect this configuration's tracer to a fresh,
            # profile-specific file. This reassigns a module ATTRIBUTE
            # at runtime (module._tracer = ...); it does not edit the
            # module's source, and run_c*_agent() reads `_tracer` as a
            # global at call time, so it picks up the redirect
            # immediately (see each spec/ module: `tracer = _tracer`).
            module._tracer = EventLogger(path=_trace_path(tag, profile))

            reports = []
            errors = 0
            for query in FULL_QUERY_SEQUENCE:
                try:
                    reports.append(run_fn(query, base_url=base_url, **extra_kwargs))
                except Exception as exc:
                    errors += 1
                    print(f"  [{label}/{profile}] ERROR on {query!r}: {exc}")

            with open(_reports_path(tag, profile), "w", encoding="utf-8") as f:
                for r in reports:
                    f.write(json.dumps(r, default=str) + "\n")

            status = "OK" if errors == 0 else f"{errors} error(s)"
            print(f"  {label}: {len(reports)}/{len(FULL_QUERY_SEQUENCE)} requests -> "
                  f"{_trace_path(tag, profile).name} + {_reports_path(tag, profile).name}  [{status}]")
        print()

    c0_hash_after = _sha256(C0_BASELINE_PATH)
    print(f"C0 baseline SHA-256 (after):  {c0_hash_after}")
    if c0_hash_before != c0_hash_after:
        raise RuntimeError(
            "C0's official baseline trace CHANGED during this benchmark run! "
            f"before={c0_hash_before} after={c0_hash_after}. Investigate immediately."
        )
    print("C0 baseline verified unchanged.\n")
    print("Next: python analysis/analyze_benchmark.py")


if __name__ == "__main__":
    main()
