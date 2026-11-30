"""
Small sanity test for trace/logger.py.

Not a pytest suite - just a plain script:

    python trace/test_logger.py

It logs a handful of sample events (one per supported phase, plus one
via the timed context-manager API) into a scratch file, then re-reads
that file to check that:
  1. the JSONL file was created,
  2. every line parses as valid JSON,
  3. every event has all the required fields (and a valid phase).
"""

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from trace.logger import EventLogger, REQUIRED_FIELDS, VALID_PHASES

# Use a dedicated scratch file so this test never mixes with real
# research trace data written to trace/results/events.jsonl.
TEST_LOG_PATH = Path(__file__).resolve().parent / "results" / "test_events.jsonl"


def main() -> None:
    # Start from a clean file so repeated runs don't accumulate lines.
    if TEST_LOG_PATH.exists():
        TEST_LOG_PATH.unlink()

    logger = EventLogger(path=TEST_LOG_PATH)

    # One sample event per supported phase, using the manual API
    # (caller supplies its own start/end timestamps).
    for i, phase in enumerate(sorted(VALID_PHASES)):
        t_start = time.perf_counter() * 1000.0
        t_end = t_start + 5.0
        logger.log_event(
            req_id="test-req-1",
            step=i,
            phase=phase,
            t_start_ms=t_start,
            t_end_ms=t_end,
            tokens_drafted=4,
            tokens_accepted=3,
            slots_used=1,
        )

    # One more event using the timed context-manager API.
    with logger.event("test-req-2", step=0, phase="tool_wait", slots_used=2):
        time.sleep(0.01)

    logger.close()

    # --- verification -------------------------------------------------
    assert TEST_LOG_PATH.exists(), "events.jsonl was not created"

    lines = TEST_LOG_PATH.read_text(encoding="utf-8").strip().splitlines()
    expected_count = len(VALID_PHASES) + 1
    assert len(lines) == expected_count, f"expected {expected_count} lines, got {len(lines)}"

    for line in lines:
        event = json.loads(line)  # raises ValueError if this line is not valid JSON
        for field in REQUIRED_FIELDS:
            assert field in event, f"missing field '{field}' in event: {event}"
        assert event["phase"] in VALID_PHASES, f"unexpected phase: {event['phase']}"
        assert event["duration_ms"] == event["t_end_ms"] - event["t_start_ms"], "duration_ms mismatch"

    print(f"OK: {len(lines)} events written to {TEST_LOG_PATH}")
    print("OK: every line is valid JSON")
    print("OK: every event has all required fields and a valid phase")


if __name__ == "__main__":
    main()
