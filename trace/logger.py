"""
Stage 1 instrumentation for the Cross-Layer Speculation project.

A minimal, thread-safe JSONL event logger. Every event is written as
one JSON object per line to trace/results/events.jsonl. Later stages
(C1 token speculation, C2 concurrent action speculation, C3 joint
scheduling) will log "draft"/"verify"/"rollback"/"tool_wait" events
from multiple threads at once, so all writes go through a lock.

This file does NOT implement any speculation or scheduling itself -
it only records timing/event data that those stages will produce.

Typical usage:

    from trace.logger import get_logger

    logger = get_logger()
    with logger.event(req_id="abc123", step=0, phase="tool_wait"):
        do_the_tool_call()

or, if you already measured timestamps yourself:

    logger.log_event(
        req_id="abc123", step=0, phase="decode",
        t_start_ms=t0, t_end_ms=t1,
        tokens_drafted=8, tokens_accepted=8, slots_used=1,
    )
"""

import json
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Optional, Union

# Where events are written. Relative to this file so it doesn't matter
# what directory the caller was launched from.
DEFAULT_LOG_PATH = Path(__file__).resolve().parent / "results" / "events.jsonl"

# Phases every stage of this project is expected to log. C0 (the
# baseline agent) will only ever use "tool_wait" (and could use
# "prefill"/"decode" once it talks to a real model); the speculative
# stages add "draft" / "verify" / "rollback".
VALID_PHASES = {"prefill", "decode", "draft", "verify", "tool_wait", "rollback"}

# The fields every logged event must contain. Exposed so tests (and
# later stages) can validate against the same list instead of
# duplicating it.
REQUIRED_FIELDS = [
    "req_id",
    "step",
    "phase",
    "t_start_ms",
    "t_end_ms",
    "duration_ms",
    "tokens_drafted",
    "tokens_accepted",
    "slots_used",
]


class EventLogger:
    """
    Thread-safe writer for one JSONL trace file.

    Every event is appended as a single JSON line and flushed
    immediately, so events are durable even if the process is
    interrupted mid-run. A single `threading.Lock` serializes writes,
    which is all the thread-safety this needs: concurrent callers
    (e.g. C2's concurrently-executed speculative tool calls) can share
    one EventLogger instance safely.
    """

    def __init__(self, path: Optional[Union[str, Path]] = None):
        self.path = Path(path) if path else DEFAULT_LOG_PATH
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._file = open(self.path, "a", encoding="utf-8")

    def log_event(
        self,
        req_id: str,
        step: int,
        phase: str,
        t_start_ms: float,
        t_end_ms: float,
        tokens_drafted: int = 0,
        tokens_accepted: int = 0,
        slots_used: int = 1,
    ) -> Dict[str, Any]:
        """Build and write one event as a single JSON line. Returns the event dict."""
        if phase not in VALID_PHASES:
            raise ValueError(f"Unknown phase '{phase}'. Must be one of {sorted(VALID_PHASES)}")

        event = {
            "req_id": req_id,
            "step": step,
            "phase": phase,
            "t_start_ms": t_start_ms,
            "t_end_ms": t_end_ms,
            "duration_ms": t_end_ms - t_start_ms,
            "tokens_drafted": tokens_drafted,
            "tokens_accepted": tokens_accepted,
            "slots_used": slots_used,
        }

        line = json.dumps(event)
        with self._lock:
            self._file.write(line + "\n")
            self._file.flush()
        return event

    @contextmanager
    def event(
        self,
        req_id: str,
        step: int,
        phase: str,
        tokens_drafted: int = 0,
        tokens_accepted: int = 0,
        slots_used: int = 1,
    ):
        """
        Time a block of code and log it as one event:

            with logger.event(req_id, step=1, phase="tool_wait"):
                result = call_the_tool()

        Uses time.perf_counter(), a monotonic high-resolution clock
        that (unlike time.time()) is never affected by system clock
        adjustments - important once C2/C3 measure fine-grained
        concurrent timings.
        """
        if phase not in VALID_PHASES:
            raise ValueError(f"Unknown phase '{phase}'. Must be one of {sorted(VALID_PHASES)}")

        t_start_ms = time.perf_counter() * 1000.0
        try:
            yield
        finally:
            t_end_ms = time.perf_counter() * 1000.0
            self.log_event(
                req_id=req_id,
                step=step,
                phase=phase,
                t_start_ms=t_start_ms,
                t_end_ms=t_end_ms,
                tokens_drafted=tokens_drafted,
                tokens_accepted=tokens_accepted,
                slots_used=slots_used,
            )

    def close(self) -> None:
        with self._lock:
            self._file.close()


# ---------------------------------------------------------------------------
# Module-level default logger, so callers (runtime/agent.py, and later
# C1/C2/C3) can just do `from trace.logger import get_logger, log_event`
# without constructing/passing an EventLogger instance around.
# ---------------------------------------------------------------------------

_default_logger: Optional[EventLogger] = None
_default_logger_lock = threading.Lock()


def get_logger() -> EventLogger:
    """Return the shared, process-wide EventLogger, creating it on first use."""
    global _default_logger
    if _default_logger is None:
        with _default_logger_lock:
            if _default_logger is None:
                _default_logger = EventLogger()
    return _default_logger


def log_event(*args: Any, **kwargs: Any) -> Dict[str, Any]:
    """Shortcut for get_logger().log_event(...)."""
    return get_logger().log_event(*args, **kwargs)


@contextmanager
def event(*args: Any, **kwargs: Any):
    """Shortcut for get_logger().event(...)."""
    with get_logger().event(*args, **kwargs):
        yield
