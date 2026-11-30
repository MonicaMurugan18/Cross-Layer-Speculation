"""
Application configuration for the Cross-Layer Speculation web demo API.

All values are read from environment variables with safe local-dev
defaults, so nothing here needs to be committed as a secret. This file
is new application code - it does not touch bench/, analysis/, spec/,
sched/, runtime/, or tools/.

NOTE ON PORTS: the mock tool server (tools/server.py) has used port
8000 as its DEFAULT_BASE_URL throughout this entire project (every
runtime/bench script). This API therefore defaults to a DIFFERENT
port (8001) so the two can run side by side without colliding -
override with APP_PORT if needed.
"""

import os

# The C4 joint budget used by this web demo. Ablation
# (analysis/results/c4_budget_ablation_report.md) found budget=2 to be
# the current defensible default - NOT proven fastest, but the most
# resource-efficient of the tested budgets. This does not change
# sched/joint_budget_scheduler.py's own DEFAULT_JOINT_BUDGET (also 2)
# or any benchmark's behavior; it only sets what this API passes in.
JOINT_BUDGET = int(os.environ.get("JOINT_BUDGET", "2"))

# Where the mock tool server (tools/server.py) is listening.
MOCK_SERVER_URL = os.environ.get("MOCK_SERVER_URL", "http://127.0.0.1:8000")

# This API's own port (deliberately different from the mock server's
# port 8000 - see note above).
APP_PORT = int(os.environ.get("APP_PORT", "8001"))

# Comma-separated list of allowed frontend origins. No wildcard, ever.
# Default covers the Vite dev server's usual ports: 5173, plus 5174 which
# Vite falls back to automatically when 5173 is already in use. Override
# with the CORS_ORIGINS env var to point at a deployed frontend origin.
CORS_ORIGINS = [
    o.strip()
    for o in os.environ.get("CORS_ORIGINS", "http://localhost:5173,http://localhost:5174").split(",")
    if o.strip()
]

ENVIRONMENT = os.environ.get("APP_ENV", "development")
