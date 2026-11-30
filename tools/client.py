"""
Simple client for the mock tool server (server.py).

Usage:
    # List available tools and their schemas
    python client.py list

    # Call a tool with JSON params
    python client.py call get_weather --params '{"location": "Paris"}'

    # Call a tool with key=value params (simple values only)
    python client.py call get_price --param product_id=P1234ABCD

Programmatic usage:
    from client import MockToolClient
    client = MockToolClient("http://127.0.0.1:8000")
    result = client.call("get_weather", location="Paris")
"""

import argparse
import json
import time
import urllib.error
import urllib.request
from typing import Any, Dict, Tuple

DEFAULT_BASE_URL = "http://127.0.0.1:8000"


class MockToolClient:
    """Thin HTTP client for the mock tool server."""

    def __init__(self, base_url: str = DEFAULT_BASE_URL, timeout: float = 30.0):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def health(self) -> Dict[str, Any]:
        return self._get("/health")

    def list_tools(self) -> Dict[str, Any]:
        return self._get("/tools")

    def call(self, tool_name: str, **params: Any) -> Tuple[Dict[str, Any], float]:
        """Call a tool, returning (response_json, measured_wall_clock_ms)."""
        url = f"{self.base_url}/tools/{tool_name}"
        data = json.dumps(params).encode("utf-8")
        req = urllib.request.Request(
            url, data=data, headers={"Content-Type": "application/json"}, method="POST"
        )
        start = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8")
            raise RuntimeError(f"Tool call failed ({exc.code}): {detail}") from exc
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return body, elapsed_ms

    def _get(self, path: str) -> Dict[str, Any]:
        url = f"{self.base_url}{path}"
        with urllib.request.urlopen(url, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))


def _parse_key_value_params(pairs: list) -> Dict[str, Any]:
    params: Dict[str, Any] = {}
    for pair in pairs:
        if "=" not in pair:
            raise ValueError(f"Invalid --param '{pair}', expected key=value")
        key, value = pair.split("=", 1)
        # Try to interpret numbers/booleans, otherwise keep as string.
        if value.lower() in ("true", "false"):
            parsed_value: Any = value.lower() == "true"
        else:
            try:
                parsed_value = int(value)
            except ValueError:
                try:
                    parsed_value = float(value)
                except ValueError:
                    parsed_value = value
        params[key] = parsed_value
    return params


def main() -> None:
    parser = argparse.ArgumentParser(description="Client for the mock tool server.")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL, help=f"Server base URL (default: {DEFAULT_BASE_URL})")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("health", help="Check server health")
    subparsers.add_parser("list", help="List available tools and their schemas")

    call_parser = subparsers.add_parser("call", help="Call a tool")
    call_parser.add_argument("tool_name", help="Name of the tool to call")
    call_parser.add_argument("--params", default=None, help="JSON object of parameters")
    call_parser.add_argument(
        "--param", action="append", default=[], metavar="KEY=VALUE",
        help="Add a single parameter (repeatable). Ignored if --params is given.",
    )

    args = parser.parse_args()
    client = MockToolClient(args.base_url)

    if args.command == "health":
        print(json.dumps(client.health(), indent=2))
        return

    if args.command == "list":
        print(json.dumps(client.list_tools(), indent=2))
        return

    if args.command == "call":
        if args.params:
            params = json.loads(args.params)
        else:
            params = _parse_key_value_params(args.param)

        response, wall_clock_ms = client.call(args.tool_name, **params)

        print(json.dumps(response["result"], indent=2))
        print(f"\nrequest_id:      {response['request_id']}")
        print(f"server latency:  {response['latency_ms']:.3f} ms")
        print(f"wall-clock time: {wall_clock_ms:.3f} ms")


if __name__ == "__main__":
    main()
