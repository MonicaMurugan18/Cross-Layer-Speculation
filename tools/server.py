"""
Mock tool server for Cross-Layer Speculation, Stage 1.

Exposes 15 deterministic mock tools over HTTP (FastAPI) with a
configurable simulated latency profile. No external network calls
are made; every response is derived deterministically from the
request parameters via a seeded RNG, so repeated calls with the
same arguments return the same result.

Run:
    python server.py --latency-profile medium --port 8000

Endpoints:
    GET  /health            -> liveness check
    GET  /tools              -> tool names + JSON schemas
    POST /tools/{tool_name}  -> execute a tool with a JSON body of params
"""

import argparse
import asyncio
import hashlib
import logging
import random
import time
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Dict, Optional, Type

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, ValidationError

# ---------------------------------------------------------------------------
# Config / logging
# ---------------------------------------------------------------------------

LATENCY_RANGES_MS = {
    "fast": (1, 5),
    "medium": (40, 80),
    "slow": (300, 800),
}

CONFIG: Dict[str, Any] = {"latency_profile": "fast"}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(message)s",
)
logger = logging.getLogger("mock_tool_server")

app = FastAPI(title="Mock Tool Server", version="0.1.0")


# ---------------------------------------------------------------------------
# Deterministic mock data helpers
# ---------------------------------------------------------------------------

def _rng(*parts: Any) -> random.Random:
    """Seeded RNG derived from the given parts, for deterministic mocks."""
    key = "|".join(str(p) for p in parts)
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
    return random.Random(int(digest[:16], 16))


def _short_hash(*parts: Any) -> str:
    key = "|".join(str(p) for p in parts)
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:8].upper()


CATEGORIES = [
    "Electronics", "Home & Kitchen", "Sports & Outdoors", "Books", "Toys",
    "Clothing", "Beauty", "Automotive", "Grocery", "Office Supplies",
]
CONDITIONS = [
    "Sunny", "Cloudy", "Rainy", "Snowy", "Windy", "Partly Cloudy", "Thunderstorms",
]
CARRIERS = ["FedEx", "UPS", "DHL", "USPS"]
ORDER_STATUSES = ["placed", "processing", "shipped", "out_for_delivery", "delivered", "cancelled"]
LOYALTY_TIERS = ["bronze", "silver", "gold", "platinum"]
ADJECTIVES = ["Premium", "Compact", "Wireless", "Portable", "Classic", "Deluxe", "Eco", "Pro", "Essential", "Ultra"]
NOUNS = ["Kit", "Set", "Device", "Bundle", "Edition", "System", "Pack", "Unit"]
FIRST_NAMES = ["Alex", "Jordan", "Taylor", "Morgan", "Casey", "Riley", "Sam", "Jamie", "Priya", "Wei", "Fatima", "Liam"]
LAST_NAMES = ["Smith", "Johnson", "Lee", "Garcia", "Chen", "Patel", "Kim", "Brown", "Nguyen", "Rossi"]
REVIEW_TEMPLATES = [
    "Works exactly as described, would buy again.",
    "Good value for the price, minor issues with packaging.",
    "Exceeded my expectations, highly recommend.",
    "Average product, nothing special but does the job.",
    "Arrived late but the item itself is great.",
]


# ---------------------------------------------------------------------------
# Request schemas
# ---------------------------------------------------------------------------

class WeatherParams(BaseModel):
    location: str
    date: Optional[str] = None


class SearchProductParams(BaseModel):
    query: str
    limit: Optional[int] = 5


class GetProductParams(BaseModel):
    product_id: str


class CheckInventoryParams(BaseModel):
    product_id: str
    warehouse: Optional[str] = "default"


class GetPriceParams(BaseModel):
    product_id: str


class SearchCustomerParams(BaseModel):
    query: str
    limit: Optional[int] = 5


class GetCustomerParams(BaseModel):
    customer_id: str


class SearchOrderParams(BaseModel):
    customer_id: Optional[str] = "any"
    status: Optional[str] = None
    limit: Optional[int] = 5


class GetOrderStatusParams(BaseModel):
    order_id: str


class CheckDeliveryParams(BaseModel):
    order_id: str


class CalculateShippingParams(BaseModel):
    destination: str
    weight_kg: float = 1.0
    method: Optional[str] = "standard"


class GetDiscountParams(BaseModel):
    customer_id: str
    product_id: Optional[str] = "any"


class SearchReviewsParams(BaseModel):
    product_id: str
    limit: Optional[int] = 3


class SearchCategoryParams(BaseModel):
    query: str
    limit: Optional[int] = 5


class CheckAvailabilityParams(BaseModel):
    product_id: str
    location: Optional[str] = "default"


# ---------------------------------------------------------------------------
# Tool handlers (pure, deterministic given params)
# ---------------------------------------------------------------------------

def tool_get_weather(p: Dict[str, Any]) -> Dict[str, Any]:
    location = p["location"]
    rng = _rng("weather", location, p.get("date") or "")
    return {
        "location": location,
        "date": p.get("date") or "today",
        "temperature_c": round(rng.uniform(-10, 40), 1),
        "condition": rng.choice(CONDITIONS),
        "humidity_pct": rng.randint(20, 95),
        "wind_speed_kmh": round(rng.uniform(0, 40), 1),
    }


def tool_search_product(p: Dict[str, Any]) -> Dict[str, Any]:
    query = p["query"]
    limit = p.get("limit") or 5
    results = []
    for i in range(limit):
        rng = _rng("product", query, i)
        results.append({
            "product_id": f"P{_short_hash('product', query, i)}",
            "name": f"{rng.choice(ADJECTIVES)} {query.title()} {rng.choice(NOUNS)}",
            "category": rng.choice(CATEGORIES),
            "price": round(rng.uniform(5, 500), 2),
        })
    return {"query": query, "count": len(results), "results": results}


def tool_get_product(p: Dict[str, Any]) -> Dict[str, Any]:
    product_id = p["product_id"]
    rng = _rng("product_detail", product_id)
    category = rng.choice(CATEGORIES)
    return {
        "product_id": product_id,
        "name": f"{rng.choice(ADJECTIVES)} {rng.choice(NOUNS)}",
        "category": category,
        "price": round(rng.uniform(5, 500), 2),
        "in_stock": rng.random() > 0.15,
        "description": (
            f"A {rng.choice(['premium', 'durable', 'compact', 'versatile', 'eco-friendly'])} "
            f"{category.lower()} product designed for everyday use."
        ),
    }


def tool_check_inventory(p: Dict[str, Any]) -> Dict[str, Any]:
    product_id = p["product_id"]
    warehouse = p.get("warehouse") or "default"
    rng = _rng("inventory", product_id, warehouse)
    quantity = rng.randint(0, 500)
    return {"product_id": product_id, "warehouse": warehouse, "quantity": quantity, "in_stock": quantity > 0}


def tool_get_price(p: Dict[str, Any]) -> Dict[str, Any]:
    product_id = p["product_id"]
    rng = _rng("price", product_id)
    return {"product_id": product_id, "price": round(rng.uniform(5, 500), 2), "currency": "USD"}


def tool_search_customer(p: Dict[str, Any]) -> Dict[str, Any]:
    query = p["query"]
    limit = p.get("limit") or 5
    results = []
    for i in range(limit):
        rng = _rng("customer", query, i)
        first, last = rng.choice(FIRST_NAMES), rng.choice(LAST_NAMES)
        results.append({
            "customer_id": f"C{_short_hash('customer', query, i)}",
            "name": f"{first} {last}",
            "email": f"{first.lower()}.{last.lower()}@example.com",
        })
    return {"query": query, "count": len(results), "results": results}


def tool_get_customer(p: Dict[str, Any]) -> Dict[str, Any]:
    customer_id = p["customer_id"]
    rng = _rng("customer_detail", customer_id)
    first, last = rng.choice(FIRST_NAMES), rng.choice(LAST_NAMES)
    return {
        "customer_id": customer_id,
        "name": f"{first} {last}",
        "email": f"{first.lower()}.{last.lower()}@example.com",
        "phone": f"+1-{rng.randint(200, 999)}-{rng.randint(200, 999)}-{rng.randint(1000, 9999)}",
        "loyalty_tier": rng.choice(LOYALTY_TIERS),
    }


def tool_search_order(p: Dict[str, Any]) -> Dict[str, Any]:
    customer_id = p.get("customer_id") or "any"
    status = p.get("status")
    limit = p.get("limit") or 5
    results = []
    for i in range(limit):
        rng = _rng("order", customer_id, status or "", i)
        results.append({
            "order_id": f"O{_short_hash('order', customer_id, i)}",
            "customer_id": customer_id,
            "status": status or rng.choice(ORDER_STATUSES),
            "total": round(rng.uniform(10, 1000), 2),
        })
    return {"customer_id": customer_id, "count": len(results), "results": results}


def tool_get_order_status(p: Dict[str, Any]) -> Dict[str, Any]:
    order_id = p["order_id"]
    rng = _rng("order_status", order_id)
    last_update = datetime.now(timezone.utc) - timedelta(hours=rng.randint(0, 72))
    return {
        "order_id": order_id,
        "status": rng.choice(ORDER_STATUSES),
        "last_update": last_update.isoformat(),
    }


def tool_check_delivery(p: Dict[str, Any]) -> Dict[str, Any]:
    order_id = p["order_id"]
    rng = _rng("delivery", order_id)
    carrier = rng.choice(CARRIERS)
    eta = (datetime.now(timezone.utc) + timedelta(days=rng.randint(1, 10))).date().isoformat()
    return {
        "order_id": order_id,
        "carrier": carrier,
        "tracking_number": f"{carrier[:2].upper()}{rng.randint(10**9, 10**10 - 1)}",
        "estimated_delivery": eta,
    }


def tool_calculate_shipping(p: Dict[str, Any]) -> Dict[str, Any]:
    destination = p["destination"]
    weight_kg = p.get("weight_kg") or 1.0
    method = p.get("method") or "standard"
    rng = _rng("shipping", destination, weight_kg, method)
    base = {"standard": 5.0, "express": 15.0, "overnight": 30.0}.get(method, 5.0)
    days = {"standard": rng.randint(4, 7), "express": rng.randint(2, 3), "overnight": 1}.get(method, rng.randint(4, 7))
    return {
        "destination": destination,
        "weight_kg": weight_kg,
        "method": method,
        "cost": round(base + weight_kg * rng.uniform(0.5, 2.0), 2),
        "currency": "USD",
        "estimated_days": days,
    }


def tool_get_discount(p: Dict[str, Any]) -> Dict[str, Any]:
    customer_id = p["customer_id"]
    product_id = p.get("product_id") or "any"
    rng = _rng("discount", customer_id, product_id)
    pct = rng.choice([0, 5, 10, 15, 20, 25])
    code = f"SAVE{pct}-{_short_hash('discount', customer_id, product_id)}" if pct > 0 else None
    return {"customer_id": customer_id, "product_id": product_id, "discount_pct": pct, "code": code}


def tool_search_reviews(p: Dict[str, Any]) -> Dict[str, Any]:
    product_id = p["product_id"]
    limit = p.get("limit") or 3
    results = []
    for i in range(limit):
        rng = _rng("review", product_id, i)
        results.append({
            "review_id": f"R{_short_hash('review', product_id, i)}",
            "product_id": product_id,
            "rating": rng.randint(1, 5),
            "author": f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)[0]}.",
            "text": rng.choice(REVIEW_TEMPLATES),
        })
    return {"product_id": product_id, "count": len(results), "results": results}


def tool_search_category(p: Dict[str, Any]) -> Dict[str, Any]:
    query = p["query"]
    limit = p.get("limit") or 5
    rng = _rng("category", query)
    matched = [c for c in CATEGORIES if query.lower() in c.lower()]
    if not matched:
        matched = rng.sample(CATEGORIES, min(limit, len(CATEGORIES)))
    matched = matched[:limit]
    return {"query": query, "count": len(matched), "results": matched}


def tool_check_availability(p: Dict[str, Any]) -> Dict[str, Any]:
    product_id = p["product_id"]
    location = p.get("location") or "default"
    rng = _rng("availability", product_id, location)
    available = rng.random() > 0.2
    quantity = rng.randint(0, 200) if available else 0
    return {"product_id": product_id, "location": location, "available": available, "quantity": quantity}


# ---------------------------------------------------------------------------
# Tool registry
# ---------------------------------------------------------------------------

class ToolEntry(BaseModel):
    model_config = {"arbitrary_types_allowed": True}
    description: str
    params_model: Type[BaseModel]
    handler: Callable[[Dict[str, Any]], Dict[str, Any]]


TOOL_REGISTRY: Dict[str, ToolEntry] = {
    "get_weather": ToolEntry(description="Get current weather for a location.", params_model=WeatherParams, handler=tool_get_weather),
    "search_product": ToolEntry(description="Search the product catalog by keyword.", params_model=SearchProductParams, handler=tool_search_product),
    "get_product": ToolEntry(description="Get details for a specific product.", params_model=GetProductParams, handler=tool_get_product),
    "check_inventory": ToolEntry(description="Check warehouse inventory for a product.", params_model=CheckInventoryParams, handler=tool_check_inventory),
    "get_price": ToolEntry(description="Get the current price of a product.", params_model=GetPriceParams, handler=tool_get_price),
    "search_customer": ToolEntry(description="Search customers by keyword.", params_model=SearchCustomerParams, handler=tool_search_customer),
    "get_customer": ToolEntry(description="Get details for a specific customer.", params_model=GetCustomerParams, handler=tool_get_customer),
    "search_order": ToolEntry(description="Search orders by customer and/or status.", params_model=SearchOrderParams, handler=tool_search_order),
    "get_order_status": ToolEntry(description="Get the status of a specific order.", params_model=GetOrderStatusParams, handler=tool_get_order_status),
    "check_delivery": ToolEntry(description="Get delivery/tracking info for an order.", params_model=CheckDeliveryParams, handler=tool_check_delivery),
    "calculate_shipping": ToolEntry(description="Calculate shipping cost and ETA.", params_model=CalculateShippingParams, handler=tool_calculate_shipping),
    "get_discount": ToolEntry(description="Get an available discount for a customer.", params_model=GetDiscountParams, handler=tool_get_discount),
    "search_reviews": ToolEntry(description="Search reviews for a product.", params_model=SearchReviewsParams, handler=tool_search_reviews),
    "search_category": ToolEntry(description="Search product categories by keyword.", params_model=SearchCategoryParams, handler=tool_search_category),
    "check_availability": ToolEntry(description="Check whether a product is available at a location.", params_model=CheckAvailabilityParams, handler=tool_check_availability),
}


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/health")
def health() -> Dict[str, Any]:
    return {"status": "ok", "latency_profile": CONFIG["latency_profile"]}


@app.get("/tools")
def list_tools() -> Dict[str, Any]:
    return {
        "tools": {
            name: {
                "description": entry.description,
                "parameters": entry.params_model.model_json_schema(),
            }
            for name, entry in TOOL_REGISTRY.items()
        }
    }


@app.post("/tools/{tool_name}")
async def call_tool(tool_name: str, request: Request) -> Dict[str, Any]:
    entry = TOOL_REGISTRY.get(tool_name)
    if entry is None:
        raise HTTPException(status_code=404, detail=f"Unknown tool: {tool_name}")

    raw_body = await request.body()
    body = {}
    if raw_body:
        try:
            body = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid JSON body: {exc}")

    try:
        parsed = entry.params_model(**body)
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail=exc.errors())

    request_id = str(uuid.uuid4())
    start_dt = datetime.now(timezone.utc)
    start_perf = time.perf_counter()

    result = entry.handler(parsed.model_dump())

    lo_ms, hi_ms = LATENCY_RANGES_MS[CONFIG["latency_profile"]]
    delay_s = random.uniform(lo_ms, hi_ms) / 1000.0
    await asyncio.sleep(delay_s)

    end_perf = time.perf_counter()
    end_dt = datetime.now(timezone.utc)
    latency_ms = (end_perf - start_perf) * 1000.0

    logger.info(
        "tool=%s request_id=%s start=%s end=%s latency_ms=%.3f",
        tool_name, request_id, start_dt.isoformat(), end_dt.isoformat(), latency_ms,
    )

    return {
        "request_id": request_id,
        "tool": tool_name,
        "latency_ms": round(latency_ms, 3),
        "result": result,
    }


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Mock tool server for LLM agent serving research.")
    parser.add_argument("--host", default="127.0.0.1", help="Host to bind to (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Port to bind to (default: 8000)")
    parser.add_argument(
        "--latency-profile",
        choices=list(LATENCY_RANGES_MS.keys()),
        default="fast",
        help="Simulated tool execution latency profile (default: fast)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    CONFIG["latency_profile"] = args.latency_profile
    logger.info(
        "Starting mock tool server on %s:%s with latency_profile=%s",
        args.host, args.port, args.latency_profile,
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
