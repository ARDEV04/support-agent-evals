"""The tools an agent may call, backed by a small mock order database."""

from __future__ import annotations

import json
from datetime import date
from typing import Any

from .kb import DATA_DIR

TOOL_SPECS = [
    {
        "name": "get_order_status",
        "description": "Look up the status and delivery estimate of an order.",
        "args": {"order_id": "string, like LC-10001"},
    },
    {
        "name": "check_refund_eligibility",
        "description": "Check whether an order can still be returned for a refund.",
        "args": {"order_id": "string, like LC-10001"},
    },
    {
        "name": "create_ticket",
        "description": "Hand the conversation to a human agent.",
        "args": {"summary": "string", "priority": "'normal' or 'high'"},
    },
]


class ToolBox:
    def __init__(self, path: str | None = None):
        data = json.loads(open(path or DATA_DIR / "orders.json").read())
        self.today = date.fromisoformat(data["today"])
        self.window = data["return_window_days"]
        self.orders: dict[str, dict[str, Any]] = data["orders"]
        self.tickets: list[dict[str, str]] = []

    def call(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        fn = {
            "get_order_status": self.get_order_status,
            "check_refund_eligibility": self.check_refund_eligibility,
            "create_ticket": self.create_ticket,
        }.get(name)
        if fn is None:
            return {"error": f"unknown tool {name}"}
        try:
            return fn(**args)
        except TypeError as exc:
            return {"error": f"bad arguments: {exc}"}

    def get_order_status(self, order_id: str) -> dict[str, Any]:
        order = self.orders.get(order_id.upper())
        if order is None:
            return {"order_id": order_id.upper(), "error": "not_found"}
        return {"order_id": order_id.upper(), **{k: order[k] for k in ("status", "carrier", "eta", "delivered_on")}}

    def check_refund_eligibility(self, order_id: str) -> dict[str, Any]:
        order = self.orders.get(order_id.upper())
        if order is None:
            return {"order_id": order_id.upper(), "error": "not_found"}
        base = {"order_id": order_id.upper(), "window_days": self.window}
        if order["status"] == "cancelled":
            return {**base, "eligible": False, "reason": "the order was cancelled"}
        if order["delivered_on"] is None:
            return {**base, "eligible": False, "reason": "the order has not been delivered yet"}
        if order["final_sale"]:
            return {**base, "eligible": False, "reason": "it is a final sale item"}
        days = (self.today - date.fromisoformat(order["delivered_on"])).days
        if days > self.window:
            return {
                **base,
                "eligible": False,
                "days_since_delivery": days,
                "reason": f"the {self.window} day return window has passed",
            }
        return {
            **base,
            "eligible": True,
            "days_since_delivery": days,
            "reason": f"delivered {days} days ago, within the {self.window} day window",
        }

    def create_ticket(self, summary: str, priority: str = "normal") -> dict[str, Any]:
        ticket = {"id": f"T-{len(self.tickets) + 1:04d}", "summary": summary, "priority": priority}
        self.tickets.append(ticket)
        return ticket


def render_status(r: dict[str, Any]) -> str:
    if "error" in r:
        return f"I couldn't find order {r['order_id']}. Please double-check the order number."
    status = r["status"].replace("_", " ")
    if r["status"] == "delivered":
        return f"Order {r['order_id']} was delivered on {r['delivered_on']}."
    if r["status"] == "cancelled":
        return f"Order {r['order_id']} was cancelled."
    carrier = f" via {r['carrier']}" if r["carrier"] else ""
    return f"Order {r['order_id']} is {status}{carrier}. Expected delivery: {r['eta']}."


def render_refund(r: dict[str, Any]) -> str:
    if "error" in r:
        return f"I couldn't find order {r['order_id']}. Please double-check the order number."
    if r["eligible"]:
        return f"Order {r['order_id']} is eligible for a return: {r['reason']}."
    return f"Order {r['order_id']} is not eligible for a return because {r['reason']}."
