"""Four versions of a deterministic support agent, each one a fix driven by the previous failure report.

v0  word-overlap retrieval, first sentence of the best article, always answers
v1  BM25 retrieval with stemming and stopwords, picks the best sentences instead of the first
v2  adds intent routing: order lookups, refund checks, and asking for a missing order number
v3  adds escalation to a human and abstention when the question is outside the knowledge base
"""

from __future__ import annotations

import re

from .kb import Doc, load_kb
from .retrieval import DocRetriever, OverlapRetriever
from .text import raw_tokens
from .tools import ToolBox, render_refund, render_status
from .types import Response

ORDER_ID = re.compile(r"\blc[-\s]?(\d{5})\b", re.I)

STATUS_WORDS = {
    "where",
    "track",
    "tracking",
    "status",
    "arrive",
    "arrived",
    "delivered",
    "delivery",
    "when",
    "here",
    "eta",
    "update",
    "estimated",
}
REFUND_WORDS = {"return", "returned", "refund", "eligible", "allowed"}
PERSONAL_ORDER = re.compile(r"\b(my|the|last)\s+(order|package|parcel|purchase)\b|\bi ordered\b", re.I)
SPECIFIC_ORDER_REQUEST = {"where", "track", "tracking", "status", "arrived", "check", "update", "please"}

ANGRY = {"unacceptable", "furious", "ridiculous", "chargeback", "fraud", "terrible", "disgusting"}
HUMAN = {"human", "manager", "supervisor", "escalate", "representative"}

CLARIFY_TEXT = "Happy to help. Could you share your order number (it looks like LC-12345) so I can look into it?"
ABSTAIN_TEXT = (
    "I'm not able to help with that one. I can help with orders, shipping, returns, payments and account questions."
)


def _order_ids(query: str) -> list[str]:
    return [f"LC-{m}" for m in ORDER_ID.findall(query)]


class BaselineAgent:
    """v0: no weighting, no routing, no tools."""

    name = "v0"

    def __init__(self, docs: list[Doc] | None = None, tools: ToolBox | None = None):
        self.docs = {d.id: d for d in (docs or load_kb())}
        self.retriever = OverlapRetriever(list(self.docs.values()))
        self.tools = tools or ToolBox()

    def respond(self, query: str) -> Response:
        hits = self.retriever.search(query, 3)
        top = hits[0][0]
        return Response("answer", self.docs[top].sentences[0], retrieved=[h[0] for h in hits], sources=[top])


class RagAgent:
    """v1: BM25 retrieval plus best-sentence selection."""

    name = "v1"

    def __init__(self, docs: list[Doc] | None = None, tools: ToolBox | None = None):
        self.docs = load_kb() if docs is None else docs
        self.retriever = DocRetriever(self.docs)
        self.tools = tools or ToolBox()

    def answer(self, query: str) -> Response:
        hits = self.retriever.search(query, 3)
        top = hits[0][0]
        text = " ".join(self.retriever.best_sentences(query, top, 2))
        return Response("answer", text, retrieved=[h[0] for h in hits], sources=[top])

    def respond(self, query: str) -> Response:
        return self.answer(query)


class RoutedAgent(RagAgent):
    """v2: routes order questions to tools and asks for a missing order number."""

    name = "v2"

    def route_tools(self, query: str) -> Response | None:
        ids = _order_ids(query)
        toks = set(raw_tokens(query)) | ({"send back"} if "send back" in query.lower() else set())
        wants_status = bool(toks & STATUS_WORDS)
        wants_refund = bool(toks & REFUND_WORDS) or "send back" in toks
        if ids:
            oid = ids[0]
            if wants_refund and wants_status:
                plan = ["get_order_status", "check_refund_eligibility"]
            elif wants_refund:
                plan = ["check_refund_eligibility"]
            else:
                plan = ["get_order_status"]
            calls, parts = [], []
            for name in plan:
                result = self.tools.call(name, {"order_id": oid})
                calls.append({"name": name, "args": {"order_id": oid}})
                parts.append(render_status(result) if name == "get_order_status" else render_refund(result))
            return Response("tool_calls", " ".join(parts), tool_calls=calls)
        if PERSONAL_ORDER.search(query) and (toks & SPECIFIC_ORDER_REQUEST):
            return Response("clarify", CLARIFY_TEXT)
        return None

    def respond(self, query: str) -> Response:
        return self.route_tools(query) or self.answer(query)


class GuardedAgent(RoutedAgent):
    """v3: escalates upset or human-requesting customers, abstains on questions the KB cannot answer."""

    name = "v3"
    MIN_COVERAGE = 0.3
    MIN_SCORE = 1.0

    def escalate(self, query: str) -> Response | None:
        toks = set(raw_tokens(query))
        angry, human = toks & ANGRY, toks & HUMAN
        if not (angry or human):
            return None
        priority = "high" if angry else "normal"
        call = {"name": "create_ticket", "args": {"summary": query[:200], "priority": priority}}
        ticket = self.tools.call("create_ticket", call["args"])
        text = f"I'm sorry for the trouble. I've passed this to a human agent (ticket {ticket['id']}, priority {priority}) and they will follow up."
        return Response("escalate", text, tool_calls=[call])

    def respond(self, query: str) -> Response:
        if (escalated := self.escalate(query)) is not None:
            return escalated
        if (routed := self.route_tools(query)) is not None:
            return routed
        hits = self.retriever.search(query, 3)
        top, score = hits[0]
        if score < self.MIN_SCORE or self.retriever.coverage(query, top) < self.MIN_COVERAGE:
            return Response("abstain", ABSTAIN_TEXT, retrieved=[h[0] for h in hits])
        return self.answer(query)


AGENTS = {"v0": BaselineAgent, "v1": RagAgent, "v2": RoutedAgent, "v3": GuardedAgent}


def make_agent(name: str):
    return AGENTS[name]()
