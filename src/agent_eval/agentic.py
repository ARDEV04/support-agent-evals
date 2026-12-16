"""An agentic ticket-resolution agent: the model decides, step by step, what to look up before it answers.

Unlike `LLMAgent` (one retrieval up front, at most one round of tools), this agent runs a loop. Each turn the model
returns ONE JSON object, either a tool request or a final decision:

    {"type": "tool", "name": "search_kb", "args": {"query": "..."}}
    {"type": "final", "action": "answer|tool_calls|clarify|abstain|escalate", "answer": "...", "sources": ["article-id"]}

Tools: search_kb (the knowledge base) plus the order tools in `tools.py`. The loop is bounded (`max_steps`), repeated
identical calls are answered from a cache rather than re-run, and a reply that is not valid JSON gets one repair
attempt before the case is scored as a failure. Only the order/ticket calls are reported to the scorer as
`tool_calls`; search_kb is retrieval, and its results fill `Response.retrieved`.

    python -m agent_eval run --agent agentic --split dev
"""

from __future__ import annotations

import json
from typing import Any

from .kb import load_kb
from .llm import BackendError, OpenAICompatibleBackend, parse_json
from .retrieval import DocRetriever
from .tools import TOOL_SPECS, ToolBox
from .types import ACTIONS, Response

SEARCH_SPEC = {
    "name": "search_kb",
    "description": "Search the help-centre articles. Returns the best matches with their full text.",
    "args": {"query": "string"},
}

SYSTEM = """You are a customer support agent for an online store. Resolve the customer's message by working in steps.
Each turn reply with ONE JSON object and nothing else, either a tool request:
  {"type": "tool", "name": "<tool>", "args": {...}}
or your final decision:
  {"type": "final", "action": "answer" | "tool_calls" | "clarify" | "abstain" | "escalate",
   "answer": "text for the customer", "sources": ["article ids you used"]}
Rules:
- For policy or how-to questions, call search_kb first and answer ONLY from the articles; cite their ids in "sources".
- For questions about a specific order (ids look like LC-12345) call get_order_status and/or check_refund_eligibility,
  then finish with action "tool_calls" and an answer based on the tool results. Never guess an order id or status.
- If the customer refers to their order without giving an id, finish with action "clarify" and ask for it. Call no tools.
- If the question is outside orders, shipping, returns, payments, accounts and the store's policies, finish with "abstain"
  and politely decline. Do not search for it.
- If the customer is upset or asks for a human, call create_ticket (priority "high" if angry or threatening legal action,
  otherwise "normal") and finish with action "escalate".
- If the knowledge base does not contain the answer, say so (action "abstain") rather than inventing one.
Tools: """ + json.dumps([SEARCH_SPEC, *TOOL_SPECS])

REPORTED_TOOLS = {spec["name"] for spec in TOOL_SPECS}


class AgenticAgent:
    name = "agentic"

    def __init__(self, backend: Any | None = None, tools: ToolBox | None = None, max_steps: int = 6):
        self.backend = backend or OpenAICompatibleBackend()
        self.tools = tools or ToolBox()
        self.max_steps = max_steps
        docs = load_kb()
        self.docs = {d.id: d for d in docs}
        self.retriever = DocRetriever(docs)

    def _search(self, query: str, retrieved: list[str]) -> dict[str, Any]:
        hits = self.retriever.search(str(query), 3)
        for doc_id, _ in hits:
            if doc_id not in retrieved:
                retrieved.append(doc_id)
        return {"articles": [{"id": i, "title": self.docs[i].title, "text": self.docs[i].body} for i, _ in hits]}

    def respond(self, query: str) -> Response:
        messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": f"Customer: {query}"}]
        retrieved: list[str] = []
        calls: list[dict[str, Any]] = []
        cache: dict[str, dict[str, Any]] = {}
        repaired = False
        try:
            for _ in range(self.max_steps):
                raw = self.backend.chat(messages)
                try:
                    step = parse_json(raw)
                except ValueError:
                    if repaired:
                        raise
                    repaired = True
                    messages += [
                        {"role": "assistant", "content": raw},
                        {
                            "role": "user",
                            "content": "That was not a single valid JSON object. Reply again with only JSON.",
                        },
                    ]
                    continue
                if step.get("type") == "final" or "action" in step and "name" not in step:
                    return self._finish(step, calls, retrieved)
                name, args = step.get("name"), step.get("args") or {}
                if not isinstance(name, str) or not isinstance(args, dict):
                    raise ValueError(f"malformed tool request: {step!r}")
                key = json.dumps([name, args], sort_keys=True)
                if key in cache:
                    result = {**cache[key], "note": "you already made this call; use the result above"}
                else:
                    if name == "search_kb":
                        result = self._search(args.get("query", ""), retrieved)
                    else:
                        result = self.tools.call(name, args)
                        if name in REPORTED_TOOLS:
                            calls.append({"name": name, "args": args})
                    cache[key] = result
                messages += [
                    {"role": "assistant", "content": json.dumps(step)},
                    {"role": "user", "content": "Tool result: " + json.dumps(result)},
                ]
            raise ValueError(f"no final answer after {self.max_steps} steps")
        except (BackendError, ValueError, json.JSONDecodeError) as exc:
            return Response("invalid", "", tool_calls=calls, retrieved=retrieved, error=str(exc))

    @staticmethod
    def _finish(step: dict[str, Any], calls: list[dict[str, Any]], retrieved: list[str]) -> Response:
        action = step.get("action")
        if action not in ACTIONS:
            raise ValueError(f"unknown action {action!r}")
        sources = [s for s in step.get("sources") or [] if isinstance(s, str)]
        return Response(action, str(step.get("answer") or ""), tool_calls=calls, retrieved=retrieved, sources=sources)
