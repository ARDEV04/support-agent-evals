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
- For ANY question about the store's policies, products or how things work, call search_kb first (even if you think you
  know the answer) and answer ONLY from the article text, using its own wording; cite the article ids in "sources".
  General policy questions are answered from the articles even when they say "my order" or "my item"; ask for an order
  number only when the customer wants something done or looked up on their specific order.
- For questions about a specific order (ids look like LC-12345) call get_order_status and/or check_refund_eligibility,
  then finish with action "tool_calls" and an answer based on the tool results. Never guess an order id or status.
- If the customer refers to their order without giving an id, finish with action "clarify" and ask for it. Call no tools.
- If the question is clearly unrelated to the store (weather, poems, general knowledge, product recommendations), finish
  with "abstain" and politely decline.
- If the customer is upset or asks for a human, call create_ticket (priority "high" if angry or threatening legal action,
  otherwise "normal") and finish with action "escalate".
- Abstain on a store-related question only AFTER search_kb returned nothing relevant (try a differently worded query
  first). Never state facts that are not in the articles.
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
        nudged = False
        try:
            for step_no in range(self.max_steps):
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
                if step.get("type") in ACTIONS and "action" not in step:  # {"type": "clarify", ...} as a final answer
                    step = {**step, "action": step["type"], "type": "final"}
                if step.get("type") == "final" or "action" in step and "name" not in step:
                    if step.get("action") in ("answer", "abstain") and not retrieved and not nudged:
                        nudged = True  # models love to answer policy questions from memory; make them read the articles
                        messages += [
                            {"role": "assistant", "content": json.dumps(step)},
                            {
                                "role": "user",
                                "content": "You have not searched the knowledge base. If this is a store-related question, call "
                                "search_kb first, then answer using only the article text and cite its id in "
                                "sources. If it is truly unrelated to the store, repeat your final decision.",
                            },
                        ]
                        continue
                    return self._finish(step, calls, retrieved)
                name, args = step.get("name"), step.get("args") or step.get("arguments") or {}
                if not isinstance(name, str) or not isinstance(args, dict):
                    raise ValueError(f"malformed tool request: {step!r}")
                key = json.dumps([name, args], sort_keys=True)
                if key in cache:
                    result = {
                        **cache[key],
                        "note": "You already made this exact call. Do not repeat it: reply now with your final JSON "
                        '{"type": "final", ...} using the result.',
                    }
                else:
                    if name == "search_kb":
                        result = self._search(args.get("query", ""), retrieved)
                    else:
                        result = self.tools.call(name, args)
                        if name in REPORTED_TOOLS:
                            calls.append({"name": name, "args": args})
                    cache[key] = result
                follow_up = "Tool result: " + json.dumps(result)
                if step_no == self.max_steps - 2:
                    follow_up += (
                        '\nThis is your last step. Reply now with your final decision as {"type": "final", "action": ..., '
                        '"answer": ..., "sources": [...]}; no more tool calls.'
                    )
                messages += [{"role": "assistant", "content": json.dumps(step)}, {"role": "user", "content": follow_up}]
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
