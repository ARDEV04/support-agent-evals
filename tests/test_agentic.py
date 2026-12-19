import json

from agent_eval.agentic import AgenticAgent
from agent_eval.runner import load_cases, run


class Scripted:
    def __init__(self, replies):
        self.replies, self.seen = list(replies), []

    def chat(self, messages):
        self.seen.append(messages)
        return self.replies.pop(0)


def tool(name, **args):
    return json.dumps({"type": "tool", "name": name, "args": args})


def final(action, answer="ok", sources=()):
    return json.dumps({"type": "final", "action": action, "answer": answer, "sources": list(sources)})


def test_search_then_answer_records_retrieval_and_hides_search_from_tool_calls():
    backend = Scripted([tool("search_kb", query="return window days"), final("answer", "30 days", ["returns-policy"])])
    resp = AgenticAgent(backend).respond("How long do I have to return something?")
    assert resp.action == "answer" and resp.tool_calls == [] and resp.sources == ["returns-policy"]
    assert resp.retrieved[0] == "returns-policy"
    assert "Returns policy" in backend.seen[-1][-1]["content"]  # search result reached the model


def test_multi_step_order_tools_are_reported_and_results_fed_back():
    backend = Scripted(
        [
            tool("get_order_status", order_id="LC-10001"),
            tool("check_refund_eligibility", order_id="LC-10001"),
            final("tool_calls", "shipped, not yet returnable"),
        ]
    )
    resp = AgenticAgent(backend).respond("Where is LC-10001 and can I return it?")
    assert [c["name"] for c in resp.tool_calls] == ["get_order_status", "check_refund_eligibility"]
    assert any("UPS" in m["content"] for m in backend.seen[-1])  # first tool result stayed in context


def test_escalation_opens_a_ticket():
    agent = AgenticAgent(Scripted([tool("create_ticket", summary="angry", priority="high"), final("escalate")]))
    resp = agent.respond("This is a scam")
    assert resp.action == "escalate" and agent.tools.tickets[0]["priority"] == "high"


def test_repeated_call_is_served_from_cache_not_rerun():
    call = tool("create_ticket", summary="x", priority="normal")
    agent = AgenticAgent(Scripted([call, call, final("escalate")]))
    resp = agent.respond("human please")
    assert len(agent.tools.tickets) == 1 and len(resp.tool_calls) == 1


def test_step_limit_and_bad_output_score_as_failures_not_crashes():
    looping = AgenticAgent(Scripted([tool("search_kb", query=str(i)) for i in range(10)]), max_steps=3)
    resp = looping.respond("x")
    assert resp.action == "invalid" and "no final answer" in resp.error
    assert AgenticAgent(Scripted(["nope", "still nope"])).respond("x").action == "invalid"
    assert AgenticAgent(Scripted([final("dance")])).respond("x").action == "invalid"


def test_one_repair_attempt_for_malformed_json():
    backend = Scripted(["not json", final("clarify", "Order number?")])
    assert AgenticAgent(backend).respond("Where is my order?").action == "clarify"


def test_full_run_through_the_harness():
    cases = load_cases("dev")[:2]
    replies = []
    for c in cases:
        replies += [
            tool("search_kb", query=c["query"]),
            final("answer", " ".join(c["expected"]["facts"]), [c["expected"]["doc"]]),
        ]
    rep = run(AgenticAgent(Scripted(replies)), cases=cases)
    assert rep["summary"]["passed"] == 2


def test_answer_without_searching_is_pushed_back_once():
    backend = Scripted(
        [
            final("answer", "free over $50 (invented)"),
            tool("search_kb", query="free shipping"),
            final("answer", "see article", ["shipping-costs"]),
        ]
    )
    resp = AgenticAgent(backend).respond("Is shipping free?")
    assert resp.retrieved and resp.sources == ["shipping-costs"] and resp.text == "see article"
    assert any("not searched" in m["content"] for m in backend.seen[-1])


def test_pushback_happens_only_once():
    resp = AgenticAgent(Scripted([final("answer", "a"), final("answer", "b")])).respond("hi")
    assert resp.text == "b"  # second attempt is accepted rather than looping forever


def test_near_miss_formats_are_accepted():
    backend = Scripted(
        [
            json.dumps({"name": "get_order_status", "arguments": {"order_id": "LC-10001"}}),
            json.dumps({"type": "clarify", "answer": "Which order?"}),
        ]
    )
    resp = AgenticAgent(backend).respond("Where is LC-10001?")
    assert resp.action == "clarify" and resp.tool_calls == [
        {"name": "get_order_status", "args": {"order_id": "LC-10001"}}
    ]


def test_last_step_is_told_to_finish():
    backend = Scripted([tool("search_kb", query="a"), tool("search_kb", query="b"), final("answer", "done", ["x"])])
    AgenticAgent(backend, max_steps=3).respond("q")
    assert any("last step" in m["content"] for m in backend.seen[-1])
