import pytest

from agent_eval.agents import ABSTAIN_TEXT
from agent_eval.metrics import fact_coverage, score_case, tools_match, wilson
from agent_eval.runner import load_cases, run
from agent_eval.tools import ToolBox, render_refund, render_status
from agent_eval.types import Response


class Oracle:
    """Answers every case perfectly by reading the label. Used to prove the scorer accepts correct behaviour."""

    name = "oracle"

    def __init__(self):
        self.by_query = {c["query"]: c for c in load_cases("all")}

    def respond(self, query):
        exp = self.by_query[query]["expected"]
        text = " ".join(f.split("|")[0] for f in exp["facts"]) or "ok"
        calls = [{"name": t["name"], "args": dict(t["args"])} for t in exp["tools"]]
        return Response(
            exp["action"],
            text,
            tool_calls=calls,
            retrieved=[exp["doc"]] if exp["doc"] else [],
            sources=[exp["doc"]] if exp["doc"] else [],
        )


class Always:
    def __init__(self, action, text=""):
        self.name, self.action, self.text = "always-" + action, action, text

    def respond(self, query):
        return Response(self.action, self.text)


def test_oracle_scores_perfectly():
    rep = run(Oracle(), "all")
    assert rep["summary"]["pass_rate"] == 1.0


def test_always_abstain_only_passes_out_of_scope_cases():
    rep = run(Always("abstain", ABSTAIN_TEXT), "all")
    cats = rep["summary"]["by_category"]
    assert cats["out_of_scope"]["pass_rate"] == 1.0
    assert all(v["pass_rate"] == 0.0 for c, v in cats.items() if c != "out_of_scope")
    assert rep["summary"]["false_abstain_rate"] == 1.0


def test_always_answer_with_no_text_scores_zero():
    assert run(Always("answer"), "all")["summary"]["passed"] == 0


def test_fact_alternatives_and_case_insensitivity():
    assert fact_coverage("You have 30 Days to return it", ["30 days"]) == 1.0
    assert fact_coverage("thirty days", ["30 days|thirty days"]) == 1.0
    assert fact_coverage("nothing here", ["30 days", "refund"]) == 0.0
    assert fact_coverage("refund only", ["30 days", "refund"]) == 0.5


def test_tools_match_ignores_order_and_summary_but_not_arguments():
    want = [
        {"name": "get_order_status", "args": {"order_id": "LC-10001"}},
        {"name": "check_refund_eligibility", "args": {"order_id": "LC-10001"}},
    ]
    assert tools_match(want, list(reversed(want)))
    assert not tools_match(want, want[:1])
    assert not tools_match(want, want + [{"name": "create_ticket", "args": {}}])
    assert not tools_match(want[:1], [{"name": "get_order_status", "args": {"order_id": "LC-10002"}}])
    ticket = [{"name": "create_ticket", "args": {"priority": "high"}}]
    assert tools_match(ticket, [{"name": "create_ticket", "args": {"priority": "high", "summary": "anything"}}])
    assert not tools_match(ticket, [{"name": "create_ticket", "args": {"priority": "normal", "summary": "x"}}])


def test_order_id_comparison_is_case_insensitive():
    assert tools_match(
        [{"name": "get_order_status", "args": {"order_id": "LC-10001"}}],
        [{"name": "get_order_status", "args": {"order_id": "lc-10001"}}],
    )


def test_wrong_citation_fails_a_faq_case_even_with_right_text():
    case = next(c for c in load_cases("all") if c["category"] == "faq")
    exp = case["expected"]
    text = " ".join(exp["facts"])
    good = score_case(case, Response("answer", text, retrieved=[exp["doc"]], sources=[exp["doc"]]))
    bad = score_case(case, Response("answer", text, retrieved=["warranty", exp["doc"]], sources=["warranty"]))
    assert good["passed"] and good["hit1"]
    assert not bad["passed"] and not bad["hit1"] and bad["hit3"] and bad["rr"] == 0.5


def test_wilson_interval_behaves():
    lo, hi = wilson(50, 100)
    assert lo < 0.5 < hi and 0.39 < lo and hi < 0.61
    assert wilson(0, 0) == (0.0, 0.0)
    assert wilson(100, 100)[1] == pytest.approx(1.0)


def test_aggregate_confusion_matrix_counts_every_case():
    rep = run(Always("answer", "x"), "dev")
    total = sum(sum(row.values()) for row in rep["summary"]["confusion"].values())
    assert total == rep["summary"]["n"]


def test_tool_rendering_mentions_the_facts_the_labels_expect():
    box = ToolBox()
    assert "2026-12-12" in render_status(box.get_order_status("LC-10001"))
    assert "not eligible" in render_refund(box.check_refund_eligibility("LC-10011"))
    assert "couldn't find" in render_status(box.get_order_status("LC-99999"))


class Sabotaged(Oracle):
    """Oracle with one thing removed, to prove that each part of the scorer actually matters."""

    def __init__(self, drop):
        super().__init__()
        self.drop = drop

    def respond(self, query):
        resp = super().respond(query)
        if self.drop == "facts":
            resp.text = "ok"
        elif self.drop == "tools":
            resp.tool_calls = []
        elif self.drop == "citation":
            resp.sources = []
        elif self.drop == "action":
            resp.action = "answer"
        return resp


@pytest.mark.parametrize("drop", ["facts", "tools", "citation", "action"])
def test_each_scoring_component_is_enforced(drop):
    cases = load_cases("all")
    affected = {
        "facts": sum(1 for c in cases if c["expected"]["facts"] and c["expected"]["facts"] != ["ok"]),
        "tools": sum(1 for c in cases if c["expected"]["tools"]),
        "citation": sum(1 for c in cases if c["expected"]["doc"]),
        "action": sum(1 for c in cases if c["expected"]["action"] != "answer"),
    }[drop]
    rep = run(Sabotaged(drop), "all")
    assert rep["summary"]["passed"] == len(cases) - affected, drop


def test_typographic_dashes_quotes_and_spaces_do_not_fail_a_fact():
    from agent_eval.metrics import fact_coverage

    assert fact_coverage("Refunds take 5\u20117 business days", ["5-7 business days"]) == 1.0
    assert fact_coverage("a 1\u2011year warranty", ["1-year"]) == 1.0
    assert fact_coverage("we don\u2019t refund", ["don't"]) == 1.0
    assert fact_coverage("Premium\u00a0members only", ["premium members only"]) == 1.0
    assert fact_coverage("7 business days", ["5-7 business days"]) == 0.0  # still an exact check
