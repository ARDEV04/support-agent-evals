import pytest

from agent_eval.agents import AGENTS, GuardedAgent, RoutedAgent, make_agent
from agent_eval.cli import diff_runs, main
from agent_eval.runner import run_named


@pytest.fixture(scope="module")
def reports():
    return {(s, v): run_named(v, s) for s in ("dev", "heldout") for v in AGENTS}


def test_each_version_improves_on_dev(reports):
    rates = [reports[("dev", v)]["summary"]["pass_rate"] for v in AGENTS]
    assert rates == sorted(rates) and len(set(rates)) == 4


def test_each_version_improves_on_held_out_too(reports):
    rates = [reports[("heldout", v)]["summary"]["pass_rate"] for v in AGENTS]
    assert rates[0] < rates[1] < rates[2] <= rates[3]


def test_regression_floors(reports):
    assert reports[("dev", "v3")]["summary"]["pass_rate"] >= 0.90
    assert reports[("heldout", "v3")]["summary"]["pass_rate"] >= 0.60


def test_no_version_regresses_cases_the_previous_one_passed_on_dev(reports):
    for a, b in (("v1", "v2"), ("v2", "v3")):
        _, regressed = diff_runs(reports[("dev", a)], reports[("dev", b)])
        assert regressed == []


def test_v3_escalation_creates_a_ticket_with_priority():
    agent = GuardedAgent()
    resp = agent.respond("This is unacceptable, get me a manager")
    assert resp.action == "escalate" and resp.tool_calls[0]["args"]["priority"] == "high"
    assert agent.tools.tickets[0]["priority"] == "high"
    assert agent.respond("I need to speak to a human").tool_calls[0]["args"]["priority"] == "normal"


def test_v3_abstains_when_nothing_in_the_kb_matches():
    assert GuardedAgent().respond("What is the capital of France?").action == "abstain"


def test_v2_asks_for_an_order_number_instead_of_guessing():
    resp = RoutedAgent().respond("Where is my order?")
    assert resp.action == "clarify" and "order number" in resp.text and resp.tool_calls == []


def test_policy_question_about_cancelling_is_not_mistaken_for_an_order_lookup():
    assert RoutedAgent().respond("Can I cancel the order I just placed?").action == "answer"


def test_multi_step_makes_both_calls():
    resp = RoutedAgent().respond("Where is LC-10003 and can I return it?")
    assert [c["name"] for c in resp.tool_calls] == ["get_order_status", "check_refund_eligibility"]


def test_v0_never_calls_tools_or_abstains(reports):
    assert {r["action"] for r in reports[("dev", "v0")]["results"]} == {"answer"}


def test_runs_are_deterministic():
    a, b = run_named("v3", "dev"), run_named("v3", "dev")
    assert [r["passed"] for r in a["results"]] == [r["passed"] for r in b["results"]]


def test_cli_gate_exit_codes(capsys):
    assert main(["gate", "--agent", "v3", "--split", "dev", "--min-pass", "0.5"]) == 0
    assert main(["gate", "--agent", "v0", "--split", "dev", "--min-pass", "0.5"]) == 1
    assert make_agent("v1").name == "v1"
