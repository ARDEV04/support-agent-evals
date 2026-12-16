import json

from agent_eval.kb import DATA_DIR, load_kb
from agent_eval.metrics import norm
from agent_eval.runner import load_cases
from agent_eval.types import ACTIONS

KB = {d.id: d for d in load_kb()}
ORDERS = json.loads((DATA_DIR / "orders.json").read_text())["orders"]


def test_case_ids_unique_and_splits_sized():
    cases = load_cases("all")
    assert len({c["id"] for c in cases}) == len(cases) == 100
    assert len(load_cases("dev")) == 60 and len(load_cases("heldout")) == 40


def test_every_category_present_in_both_splits():
    for split in ("dev", "heldout"):
        cats = {c["category"] for c in load_cases(split)}
        assert cats == {"faq", "order_status", "refund_check", "escalate", "out_of_scope", "clarify", "multi_step"}


def test_expected_actions_are_valid_and_consistent():
    for c in load_cases("all"):
        exp = c["expected"]
        assert exp["action"] in ACTIONS
        assert bool(exp["tools"]) == (exp["action"] in ("tool_calls", "escalate")), c["id"]
        assert (exp["doc"] is not None) == (c["category"] == "faq"), c["id"]


def test_faq_facts_really_appear_in_the_labelled_article():
    for c in load_cases("all"):
        if c["expected"]["doc"]:
            text = norm(KB[c["expected"]["doc"]].title + " " + KB[c["expected"]["doc"]].body)
            for fact in c["expected"]["facts"]:
                assert norm(fact) in text, (c["id"], fact)


def test_labelled_order_ids_exist_except_the_deliberate_unknown_one():
    unknown = []
    for c in load_cases("all"):
        for call in c["expected"]["tools"]:
            oid = call["args"].get("order_id")
            if oid and oid not in ORDERS:
                unknown.append(c["id"])
    assert len(unknown) == 1


def test_no_query_is_duplicated_across_splits():
    queries = [c["query"].lower() for c in load_cases("all")]
    assert len(set(queries)) == len(queries)
