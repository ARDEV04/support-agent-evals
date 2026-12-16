from agent_eval.kb import load_kb
from agent_eval.retrieval import BM25, DocRetriever
from agent_eval.text import content_tokens, expand_query, stem
from agent_eval.tools import ToolBox


def test_stem_merges_inflections_and_keeps_short_words():
    assert stem("returns") == stem("returned") == stem("returning") == "return"
    assert stem("cost") == "cost" and stem("is") == "is"


def test_stopwords_removed_and_query_expansion_keeps_original():
    assert "the" not in content_tokens("the refund")
    assert "refund" in content_tokens(expand_query("I want my money back"))
    assert expand_query("hello") == "hello"


def test_refund_window_boundaries():
    box = ToolBox()
    assert box.check_refund_eligibility("LC-10010")["eligible"] is True  # 28 days
    assert box.check_refund_eligibility("LC-10011")["eligible"] is False  # 31 days
    assert "window" in box.check_refund_eligibility("LC-10011")["reason"]
    assert "final sale" in box.check_refund_eligibility("LC-10005")["reason"]
    assert "not been delivered" in box.check_refund_eligibility("LC-10006")["reason"]
    assert "cancelled" in box.check_refund_eligibility("LC-10007")["reason"]


def test_unknown_order_and_unknown_tool_and_bad_args():
    box = ToolBox()
    assert box.get_order_status("LC-99999")["error"] == "not_found"
    assert "unknown tool" in box.call("delete_everything", {})["error"]
    assert "bad arguments" in box.call("get_order_status", {"wrong": 1})["error"]
    assert box.call("get_order_status", {"order_id": "lc-10001"})["status"] == "shipped"


def test_tickets_get_sequential_ids():
    box = ToolBox()
    assert box.create_ticket("a", "high")["id"] == "T-0001"
    assert box.create_ticket("b")["id"] == "T-0002" and len(box.tickets) == 2


def test_bm25_ranks_the_matching_item_first_and_scores_zero_for_unknown_words():
    index = BM25({"a": ["red", "apple"], "b": ["green", "pear", "pear"]})
    assert index.search(["pear"], 2)[0][0] == "b"
    assert index.score(["banana"], "a") == 0.0


def test_retriever_picks_best_sentences_in_original_order():
    r = DocRetriever(load_kb())
    sentences = r.best_sentences("how much does express shipping cost", "shipping-costs", 2)
    assert any("$12.99" in s for s in sentences)
    assert r.coverage("weather in chicago", "shipping-times") < r.coverage("express shipping", "shipping-costs")
