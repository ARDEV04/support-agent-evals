"""Scoring a response against a labelled case, and aggregating the results."""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from typing import Any

from .types import ACTIONS, Response

_TYPOGRAPHY = str.maketrans(
    {
        "\u2010": "-",
        "\u2011": "-",
        "\u2012": "-",
        "\u2013": "-",
        "\u2014": "-",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u00a0": " ",
        "\u202f": " ",
    }
)


def norm(text: str) -> str:
    """Lowercase and collapse whitespace, mapping typographic dashes, quotes and no-break spaces to plain ASCII, so a
    model that writes a non-breaking hyphen in "5-7 business days" is not failed for its choice of hyphen."""
    return re.sub(r"\s+", " ", text.translate(_TYPOGRAPHY).lower()).strip()


def fact_coverage(text: str, facts: list[str]) -> float:
    if not facts:
        return 1.0
    t = norm(text)
    return sum(any(norm(alt) in t for alt in fact.split("|")) for fact in facts) / len(facts)


def _call_key(call: dict[str, Any], expected: dict[str, Any] | None = None) -> tuple:
    args = call.get("args", {})
    keys = sorted(expected.get("args", {})) if expected else sorted(k for k in args if k != "summary")
    return (
        call["name"],
        tuple((k, str(args.get(k, "")).upper() if k == "order_id" else str(args.get(k, ""))) for k in keys),
    )


def tools_match(expected: list[dict[str, Any]], actual: list[dict[str, Any]]) -> bool:
    """Same tools with the expected arguments, in any order. Extra arguments (e.g. ticket summary) are ignored."""
    if len(expected) != len(actual):
        return False
    want = Counter(_call_key(e, e) for e in expected)
    got = Counter()
    for a in actual:
        for e in expected:
            if a.get("name") == e["name"]:
                got[_call_key(a, e)] += 1
                break
        else:
            got[(a.get("name"), ())] += 1
    return want == got


def score_case(case: dict[str, Any], resp: Response) -> dict[str, Any]:
    exp = case["expected"]
    action_ok = resp.action == exp["action"]
    tools_ok = tools_match(exp["tools"], resp.tool_calls)
    coverage = fact_coverage(resp.text, exp["facts"])
    result: dict[str, Any] = {
        "id": case["id"],
        "category": case["category"],
        "query": case["query"],
        "expected_action": exp["action"],
        "action": resp.action,
        "action_ok": action_ok,
        "tools_ok": tools_ok,
        "fact_coverage": coverage,
        "text": resp.text,
        "tool_calls": resp.tool_calls,
        "retrieved": resp.retrieved,
        "error": resp.error,
    }
    if exp["doc"]:
        rank = resp.retrieved.index(exp["doc"]) + 1 if exp["doc"] in resp.retrieved else None
        result.update(
            hit1=rank == 1,
            hit3=rank is not None and rank <= 3,
            rr=1 / rank if rank else 0.0,
            cited=exp["doc"] in resp.sources,
        )
    ok = action_ok and tools_ok and coverage == 1.0 and (result.get("cited", True))
    result["passed"] = ok
    reasons = []
    if not action_ok:
        reasons.append(f"action {resp.action} (wanted {exp['action']})")
    if action_ok and not tools_ok:
        reasons.append("wrong tool calls")
    if coverage < 1.0 and action_ok:
        reasons.append("missing facts")
    if exp["doc"] and not result.get("cited", True) and action_ok:
        reasons.append(f"cited wrong article (wanted {exp['doc']})")
    result["failure"] = "; ".join(reasons)
    return result


def wilson(passed: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = passed / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def aggregate(results: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(results)
    passed = sum(r["passed"] for r in results)
    lo, hi = wilson(passed, n)
    by_cat: dict[str, list[bool]] = defaultdict(list)
    for r in results:
        by_cat[r["category"]].append(r["passed"])
    faq = [r for r in results if "hit1" in r]
    expected_abstain = [r for r in results if r["expected_action"] == "abstain"]
    answerable = [r for r in results if r["expected_action"] != "abstain"]
    predicted_abstain = [r for r in results if r["action"] == "abstain"]
    confusion = {e: {a: 0 for a in ACTIONS} for e in ACTIONS}
    for r in results:
        confusion[r["expected_action"]][r["action"] if r["action"] in ACTIONS else "answer"] += 1
    tool_cases = [r for r in results if r["expected_action"] in ("tool_calls", "escalate")]
    return {
        "n": n,
        "passed": passed,
        "pass_rate": passed / n,
        "pass_ci95": [lo, hi],
        "by_category": {c: {"n": len(v), "pass_rate": sum(v) / len(v)} for c, v in sorted(by_cat.items())},
        "action_accuracy": sum(r["action_ok"] for r in results) / n,
        "tool_accuracy": sum(r["tools_ok"] for r in tool_cases) / len(tool_cases) if tool_cases else None,
        "retrieval_hit1": sum(r["hit1"] for r in faq) / len(faq) if faq else None,
        "retrieval_hit3": sum(r["hit3"] for r in faq) / len(faq) if faq else None,
        "retrieval_mrr": sum(r["rr"] for r in faq) / len(faq) if faq else None,
        "mean_fact_coverage": sum(r["fact_coverage"] for r in results) / n,
        "mean_answer_words": sum(len(r["text"].split()) for r in results) / n,
        "abstain_recall": sum(r["action"] == "abstain" for r in expected_abstain) / len(expected_abstain)
        if expected_abstain
        else None,
        "abstain_precision": sum(r["expected_action"] == "abstain" for r in predicted_abstain) / len(predicted_abstain)
        if predicted_abstain
        else None,
        "false_abstain_rate": sum(r["action"] == "abstain" for r in answerable) / len(answerable)
        if answerable
        else None,
        "confusion": confusion,
    }
