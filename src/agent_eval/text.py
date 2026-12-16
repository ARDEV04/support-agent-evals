"""Tokenisation shared by retrievers and agents."""

from __future__ import annotations

import re

STOPWORDS = frozenset(
    """a an and are as at be been but by can could did do does for from get got had has have how i if in into is it
    its just me my of on or our please so that the their them then there these they this to up us was we were what
    when where which who will with would you your am any about take long many much something still need want like
    some more other also very really thing things way ways way""".split()
)

_WORD = re.compile(r"[a-z0-9$][a-z0-9$\-]*")


def raw_tokens(text: str) -> list[str]:
    """Lower-cased word tokens, nothing removed."""
    return _WORD.findall(text.lower())


def stem(word: str) -> str:
    """A deliberately light suffix stripper (enough to merge 'returns/returned/returning')."""
    if len(word) <= 4:
        return word
    for suffix in ("ing", "ed", "es", "ly", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 4:
            return word[: -len(suffix)]
    return word


def content_tokens(text: str) -> list[str]:
    """Stemmed tokens with stopwords removed."""
    return [stem(t) for t in raw_tokens(text) if t not in STOPWORDS]


# Query expansion: a handful of everyday e-commerce synonyms, appended to the query (originals are kept).
SYNONYMS = {
    "money back": "refund",
    "send back": "return",
    "sent back": "return",
    "broken": "damaged",
    "coupon": "promo",
    "dispatch": "ship",
    "internationally": "international",
    "cutoff": "before",
    "phone": "phone call",
}


def expand_query(query: str) -> str:
    q = query.lower()
    extra = [target for phrase, target in SYNONYMS.items() if phrase in q]
    return query + " " + " ".join(extra) if extra else query
