"""Retrievers: a naive word-overlap baseline and BM25."""

from __future__ import annotations

import math
from collections import Counter

from .kb import Doc
from .text import content_tokens, expand_query, raw_tokens


class OverlapRetriever:
    """Baseline: count how many distinct query words appear in the document. No weighting."""

    def __init__(self, docs: list[Doc]):
        self.docs = docs
        self._vocab = {d.id: set(raw_tokens(d.title + " " + d.body)) for d in docs}

    def search(self, query: str, k: int = 3) -> list[tuple[str, float]]:
        q = set(raw_tokens(query))
        scored = [(d.id, float(len(q & self._vocab[d.id]))) for d in self.docs]
        return sorted(scored, key=lambda x: -x[1])[:k]


class BM25:
    """Okapi BM25 over arbitrary keyed token lists."""

    def __init__(self, items: dict[str, list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.items = items
        self.tf = {key: Counter(toks) for key, toks in items.items()}
        self.len = {key: len(toks) for key, toks in items.items()}
        self.avg = sum(self.len.values()) / max(len(items), 1)
        df: Counter[str] = Counter()
        for counts in self.tf.values():
            df.update(counts.keys())
        n = len(items)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def score(self, query_tokens: list[str], key: str) -> float:
        tf, dl = self.tf[key], self.len[key]
        total = 0.0
        for t in set(query_tokens):
            f = tf.get(t, 0)
            if f:
                total += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / self.avg))
        return total

    def search(self, query_tokens: list[str], k: int = 3, only: set[str] | None = None) -> list[tuple[str, float]]:
        keys = [key for key in self.items if only is None or key in only]
        return sorted(((key, self.score(query_tokens, key)) for key in keys), key=lambda x: -x[1])[:k]


class DocRetriever:
    """BM25 over articles (the title counts double) plus sentence selection inside an article."""

    def __init__(self, docs: list[Doc]):
        self.docs = {d.id: d for d in docs}
        self.doc_index = BM25({d.id: content_tokens(d.title) * 2 + content_tokens(d.body) for d in docs})
        self.sent_index = BM25({f"{d.id}#{i}": content_tokens(s) for d in docs for i, s in enumerate(d.sentences)})
        self.doc_vocab = {d.id: set(content_tokens(d.title + " " + d.body)) for d in docs}

    def search(self, query: str, k: int = 3) -> list[tuple[str, float]]:
        return self.doc_index.search(content_tokens(expand_query(query)), k)

    def best_sentences(self, query: str, doc_id: str, n: int = 2) -> list[str]:
        keys = {f"{doc_id}#{i}" for i in range(len(self.docs[doc_id].sentences))}
        ranked = self.sent_index.search(content_tokens(expand_query(query)), n, only=keys)
        chosen = sorted(int(key.split("#")[1]) for key, score in ranked if score > 0)
        sentences = self.docs[doc_id].sentences
        return [sentences[i] for i in chosen] or [sentences[0]]

    def coverage(self, query: str, doc_id: str) -> float:
        """Share of the query's content words that appear in the article."""
        toks = set(content_tokens(expand_query(query)))
        return len(toks & self.doc_vocab[doc_id]) / len(toks) if toks else 0.0
