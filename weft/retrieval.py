"""
WEFT Layer 1b — Retrieval memory (associative recall).

A BM25 index over raw observed documents. Weights (IDF, length norm) are
statistics of the raw data, not learned parameters. Used to retrieve
analogous past observations and to bias multiple-choice scoring by
majority evidence among nearest neighbours.
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from typing import Dict, List, Tuple

from .compressor import tokenize


class BM25Memory:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.docs: List[str] = []
        self.doc_tokens: List[List[str]] = []
        self.doc_len: List[int] = []
        self.inverted: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
        self.avgdl = 0.0

    def add(self, doc: str) -> None:
        toks = tokenize(doc)
        idx = len(self.docs)
        self.docs.append(doc)
        self.doc_tokens.append(toks)
        self.doc_len.append(len(toks))
        counts: Dict[str, int] = defaultdict(int)
        for t in toks:
            counts[t] += 1
        for t, c in counts.items():
            self.inverted[t].append((idx, c))
        self.avgdl = sum(self.doc_len) / max(len(self.doc_len), 1)

    def add_many(self, docs) -> None:
        for d in docs:
            self.add(d)

    def idf(self, term: str) -> float:
        n = len(self.inverted.get(term, ()))
        N = max(len(self.docs), 1)
        return math.log((N - n + 0.5) / (n + 0.5) + 1.0)

    def search(self, query: str, k: int = 8) -> List[Tuple[int, float]]:
        q = tokenize(query)
        scores: Dict[int, float] = defaultdict(float)
        for t in q:
            for idx, c in self.inverted.get(t, ()):
                dl = self.doc_len[idx]
                denom = c + self.k1 * (1 - self.b + self.b * dl / max(self.avgdl, 1))
                scores[idx] += self.idf(t) * c * (self.k1 + 1) / denom
        ranked = sorted(scores.items(), key=lambda kv: -kv[1])
        return ranked[:k]
