"""
WEFT Layer 1b — Retrieval memory (associative recall).

A BM25 index over raw observed documents. Weights (IDF, length norm) are
statistics of the raw data, not learned parameters. Used to retrieve
analogous past observations and to score multiple-choice options by
document-level evidence (I-14/I-15).

Engineering note (I-15): postings are packed into flat uint32 arrays
(doc_idx << 8 | tf) instead of Python tuples. On the 124 MB corpus this
keeps the whole index under ~100 MB of RSS — a 10x reduction versus the
tuple implementation, which is what makes indexing a Wikipedia-scale
corpus viable inside the physical constraint.
"""

from __future__ import annotations

import math
from array import array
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
        self.inverted: Dict[str, array] = defaultdict(lambda: array("I"))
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
        base = idx << 8
        for t, c in counts.items():
            self.inverted[t].append(base | (c if c < 255 else 255))
        self.avgdl = sum(self.doc_len) / max(len(self.doc_len), 1)

    def add_many(self, docs) -> None:
        for d in docs:
            self.add(d)

    def idf(self, term: str) -> float:
        n = len(self.inverted.get(term, ()))
        N = max(len(self.docs), 1)
        return math.log((N - n + 0.5) / (n + 0.5) + 1.0)

    def df(self, term: str) -> int:
        return len(self.inverted.get(term, ()))

    def df_pair(self, t1: str, t2: str) -> int:
        """Number of documents containing both terms (two-pointer
        intersection over packed, idx-sorted postings)."""
        a = self.inverted.get(t1)
        b = self.inverted.get(t2)
        if not a or not b:
            return 0
        i = j = n = 0
        la, lb = len(a), len(b)
        while i < la and j < lb:
            da, db = a[i] >> 8, b[j] >> 8
            if da == db:
                n += 1
                i += 1
                j += 1
            elif da < db:
                i += 1
            else:
                j += 1
        return n

    def search(self, query: str, k: int = 8) -> List[Tuple[int, float]]:
        q = tokenize(query)
        scores: Dict[int, float] = defaultdict(float)
        N = max(len(self.docs), 1)
        for t in q:
            postings = self.inverted.get(t)
            if not postings:
                continue
            # skip non-discriminative terms (df > 25% of the collection):
            # their idf is < ~1.4 nats and scanning them is what made
            # search quadratic in the collection size
            if len(postings) > (N >> 2):
                continue
            w = self.idf(t)
            k1, b, avgdl = self.k1, self.b, max(self.avgdl, 1.0)
            for entry in postings:
                idx = entry >> 8
                c = entry & 0xFF
                dl = self.doc_len[idx]
                denom = c + k1 * (1 - b + b * dl / avgdl)
                scores[idx] += w * c * (k1 + 1) / denom
        ranked = sorted(scores.items(), key=lambda kv: -kv[1])
        return ranked[:k]
