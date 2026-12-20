"""
WEFT Layer 1 v2 — Adaptive Hierarchical Compressor (PREDICT + ABSTRACT).

Iteration-2 implementation (speed/memory evolution after E-5/E-7):
  * tokens are interned and encoded as compact integers
  * contexts are rolling integer tuples (no per-step list slicing)
  * MDL-preserving pruning of singleton evidence
  * MDL-preserving pruning keeps the deployed size small

Math unchanged from docs/THEORY.md §2.1 (interpolated PPM with absolute
discounting). Learning = exact Bayesian count updates; no gradients.
"""

from __future__ import annotations

import math
import re
import sys
import pickle
from collections import defaultdict, deque
from typing import Dict, List, Tuple

_TOKEN_RE = re.compile(r"[a-z]+|\d+|[^\sa-z\d]", re.IGNORECASE)


def tokenize(text: str) -> List[str]:
    return [sys.intern(t.lower()) for t in _TOKEN_RE.findall(text)]


class InterpolatedNGram:
    def __init__(self, order: int = 5, discount: float = 0.75,
                 max_contexts: int = 150_000):
        self.order = order
        self.discount = discount
        self.max_contexts = max_contexts
        self.vocab: Dict[str, int] = {}
        self.ivocab: List[str] = []
        self.counts: List[Dict[tuple, Dict[int, int]]] = [
            defaultdict(dict) for _ in range(order + 1)
        ]
        self.unigram: Dict[int, int] = defaultdict(int)
        self.total = 0

    def _tid(self, tok: str) -> int:
        i = self.vocab.get(tok)
        if i is None:
            i = len(self.ivocab)
            self.vocab[tok] = i
            self.ivocab.append(tok)
        return i

    # ---------------- learning ----------------

    def observe(self, tokens: List[str]) -> None:
        order = self.order
        counts = self.counts
        unigram = self.unigram
        ids = [self._tid(t) for t in tokens]
        n = len(ids)
        total = self.total
        for i in range(n):
            tok = ids[i]
            unigram[tok] += 1
            total += 1
            ctx: tuple = ()
            for k in range(1, min(order, i) + 1):
                # ctx = the k tokens immediately before position i, in order
                ctx = (ids[i - k],) + ctx
                d = counts[k].get(ctx)
                if d is not None:
                    if tok in d:
                        d[tok] += 1
                    else:
                        d[tok] = 1
                elif len(counts[k]) < self.max_contexts:
                    # bounded streaming model: first contexts win; memory
                    # stays O(max_contexts) (physical constraint, ITER I-4)
                    counts[k][ctx] = {tok: 1}
        self.total = total

    def observe_text(self, text: str) -> None:
        self.observe(tokenize(text))

    def observe_docs(self, docs) -> None:
        for doc in docs:
            self.observe_text(doc)

    def prune(self, min_count: int = 2) -> None:
        for k in range(1, len(self.counts)):
            table = self.counts[k]
            drop = []
            for ctx, d in table.items():
                tot = sum(d.values())
                if tot < min_count or (k >= 3 and tot < min_count + 1):
                    drop.append(ctx)
                else:
                    for tok in list(d):
                        if d[tok] < min_count:
                            del d[tok]
                    if not d:
                        drop.append(ctx)
            for ctx in drop:
                del table[ctx]

    # ---------------- inference ----------------

    def _uni_prob(self, tok: int) -> float:
        V = max(len(self.ivocab), 1)
        return (self.unigram.get(tok, 0) + 0.5) / (self.total + 0.5 * (V + 1))

    def logprob_ids(self, ids: List[int], i: int) -> float:
        tok = ids[i]
        p = 0.0
        weight = 1.0
        for k in range(min(self.order, i), -1, -1):
            ctx = tuple(ids[i - k:i])
            table = self.counts[k].get(ctx)
            if table:
                n_ctx = sum(table.values())
                c = table.get(tok, 0)
                n_types = len(table)
                disc = self.discount
                p_tok = max(c - disc, 0.0) / n_ctx if c > 0 else 0.0
                lam = (disc * n_types) / n_ctx
                p += weight * p_tok
                weight *= lam
                if weight < 1e-9:
                    break
        p += weight * self._uni_prob(tok)
        return math.log(max(p, 1e-12))

    def text_logprob(self, text: str) -> float:
        ids = [self._tid(t) for t in tokenize(text)]   # unseen -> vocab append
        return sum(self.logprob_ids(ids, i) for i in range(1, len(ids)))

    def bits_per_token(self, text: str) -> float:
        toks = tokenize(text)
        if len(toks) < 2:
            return 0.0
        return -self.text_logprob(text) / math.log(2) / (len(toks) - 1)

    # ---------------- compression-based QA ----------------

    def pmi_scores(self, question: str, options: List[str]) -> List[float]:
        """Compression-based PMI score for each option (nats)."""
        scores: List[float] = []
        q_ids = [self.vocab.get(t, -1) for t in tokenize(question)]
        for opt in options:
            o_toks = tokenize(opt)
            o_ids = [self.vocab.get(t, -1) for t in o_toks]
            joint = [x for x in q_ids if x >= 0] + [x for x in o_ids if x >= 0]
            qn = len([x for x in q_ids if x >= 0])
            s_joint = sum(self.logprob_ids(joint, j) for j in range(qn, len(joint)))
            s_alone = sum(self.logprob_ids(o_ids, j)
                          for j in range(1, len(o_ids)) if o_ids[j] >= 0)
            scores.append(s_joint - 0.5 * s_alone)
        return scores

    def pmi_choice(self, question: str, options: List[str]) -> int:
        scores = self.pmi_scores(question, options)
        return max(range(len(scores)), key=lambda i: scores[i])

    def token_bits(self, tok: str) -> float:
        """Code length in bits of a constant under the language model —
        the shared currency for Loom constants (THEORY §2.3)."""
        toks = tokenize(tok)
        if not toks:
            return 2.0
        total = 0.0
        for t in toks:
            tid = self.vocab.get(t)
            if tid is None:
                p = 0.5 / (self.total + 0.5 * (len(self.ivocab) + 1))
                total += -math.log(max(p, 1e-12)) / math.log(2)
            else:
                total += -self.logprob_ids([tid], 0) / math.log(2)
        return total

    # ---------------- persistence ----------------

    def save(self, path: str) -> None:
        with open(path, "wb") as f:
            pickle.dump({
                "order": self.order, "discount": self.discount,
                "counts": [dict(c) for c in self.counts],
                "unigram": dict(self.unigram),
                "vocab": self.vocab, "ivocab": self.ivocab,
                "total": self.total,
            }, f, protocol=4)

    @classmethod
    def load(cls, path: str) -> "InterpolatedNGram":
        with open(path, "rb") as f:
            d = pickle.load(f)
        m = cls(order=d["order"], discount=d["discount"])
        m.counts = [defaultdict(dict, c) for c in d["counts"]]
        m.unigram = defaultdict(int, d["unigram"])
        m.vocab = d["vocab"]
        m.ivocab = d["ivocab"]
        m.total = d["total"]
        return m
