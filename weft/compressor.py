"""
WEFT Layer 1 — Adaptive Hierarchical Compressor (PREDICT + ABSTRACT).

Perception is prediction; prediction is compression.

The model is an interpolated PPM-style n-gram distribution over a token
stream produced by a learned lexical segmentation. All statistics are
adaptive counts — there are no trainable weights and no gradient descent.
Learning = online Bayesian count updates (equivalently: growing a prefix
tree of contexts), which is exactly equivalent to minimizing cumulative
log-loss (MDL) on the raw stream.

Scoring texts by this model gives:
  * log P(text)                 — evidence / anomaly
  * PMI(Q;A) = ln P(Q+A) - ln P(Q) - ln P(A)   — association for
    multiple-choice scoring (compression-based QA)
"""

from __future__ import annotations

import math
import re
import pickle
from collections import defaultdict
from typing import Dict, List, Tuple

_TOKEN_RE = re.compile(r"[a-z]+|\d+|[^\sa-z\d]", re.IGNORECASE)


def tokenize(text: str) -> List[str]:
    """Domain-agnostic lexical segmentation: words, digit runs, symbols."""
    return [t.lower() for t in _TOKEN_RE.findall(text)]


class InterpolatedNGram:
    """
    Interpolated n-gram model with absolute-discount smoothing.

    P(t | ctx) = (c(ctx,t) - d)+ / N(ctx)  +  lambda(ctx) * P(t | suffix(ctx))

    with lambda determined by the discounted mass. Contexts live in a
    prefix tree of dicts up to `order` tokens. This is a pure count model:
    'training' is inserting counts; 'inference' is a lookup.
    """

    def __init__(self, order: int = 5, discount: float = 0.75,
                 max_contexts: int = 400_000):
        self.order = order
        self.discount = discount
        self.max_contexts = max_contexts
        # counts[k][ctx_k] = {token: count}; counts[0] is the unigram table
        self.counts: List[Dict[tuple, Dict[str, int]]] = [
            defaultdict(dict) for _ in range(order + 1)
        ]
        self.unigram: Dict[str, int] = defaultdict(int)
        self.total = 0
        self.n_types = 0

    # ---------------- learning (online count updates) ----------------

    def observe(self, tokens: List[str]) -> None:
        order = self.order
        for i, tok in enumerate(tokens):
            self.unigram[tok] += 1
            self.total += 1
            for k in range(order + 1):
                if i - k < 0:
                    break
                ctx = tuple(tokens[i - k:i])
                d = self.counts[k][ctx]
                if tok in d:
                    d[tok] += 1
                else:
                    if len(d) == 0 and len(self.counts[k]) > self.max_contexts:
                        # budget guard: drop a shallow context table entry
                        self.counts[k].pop(next(iter(self.counts[k])))
                    d[tok] = 1
        self.n_types = len(self.unigram)

    def observe_text(self, text: str) -> None:
        self.observe(tokenize(text))

    def observe_docs(self, docs, chunk: int = 200_000) -> None:
        for doc in docs:
            self.observe_text(doc)

    # ---------------- inference (log-loss) ----------------

    def _uni_prob(self, tok: str) -> float:
        # add-0.5 smoothing over observed vocabulary + 1 unknown slot
        return (self.unigram.get(tok, 0) + 0.5) / (self.total + 0.5 * (self.n_types + 1))

    def logprob(self, tokens: List[str], i: int) -> float:
        """log P(tokens[i] | tokens[:i]) under interpolated backoff."""
        tok = tokens[i]
        p = 0.0
        weight = 1.0
        for k in range(min(self.order, i), -1, -1):
            ctx = tuple(tokens[i - k:i])
            table = self.counts[k].get(ctx)
            if table:
                n_ctx = sum(table.values())
                c = table.get(tok, 0)
                n_types = len(table)
                disc = self.discount
                if c > 0:
                    p_tok = max(c - disc, 0.0) / n_ctx
                else:
                    p_tok = 0.0
                lam = (disc * n_types) / n_ctx
                p += weight * p_tok
                weight *= lam
                if weight < 1e-9:
                    break
            # else: full weight falls through to the suffix
        p += weight * self._uni_prob(tok)
        return math.log(max(p, 1e-12))

    def text_logprob(self, text: str) -> float:
        toks = tokenize(text)
        return sum(self.logprob(toks, i) for i in range(1, len(toks)))

    def bits_per_token(self, text: str) -> float:
        toks = tokenize(text)
        if len(toks) < 2:
            return 0.0
        return -self.text_logprob(text) / math.log(2) / (len(toks) - 1)

    # ---------------- compression-based QA ----------------

    def pmi_choice(self, question: str, options: List[str]) -> int:
        """
        Compression-based multiple choice (PMI-DC):
        choose argmax_a  ln P(Q + a) - ln P(a).  Question and answer are
        placed in a joint context so the compressor's expectation of the
        answer *given* the question drives the score.
        """
        best_i, best_s = 0, -1e18
        q_toks = tokenize(question)
        for i, opt in enumerate(options):
            o_toks = tokenize(opt)
            joint = q_toks + o_toks
            # score only the answer tokens in joint context
            s_joint = sum(self.logprob(joint, j)
                          for j in range(len(q_toks), len(joint)))
            s_alone = sum(self.logprob(o_toks, j) for j in range(1, len(o_toks)))
            s = s_joint - 0.5 * s_alone  # mild PMI-style contrast
            if s > best_s:
                best_i, best_s = i, s
        return best_i

    # ---------------- persistence ----------------

    def save(self, path: str) -> None:
        with open(path, "wb") as f:
            pickle.dump({
                "order": self.order, "discount": self.discount,
                "counts": [dict(c) for c in self.counts],
                "unigram": dict(self.unigram),
                "total": self.total,
            }, f, protocol=4)

    @classmethod
    def load(cls, path: str) -> "InterpolatedNGram":
        with open(path, "rb") as f:
            d = pickle.load(f)
        m = cls(order=d["order"], discount=d["discount"])
        m.counts = [defaultdict(dict, c) for c in d["counts"]]
        m.unigram = defaultdict(int, d["unigram"])
        m.total = d["total"]
        m.n_types = len(m.unigram)
        return m
