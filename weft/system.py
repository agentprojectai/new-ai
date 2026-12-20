"""
WEFT system: the three-layer weightless machine exposed through the same
task interface as the baseline LLM.

  answer_mc(q, options)        — compression-based PMI choice
  answer_gen(task, demos, inp) — MDL program induction from the raw demos,
                                 then execution of the induced program

Both capabilities come from learned objects (compressor statistics; induced
programs). There is no task-specific code path anywhere in this module.
"""

from __future__ import annotations

import math
import os
import pickle
import time
from typing import List, Tuple

from .compressor import InterpolatedNGram
from .retrieval import BM25Memory
from .loom import induce, run_solution, describe, Solution


class WeftSystem:
    def __init__(self, order: int = 5):
        self.lm = InterpolatedNGram(order=order)
        self.mem = BM25Memory()
        self._solutions = {}          # task -> induced Solution
        self._program_log = []

    # ---------------- training on raw data ----------------

    def train(self, docs: List[str], prune: bool = True) -> float:
        t0 = time.time()
        self.lm.observe_docs(docs)
        if prune:
            self.lm.prune(min_count=2)
        self.mem.add_many(docs)
        return time.time() - t0

    # ---------------- capabilities ----------------

    def answer_mc(self, question: str, options: List[str]) -> int:
        """Compression-based PMI (V1).

        Mechanism selection record (I-14/I-15, all on dev splits that
        exclude every scored battery item): on 240 dev items V4 (evidence-
        tail-conditioned PMI) led 27.9% vs 26.3%, but the 2,400-item
        paired replication was a tie (467 vs 465, crossing over), V4
        failed to replicate on the battery itself (18.3% vs 23.75%), and
        V4 costs ~200x more per item. On a statistical tie the original,
        faster mechanism is retained — V2 (BM25 corroboration) and V7
        (document-level lift) were already falsified at chance. The
        knowledge wall (THEORY 4.3) stands: MMLU remains a documented
        loss against MiniCPM5-2B's trained knowledge."""
        return self.lm.pmi_choice(question, options)

    # -- I-14: retrieval-evidence scoring (the BM25 layer, now wired in) --

    def _option_evidence_from(self, hits, option: str) -> float:
        """Corroboration of `option` inside already-retrieved documents:
        BM25 relevance mass of documents that also contain the option's
        informative terms. Fully general: IDF and relevance are statistics
        of the raw data."""
        from .compressor import tokenize
        opt_toks = set(tokenize(option))
        if not opt_toks or not hits:
            return 0.0
        known = [t for t in opt_toks if t in self.mem.inverted]
        if not known:
            return 0.0
        denom = sum(self.mem.idf(t) for t in known)
        ev = 0.0
        for idx, sc in hits:
            dtoks = set(self.mem.doc_tokens[idx])
            overlap = opt_toks & dtoks
            if overlap:
                rel = sum(self.mem.idf(t) for t in overlap) / denom
                ev += sc * rel
        return ev

    def evidence_pmi_choice(self, question: str, options: List[str],
                            lam: float = 1.0) -> int:
        """V2: PMI(Q;A) + lambda * retrieval corroboration of A."""
        base = self.lm.pmi_scores(question, options)
        hits = self.mem.search(question, k=8)
        best_i, best_s = 0, -1e18
        for i, opt in enumerate(options):
            s = base[i] + lam * self._option_evidence_from(hits, opt)
            if s > best_s:
                best_i, best_s = i, s
        return best_i

    def lift_scores(self, question: str, options: List[str]) -> List[float]:
        """V7: document-level co-occurrence PMI between the question's
        content terms and each option's terms.

        This is the fact-binding mechanism the order-5 LM lacks: it counts,
        over the whole memory, how much more often the question's terms
        and the option's terms appear in the *same document* than chance
        would predict. Pure statistics of raw data — no task knowledge.
        """
        from .compressor import tokenize
        N = max(len(self.mem.docs), 1)
        cap = max(N >> 3, 4)
        q_terms = [t for t in dict.fromkeys(tokenize(question))
                   if 2 <= len(t) and self.mem.df(t) < cap]
        if not q_terms:
            return [0.0] * len(options)
        scores = []
        for opt in options:
            o_terms = [t for t in dict.fromkeys(tokenize(opt))
                       if 2 <= len(t) and self.mem.df(t) < cap]
            if not o_terms:
                scores.append(0.0)
                continue
            lift_sum, pairs = 0.0, 0
            for t in q_terms:
                n1 = self.mem.df(t)
                for o in o_terms:
                    n2 = self.mem.df(o)
                    n12 = self.mem.df_pair(t, o)
                    if n12 == 0:
                        continue
                    lift_sum += math.log((n12 + 0.5) / (n1 * n2 / N + 0.5))
                    pairs += 1
            scores.append(lift_sum / pairs if pairs else 0.0)
        return scores

    def lift_choice(self, question: str, options: List[str]) -> int:
        """V7a: document-level lift alone."""
        scores = self.lift_scores(question, options)
        return max(range(len(scores)), key=lambda i: scores[i])

    def pmi_lift_choice(self, question: str, options: List[str],
                        lam: float = 1.0) -> int:
        """V7b: compression PMI + lambda * document-level lift."""
        base = self.lm.pmi_scores(question, options)
        lift = self.lift_scores(question, options)
        scores = [base[i] + lam * lift[i] for i in range(len(options))]
        return max(range(len(scores)), key=lambda i: scores[i])

    def evidence_pmi_choice_v4(self, question: str, options: List[str]) -> int:
        """V4: PMI where the option is conditioned on the *retrieved
        evidence tail* as well as the question — the fact-bridging window
        that an order-5 LM lacks natively."""
        from .compressor import tokenize
        best_i, best_s = 0, -1e18
        for i, opt in enumerate(options):
            hits = self.mem.search(question + " " + opt, k=1)
            if hits:
                ev_doc = self.mem.docs[hits[0][0]]
                ev_toks = tokenize(ev_doc)[-8:]
                q_ids = [self.lm.vocab.get(t, -1)
                         for t in tokenize(question)]
                e_ids = [self.lm.vocab.get(t, -1) for t in ev_toks]
                o_ids = [self.lm.vocab.get(t, -1) for t in tokenize(opt)]
                ctx = ([x for x in q_ids if x >= 0] +
                       [x for x in e_ids if x >= 0])
                joint = ctx + [x for x in o_ids if x >= 0]
                cn = len(ctx)
                s_joint = sum(self.lm.logprob_ids(joint, j)
                              for j in range(cn, len(joint)))
                s_alone = sum(self.lm.logprob_ids(o_ids, j)
                              for j in range(1, len(o_ids)) if o_ids[j] >= 0)
                s = s_joint - 0.5 * s_alone
            else:
                s = self.lm.pmi_scores(question, [opt])[0]
            if s > best_s:
                best_i, best_s = i, s
        return best_i

    def answer_gen(self, task: str, demos: List[dict], inp: str) -> str:
        key = (task, tuple((d["input"], d["target"]) for d in demos))
        if key not in self._solutions:
            sol = induce([(d["input"], d["target"]) for d in demos],
                         cost_fn=self.lm.token_bits)
            self._solutions[key] = sol
            self._program_log.append(
                {"task": task, "program": describe(sol),
                 "coverage": getattr(sol, "coverage", None)})
            print(f"[loom] {task}: {describe(sol)} "
                  f"(coverage={getattr(sol, 'coverage', None)})",
                  flush=True)
        sol = self._solutions[key]
        if sol is None:
            return ""
        return run_solution(sol, inp)

    def program_log(self):
        return self._program_log

    def serialized_bytes(self) -> int:
        lm = self.lm
        blob = pickle.dumps({
            "counts": [dict(c) for c in lm.counts],
            "unigram": dict(lm.unigram),
            "vocab": lm.vocab, "ivocab": lm.ivocab,
            "total": lm.total,
        }, protocol=4)
        return len(blob)


def load_raw_corpus(paths: List[str]) -> List[str]:
    docs = []
    for p in paths:
        if not os.path.exists(p):
            continue
        with open(p, encoding="utf-8", errors="ignore") as f:
            txt = f.read()
        # chunk into paragraphs as raw documents
        for para in txt.split("\n\n"):
            para = para.strip()
            if len(para) > 40:
                docs.append(para)
    return docs


def build_system(corpus_paths: List[str] = None):
    """Train the WEFT system on raw external corpora. Returns
    (system, train_seconds, serialized_bytes)."""
    sys_ = WeftSystem()
    if corpus_paths is None:
        corpus_paths = [
            os.path.join(os.path.dirname(os.path.dirname(
                os.path.abspath(__file__))), "work", "corpus", "raw.txt"),
        ]
    docs = load_raw_corpus(corpus_paths)
    if not docs:
        docs = ["the quick brown fox jumps over the lazy dog"]
    secs = sys_.train(docs)
    return sys_, secs, sys_.serialized_bytes()
