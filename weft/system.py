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
        return self.lm.pmi_choice(question, options)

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
