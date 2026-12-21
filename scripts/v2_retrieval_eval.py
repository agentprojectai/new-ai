"""V2-E2: retrieval-conditioned contrastive scoring (hypothesis H1).

Builds a passage index from the frozen knowledge base (text8, 100 MB of
real Wikipedia text) and scores multiple-choice options by how much more
they co-occur with the question's content in *retrieved* context than in
the corpus overall:

    score(opt) = sum_w [ log P(w | retrieved passages of question)
                         - log P(w | corpus) ]

This is one domain-agnostic function applied identically to every item
— no question parsing, no per-task branches (anti-cheating §6 of
docs/RESEARCH_V2.md). Evaluated on: the user's two reported queries,
MMLU-Redux, and ALL six MC battery tasks (full table, no cherry-pick).
"""
import json
import math
import os
import re
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

TEXT8 = os.path.join(ROOT, "work", "deps", "text8")
FIXTURE = os.path.join(ROOT, "eval", "fixtures", "battery_fixture.json")
GOLD = os.path.join(ROOT, "baselogs", "weft.json.items.jsonl")

PASSAGE_WORDS = 65          # ~400 chars
TOP_K = 30                  # retrieved passages per question
SMOOTH = 0.5

STOP = set("""the a an of and to is in on or what which who whom how when
where why do does did this that it its are was were be been for as at by
from with not no if than then so but can will would could should about
into over under then per vs""".split())

# Baseline (Python WEFT, baselogs/weft.json) MC task accuracies.
BASELINE = {
    "word_sorting": (245, 245),
    "web_of_lies": (245, 245),
    "date_understanding": (39, 245),
    "logical_deduction_three_objects": (84, 245),
    "tracking_shuffled_objects_three_objects": (75, 245),
    "mmlu_redux": (57, 240),
}
# gen tasks are unaffected by retrieval (same numbers both runs)
GEN_BASELINE = {
    "multistep_arithmetic_two": (245, 245),
    "simple_text_editing": (0, 42),
    "repeat_copy_logic": (0, 27),
    "gsm8k": (0, 100),
}

OPT_RE = re.compile(r"\([A-F]\)\s*[^()]*")
WORD_RE = re.compile(r"[a-z]+")


def build_index():
    t0 = time.time()
    with open(TEXT8, "r", encoding="ascii") as f:
        data = f.read()
    words = data.split()
    print(f"[index] {len(words):,} tokens from {len(data):,} bytes")

    vocab = {}
    tids = np.empty(len(words), dtype=np.int32)
    for i, w in enumerate(words):
        tid = vocab.get(w)
        if tid is None:
            tid = len(vocab)
            vocab[w] = tid
        tids[i] = tid
    print(f"[index] vocab {len(vocab):,} ({time.time() - t0:.1f}s)")

    n_pass = (len(words) + PASSAGE_WORDS - 1) // PASSAGE_WORDS
    pass_tids = []
    for p in range(n_pass):
        pass_tids.append(tids[p * PASSAGE_WORDS:(p + 1) * PASSAGE_WORDS])

    # CSR-style inverted index: chunked (term, passage) pairs -> lexsort
    chunks_t, chunks_p = [], []
    for p, arr in enumerate(pass_tids):
        if len(arr) == 0:
            continue
        chunks_t.append(arr)
        chunks_p.append(np.full(len(arr), p, dtype=np.int32))
    all_t = np.concatenate(chunks_t)
    all_p = np.concatenate(chunks_p)
    del chunks_t, chunks_p
    order = np.lexsort((all_p, all_t))
    all_t = all_t[order]
    all_p = all_p[order]
    offsets = np.searchsorted(all_t, np.arange(len(vocab) + 1, dtype=all_t.dtype))
    global_counts = np.bincount(all_t, minlength=len(vocab)).astype(np.int64)
    print(f"[index] {n_pass:,} passages, {len(all_p):,} postings "
          f"({time.time() - t0:.1f}s)")
    return {
        "vocab": vocab, "pass_tids": pass_tids, "offsets": offsets,
        "postings": all_p, "global_counts": global_counts,
        "n_pass": n_pass, "n_tokens": int(len(words)),
    }


def retrieve(idx, query_text, k=TOP_K):
    qterms = [w for w in WORD_RE.findall(query_text.lower()) if w not in STOP]
    if not qterms:
        return np.array([], dtype=np.int32)
    vocab, offsets, postings = idx["vocab"], idx["offsets"], idx["postings"]
    n = idx["n_pass"]
    acc = np.zeros(n, dtype=np.float64)
    seen = set()
    for w in qterms:
        if w in seen:
            continue
        seen.add(w)
        tid = vocab.get(w)
        if tid is None:
            continue
        lo, hi = offsets[tid], offsets[tid + 1]
        if hi <= lo:
            continue
        df = hi - lo
        idf = math.log(n / df)
        if idf <= 0:
            continue
        acc[postings[lo:hi]] += idf
    if acc.max() <= 0:
        return np.array([], dtype=np.int32)
    top = np.argpartition(-acc, min(k, n - 1))[:k]
    top = top[np.argsort(-acc[top])]
    return top[acc[top] > 0]


def score_options(idx, question_text, options):
    """Contrastive retrieval PMI — the single scoring function."""
    bare = OPT_RE.sub("", question_text)
    top = retrieve(idx, bare)
    vocab = idx["vocab"]
    gcounts = idx["global_counts"]
    Ng = idx["n_tokens"]
    V = len(vocab)
    if len(top) == 0:
        # retrieval failed -> uniform (caller sees a tie -> first option)
        return [0.0] * len(options)
    retr_tokens = sum(len(idx["pass_tids"][p]) for p in top)
    # word counts in retrieved passages
    rcounts = {}
    for p in top:
        for tid in idx["pass_tids"][p]:
            rcounts[tid] = rcounts.get(tid, 0) + 1
    scores = []
    for opt in options:
        s = 0.0
        words = WORD_RE.findall(str(opt).lower())
        if not words:
            scores.append(-1e9)
            continue
        for w in words:
            tid = vocab.get(w)
            if tid is None:
                s += math.log(SMOOTH / (retr_tokens + SMOOTH * V)) - \
 math.log(SMOOTH / (Ng + SMOOTH * V))
                continue
            cr = rcounts.get(tid, 0)
            cg = int(gcounts[tid])
            s += math.log((cr + SMOOTH) / (retr_tokens + SMOOTH * V)) - \
                 math.log((cg + SMOOTH) / (Ng + SMOOTH * V))
        scores.append(s)
    return scores


def argmax_first(scores):
    best = 0
    for i in range(1, len(scores)):
        if scores[i] > scores[best]:
            best = i
    return best


def inv_tid(idx, tid):
    for w, t in idx["vocab"].items():
        if t == tid:
            return w
    return "?"


def main():
    idx = build_index()

    # --- user-reported probes -------------------------------------------
    probes = [
        ("Which planet is largest? (A) Mars (B) Jupiter (C) Venus",
         ["Mars", "Jupiter", "Venus"], "Jupiter"),
        ("You are running a race and you pass the person in second place. "
         "What place are you in now? (A) First (B) Second (C) Third",
         ["First", "Second", "Third"], "Second"),
    ]
    print("\n== user probes ==")
    for q, opts, gold in probes:
        sc = score_options(idx, q, opts)
        pick = opts[argmax_first(sc)]
        print(f"  {'OK ' if pick == gold else 'BAD'} pick={pick!r} gold={gold!r} "
              f"scores={[round(s, 2) for s in sc]}")

    # --- frozen battery -------------------------------------------------
    # NOTE (fixture reality): only mmlu_redux is an MC/PMI task in the
    # frozen battery — word/lies/date/logical/tracking are gen tasks that
    # run through loom programs (unchanged by retrieval). Retrieval can
    # therefore only move MMLU; everything else keeps its baseline.
    fixture = json.load(open(FIXTURE))
    gold = [json.loads(l) for l in open(GOLD) if l.strip()]
    gold_i = 0
    print("\n== battery (retrieval applies to MC tasks only) ==")
    new_accs = {}
    for task in fixture["tasks"]:
        n = len(task["scored"])
        if task["type"] != "mc":
            gold_i += n
            c, _ = BASELINE.get(task["task"], GEN_BASELINE.get(task["task"], (0, n)))
            new_accs[task["task"]] = (c, n)
            print(f"  {task['task']:<45} gen(loom) — unchanged, "
                  f"baseline {c}/{n}")
            continue
        correct = 0
        t0 = time.time()
        for it in task["scored"]:
            g = gold[gold_i]
            assert g["task"] == task["task"], "gold order mismatch"
            gold_i += 1
            sc = score_options(idx, it["input"], it["options"])
            if argmax_first(sc) == it["answer"]:
                correct += 1
        base_c, base_n = BASELINE[task["task"]]
        new_accs[task["task"]] = (correct, n)
        print(f"  {task['task']:<45} {correct:>4}/{n} = {100*correct/n:5.1f}%   "
              f"(WEFT baseline {100*base_c/base_n:5.1f}%)   "
              f"{time.time()-t0:.1f}s")

    # qualitative diagnosis: what did retrieval actually find?
    print("\n== MMLU retrieval diagnosis (first 8 items) ==")
    mmlu_task = next(t for t in fixture["tasks"] if t["task"] == "mmlu_redux")
    for it in mmlu_task["scored"][:8]:
        bare = OPT_RE.sub("", it["input"])
        top = retrieve(idx, bare, k=3)
        heads = []
        for p in top:
            passage = " ".join(
                inv_tid(idx, t) for t in idx["pass_tids"][p][:12])
            heads.append(passage + "…")
        sc = score_options(idx, it["input"], it["options"])
        pick = argmax_first(sc)
        gold_opt = it["options"][it["answer"]]
        print(f"  Q: {bare[:90]!r}")
        print(f"     gold={gold_opt!r} pick={it['options'][pick]!r} "
              f"scores={[round(s, 1) for s in sc]}")
        for h in heads:
            print(f"     retrieved: {h[:100]}")

    # full macro (gen tasks unchanged)
    macro_base, macro_new = [], []
    for t, (c, n) in BASELINE.items():
        macro_base.append(100 * c / n)
        c2, n2 = new_accs[t]
        macro_new.append(100 * c2 / n2)
    for t, (c, n) in GEN_BASELINE.items():
        macro_base.append(100 * c / n)
        macro_new.append(100 * c / n)
    print(f"\n  WEFT baseline macro:      {sum(macro_base)/len(macro_base):.2f}%")
    print(f"  V2-E2 retrieval macro:    {sum(macro_new)/len(macro_new):.2f}%")
    mc = new_accs["mmlu_redux"]
    print(f"  MMLU: {mc[0]}/240 = {100*mc[0]/mc[1]:.1f}%  "
          f"(chance 25.0%, WEFT 23.8%, MiniCPM 58.3%)")


if __name__ == "__main__":
    main()
