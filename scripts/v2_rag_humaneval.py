"""V2-E6R: retrieval-wrapped HumanEval — the A8 system component.

Mechanism (not claimed as novel; RAG/RETRO prior art): before decoding,
retrieve the most TF-IDF-similar code window from the *training
corpus* (cpython/django/requests/flask sources — never HumanEval) and
prepend it to the prompt as reference context. The model continues
after the PROMPT (retrieval sits before it), and only prompt+completion
is executed — retrieved text never enters the output directly.

Both backends use the identical retrieval (same index, same query
text); MiniCPM sees window+prompt as chat content, the proposer sees
the byte concatenation (fits ctx-1024 models; ctx-256 models are
context-starved by design and reported as such).

Usage:
  python3 scripts/v2_rag_humaneval.py --backend minicpm --out work/e6r_minicpm.jsonl
  python3 scripts/v2_rag_humaneval.py --backend proposer --arch conv \
      --ctx 1024 --checkpoint work/v2_conv3_avg.pt --out work/e6r_conv.jsonl
"""
import argparse
import json
import math
import os
import re
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from human_eval.data import read_problems  # noqa: E402
from human_eval.execution import check_correctness  # noqa: E402
from v2_humaneval_eval import (  # noqa: E402
    chat_completion, extract_code, check)

CODE_DIR = os.path.join(ROOT, "work", "deps", "codecorpus")
WORD_RE = re.compile(rb"[A-Za-z_][A-Za-z0-9_]*|\S")
WINDOW = 448          # bytes per reference window
MAX_WINDOWS = 400_000 # index cap (RAM-bounded)


def build_index(max_bytes=0):
    """TF-IDF inverted index over corpus code windows (word terms)."""
    t0 = time.time()
    files = []
    for base, _dirs, fnames in os.walk(CODE_DIR):
        for fn in fnames:
            if fn.endswith(".py"):
                files.append(os.path.join(base, fn))
    files.sort()
    docs_terms, docs_meta, total_bytes = [], [], 0
    for fidx, path in enumerate(files):
        if max_bytes and total_bytes >= max_bytes:
            break
        try:
            data = open(path, "rb").read()
        except OSError:
            continue
        total_bytes += len(data)
        for off in range(0, len(data), WINDOW):
            chunk = data[off:off + WINDOW]
            docs_terms.append(WORD_RE.findall(chunk))
            docs_meta.append((fidx, off, len(chunk)))
            if len(docs_terms) >= MAX_WINDOWS:
                break
        if len(docs_terms) >= MAX_WINDOWS:
            break
    vocab, postings_t, postings_d = {}, [], []
    df = None
    for d, terms in enumerate(docs_terms):
        for t in set(terms):
            tid = vocab.get(t)
            if tid is None:
                tid = len(vocab)
                vocab[t] = tid
                if df is None:
                    df = np.zeros(1 << 16, dtype=np.int32)
                if tid >= len(df):
                    df = np.concatenate(
                        [df, np.zeros(len(df), dtype=np.int32)])
                df[tid] += 1
            postings_t.append(tid)
            postings_d.append(d)
    n = len(docs_terms)
    df = df[:len(vocab)] if df is not None else np.zeros(0)
    idf = np.log((1 + n) / (1 + df)) + 1.0
    # sort postings by term for slice retrieval
    order = np.argsort(np.array(postings_t, dtype=np.int64), kind="stable")
    p_t = np.array(postings_t, dtype=np.int32)[order]
    p_d = np.array(postings_d, dtype=np.int32)[order]
    bounds = np.searchsorted(p_t, np.arange(len(vocab) + 1))
    print(f"[index] {n:,} windows, vocab {len(vocab):,}, "
          f"{len(p_d):,} postings "
          f"({time.time() - t0:.1f}s, {total_bytes // 1_000_000} MB)")
    return {"vocab": vocab, "bounds": bounds, "pd": p_d, "idf": idf,
            "docs_meta": docs_meta, "files": files, "n": n}


def retrieve(idx, query_bytes, k=1):
    q_terms = WORD_RE.findall(query_bytes)
    if not q_terms:
        return []
    scores = np.zeros(idx["n"], dtype=np.float64)
    for t in set(q_terms):
        tid = idx["vocab"].get(t)
        if tid is None:
            continue
        lo, hi = idx["bounds"][tid], idx["bounds"][tid + 1]
        if hi > lo:
            scores[idx["pd"][lo:hi]] += idx["idf"][tid]
    if scores.max() <= 0:
        return []
    top = np.argpartition(-scores, min(k, idx["n"] - 1))[:k]
    top = top[np.argsort(-scores[top])]
    return [int(i) for i in top if scores[i] > 0]


_FILE_CACHE = {}


def window_bytes(idx, doc_i):
    """Raw bytes of a window (spacing/newlines preserved for the model)."""
    fidx, off, ln = idx["docs_meta"][doc_i]
    path = idx["files"][fidx]
    data = _FILE_CACHE.get(path)
    if data is None:
        if len(_FILE_CACHE) > 8:
            _FILE_CACHE.clear()
        data = open(path, "rb").read()
        _FILE_CACHE[path] = data
    return data[off:off + ln]


SUFFIX = "\n# Output only the completed function code.\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["minicpm", "proposer"],
                    required=True)
    ap.add_argument("--host", default="http://127.0.0.1:8090")
    ap.add_argument("--checkpoint", default=os.path.join(
        ROOT, "work", "v2_conv3_avg.pt"))
    ap.add_argument("--arch", choices=["plain", "conv", "convar"],
                    default="conv")
    ap.add_argument("--ctx", type=int, default=1024)
    ap.add_argument("--d", type=int, default=384,
                    help="model width (must match training)")
    ap.add_argument("--layers", type=int, default=6,
                    help="model depth (must match training)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--index-bytes", type=int, default=0,
                    help="0 = full corpus (RAM ~1.5x corpus)")
    ap.add_argument("--eos", action="store_true",
                    help="AN30: decode byte 12 (FF) as a stop signal — "
                         "required for checkpoints trained with --eos")
    args = ap.parse_args()

    if args.eos:
        from v2_train_proposer import set_eos
        set_eos(True)

    problems = read_problems()
    task_ids = sorted(problems)
    if args.limit:
        task_ids = task_ids[:args.limit]

    idx = build_index(args.index_bytes)

    model = None
    if args.backend == "proposer":
        import torch
        from v2_train_proposer import ProposerLM, ConvProposer, ConvARProposer
        cls = {"plain": ProposerLM, "conv": ConvProposer,
               "convar": ConvARProposer}[args.arch]
        model = cls(d=args.d, layers=args.layers, ctx=args.ctx)
        model.load_state_dict(torch.load(args.checkpoint,
                                         map_location="cpu"))
        model.eval()
        print(f"loaded proposer {args.arch}@{args.ctx} "
              f"({os.path.basename(args.checkpoint)})")

    n_pass = 0
    t0 = time.time()
    with open(args.out, "w") as f:
        for i, tid in enumerate(task_ids, 1):
            prompt = problems[tid]["prompt"]
            hits = retrieve(idx, prompt.encode("utf-8", "replace"), k=1)
            ref = (window_bytes(idx, hits[0]).decode("utf-8", "replace")
                   if hits else "")
            full_prompt = (ref + ("\n# Reference implementation style:\n"
                                  if ref else "") + prompt + SUFFIX)
            if args.backend == "minicpm":
                completion = chat_completion(args.host, full_prompt,
                                             args.max_tokens)
                code = prompt + extract_code(completion)
            else:
                import torch
                from v2_train_proposer import encode
                with torch.no_grad():
                    ids = encode(full_prompt).tolist()[:args.ctx]  # head: ref + signature
                    new_ids = model.generate(ids, max_new=args.max_tokens)
                # AN30: drop the EOS byte (12) and other C0 controls
                completion = "".join(chr(b) for b in new_ids
                                     if b in (9, 10, 13) or 32 <= b < 128)
                code = prompt + completion
            passed, raw = check(tid, problems[tid], code)
            n_pass += passed
            f.write(json.dumps({
                "task_id": tid, "passed": passed, "retrieved": bool(ref),
                "completion": completion[:4000],
                "result": raw.get("result"),
            }) + "\n")
            f.flush()
            if i % 10 == 0 or i == len(task_ids):
                print(f"[{i}/{len(task_ids)}] pass@1 = {n_pass}/{i} "
                      f"({100 * n_pass / i:.1f}%)  "
                      f"elapsed {time.time() - t0:.0f}s", flush=True)
    print(f"\nFINAL {args.backend}+RAG: pass@1 = {n_pass}/{len(task_ids)} "
          f"= {100 * n_pass / len(task_ids):.1f}%  "
          f"({time.time() - t0:.0f}s) -> {args.out}")


if __name__ == "__main__":
    main()
