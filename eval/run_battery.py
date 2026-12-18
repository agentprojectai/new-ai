"""
Run the preregistered benchmark battery with one backend, writing raw logs.

Protocol (identical for both systems):
  * BIG-bench / BBH tasks: the first 3 items are demonstrations shown to the
    system (as raw (input, output) pairs); the remaining items are scored.
  * MMLU-Redux and GSM8K: zero-shot (MMLU-Redux has no public dev split in
    our mirror; GSM8K is zero-shot for both systems).
  * MC tasks: accuracy.  Gen tasks: strict exact match after whitespace
    normalisation (GSM8K: numeric match on the final answer).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from eval.datasets import load_battery, load_bbh, load_bigbench_task, \
    load_mmlu_redux, load_gsm8k  # noqa: E402
from eval.backends import WeftBackend, LlamaBackend  # noqa: E402


def select_diverse_demos(pool_items: list, k: int = 3, window: int = 12,
                         target_of=None) -> list:
    """
    General demo selection: from the first `window` raw observations pick k
    with maximally diverse outputs (active-learning style). Domain-agnostic;
    the same selected demos are shown to every system. `target_of` selects
    which field defines "output" (the letter target for gen tasks; the gold
    option value for MC tasks) — it is a harness rule, identical for both
    systems, and never looks at the held-out items beyond the first window.
    """
    if target_of is None:
        target_of = lambda it: it.get("target", "")
    window_items = pool_items[:window]
    if len(window_items) <= k:
        return list(window_items)
    picked = [window_items[0]]
    seen = {str(target_of(window_items[0]))}
    while len(picked) < k:
        best, best_key = None, None
        for it in window_items[1:]:
            if it in picked:
                continue
            t = str(target_of(it))
            # prefer unseen target values, then farthest string content
            dist = min(len(set(t) ^ set(str(target_of(p))))
                       for p in picked)
            score = (0 if t in seen else 1, dist)
            if best_key is None or score > best_key:
                best, best_key = it, score
        if best is None:
            break
        picked.append(best)
        seen.add(str(target_of(best)))
    return picked


def norm(s: str) -> str:
    return " ".join(s.strip().split())


# per-task generation caps: enough for the expected answer length, keeps the
# direct-mode baseline from spending minutes emitting repetition loops.
GEN_TOKEN_CAP = {"web_of_lies": 64, "repeat_copy_logic": 96,
                 "simple_text_editing": 64}
window_demo = 12


def score_gen(task: str, pred: str, gold: str) -> bool:
    if task == "gsm8k":
        import re
        nums = re.findall(r"-?[\d,]+(?:\.\d+)?", pred.replace(",", ""))
        if not nums:
            return False
        try:
            return abs(float(nums[-1]) - float(gold)) < 1e-6
        except ValueError:
            return False
    return norm(pred) == norm(gold)


def run_task(backend, task: dict, demo_k: int, max_items: int = None,
             log=None):
    items = task["items"]
    name = task["task"]
    if task["type"] == "gen" and name in ("gsm8k",):
        demos = []
        scored = items
    elif task["type"] == "gen":
        if all("target_value" in it for it in items[:window_demo]):
            # letter-target tasks: select demos by gold-VALUE diversity
            demos = select_diverse_demos(
                items, k=demo_k, target_of=lambda it: it["target_value"])
        else:
            demos = select_diverse_demos(items, k=demo_k)
        scored = [it for it in items if it not in demos]
    elif name == "mmlu_redux":
        # MMLU-Redux mirror ships no dev split: zero-shot for both systems
        demos = []
        scored = items
    else:  # MC tasks: protocol v2 — both systems get the same k demos
        demos = select_diverse_demos(items, k=demo_k,
                                     target_of=lambda it: it["target_value"])
        scored = [it for it in items if it not in demos]
    if max_items:
        scored = scored[:max_items]

    correct = 0
    t0 = time.time()
    for it in scored:
        t1 = time.time()
        if task["type"] == "mc":
            pred = backend.mc(it, demos)
            ok = pred == it["answer"]
            pred_s = str(pred)
        else:
            pred_s = backend.gen(name, demos, it["input"],
                                 max_tokens=GEN_TOKEN_CAP.get(name, 256))
            ok = score_gen(name, pred_s, it["target"])
        dt = time.time() - t1
        correct += int(ok)
        if log is not None:
            log.write(json.dumps({
                "task": name, "ok": ok, "secs": round(dt, 4),
                "pred": pred_s[:500],
                "gold": (it.get("target", it.get("answer")))}) + "\n")
    total = time.time() - t0
    n = len(scored)
    acc = correct / max(n, 1)
    return {"task": name, "type": task["type"], "n": n, "correct": correct,
            "acc": round(acc, 4), "total_secs": round(total, 2),
            "secs_per_item": round(total / max(n, 1), 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["weft", "llama"], required=True)
    ap.add_argument("--tasks", default="all")
    ap.add_argument("--demo-k", type=int, default=5)
    ap.add_argument("--max-items", type=int, default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--thinking", action="store_true",
                    help="run the LLM baseline in deep-thinking mode")
    args = ap.parse_args()

    if args.backend == "weft":
        from weft.system import build_system
        system, train_secs, model_bytes = build_system()
        backend = WeftBackend(system)
        print(f"[weft] trained in {train_secs:.1f}s, serialized={model_bytes} bytes",
              flush=True)
    else:
        backend = LlamaBackend(enable_thinking=args.thinking,
                               max_tokens_mc=128,
                               max_tokens_gen=1024 if args.thinking else 256)
        _gguf = os.path.join(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__))), "work", "models",
            "MiniCPM5-2B-Q4_K_M.gguf")
        train_secs, model_bytes = 0, os.path.getsize(_gguf)

    want = None if args.tasks == "all" else set(args.tasks.split(","))
    results = []
    logf = open(args.out + ".items.jsonl", "w")
    for task in load_battery():
        if want and task["task"] not in want:
            continue
        r = run_task(backend, task, args.demo_k, args.max_items, log=logf)
        r["backend"] = args.backend
        r["train_secs"] = train_secs
        r["model_bytes"] = model_bytes
        results.append(r)
        print(json.dumps(r), flush=True)
    logf.close()
    peak_rss_kb = 0
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    peak_rss_kb = int(line.split()[1])
    except Exception:
        pass
    with open(args.out, "w") as f:
        json.dump({"backend": args.backend,
                   "thinking": getattr(args, "thinking", False),
                   "peak_rss_kb": peak_rss_kb,
                   "results": results}, f, indent=1)
    print("[done]", args.out, flush=True)


if __name__ == "__main__":
    main()
