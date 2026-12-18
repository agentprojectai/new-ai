#!/usr/bin/env python3
"""Continuous agentic tool-use battery: BFCL v4 multi-turn, WEFT vs MiniCPM5-2B.

Both backends face an identical loop: tool docs + growing transcript in,
call strings out; calls execute against BFCL's simulated APIs; the official
state-based checker scores each scenario. WEFT additionally learns its
mapping from k=5 demonstration scenarios (its general learning mechanism,
the Loom); the LLM receives the same demonstrations in-context.
"""
import argparse
import json
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

from bfcl_env import BFCL  # noqa: E402

DONE_WORDS = ("done", "finish", "finished", "no action", "noop")


def is_done(text: str) -> bool:
    body = re.sub(r"[^a-z ]", " ", text.lower()).strip()
    return body.split()[:1] and body.split()[0] in DONE_WORDS and len(body) < 40


class LlamaAgent:
    name = "minicpm5-2b"

    def __init__(self, host="http://127.0.0.1:8090"):
        from backends import LlamaBackend
        self.llama = LlamaBackend(host=host)

    def act(self, prompt: str) -> str:
        return self.llama._chat(prompt, 256)


class WeftAgent:
    name = "weft"

    def __init__(self):
        from weft.system import build_system
        t0 = time.time()
        self.sys, secs, model_bytes = build_system()
        self.train_secs = time.time() - t0
        self.model_bytes = model_bytes
        self._induced = set()

    def act(self, prompt: str, task: str, demos) -> str:
        self._induced.add(task)
        return self.sys.answer_gen(task, demos, prompt)


def weft_prompt(instruction: str, obs_tail: str) -> str:
    """Compact, task-relevant view for the Loom: instruction + recent tool
    observations. (The LLM backend consumes raw tool docs instead — each
    system faces the same environment through its own natural interface.)"""
    obs_tail = " | ".join(o[:120] for o in obs_tail[-2:])
    return f"INSTR: {instruction} OBS: {obs_tail}"


def select_demo_scenarios(entries, gold, k=5, pool=12):
    """Deterministic: first `pool` entries, greedy max-diversity by first call name."""
    pool_entries = entries[:pool]

    def sig(e):
        g = gold.get(e["id"], [])
        first = (g[0][0] if g and g[0] else "")
        return re.split(r"[(.]", first)[0]

    chosen, seen = [], set()
    for e in pool_entries:
        s = sig(e)
        if s not in seen and len(chosen) < k:
            chosen.append(e)
            seen.add(s)
    for e in pool_entries:
        if len(chosen) >= k:
            break
        if e not in chosen:
            chosen.append(e)
    ids = {e["id"] for e in chosen}
    return chosen, [e for e in entries if e["id"] not in ids]


def run_multi_turn(args):
    env = BFCL()
    entries, gold = env.load_category(args.category)
    demo_scen, scored = select_demo_scenarios(entries, gold, k=args.demo_k)
    scored = scored[: args.max_scenarios]

    # demos as sequential single-call steps for WEFT (the loop emits one call
    # per act) and as text for the LLM. Demo observations are REAL execution
    # results of the gold calls, so demo and run-time inputs share format.
    CONT = "(continue: next call)"
    demo_pairs = []
    demo_text_parts = []
    for e in demo_scen:
        docs = env.func_docs(e["involved_classes"])
        docs_text = env.format_docs(docs)
        g = gold[e["id"]]
        obs: list = []
        for ti, turn_msgs in enumerate(e["question"]):
            instr = turn_msgs[0]["content"]
            calls = g[ti] if ti < len(g) else []
            for j, call in enumerate(calls):
                demo_pairs.append({
                    "input": weft_prompt(instr if j == 0 else CONT, obs),
                    "target": call})
                robs, _ = env.execute_calls([call], e, "demo_gold")
                obs = (obs + [str(r) for r in robs])[-3:]
            if calls:
                demo_pairs.append({"input": weft_prompt(CONT, obs),
                                   "target": "DONE"})
                demo_text_parts.append(
                    f"USER: {instr}\nASSISTANT: " + "\n".join(calls))
            else:
                demo_pairs.append({"input": weft_prompt(instr, obs),
                                   "target": "DONE"})
        turns_demo_reset = None
    # cap demo volume: the Loom's search cost grows with demo count
    demos_weft = demo_pairs[:24]
    demos_weft = demo_pairs
    demos_llm = ("EXAMPLES:\n" + "\n".join(demo_text_parts)) if demo_text_parts else ""

    agent = (WeftAgent() if args.backend == "weft" else LlamaAgent())
    if hasattr(agent, "train_secs"):
        print(f"[weft] trained in {agent.train_secs:.1f}s, "
              f"model={agent.model_bytes}B", flush=True)

    logf = open(args.out + ".items.jsonl", "w")
    results, ok_count = [], 0
    t_all = time.time()
    for si, e in enumerate(scored):
        t0 = time.time()
        docs = env.func_docs(e["involved_classes"])
        docs_text = env.format_docs(docs)
        g = gold[e["id"]]
        print(f"  [{si+1}/{len(scored)}] {e['id']} "
              f"turns={len(e['question'])} ...", flush=True)
        decoded = []          # [turn][substep][calls]
        turns_hist = []
        obs_tail = []
        for ti, turn_msgs in enumerate(e["question"]):
            instr = turn_msgs[0]["content"]
            substeps = []
            for sub in range(args.max_substeps):
                if args.backend == "weft":
                    wprompt = weft_prompt(
                        instr if sub == 0 else "(continue: next call)",
                        obs_tail)
                    text = agent.act(wprompt, f"bfcl_{args.category}",
                                     demos_weft)
                else:
                    prompt = env.format_prompt(
                        docs_text, turns_hist,
                        instr if sub == 0 else
                        "(continue: more calls if needed, else DONE)",
                        demos_text=demos_llm)
                    text = agent.act(prompt)
                calls = env.parse_calls(text)
                if not calls or is_done(text):
                    if not calls:
                        break
                results_obs, _ = env.execute_calls(calls, e, agent.name)
                substeps.append(calls)
                obs_tail = (obs_tail + [str(r) for r in results_obs])[-3:]
                turns_hist.append((instr if sub == 0 else "(continue)",
                                   calls, results_obs))
            decoded.append(substeps)
        ok, err = env.score_multi_turn(decoded, e, g, agent.name)
        ok_count += int(ok)
        dt = time.time() - t0
        n_calls = sum(len(c) for ss in decoded for c in ss)
        results.append({"id": e["id"], "ok": ok, "err": err,
                        "secs": round(dt, 3), "n_calls": n_calls,
                        "turns": len(e["question"])})
        logf.write(json.dumps(results[-1]) + "\n")
        logf.flush()
        print(f"  [{si+1}/{len(scored)}] {e['id']}: ok={ok} err={err} "
              f"calls={n_calls} {dt:.1f}s", flush=True)

    summary = {
        "task": f"bfcl_v4_{args.category}", "type": "agentic_multi_turn",
        "n": len(scored), "correct": ok_count, "acc": ok_count / max(len(scored), 1),
        "total_secs": round(time.time() - t_all, 1),
        "secs_per_item": round((time.time() - t_all) / max(len(scored), 1), 3),
        "backend": agent.name, "demo_scenarios": [d["id"] for d in demo_scen],
    }
    if hasattr(agent, "train_secs"):
        summary["train_secs"] = round(agent.train_secs, 1)
        summary["model_bytes"] = agent.model_bytes
    logf.close()
    json.dump(summary, open(args.out, "w"), indent=1)
    print(json.dumps(summary), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["weft", "llama"], required=True)
    ap.add_argument("--category", default="multi_turn_base")
    ap.add_argument("--demo-k", type=int, default=5)
    ap.add_argument("--max-scenarios", type=int, default=40)
    ap.add_argument("--max-substeps", type=int, default=3)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    run_multi_turn(args)


if __name__ == "__main__":
    main()
