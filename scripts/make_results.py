#!/usr/bin/env python3
"""Compile battery results into summary JSON + markdown tables.

Reads baselogs/*.items.jsonl (item-level logs) plus baselogs/weft.json
(WEFT summary incl. model_bytes/train_secs/peak_rss_kb) and the recorded
baseline profile constants. Emits results.json and prints markdown tables.

LLM battery ran in several parts after a harness crash (socket timeout);
each part is a separate .items.jsonl. Per-task precedence below assigns
each task to exactly one part file (first match wins), so no item is
double-counted.
"""
import argparse
import glob
import json
import statistics
from collections import defaultdict

REASONING_TASKS = [
    "word_sorting", "web_of_lies", "multistep_arithmetic_two",
    "dyck_languages",
    "repeat_copy_logic", "simple_text_editing",
    "date_understanding", "logical_deduction_three_objects",
    "tracking_shuffled_objects_three_objects",
]
SECONDARY_TASKS = ["mmlu_redux", "gsm8k"]

# task -> ordered part files (basename prefix) that may contribute it
LLM_PARTS = [
    ("llm_direct", ["word_sorting", "web_of_lies", "multistep_arithmetic_two"]),
    ("llm_mc1", ["date_understanding", "logical_deduction_three_objects",
                 "tracking_shuffled_objects_three_objects"]),
    ("llm_mc2", ["mmlu_redux", "gsm8k"]),
    ("llm_gen2", ["repeat_copy_logic", "simple_text_editing"]),
    ("llm_multistep", ["multistep_arithmetic_two"]),  # fallback only
]

# Baseline profile (measured, docs/baselogs/profile_baseline.md):
GGUF_BYTES = 1_561_318_368
GGUF_SHA256 = "ec2d58012dd9b0915876a526ed4a6b39e56f4644422d52ad16d820b7c3f99602"
LLM_PEAK_RSS_KB = 2_750_328
LLM_PROMPT_TOK_S = 26.79
LLM_GEN_TOK_S = 8.79


def load_items(path):
    out = []
    for line in open(path):
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue  # trailing partial line during flush
    return out


def summarize(items):
    by = defaultdict(lambda: [0, 0, []])
    for r in items:
        t = r["task"]
        by[t][0] += int(r["ok"])
        by[t][1] += 1
        by[t][2].append(r["secs"])
    out = {}
    for t, (ok, n, secs) in by.items():
        out[t] = {
            "n": n, "correct": ok, "acc": ok / max(n, 1),
            "secs_total": sum(secs),
            "secs_first": secs[0] if secs else 0.0,
            "secs_median_steady": statistics.median(secs[1:]) if len(secs) > 1 else None,
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baselogs", default="baselogs")
    ap.add_argument("--out", default="results.json")
    args = ap.parse_args()

    # ---- WEFT: single source of truth
    weft_summary = json.load(open(f"{args.baselogs}/weft.json"))
    weft_items = load_items(f"{args.baselogs}/weft.json.items.jsonl")
    weft = summarize(weft_items)

    # ---- LLM: merge part files by task precedence
    claimed = set()
    llm_items = []
    parts_used = {}
    for part, tasks in LLM_PARTS:
        path = f"{args.baselogs}/{part}.json.items.jsonl"
        try:
            its = load_items(path)
        except FileNotFoundError:
            continue
        take = [r for r in its if r["task"] in tasks and r["task"] not in claimed]
        claimed |= {r["task"] for r in take}
        llm_items.extend(take)
        if take:
            parts_used[part] = len(take)
    llm = summarize(llm_items)

    def row(task):
        w = weft.get(task, {})
        l = llm.get(task, {})
        return {
            "task": task,
            "weft_acc": w.get("acc"), "weft_n": w.get("n"),
            "llm_acc": l.get("acc"), "llm_n": l.get("n"),
            "weft_steady_s": w.get("secs_median_steady"),
            "llm_s_per_item": (l.get("secs_total", 0) / l["n"]) if l.get("n") else None,
        }

    res = {
        "protocol": "first-12 demos (k=5 by target diversity) excluded from scoring; "
                    "gen=exact match, gsm8k=numeric, mmlu/letter tasks=choice accuracy; "
                    "identical items per system (seeded selection)",
        "model": {
            "llm": {"name": "MiniCPM5-2B Q4_K_M (llama.cpp, direct mode)",
                    "gguf_bytes": GGUF_BYTES, "gguf_sha256": GGUF_SHA256,
                    "peak_rss_kb": LLM_PEAK_RSS_KB,
                    "prompt_tok_s": LLM_PROMPT_TOK_S, "gen_tok_s": LLM_GEN_TOK_S},
            "weft": {"corpus_bytes": 24_046_985,
                     "model_bytes": weft_summary["results"][0]["model_bytes"] if weft_summary.get("results") else None,
                     "train_secs": weft_summary["results"][0]["train_secs"] if weft_summary.get("results") else None,
                     "peak_rss_kb": weft_summary.get("peak_rss_kb")},
        },
        "tasks": {t: {"weft": weft.get(t), "llm": llm.get(t)}
                  for t in REASONING_TASKS + SECONDARY_TASKS},
        "rows": [row(t) for t in REASONING_TASKS + SECONDARY_TASKS],
        "llm_parts_used": parts_used,
    }

    def avg(accs):
        accs = [a for a in accs if a is not None]
        return sum(accs) / len(accs) if accs else None

    res["reasoning_avg"] = {
        "weft": avg([weft.get(t, {}).get("acc") for t in REASONING_TASKS]),
        "llm": avg([llm.get(t, {}).get("acc") for t in REASONING_TASKS]),
        "note": "macro-average over the 8 BBH-reasoning tasks",
    }
    res["secondary_avg"] = {
        "weft": avg([weft.get(t, {}).get("acc") for t in SECONDARY_TASKS]),
        "llm": avg([llm.get(t, {}).get("acc") for t in SECONDARY_TASKS]),
    }

    with open(args.out, "w") as f:
        json.dump(res, f, indent=1)

    # markdown
    print("| task | n | WEFT acc | MiniCPM5-2B (direct) acc | WEFT steady/item | LLM s/item |")
    print("|---|---|---|---|---|---|")
    for r in res["rows"]:
        wa = f"{r['weft_acc']*100:.1f}%" if r["weft_acc"] is not None else "—"
        la = f"{r['llm_acc']*100:.1f}%" if r["llm_acc"] is not None else "—"
        ws = f"{r['weft_steady_s']*1000:.1f} ms" if r["weft_steady_s"] is not None else "—"
        ls = f"{r['llm_s_per_item']:.1f} s" if r["llm_s_per_item"] is not None else "—"
        print(f"| {r['task']} | {r['weft_n'] or r['llm_n']} | {wa} | {la} | {ws} | {ls} |")
    ra = res["reasoning_avg"]
    print(f"\nreasoning macro-avg: WEFT {ra['weft']*100:.1f}% vs LLM "
          f"{(ra['llm'] or 0)*100:.1f}%")
    print(f"secondary macro-avg (MMLU+GSM8K): WEFT {(res['secondary_avg']['weft'] or 0)*100:.1f}% vs LLM "
          f"{(res['secondary_avg']['llm'] or 0)*100:.1f}%")


if __name__ == "__main__":
    main()
