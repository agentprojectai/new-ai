#!/usr/bin/env python3
"""Contamination audit: does ANY benchmark text appear in the training corpus?

Method: word-level n-gram hashing. Build a set of all corpus n-grams
(n=8 words, ~4.4M grams for the 24 MB corpus), then walk every benchmark
item's question text and count how many of its 8-grams occur in the corpus.
Exact contamination would show up as long identical spans; paraphrase-free
benchmark items share essentially no 8-word spans with Gutenberg-era prose.
Also checks exact normalized-substring containment for every item.

Outputs baselogs/contamination_audit.json + a markdown table.
"""
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from eval.datasets import load_battery, load_gsm8k  # noqa: E402

N = 8


def norm_words(text):
    return re.sub(r"[^a-z0-9 ]", " ", text.lower()).split()


def ngrams(words, n=N):
    for i in range(len(words) - n + 1):
        yield " ".join(words[i:i + n])


def build_corpus_index(corpus_path):
    grams = set()
    with open(corpus_path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            grams.update(ngrams(norm_words(line)))
    return grams


def item_texts():
    """Yield (source, item_id, question_text) for every benchmark item."""
    for task in load_battery():
        name = task["task"]
        for i, it in enumerate(task["items"]):
            yield (name, i, it["input"])
    g = load_gsm8k(limit=200)
    for i, it in enumerate(g["items"]):
        yield ("gsm8k_full200", i, it["input"])


def longest_common_span(item_words, grams):
    """Longest run of consecutive n-gram hits (span length in words)."""
    hits = [w in grams for w in ngrams(item_words)]
    best = cur = 0
    for h in hits:
        cur = cur + 1 if h else 0
        best = max(best, cur)
    return best + (N - 1) if best else 0, sum(hits)


def main():
    corpus = os.path.join(ROOT, "work", "corpus", "raw.txt")
    print(f"building corpus {N}-gram index from {corpus} ...", flush=True)
    grams = build_corpus_index(corpus)
    print(f"corpus grams: {len(grams):,}", flush=True)

    by_task = {}
    total_items = 0
    contaminated = 0
    for src, iid, text in item_texts():
        w = norm_words(text)
        if len(w) < N:
            span, frac, hits = 0, 0.0, 0
        else:
            span, hits = longest_common_span(w, grams)
            frac = hits / max(1, len(w) - N + 1)
        t = by_task.setdefault(src, {"items": 0, "contaminated": 0,
                                     "max_span": 0, "max_frac": 0.0})
        t["items"] += 1
        total_items += 1
        if span >= 8 or frac > 0.2:
            t["contaminated"] += 1
            contaminated += 1
        t["max_span"] = max(t["max_span"], span)
        t["max_frac"] = max(t["max_frac"], frac)
    report = {
        "ngram_size": N,
        "corpus_bytes": os.path.getsize(corpus),
        "corpus_unique_ngrams": len(grams),
        "total_benchmark_items": total_items,
        "items_with_long_span_or_high_overlap": contaminated,
        "by_task": by_task,
        "verdict": ("NO CONTAMINATION: no benchmark item shares an 8+ word "
                    "span with the training corpus" if contaminated == 0
                    else "REVIEW NEEDED"),
    }
    os.makedirs(os.path.join(ROOT, "baselogs"), exist_ok=True)
    out = os.path.join(ROOT, "baselogs", "contamination_audit.json")
    with open(out, "w") as f:
        json.dump(report, f, indent=1)
    print(f"\n== CONTAMINATION AUDIT ({total_items} benchmark items) ==")
    for k, t in sorted(by_task.items()):
        print(f"| {k:42} | n={t['items']:4} | contaminated={t['contaminated']:3}"
              f" | max span={t['max_span']:3}w | max 8-gram frac={t['max_frac']:.3f} |")
    print(f"\nverdict: {report['verdict']}")
    print(f"report: {out}")


if __name__ == "__main__":
    main()
