"""Merge train + bench outputs, score text coherence, write metrics.json.

python scripts/score.py --dir experiments/logs/w1/dense
"""
import argparse
import json
import os
import re
from collections import Counter


def ngram_stats(text: str):
    toks = re.findall(r"[A-Za-z]+|[^\sA-Za-z]", text.lower())
    if len(toks) < 8:
        return {"distinct2": 0.0, "repeat4_max": 0, "words": len(toks)}
    bigrams = list(zip(toks[:-1], toks[1:]))
    d2 = len(set(bigrams)) / len(bigrams)
    four = [tuple(toks[i:i + 4]) for i in range(len(toks) - 3)]
    counts = Counter(four)
    # longest run of one repeated 4-gram consecutively
    max_run, run = 1, 1
    for i in range(1, len(four)):
        if four[i] == four[i - 1]:
            run += 1
            max_run = max(max_run, run)
        else:
            run = 1
    return {"distinct2": round(d2, 3), "repeat4_max": max_run,
            "repeat4_max_count": counts.most_common(1)[0][1] if four else 0,
            "words": len(toks)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    args = ap.parse_args()
    d = args.dir

    with open(os.path.join(d, "metrics_train.json")) as f:
        mt = json.load(f)
    bench = {}
    bp = os.path.join(d, "bench.json")
    if os.path.exists(bp):
        with open(bp) as f:
            bench = json.load(f)

    samples = ""
    sp = os.path.join(d, "samples.txt")
    if os.path.exists(sp):
        with open(sp, "rb") as f:
            samples = f.read().decode("utf-8", errors="replace")
    blocks = [b.strip() for b in samples.split("\n---\n") if b.strip()]

    coh = {"n_samples": len(blocks)}
    if not blocks:
        coh.update({"gate_repetition": False, "gate_distinct2": False,
                    "gate_sentences": False, "note": "no non-empty samples"})
    if blocks:
        per = [ngram_stats(b) for b in blocks]
        coh.update({
            "distinct2_mean": round(sum(p["distinct2"] for p in per) / len(per), 3),
            "repeat4_max": max(p["repeat4_max"] for p in per),
            "words_mean": round(sum(p["words"] for p in per) / len(per), 1),
            "terminal_punct_ratio": round(
                sum(b.count(".") + b.count("!") + b.count("?") for b in blocks)
                / max(1, sum(p["words"] for p in per)), 3),
        })
        # gate checks (spec section 3.2 C)
        coh["gate_repetition"] = coh["repeat4_max"] < 6
        coh["gate_distinct2"] = coh["distinct2_mean"] >= 0.75
        coh["gate_sentences"] = coh["terminal_punct_ratio"] >= 0.03 and len(blocks) >= 3

    merged = {**mt, "bench": bench, "coherence": coh}
    with open(os.path.join(d, "metrics.json"), "w") as f:
        json.dump(merged, f, indent=2)
    print(json.dumps({
        "idea": mt["idea"],
        "val_ppl_q": mt.get("val_ppl_q"),
        "steps": mt.get("steps_done"),
        "decode_tps": bench.get("decode_tps"),
        "peak_rss_mb": round(bench.get("peak_rss_kb", 0) / 1024, 1),
        "coherence_gates": [coh.get("gate_repetition"), coh.get("gate_distinct2"),
                            coh.get("gate_sentences")],
    }, indent=2))


if __name__ == "__main__":
    main()
