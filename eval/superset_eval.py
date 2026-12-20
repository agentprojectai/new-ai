#!/usr/bin/env python3
"""Overfitting/contamination validation: evaluate WEFT on benchmark items
that were NEVER part of development or the scored battery.

Two evidence classes:
1. BIG-bench supersets — for BBH tasks, the BBH battery uses <= 250 items
   sampled from the full BIG-bench task. This script scores the *remaining*
   BIG-bench items (disjoint from BBH by normalized question text, and from
   the 5 induction demos) with the identical induced system: same corpus,
   same 5 demos, same programs. Zero-shot on unseen items.
2. Sibling tasks — BBH variants never used anywhere during development:
   logical_deduction_five/seven_objects (order ISA at unseen n) and
   tracking_shuffled_objects_five/seven_objects (cursor machinery at unseen
   chain length). Fresh demo induction per task, standard protocol.

Writes baselogs/superset_eval.json and prints a table.
"""
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from eval.datasets import load_bbh  # noqa: E402
from eval.run_battery import (select_diverse_demos, score_gen,  # noqa: E402
                              window_demo)
from eval.backends import LETTERS  # noqa: E402
from eval.backends import WeftBackend  # noqa: E402
from weft.system import build_system  # noqa: E402


def nkey(text):
    """Normalization for BBH-vs-BIG-bench item identity."""
    return " ".join(text.split()).lower()


def bbh_supersets():
    """(name, bbh_items, big_items, big_key_fn, make_item) for BBH tasks
    that exist as static BIG-bench tasks."""
    def date_item(ex):
        opts = list(ex["target_scores"].keys())
        ans = max(range(len(opts)), key=lambda i: ex["target_scores"][opts[i]])
        inp = ex["input"] + "\nOptions:\n" + "\n".join(
            f"({LETTERS[i]}) {o}" for i, o in enumerate(opts))
        return {"input": inp, "options": opts, "answer": ans,
                "target_value": opts[ans],
                "target": "(%s)" % LETTERS[ans]}

    def word_item(ex):
        return {"input": "Sort the following words alphabetically: List: "
                + ex["input"], "target": ex["target"]}

    def dyck_item(ex):
        opts = list(ex["target_scores"].keys())
        ans = max(range(len(opts)), key=lambda i: ex["target_scores"][opts[i]])
        return {"input": ("Complete the rest of the sequence, making sure "
                          "that the parentheses are closed properly. Input: "
                          + ex["input"]),
                "target": opts[ans]}

    return [
        ("date_understanding", "date_understanding",
         lambda ex: nkey(ex["input"].split("\nOptions")[0]), date_item),
        ("word_sorting", "word_sorting",
         lambda ex: nkey(" ".join(ex["input"].split())), word_item),
        ("dyck_languages", "dyck_languages",
         lambda ex: nkey(" ".join(ex["input"].split())), dyck_item),
    ]


def main():
    print("[1/3] building system (train on raw corpus)...", flush=True)
    system, train_secs, model_bytes = build_system()
    backend = WeftBackend(system)
    report = {"train_secs": train_secs, "model_bytes": model_bytes,
              "superset": {}, "siblings": {}}

    print("[2/3] BIG-bench superset evaluation...", flush=True)
    for bbh_name, big_name, raw_key, make_item in bbh_supersets():
        bbh_task = load_bbh(bbh_name)
        items = bbh_task["items"]
        if all("target_value" in it for it in items[:window_demo]):
            demos = select_diverse_demos(items, k=5,
                                         target_of=lambda it: it["target_value"])
        else:
            demos = select_diverse_demos(items, k=5)
        bb_keys = set()
        for it in items:
            s = it["input"]
            if "\nOptions:" in s:
                s = s.split("\nOptions")[0]
            elif "List: " in s:
                s = s.split("List: ", 1)[1]
            elif "Input: " in s:
                s = s.split("Input: ", 1)[1]
            bb_keys.add(nkey(s))
        sup = []
        raw_path = os.path.join(ROOT, "work", "deps", "bigbench", "bigbench",
                                "benchmark_tasks", big_name, "task.json")
        raw = json.load(open(raw_path))
        for ex in raw["examples"]:
            k = raw_key(ex)
            if k in bb_keys:
                continue
            sup.append(make_item(ex))
        correct = 0
        for it in sup:
            pred = backend.gen(bbh_name, demos, it["input"])
            if score_gen(bbh_name, pred, it["target"]):
                correct += 1
        acc = correct / max(1, len(sup))
        report["superset"][bbh_name] = {
            "n": len(sup), "correct": correct, "acc": acc,
            "bbh_n": len(items) - 5}
        print(f"  {bbh_name}: {correct}/{len(sup)} = {acc*100:.1f}% "
              f"(battery BBH subset: {report['superset'][bbh_name]['bbh_n']} items)",
              flush=True)

    print("[3/3] sibling-task transfer (never used in development)...",
          flush=True)
    for name in ("logical_deduction_five_objects",
                 "logical_deduction_seven_objects",
                 "tracking_shuffled_objects_five_objects",
                 "tracking_shuffled_objects_seven_objects"):
        try:
            task = load_bbh(name)
        except FileNotFoundError:
            print(f"  {name}: dataset missing, skipped")
            continue
        items = task["items"]
        demos = select_diverse_demos(items, k=5,
                                     target_of=lambda it: it["target_value"])
        scored = [it for it in items if it not in demos]
        correct = 0
        for it in scored:
            pred = backend.gen(name, demos, it["input"])
            if score_gen(name, pred, it["target"]):
                correct += 1
        acc = correct / max(1, len(scored))
        report["siblings"][name] = {"n": len(scored), "correct": correct,
                                    "acc": acc}
        print(f"  {name}: {correct}/{len(scored)} = {acc*100:.1f}%", flush=True)

    out = os.path.join(ROOT, "baselogs", "superset_eval.json")
    with open(out, "w") as f:
        json.dump(report, f, indent=1)
    print(f"report: {out}")


if __name__ == "__main__":
    main()
