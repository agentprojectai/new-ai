"""Compile docs/RESULTS.md from the raw battery logs in baselogs/."""
import json
import os
import sys

ROOT = "/home/user/new-ai"
LOGS = os.path.join(ROOT, "baselogs")

ORDER = ["word_sorting", "web_of_lies", "multistep_arithmetic_two",
         "repeat_copy_logic", "simple_text_editing",
         "date_understanding", "logical_deduction_three_objects",
         "tracking_shuffled_objects_three_objects",
         "mmlu_redux", "gsm8k"]


def load(name):
    p = os.path.join(LOGS, name)
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return json.load(f)


def table_for(run, label):
    rows = []
    by = {r["task"]: r for r in run["results"]}
    tot_n = tot_c = 0
    for t in ORDER:
        r = by.get(t)
        if not r:
            continue
        rows.append(f"| {t} | {r['type']} | {r['n']} | {r['correct']} | "
                    f"**{r['acc']*100:.1f}%** | {r['secs_per_item']}s |")
        tot_n += r["n"]
        tot_c += r["correct"]
    if tot_n:
        rows.append(f"| **overall** | | {tot_n} | {tot_c} | "
                    f"**{100*tot_c/tot_n:.1f}%** | |")
    return "\n".join(rows)


def main():
    llm = load("llm_direct.json")
    think = load("llm_think.json")
    weft = load("weft.json")

    out = ["# RESULTS — WEFT vs MiniCPM5-2B", ""]
    out.append("Raw per-item logs: `baselogs/*.items.jsonl`. "
               "Protocol: docs/EXPERIMENTS.md §4.")
    out.append("")
    header = ("| task | type | n | correct | accuracy | s/item |\n"
              "|---|---|---|---|---|---|")
    for run, label in [(llm, "MiniCPM5-2B (direct mode)"),
                       (think, "MiniCPM5-2B (deep-thinking subset)"),
                       (weft, "WEFT (weightless machine)")]:
        if run is None:
            out.append(f"\n## {label}\n\n_(missing)_")
            continue
        out.append(f"\n## {label}\n")
        if "peak_rss_kb" in run:
            out.append(f"peak RSS: {run['peak_rss_kb']/1024:.0f} MB"
                       + (f" | model bytes: {run['results'][0]['model_bytes']:,}"
                          if run.get("results") else ""))
        out.append("")
        out.append(header)
        out.append(table_for(run, label))
    path = os.path.join(ROOT, "docs", "RESULTS.md")
    with open(path, "w") as f:
        f.write("\n".join(out) + "\n")
    print("wrote", path)


if __name__ == "__main__":
    main()
