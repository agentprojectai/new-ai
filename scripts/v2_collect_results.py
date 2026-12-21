"""V2: collect every E6/E7 result file into one comparison table.

Reads (whatever exists):
  docs/RESULTS_V2_E6_minicpm.jsonl            MiniCPM HumanEval
  docs/RESULTS_V2_E6_proposer_*.jsonl         proposer HumanEval variants
  work/e6_proposer_big*.jsonl / e6r_*          big-model / RAG runs
  docs/RESULTS_V2_E7_minicpm.jsonl            MiniCPM agentic
  work/e7_*.jsonl                              proposer agentic variants

Writes docs/RESULTS_V2_E6E7.md and prints it.
"""
import glob
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load(path):
    rows = {}
    for line in open(path):
        try:
            r = json.loads(line)
            rows[r["task_id"] if "task_id" in r else r["task"]] = r
        except (ValueError, KeyError):
            continue
    return rows


def e6_line(name, path):
    rows = load(path)
    if not rows:
        return None
    n = len(rows)
    p = sum(1 for r in rows.values() if r.get("passed"))
    return f"| {name} | {p}/{n} | {100 * p / n:.1f} % |"


def e7_line(name, path):
    rows = load(path)
    if not rows:
        return None
    n = len(rows)
    s = sum(1 for r in rows.values() if r.get("solved"))
    detail = ", ".join(
        f"{t}: {'Y' if r.get('solved') else 'n'}"
        for t, r in sorted(rows.items()))
    return f"| {name} | {s}/{n} | {detail} |"


def main():
    e6_files = [
        ("MiniCPM5-2B (baseline)", "docs/RESULTS_V2_E6_minicpm.jsonl"),
        ("ours plain@256 (small)", "docs/RESULTS_V2_E6_proposer_plain.jsonl"),
        ("ours conv@1024 (small)", "docs/RESULTS_V2_E6_proposer_conv.jsonl"),
    ] + [(os.path.basename(p), p) for p in sorted(
        glob.glob(os.path.join(ROOT, "work", "e6_proposer_*.jsonl"))
        + glob.glob(os.path.join(ROOT, "work", "e6r_*.jsonl")))]
    e7_files = [
        ("MiniCPM5-2B (baseline)", "docs/RESULTS_V2_E7_minicpm.jsonl"),
        ("ours plain@256 (small)", "docs/RESULTS_V2_E7_proposer_plain.jsonl"),
        ("ours conv@1024 (small)", "docs/RESULTS_V2_E7_proposer_conv.jsonl"),
    ] + [(os.path.basename(p), p) for p in sorted(
        glob.glob(os.path.join(ROOT, "work", "e7_*.jsonl"))
        + glob.glob(os.path.join(ROOT, "work", "e7r_*.jsonl")))]

    out = ["# V2 E6/E7 comparison (auto-collected)", ""]

    def sig(path):
        rows = load(path)
        return tuple(sorted(
            (k, bool(r.get("passed", r.get("solved"))))
            for k, r in rows.items()))

    out += ["## E6 — official HumanEval pass@1", "",
            "| system | passed | pass@1 |", "|---|---|---|"]
    seen, done = set(), set()
    for name, rel in e6_files:
        p = rel if os.path.isabs(rel) else os.path.join(ROOT, rel)
        if p in seen or not os.path.exists(p):
            continue
        seen.add(p)
        s = sig(p)
        if s in done:  # same run saved under docs/ and work/
            continue
        done.add(s)
        line = e6_line(name, p)
        if line:
            out.append(line)
    out += ["", "## E7 — agentic tasks (pdf, csv, refactor)", "",
            "| system | solved | detail |", "|---|---|---|"]
    seen, done = set(), set()
    for name, rel in e7_files:
        p = rel if os.path.isabs(rel) else os.path.join(ROOT, rel)
        if p in seen or not os.path.exists(p):
            continue
        seen.add(p)
        s = sig(p)
        if s in done:
            continue
        done.add(s)
        line = e7_line(name, p)
        if line:
            out.append(line)
    out.append("")
    text = "\n".join(out)
    dest = os.path.join(ROOT, "docs", "RESULTS_V2_E6E7.md")
    open(dest, "w").write(text)
    print(text)
    print(f"-> {dest}")


if __name__ == "__main__":
    main()
