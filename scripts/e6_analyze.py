#!/usr/bin/env python3
"""Standard E6 SCR analyzer: pass@1 + parse% + loop% + def% for any
SCR jsonl (internal capability diagnostics, not external claims)."""
import json, sys, re, ast

def analyze(path, problems=None):
    rows = [json.loads(l) for l in open(path) if l.strip()]
    if not rows:
        print(f"{path}: empty"); return
    p = sum(1 for r in rows if r.get("passed"))
    ok = loop = dname = 0
    for r in rows:
        c = r.get("completion") or ""
        prog = (problems.get(r["task_id"], {}).get("prompt", "") + c) \
            if problems else None
        if prog is not None:
            try:
                ast.parse(prog); ok += 1
            except (SyntaxError, ValueError):
                pass
        loop += bool(re.search(r"(.)\1{12,}", c))
        dname += bool(re.search(r"def [A-Za-z_]+\(", c))
    n = len(rows)
    extra = (f"  parse {ok}/{n} ({100*ok/n:.1f}%)  def {dname}  loop {loop}"
             if problems else "")
    print(f"{path.split('/')[-1]:34s} pass {p}/{n} ({100*p/n:.1f}%){extra}")

if __name__ == "__main__":
    problems = None
    try:
        from human_eval.data import read_problems
        problems = read_problems()
    except Exception:
        pass
    for path in sys.argv[1:]:
        analyze(path, problems)
