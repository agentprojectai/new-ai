#!/usr/bin/env python3
"""Where does the kept context END (after docstring-close / mid-docstring /
pre-docstring) and how does that relate to parse success? Internal
diagnostic for the presentation line of attack (AN15)."""
import json, sys, re, ast

def kept_end(prompt, ctx=256):
    head = prompt[:ctx]
    # line-aligned? (approximate: does head end with \n or is it the full prompt)
    # classify by docstring state at end of head
    n_open = len(re.findall(r'"""|\'\'\'', head))
    if len(prompt) <= ctx:
        state = "full-prompt"          # everything fits
    elif n_open % 2 == 1:
        state = "mid-docstring"
    else:
        # no unclosed quote — is the tail inside a def body region?
        state = "after-quote-or-pre"
    return state, head.endswith("\n"), len(prompt)

def main(path, ctx=256):
    from human_eval.data import read_problems
    probs = read_problems()
    rows = [json.loads(l) for l in open(path) if l.strip()]
    buckets = {}
    for r in rows:
        pr = probs[r["task_id"]]["prompt"]
        state, nl, plen = kept_end(pr, ctx)
        try:
            ast.parse(pr + (r.get("completion") or "")); ok = True
        except (SyntaxError, ValueError):
            ok = False
        b = buckets.setdefault(state, [0, 0])
        b[0] += ok; b[1] += 1
    for k, (ok, n) in sorted(buckets.items()):
        print(f"  end={k:20s} parse {ok}/{n} = {100*ok/max(n,1):.0f}%")

if __name__ == "__main__":
    ctx = int(sys.argv[1]) if len(sys.argv) > 1 else 256
    for path in sys.argv[2:]:
        print(path.split("/")[-1])
        main(path, ctx)
