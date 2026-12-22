#!/usr/bin/env python3
"""Standard E6 SCR analyzer: pass@1 + parse% + STATEMENT-level parse%
(real code in the target function) + loop% + def% for any SCR jsonl
(internal capability diagnostics, not external claims)."""
import json, sys, re, ast

def target_stmt_ok(prog):
    """True if the FIRST function def in prog has >=1 real statement in
    its body (not just docstring/comments/pass)."""
    try:
        tree = ast.parse(prog)
    except (SyntaxError, ValueError):
        return False
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            body = node.body
            # drop leading docstring
            if (body and isinstance(body[0], ast.Expr)
                    and isinstance(body[0].value, (ast.Constant,))):
                body = body[1:]
            for st in body:
                if isinstance(st, ast.Pass):
                    continue
                if isinstance(st, ast.Expr) and isinstance(
                        st.value, ast.Constant) and isinstance(
                        st.value.value, str):
                    continue  # comment-echo prose lands as Expr? no — but be safe
                if isinstance(st, ast.Expr) and isinstance(
                        st.value, ast.Constant):
                    continue
                return True
            return False
    return False

def analyze(path, problems=None):
    rows = [json.loads(l) for l in open(path) if l.strip()]
    if not rows:
        print(f"{path}: empty"); return
    p = sum(1 for r in rows if r.get("passed"))
    ok = stmt = run = ctl = dname = 0
    for r in rows:
        c = r.get("completion") or ""
        prog = (problems.get(r["task_id"], {}).get("prompt", "") + c) \
            if problems else None
        if prog is not None:
            try:
                ast.parse(prog); ok += 1
            except (SyntaxError, ValueError):
                pass
            if target_stmt_ok(prog):
                stmt += 1
        # AN31: split the old ambiguous `loop` counter into TWO metrics —
        #   run  = byte-run pathology (byte repeated 13+ times; LOWER better)
        #   ctl  = loop-construction presence (for/while; presence, not score)
        run += bool(re.search(r"(.)\1{12,}", c))
        ctl += bool(re.search(r"\b(for|while)\b", c))
        dname += bool(re.search(r"def [A-Za-z_]+\(", c))
    n = len(rows)
    extra = (f"  parse {ok}/{n} ({100*ok/n:.0f}%)  stmt {stmt}/{n} "
             f"({100*stmt/n:.0f}%)  def {dname}  run {run}  ctl {ctl}"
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
