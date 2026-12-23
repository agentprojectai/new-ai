#!/usr/bin/env python3
"""E6 failure-mode taxonomy (AN32) — extends e6_analyze with the
capability-CHAIN diagnosis: for each completion, where does the chain
docstring-close -> param-binding -> parseable -> statement -> pass break?

Pure jsonl measurement (HumanEval prompts + completions), no model, no
solver: regex/AST diagnostics on outputs the models already produced.
Classifies every completion into the FIRST broken link:

  doc    prompt's docstring never closed (model still writing prose)
  bind   parses (or not) but never references a signature parameter
         (body cannot depend on inputs -> task impossible)
  parse  binds but completion is not valid Python
  stmt   parses but the target function has no real statement
  sem    has statements but tests fail (wrong semantics)
  pass   tests pass

Usage: e6_failure_taxonomy.py file1.jsonl [file2.jsonl ...]
"""
import ast
import json
import re
import sys
from collections import Counter


def target_name(prompt: str) -> str:
    """Function name = first `def NAME(` in the HumanEval prompt
    (task_id is HumanEval/<idx>, NOT the def name)."""
    m = re.search(r"(?:async\s+)?def\s+(\w+)\s*\(", prompt)
    return m.group(1) if m else ""


def sig_params(prompt: str, task_id: str) -> list[str]:
    """Parameter names of the target function from the prompt text."""
    fname = target_name(prompt) or task_id
    m = re.search(rf"def\s+{re.escape(fname)}\s*\(([^)]*)\)", prompt)
    if not m:
        return []
    params = []
    for part in m.group(1).split(","):
        name = part.split(":")[0].split("=")[0].strip()
        if name and name not in ("self", "cls") and re.fullmatch(r"\w+", name):
            params.append(name)
    return params


def doc_open(prompt: str) -> int:
    """Odd count of triple-quote markers => docstring still open."""
    return (prompt.count('"""') + prompt.count("'''")) % 2


def first_line_class(text: str) -> str:
    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith("#"):
            return "comment"
        if s.startswith(("def ", "class ", "async def ")):
            return "def"
        if s.startswith(("import ", "from ")):
            return "import"
        if s.startswith(('"""', "'''", '"', "'")):
            return "string"
        return "code"
    return "empty"


def target_stmt_ok(prog: str, task_id: str) -> bool:
    try:
        tree = ast.parse(prog)
    except (SyntaxError, ValueError):
        return False
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) \
                and node.name == task_id:
            body = node.body
            if body and isinstance(body[0], ast.Expr) \
                    and isinstance(body[0].value, ast.Constant) \
                    and isinstance(body[0].value.value, str):
                body = body[1:]
            for st in body:
                if isinstance(st, ast.Pass):
                    continue
                if isinstance(st, ast.Expr) \
                        and isinstance(st.value, ast.Constant):
                    continue
                return True
    return False


def parses(prog: str) -> bool:
    try:
        ast.parse(prog)
        return True
    except (SyntaxError, ValueError):
        return False


def classify(rec: dict) -> str:
    prompt = rec.get("prompt", "")
    comp = rec.get("completion", "")
    fname = target_name(prompt)
    params = sig_params(prompt, fname)

    # 1. docstring closure
    if doc_open(prompt) == 1 and '"""' not in comp and "'''" not in comp:
        return "doc"
    # 2. parameter binding (necessary condition for almost every task)
    bound = any(re.search(rf"\b{re.escape(p)}\b", comp) for p in params)
    code = prompt + ("\n# solution:\n" if "# solution:" in comp else "") + comp
    p = parses(code)
    if params and not bound:
        # still allow the rare no-arg task to fall through
        return "bind"
    # 3. parse
    if not p:
        return "parse"
    # 4. statement in target
    if not target_stmt_ok(code, fname):
        return "stmt"
    # 5. semantics
    if not rec.get("passed", False):
        return "sem"
    return "pass"


def main(paths):
    order = ["doc", "bind", "parse", "stmt", "sem", "pass"]
    for path in paths:
        rows = [json.loads(l) for l in open(path) if l.strip()]
        # prompt is not stored in SCR jsonls -> fetch from human-eval
        try:
            from human_eval.data import read_problems
            probs = read_problems()
        except Exception:
            probs = {}
        n = len(rows)
        c = Counter()
        first_line = Counter()
        for r in rows:
            if "prompt" not in r and r.get("task_id") in probs:
                r["prompt"] = probs[r["task_id"]]["prompt"]
            if "prompt" not in r:
                c["unknown"] += 1
                continue
            c[classify(r)] += 1
            first_line[first_line_class(r.get("completion", ""))] += 1
        dist = " | ".join(f"{k} {c[k]:3d} ({100*c[k]/n:4.1f}%)"
                          for k in order if c[k])
        fl = " ".join(f"{k}={v}" for k, v in first_line.most_common(4))
        print(f"{path}\n  n={n}  chain: {dist}"
              + (f" | other {c['unknown']}" if c["unknown"] else ""))
        print(f"  first-line: {fl}")


if __name__ == "__main__":
    main(sys.argv[1:])
