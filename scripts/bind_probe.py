#!/usr/bin/env python3
"""Bind probe (AN32): measure raw in-context identifier binding — can the
model copy the prompt's parameter names into a generated body?

INTERNAL DIAGNOSTIC ONLY (like byte_class_acc): synthetic generic
prompts, never a claim metric; external benchmarks carry all claims
(anti-cheating rules). Two name families per prompt:
  * nonce names (zorbl/flimnap-style) — cannot come from pretraining,
    so a mention proves COPY from the prompt;
  * common names (items/sep) — measures the seen-vs-new gap that
    tiny-python-llm reports independently (55.6% vs 27.4% top-1).

Usage:
  python3 scripts/bind_probe.py --checkpoint work/t13.pt --ctx 512 \
      [--d 384 --layers 6 --n 24 --max-tokens 96]
"""
import argparse
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

NONCE = ["zorbl", "flimnap", "wibble", "gronk", "plinth", "mimsy"]
COMMON = ["items", "sep", "total", "count", "value", "data"]

TEMPLATES = [
    'def probe_fn({p1}, {p2}):\n    """Compute a result."""\n',
    'def probe_fn({p1}, {p2}):\n    """Return the processed input."""\n    \n',
    'def probe_fn({p1}):\n    """Do the thing."""\n',
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--arch", choices=["plain", "conv", "convar"],
                    default="plain")
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--d", type=int, default=384)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--max-tokens", type=int, default=96)
    ap.add_argument("--eos", action="store_true")
    args = ap.parse_args()

    import torch
    from v2_train_proposer import (ProposerLM, ConvProposer, ConvARProposer,
                                   encode, set_eos)
    if args.eos:
        set_eos(True)
    cls = {"plain": ProposerLM, "conv": ConvProposer,
           "convar": ConvARProposer}[args.arch]
    model = cls(d=args.d, layers=args.layers, ctx=args.ctx)
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu"))
    model.eval()

    rows = []
    for i in range(args.n):
        fam = "nonce" if i % 2 == 0 else "common"
        pool = NONCE if fam == "nonce" else COMMON
        p1 = pool[i % len(pool)]
        p2 = pool[(i + 3) % len(pool)]
        prompt = TEMPLATES[i % len(TEMPLATES)].format(p1=p1, p2=p2)
        ids = encode(prompt).tolist()[:args.ctx]
        with torch.no_grad():
            out = model.generate(ids, max_new=args.max_tokens)
        comp = "".join(chr(b) for b in out
                       if b in (9, 10, 13) or 32 <= b < 128)
        bound = [p for p in (p1, p2)
                 if re.search(rf"\b{re.escape(p)}\b", comp)]
        try:
            import ast
            ast.parse(prompt + comp)
            parses = True
        except (SyntaxError, ValueError):
            parses = False
        rows.append((fam, bool(bound), parses, comp))

    n = len(rows)
    for fam in ("nonce", "common"):
        sub = [r for r in rows if r[0] == fam]
        b = sum(r[1] for r in sub)
        p = sum(r[2] for r in sub)
        print(f"{fam:6s} n={len(sub)}  bind {b}/{len(sub)} "
              f"({100*b/max(len(sub),1):.0f}%)  parse {p}/{len(sub)}")
    # one sample per family for qualitative reading
    for fam in ("nonce", "common"):
        for r in rows:
            if r[0] == fam:
                print(f"[{fam} sample] {r[3][:120]!r}")
                break


if __name__ == "__main__":
    main()
