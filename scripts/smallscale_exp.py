"""Small-scale falsification experiments (sandbox, 2 CPU cores).

Tests the two levers that AN14/AN15 left unmeasured, at a scale that
finishes in minutes, on REAL code (requests + flask, fetched via
codeload) with a file-level held-out split. Internal diagnostics only:
held-out function-body NLL, parse rate, statement-in-target rate,
exact-body rate. NOT an external benchmark claim — the external test
remains HumanEval (scripts/v2_humaneval_eval.py) on the GH fleet.

Arms (one factor at a time, same seed/data/budget):
  plain     random windows, all-token CE loss (current prod recipe)
  bodyloss  random windows, CE loss ONLY on indented body-line bytes
            (docstring / signature / comment bytes = pure context)
Then, per arm: greedy decode vs sample k=12 (T=0.8) on held-out
function prompts (signature + docstring -> body).

Usage:  OMP_NUM_THREADS=2 python3 scripts/smallscale_exp.py \
            --steps 500 --out work/smallscale.json
"""
import argparse, ast, hashlib, json, os, re, sys, time
os.environ.setdefault("OMP_NUM_THREADS", "2")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import torch

from v2_train_proposer import ProposerLM, encode  # noqa: E402

CORPUS = os.path.join(ROOT, "work", "deps", "smallcorpus")


def load_files():
    paths = []
    for dp, _dn, fn in os.walk(CORPUS):
        for f in sorted(fn):
            if f.endswith(".py"):
                paths.append(os.path.join(dp, f))
    train, val = [], []
    for p in paths:
        try:
            with open(p, "rb") as fh:
                data = fh.read()
        except OSError:
            continue
        if len(data) < 2000:
            continue
        h = int(hashlib.md5(p.encode()).hexdigest()[:8], 16)
        (val if h % 5 == 0 else train).append(data)
    return train, val


def body_mask(window_bytes: bytes) -> bytes:
    """1 for bytes on indented body lines (not comment-only, not inside
    a triple-quoted docstring), 0 otherwise. Line-scan only."""
    mask = bytearray(len(window_bytes))
    in_tq = None
    pos = 0
    for line in window_bytes.splitlines(keepends=True):
        if in_tq:
            if in_tq in line:
                in_tq = None
            pos += len(line)
            continue
        stripped = line.strip()
        indent = len(line) - len(line.lstrip(b" \t"))
        is_body = indent >= 4 and stripped and not stripped.startswith(b"#")
        if is_body and b'"""' in line:
            # docstring start inside a body line: count up to it only
            pass
        if stripped.startswith(b'"""') or stripped.startswith(b"'''"):
            in_tq = stripped[:3]
            is_body = False
        if is_body:
            mask[pos:pos + len(line)] = b"\x01" * len(line)
        pos += len(line)
    return bytes(mask)


def extract_functions(val_files, cap=40):
    """Top-level defs from held-out files (ast, dataset construction
    only): prompt = source through the docstring (or the signature),
    target = the remaining body lines."""
    out = []
    for data in val_files:
        text = data.decode("utf-8", errors="replace")
        try:
            tree = ast.parse(text)
        except SyntaxError:
            continue
        lines = text.splitlines()
        for node in tree.body:
            if not isinstance(node, ast.FunctionDef):
                continue
            prompt_end = node.lineno
            first = node.body[0] if node.body else None
            if (isinstance(first, ast.Expr)
                    and isinstance(first.value, ast.Constant)
                    and isinstance(first.value.value, str)):
                prompt_end = first.end_lineno
            prompt = "\n".join(lines[node.lineno - 1:prompt_end]) + "\n"
            body = "\n".join(lines[prompt_end:node.end_lineno])
            if 30 <= len(prompt.encode()) <= 180 and 15 <= len(body.encode()) <= 200:
                out.append({"prompt": prompt, "body": body})
                if len(out) >= cap:
                    return out
    return out

def get_batch(data: bytes, B, T, rng, body_loss):
    starts = [rng.randrange(0, len(data) - T - 1) for _ in range(B)]
    idx = torch.tensor([[(b if b < 128 else 63) for b in data[s:s + T + 1]]
                        for s in starts], dtype=torch.long)
    if not body_loss:
        return idx, None
    masks = []
    for s in starts:
        m = body_mask(data[s:s + T])  # mask aligns with targets idx[:,1:]
        masks.append([1 if b else 0 for b in m])
    return idx, torch.tensor(masks, dtype=torch.float)


def train_arm(name, data, steps, args, rng):
    torch.manual_seed(0)
    model = ProposerLM(d=args.d, layers=args.layers, heads=args.heads,
                       ffn=args.d * 4, ctx=args.ctx)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    body_loss = (name == "bodyloss")
    t0 = time.time()
    for step in range(steps):
        idx, w = get_batch(data, args.B, args.ctx, rng, body_loss)
        logits = model(idx[:, :-1])[0]
        tgt = idx[:, 1:]
        loss = torch.nn.functional.cross_entropy(
            logits.reshape(-1, 128), tgt.reshape(-1), reduction="none"
        ).view(tgt.shape)
        if body_loss:
            loss = (loss * w).sum() / w.sum().clamp(min=1.0)
        else:
            loss = loss.mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 100 == 0 or step == steps - 1:
            print(f"[{name}] step {step} loss {loss.item():.4f} "
                  f"{time.time()-t0:.0f}s", flush=True)
    return model


def body_nll(model, funcs, args):
    """NLL of held-out body bytes given the prompt (the B2 yardstick)."""
    model.eval()
    vals = []
    with torch.no_grad():
        for f in funcs:
            full = encode(f["prompt"] + f["body"]).tolist()
            pids = encode(f["prompt"]).tolist()
            seq = torch.tensor([full[:args.ctx]], dtype=torch.long)
            logits = model(seq[:, :-1])[0][0]
            tgt = torch.tensor(full[1:args.ctx])
            nll = torch.nn.functional.cross_entropy(
                logits[:len(tgt)], tgt, reduction="none")
            # body positions: index >= len(pids)-1 in target space
            body = nll[max(0, len(pids) - 1):]
            if len(body):
                vals.append(body.mean().item())
    return sum(vals) / max(1, len(vals))


def clean_completion(prompt, gen):
    cut = len(gen)
    for marker in ("\n\n", "\ndef ", "\nclass ", "\n@"):
        i = gen.find(marker)
        if i >= 0:
            cut = min(cut, i)
    return gen[:cut].rstrip()


def score(prompt, body, gen):
    comp = clean_completion(prompt, gen)
    try:
        tree = ast.parse(prompt + comp)
        fn = next((n for n in tree.body if isinstance(n, ast.FunctionDef)), None)
        stmt = bool(fn and len(fn.body) >= 1)
        parse = True
    except SyntaxError:
        parse, stmt = False, False
    exact = comp.strip() == body.strip()
    return parse, stmt, exact


def decode_eval(model, funcs, args, mode):
    model.eval()
    n_parse = n_stmt = n_exact = 0
    with torch.no_grad():
        for f in funcs:
            ids = encode(f["prompt"]).tolist()[:model.ctx]
            if mode == "greedy":
                gen = "".join(chr(b) for b in model.generate(
                    ids, max_new=120, temperature=0.0) if 9 <= b < 128)
                if score(f["prompt"], f["body"], gen)[2]:
                    n_exact += 1
                p, s, _ = score(f["prompt"], f["body"], gen)
                n_parse += p; n_stmt += s
            else:
                torch.manual_seed(hash(f["prompt"]) & 0xFFFF)
                any_parse = any_stmt = any_exact = False
                for _ in range(args.k):
                    gen = "".join(chr(b) for b in model.generate(
                        ids, max_new=120, temperature=0.8) if 9 <= b < 128)
                    p, s, e = score(f["prompt"], f["body"], gen)
                    any_parse |= p; any_stmt |= s; any_exact |= e
                n_parse += any_parse; n_stmt += any_stmt; n_exact += any_exact
    return {"n": len(funcs), "parse": n_parse, "stmt": n_stmt,
            "exact_any": n_exact}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--ctx", type=int, default=192)
    ap.add_argument("--B", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--k", type=int, default=12)
    ap.add_argument("--out", default=os.path.join(ROOT, "work", "smallscale.json"))
    args = ap.parse_args()

    train_files, val_files = load_files()
    print(f"files: {len(train_files)} train, {len(val_files)} val", flush=True)
    data = b"\n\n\n".join(train_files)
    print(f"train bytes: {len(data):,}", flush=True)
    funcs = extract_functions(val_files)
    print(f"held-out functions: {len(funcs)}", flush=True)
    results = {}
    for name in ("plain", "bodyloss"):
        rng = __import__("random").Random(7)
        model = train_arm(name, data, args.steps, args, rng)
        results[name] = {
            "body_nll": body_nll(model, funcs, args),
            "greedy": decode_eval(model, funcs, args, "greedy"),
            "sample_k": decode_eval(model, funcs, args, "sample"),
        }
        print(f"== {name}: {results[name]}", flush=True)
    with open(args.out, "w") as fh:
        json.dump(results, fh, indent=1)
    print("SMALLSCALE_DONE", results)


if __name__ == "__main__":
    main()
