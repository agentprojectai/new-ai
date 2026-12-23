"""S1 flywheel prototype — syntax-only self-training at tiny scale.

Base: plain byte LM (d=192, L=4, ctx=256) trained on requests+flask.
Round 1: for ~60 TRAINING-set functions, sample k=8 (T=0.8), keep
completions that parse with >=1 statement (no tests exist for
arbitrary corpus functions — syntax is the only verifier).
Phase 2: SFT on (prompt -> own parseable sample) pairs, loss only on
the sample bytes, 300 steps.
Eval: base vs flywheel on 40 UNSEEN-repo (werkzeug) functions:
greedy + sample@16 parse/stmt/exact-any, body NLL.

Mechanism is rejection sampling / STaR (prior art, struck as novelty);
the open empirical question is whether a syntax-only verifier moves
exact@k at 25 MB scale. Usage:
  OMP_NUM_THREADS=2 python3 scripts/flywheel_exp.py --out work/flywheel.json
"""
import argparse, json, os, random, sys, time
os.environ.setdefault("OMP_NUM_THREADS", "2")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import torch
from v2_train_proposer import ProposerLM, encode  # noqa: E402
from smallscale_exp import load_files, extract_functions, body_nll, score  # noqa: E402
from smallscale_exp2 import load_holdout_files, get_batch, decode_eval  # noqa: E402


def train_base(data, args, rng):
    torch.manual_seed(0)
    model = ProposerLM(d=args.d, layers=args.layers, heads=args.heads,
                       ffn=args.d * 4, ctx=args.ctx)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    for step in range(args.steps):
        idx, _ = get_batch(data, args.B, args.ctx, rng, False)
        logits = model(idx[:, :-1])[0]
        loss = torch.nn.functional.cross_entropy(
            logits.reshape(-1, 128), idx[:, 1:].reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 250 == 0 or step == args.steps - 1:
            print(f"[base] step {step} loss {loss.item():.4f}", flush=True)
    return model


def collect_samples(model, funcs, k, temp):
    """prompt -> list of distinct parseable completions."""
    model.eval()
    kept = {}
    with torch.no_grad():
        for f in funcs:
            ids = encode(f["prompt"]).tolist()[:model.ctx]
            seen = set()
            for _ in range(k):
                gen = "".join(chr(b) for b in model.generate(
                    ids, max_new=140, temperature=temp) if 9 <= b < 128)
                # cut at next top-level construct, like score()
                cut = len(gen)
                for mk in ("\n\n", "\ndef ", "\nclass ", "\n@"):
                    i = gen.find(mk)
                    if i >= 0:
                        cut = min(cut, i)
                comp = gen[:cut].rstrip()
                if comp in seen:
                    continue
                seen.add(comp)
                try:
                    import ast
                    tree = ast.parse(f["prompt"] + comp)
                    fn = next((n for n in tree.body
                               if isinstance(n, ast.FunctionDef)), None)
                    if fn and len(fn.body) >= 1:
                        kept.setdefault(f["prompt"], []).append(comp)
                except SyntaxError:
                    pass
    return kept


def sft(model, kept, args, rng):
    """Loss only on sample bytes; prompt bytes are pure context.
    Sequences are right-padded with byte 0 and padded targets masked."""
    import torch.nn.functional as F
    items = [(p, c) for p, cs in kept.items() for c in cs]
    print(f"[flywheel] {len(kept)} prompts, {len(items)} parseable samples",
          flush=True)
    if not items:
        return model
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4)
    for step in range(args.sft_steps):
        batch = [items[rng.randrange(len(items))] for _ in range(args.B)]
        seqs, masks = [], []
        for prompt, comp in batch:
            pids = encode(prompt).tolist()
            cids = encode(comp).tolist()
            seq = (pids + cids)[:args.ctx]
            # mask aligns with targets seq[1:]: 1 only on sample bytes
            m = [0] * max(0, min(len(pids), args.ctx) - 1) + \
                [1] * max(0, len(seq) - 1 - max(0, min(len(pids), args.ctx) - 1))
            seqs.append(seq); masks.append(m)
        maxlen = max(len(s) for s in seqs)
        pad = torch.tensor([s + [0] * (maxlen - len(s)) for s in seqs],
                            dtype=torch.long)
        mask_t = torch.tensor([m + [0] * (maxlen - 1 - len(m)) for m in masks],
                               dtype=torch.float)
        logits = model(pad[:, :-1])[0]
        per = F.cross_entropy(logits.reshape(-1, 128),
                              pad[:, 1:].reshape(-1),
                              reduction="none").view(pad.shape[0], -1)
        loss = (per * mask_t).sum() / mask_t.sum().clamp(min=1.0)
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 50 == 0 or step == args.sft_steps - 1:
            print(f"[flywheel] sft step {step} loss {loss.item():.4f}",
                  flush=True)
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--sft-steps", type=int, default=300)
    ap.add_argument("--d", type=int, default=192)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=6)
    ap.add_argument("--ctx", type=int, default=256)
    ap.add_argument("--B", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--out", default=os.path.join(ROOT, "work", "flywheel.json"))
    args = ap.parse_args()

    train_files, _ = load_files()
    data = b"\n\n\n".join(train_files)
    rng = random.Random(7)
    model = train_base(data, args, rng)

    hold_funcs = extract_functions(load_holdout_files(), cap=40)
    print(f"held-out werkzeug functions: {len(hold_funcs)}", flush=True)
    base_eval = {
        "body_nll": body_nll(model, hold_funcs, args),
        "greedy": decode_eval(model, hold_funcs, args, 1, 0.0),
        "sample16": decode_eval(model, hold_funcs, args, 16, 0.8),
    }
    print(f"== base: {base_eval}", flush=True)

    train_funcs = extract_functions(train_files, cap=60)
    print(f"training functions for flywheel: {len(train_funcs)}", flush=True)
    kept = collect_samples(model, train_funcs, args.k, 0.8)
    model = sft(model, kept, args, rng)
    fly_eval = {
        "body_nll": body_nll(model, hold_funcs, args),
        "greedy": decode_eval(model, hold_funcs, args, 1, 0.0),
        "sample16": decode_eval(model, hold_funcs, args, 16, 0.8),
    }
    print(f"== flywheel: {fly_eval}", flush=True)
    with open(args.out, "w") as fh:
        json.dump({"base": base_eval, "flywheel": fly_eval}, fh, indent=1)
    print("FLYWHEEL_DONE", {"base": base_eval, "flywheel": fly_eval})


if __name__ == "__main__":
    main()
