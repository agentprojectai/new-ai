"""V2-H3 proposer v0 — the interface component of the V2 architecture.

A byte-level decoder transformer trained ONLY on raw source code (the
charter's "trained proposer": maps raw prompts to code continuations).
This is deliberately the *only* gradient-trained substrate; knowledge
lives in the memory store (H1/E2) and reasoning in the program search
(H2). v0 exists to (a) establish the coding baseline on a genuine
external benchmark and (b) exercise the sharded-training hooks used by
both the sandbox (multi-process) and the GitHub Actions matrix:

    shard slicing:   --shard i --num-shards N   (disjoint data slices)
    warm start:      --init path/to/round.pt     (federated averaging)
    aggregate:       scripts/v2_train_proposer.py --aggregate a.pt,b.pt --out mean.pt

Domain: printable ASCII + newline/tab (code). No benchmark text is ever
training data; the corpus is cpython/django/requests/flask sources.
"""
import argparse
import json
import math
import os
import random
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CODE_DIR = os.path.join(ROOT, "work", "deps", "codecorpus")
DEFAULT_OUT = os.path.join(ROOT, "work", "v2_proposer.pt")

# code domain inside byte-vocab 128: \t \n \r + printable ASCII
CODE_BYTES = [9, 10, 13] + list(range(32, 127))


def encode(s: str) -> torch.Tensor:
    out = []
    for b in s.encode("utf-8", errors="replace"):
        out.append(b if b < 128 else 63)  # '?' for non-ascii
    return torch.tensor(out, dtype=torch.long)


def domain_mask(logits: torch.Tensor) -> torch.Tensor:
    bad = torch.ones(logits.size(-1), dtype=torch.bool)
    for b in CODE_BYTES:
        bad[b] = False
    logits[..., bad] = float("-inf")
    return logits


class ProposerLM(nn.Module):
    def __init__(self, d=384, layers=6, heads=6, ffn=1536, ctx=256, vocab=128):
        super().__init__()
        self.ctx = ctx
        self.tok = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(ctx, d)
        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d, heads, ffn, dropout=0.0, batch_first=True,
                norm_first=True, activation="gelu")
            for _ in range(layers)
        ])
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device)
        x = self.tok(idx) + self.pos(pos)[None]
        mask = torch.triu(torch.ones(T, T, device=idx.device), 1).bool()
        for blk in self.blocks:
            x = blk(x, src_mask=mask)
        logits = self.head(self.ln_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, ids, max_new=512, temperature=0.0):
        out = list(ids)
        for _ in range(max_new):
            idx = torch.tensor([out[-self.ctx:]], dtype=torch.long)
            logits, _ = self(idx)
            logits = logits[0, -1]
            if temperature and temperature > 0:
                probs = F.softmax(logits / temperature, dim=-1)
                nxt = int(torch.multinomial(probs, 1).item())
            else:
                nxt = int(domain_mask(logits).argmax().item())
            out.append(nxt)
            if nxt == 10 and len(out) > len(ids) + 8:
                # keep going; stopping heuristics belong to the evaluator
                pass
        return out[len(ids):]


def load_code(n_bytes: int, shard: int, num_shards: int) -> torch.Tensor:
    """Concatenate .py files (sorted, deterministic), take a data slice."""
    files = []
    for base, _dirs, fnames in os.walk(CODE_DIR):
        for fn in fnames:
            if fn.endswith(".py"):
                files.append(os.path.join(base, fn))
    files.sort()
    # round-robin file assignment so every shard sees all subdirectories
    mine = files[shard::num_shards]
    buf = bytearray()
    for path in mine:
        if len(buf) >= n_bytes:
            break
        try:
            with open(path, "rb") as f:
                buf.extend(f.read(min(200_000, n_bytes - len(buf) + 1))
                           .replace(b"\x00", b""))
        except (OSError, UnicodeDecodeError):
            continue
    # clamp to the model's byte vocab: any byte >= 128 (UTF-8 multibyte in
    # comments/docstrings) becomes '?' — raw values would crash the 128-vocab
    # embedding with "index out of range in self".
    t = torch.tensor([b if b < 128 else 63 for b in bytes(buf[:n_bytes])],
                     dtype=torch.long)
    n = int(len(t) * 0.99)
    return t[:n], t[n:]


def get_batch(data, B, T):
    ix = torch.randint(len(data) - T - 1, (B,))
    x = torch.stack([data[i:i + T] for i in ix])
    y = torch.stack([data[i + 1:i + T + 1] for i in ix])
    return x, y


def aggregate(paths, out):
    state = None
    for p in paths:
        s = torch.load(p, map_location="cpu")
        if state is None:
            state = {k: v.float().clone() for k, v in s.items()}
        else:
            for k in state:
                state[k] += s[k].float()
    for k in state:
        state[k] /= len(paths)
    torch.save(state, out)
    print(f"aggregated {len(paths)} checkpoints -> {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--chars", type=int, default=12_000_000)
    ap.add_argument("--d", type=int, default=384)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--ctx", type=int, default=256)
    ap.add_argument("--B", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--init", default=None)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--aggregate", default=None,
                    help="comma-separated ckpts to average, then exit")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if args.aggregate:
        aggregate([p for p in args.aggregate.split(",") if p], args.out)
        return

    random.seed(args.seed + args.shard)
    torch.manual_seed(args.seed + args.shard)

    model = ProposerLM(d=args.d, layers=args.layers, ctx=args.ctx)
    if args.init:
        model.load_state_dict(torch.load(args.init, map_location="cpu"))
        print(f"warm start from {args.init}")
    n_params = sum(p.numel() for p in model.parameters())
    print(f"proposer v0: {n_params:,} params | shard "
          f"{args.shard}/{args.num_shards}")

    train, val = load_code(args.chars, args.shard, args.num_shards)
    print(f"data: {len(train):,} train bytes, {len(val):,} val bytes")
    if len(train) < args.ctx + 2:
        raise SystemExit("shard too small — increase --chars")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps)
    t0 = time.time()
    model.train()
    last = {}
    for step in range(1, args.steps + 1):
        x, y = get_batch(train, args.B, args.ctx)
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 50 == 0 or step == 1:
            model.eval()
            vx, vy = get_batch(val, 8, args.ctx)
            with torch.no_grad():
                _, vloss = model(vx, vy)
            model.train()
            rate = step * args.B * args.ctx / (time.time() - t0)
            print(f"step {step:5d}  train {loss.item():.3f}  "
                  f"val {vloss.item():.3f}  {rate:,.0f} tok/s", flush=True)
            last = {"step": step, "train": loss.item(), "val": vloss.item()}
    model.eval()

    torch.save(model.state_dict(), args.out)
    metrics = {"params": n_params, "shard": args.shard,
               "num_shards": args.num_shards, "last": last,
               "wall_s": time.time() - t0, "out": args.out}
    with open(args.out + ".metrics.json", "w") as f:
        json.dump(metrics, f, indent=1)
    print(f"saved {args.out} ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
