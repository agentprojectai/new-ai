"""V2-E3 (control): a small dense byte-level transformer trained on CPU
from the same text8 source — the "existing architecture" bar that the
V2 novel substrates must beat at our compute scale.

Honest by construction:
  * one standard pre-LN transformer, no tricks, no V2 components;
  * trained only on text8 (real Wikipedia), never on benchmark items;
  * evaluated with the SAME probes as V2-E2 (user queries + MMLU-Redux
    via length-normalized option log-likelihood — the standard LM way).

Usage:
  /tmp/tv/bin/python scripts/v2_control_lm.py --steps 500
  /tmp/tv/bin/python scripts/v2_control_lm.py --probe-only \
      --checkpoint work/v2_control.pt
"""
import argparse
import json
import math
import os
import random
import re
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEXT8 = os.path.join(ROOT, "work", "deps", "text8")
FIXTURE = os.path.join(ROOT, "eval", "fixtures", "battery_fixture.json")

# text8's character domain: lowercase letters + space. Anything else in
# probe text (punctuation, digits, unicode) maps to space — the control
# LM has never seen those bytes, so they are out-of-domain markers.
def encode(s: str) -> torch.Tensor:
    out = []
    for ch in s.lower():
        if "a" <= ch <= "z" or ch == " ":
            out.append(ord(ch))
        else:
            out.append(32)
    return torch.tensor(out, dtype=torch.long)


def domain_mask(logits: torch.Tensor) -> torch.Tensor:
    """Greedy samples stay inside the text8 domain."""
    bad = torch.ones(logits.size(-1), dtype=torch.bool)
    bad[32] = False
    bad[97:123] = False
    logits[..., bad] = float("-inf")
    return logits


class ControlLM(nn.Module):
    def __init__(self, d=192, layers=4, heads=4, ffn=768, ctx=128, vocab=128):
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


def load_data(n_bytes: int):
    with open(TEXT8, "rb") as f:
        raw = f.read(n_bytes)
    t = torch.tensor(list(raw), dtype=torch.long)
    n = int(len(t) * 0.99)
    return t[:n], t[n:]


def get_batch(data, B, T, device):
    ix = torch.randint(len(data) - T - 1, (B,))
    x = torch.stack([data[i:i + T] for i in ix])
    y = torch.stack([data[i + 1:i + T + 1] for i in ix])
    return x.to(device), y.to(device)


def option_score(model, question: str, option: str) -> float:
    """Length-normalized log P(option | question) in the byte domain."""
    ctx_bytes = encode(question).tolist()
    opt_bytes = encode(" " + option + " ").tolist()
    seq = (ctx_bytes + opt_bytes)[-model.ctx:]
    start = len(seq) - len(opt_bytes)
    idx = torch.tensor([seq], dtype=torch.long)
    with torch.no_grad():
        logits, _ = model(idx)
    lp = 0.0
    n_scored = 0
    # logits at position i predict byte i+1; the first option byte sits
    # at `start`, predicted by logits[start-1] (the question's last byte).
    for i in range(max(0, start - 1), len(seq) - 1):
        tgt = seq[i + 1]
        logp = F.log_softmax(logits[0, i], dim=-1)[tgt].item()
        lp += logp
        n_scored += 1
    return lp / max(1, n_scored)


def run_probes(model, mmlu_items, label):
    print(f"\n== probes ({label}) ==")
    probes = [
        ("Which planet is largest? (A) Mars (B) Jupiter (C) Venus",
         ["Mars", "Jupiter", "Venus"], "Jupiter"),
        ("You are running a race and you pass the person in second place. "
         "What place are you in now? (A) First (B) Second (C) Third",
         ["First", "Second", "Third"], "Second"),
    ]
    ok = 0
    for q, opts, gold in probes:
        sc = [option_score(model, q, o) for o in opts]
        pick = opts[sc.index(max(sc))]
        ok += pick == gold
        print(f"  {'OK ' if pick == gold else 'BAD'} pick={pick!r} gold={gold!r} "
              f"scores={[round(s, 3) for s in sc]}")
    correct = 0
    t0 = time.time()
    for it in mmlu_items:
        sc = [option_score(model, it["input"], o) for o in it["options"]]
        if sc.index(max(sc)) == it["answer"]:
            correct += 1
    n = len(mmlu_items)
    print(f"  MMLU-Redux: {correct}/{n} = {100*correct/n:.1f}% "
          f"(chance 25.0, WEFT 23.8, retrieval-E2 23.3, MiniCPM 58.3) "
          f"[{time.time()-t0:.0f}s]")
    return correct, n, ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--chars", type=int, default=4_000_000)
    ap.add_argument("--d", type=int, default=192)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--ctx", type=int, default=128)
    ap.add_argument("--B", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--probe-only", action="store_true")
    ap.add_argument("--checkpoint", default=os.path.join(ROOT, "work", "v2_control.pt"))
    ap.add_argument("--out", default=os.path.join(ROOT, "work", "v2_control_metrics.json"))
    args = ap.parse_args()

    random.seed(0)
    torch.manual_seed(0)
    device = "cpu"

    mmlu = next(t for t in json.load(open(FIXTURE))["tasks"]
                if t["task"] == "mmlu_redux")["scored"]

    model = ControlLM(d=args.d, layers=args.layers, ctx=args.ctx)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"control LM: {n_params:,} params, d={args.d}, "
          f"layers={args.layers}, ctx={args.ctx}")

    if args.probe_only:
        model.load_state_dict(torch.load(args.checkpoint, map_location=device))
        run_probes(model, mmlu, "checkpoint")
        return

    train, val = load_data(args.chars)
    print(f"data: {len(train):,} train bytes, {len(val):,} val bytes")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps)

    metrics = {"params": n_params, "steps": [], "val_loss": None,
               "mmlu": None, "probes": None}
    t_start = time.time()
    model.train()
    for step in range(1, args.steps + 1):
        x, y = get_batch(train, args.B, args.ctx, device)
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 25 == 0 or step == 1:
            model.eval()
            vx, vy = get_batch(val, 8, args.ctx, device)
            with torch.no_grad():
                _, vloss = model(vx, vy)
            model.train()
            rate = step * args.B * args.ctx / (time.time() - t_start)
            print(f"step {step:4d}  train {loss.item():.3f}  "
                  f"val {vloss.item():.3f}  {rate:,.0f} tok/s", flush=True)
            metrics["steps"].append({"step": step, "train": loss.item(),
                                     "val": vloss.item()})
    model.eval()

    # final val loss
    losses = []
    for _ in range(20):
        vx, vy = get_batch(val, 8, args.ctx, device)
        with torch.no_grad():
            _, vloss = model(vx, vy)
        losses.append(vloss.item())
    metrics["val_loss"] = sum(losses) / len(losses)
    print(f"\nfinal val loss: {metrics['val_loss']:.3f} "
          f"(uniform byte baseline ~{math.log(128):.3f})")

    # qualitative samples
    print("\n== samples (greedy continuation) ==")
    for prompt in ["the ", "in the ", "a man "]:
        ids = encode(prompt).tolist()[:args.ctx - 1]
        with torch.no_grad():
            for _ in range(60):
                idx = torch.tensor([ids[-args.ctx:]])
                logits, _ = model(idx)
                nxt = domain_mask(logits[0, -1]).argmax().item()
                ids.append(nxt)
        print(f"  {prompt!r} -> {''.join(chr(c) for c in ids[len(prompt):])!r}")

    c, n, pk = run_probes(model, mmlu, "trained control")
    metrics["mmlu"] = {"correct": c, "n": n}
    metrics["probes"] = pk
    metrics["wall_s"] = time.time() - t_start
    torch.save(model.state_dict(), args.checkpoint)
    with open(args.out, "w") as f:
        json.dump(metrics, f, indent=1)
    print(f"\nsaved {args.checkpoint} + {args.out}")


if __name__ == "__main__":
    main()
