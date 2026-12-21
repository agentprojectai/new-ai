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


class ConvProposer(nn.Module):
    """A1 — byte-hierarchy conv tokenizer (V2_IDEAS.md).

    One causal conv (kernel 8, stride 4, left-pad 4) turns bytes into a
    4x shorter sequence: position t encodes bytes [4t-4 .. 4t+3] and the
    head predicts the NEXT group of 4 bytes [4t+4 .. 4t+7] (as 4x128
    logits). Consequences vs the plain model:
      * transformer sees T/4 positions -> attention 16x cheaper,
        FFN 4x cheaper per window at the same byte throughput;
      * decode emits 4 bytes per forward pass (~4x faster generation);
      * receptive field of the stem is 8 bytes before the group (vs 1),
        while the vocabulary stays 128 (no tokenizer, no OOV).
    Targets are the y-shifted groups y[4t+3 : 4t+7] where y[j] = next
    byte after x[j]; the first 3 bytes of each window are context-only
    (~1.2% of tokens) — the cost of strict causality.
    """

    STRIDE = 4
    STEM_K = 8

    def __init__(self, d=384, layers=6, heads=6, ffn=1536, ctx=256,
                 vocab=128):
        super().__init__()
        assert ctx % self.STRIDE == 0
        self.ctx = ctx
        self.vocab = vocab
        self.stem = nn.Conv1d(vocab, d, kernel_size=self.STEM_K,
                              stride=self.STRIDE, padding=0)
        self.stem_norm = nn.LayerNorm(d)
        self.pos = nn.Embedding(ctx // self.STRIDE, d)
        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d, heads, ffn, dropout=0.0, batch_first=True,
                norm_first=True, activation="gelu")
            for _ in range(layers)
        ])
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, self.STRIDE * vocab, bias=False)

    def featurize(self, idx):
        """(B, T) bytes -> (B, T/4, d) causal group features."""
        B, T = idx.shape
        x = F.one_hot(idx, self.vocab).transpose(1, 2).float()
        x = F.pad(x, (self.STRIDE, 0))          # window t: [4t-4 .. 4t+3]
        h = self.stem(x).transpose(1, 2)        # (B, T/4, d)
        h = self.stem_norm(h)
        p = torch.arange(h.size(1), device=idx.device)
        return h + self.pos(p)[None]

    def forward(self, idx, targets=None):
        """idx: (B, T) bytes. targets: (B, T+3) next-bytes (y)."""
        h = self.featurize(idx)
        T4 = h.size(1)
        mask = torch.triu(torch.ones(T4, T4, device=idx.device), 1).bool()
        for blk in self.blocks:
            h = blk(h, src_mask=mask)
        logits = self.head(self.ln_f(h))        # (B, T/4, 4*vocab)
        loss = None
        if targets is not None:
            # group t predicts y[4t+3 : 4t+7]
            tgt = torch.stack(
                [targets[:, 3 + self.STRIDE * t: 7 + self.STRIDE * t]
                 for t in range(T4)], dim=1)    # (B, T/4, 4)
            # CE wants class dim at index 1: (N, vocab, STRIDE)
            loss = F.cross_entropy(
                logits.view(-1, self.vocab, self.STRIDE),
                tgt.reshape(-1, self.STRIDE))
        return logits, loss

    @torch.no_grad()
    def generate(self, ids, max_new=512, temperature=0.0):
        out = list(ids)
        while len(out) - len(ids) < max_new:
            take = min(self.ctx, (len(out) // self.STRIDE) * self.STRIDE)
            ctx = out[-take:] if take else out[-1:]
            if len(ctx) < self.STRIDE:
                ctx = [0] * (self.STRIDE - len(ctx)) + ctx
            idx = torch.tensor([ctx], dtype=torch.long)
            h = self.featurize(idx)
            T4 = h.size(1)
            mask = torch.triu(torch.ones(T4, T4), 1).bool()
            for blk in self.blocks:
                h = blk(h, src_mask=mask)
            logits = self.head(self.ln_f(h))[0, -1]   # (4*vocab,)
            logits = logits.view(self.STRIDE, self.vocab)
            for g in range(self.STRIDE):
                if len(out) - len(ids) >= max_new:
                    break
                gl = logits[g]
                if temperature and temperature > 0:
                    probs = F.softmax(gl / temperature, dim=-1)
                    nxt = int(torch.multinomial(probs, 1).item())
                else:
                    nxt = int(domain_mask(gl).argmax().item())
                out.append(nxt)
        return out[len(ids):]


class ConvARProposer(ConvProposer):
    """A1.1 — micro-autoregressive group head (A1's quality fix).

    A1's joint 4-byte head must predict a group without seeing its own
    earlier bytes — strictly harder than next-byte prediction, which is
    why it lost 0.56 nats/byte. A1.1 keeps the SAME stem/transformer
    (4x shorter sequence, 4 bytes decoded per transformer pass) but
    decodes each group with a 4-step recurrence through a tiny shared
    head: byte g conditions on h_t, sub-step g, and byte g-1. Cost per
    group = 1 transformer pass + 4 cheap head steps (~3x plain decode
    speed), while every byte conditions on all previous bytes.
    """

    def __init__(self, d=384, layers=6, heads=6, ffn=1536, ctx=256,
                 vocab=128):
        super().__init__(d, layers, heads, ffn, ctx, vocab)
        self.head = nn.Linear(d, vocab, bias=False)      # replace joint head
        self.byte_emb = nn.Embedding(vocab, d)
        self.sub_emb = nn.Embedding(self.STRIDE, d)

    def _sub_logits(self, h, prev, g):
        return self.head(h + self.sub_emb.weight[g] + self.byte_emb(prev))

    def forward(self, idx, targets=None):
        """idx: (B, T) bytes. targets: (B, T+3) next-bytes (y)."""
        h = self.featurize(idx)
        T4 = h.size(1)
        mask = torch.triu(torch.ones(T4, T4, device=idx.device), 1).bool()
        for blk in self.blocks:
            h = blk(h, src_mask=mask)
        h = self.ln_f(h)
        if targets is None:
            return h, None
        # group t sub-g target = y[4t+3+g]; prev_0 = x[4t+3] (window end)
        prev = torch.stack([idx[:, 3 + self.STRIDE * t]
                            for t in range(T4)], dim=1)      # (B, T4)
        loss = h.new_zeros(())
        for g in range(self.STRIDE):
            tgt = torch.stack(
                [targets[:, 3 + self.STRIDE * t + g]
                 for t in range(T4)], dim=1)                 # (B, T4)
            logits = self._sub_logits(h, prev, g)
            loss = loss + F.cross_entropy(
                logits.reshape(-1, self.vocab), tgt.reshape(-1)) \
                / self.STRIDE
            prev = tgt                                       # teacher force
        return h, loss

    @torch.no_grad()
    def generate(self, ids, max_new=512, temperature=0.0):
        out = list(ids)
        while len(out) - len(ids) < max_new:
            take = min(self.ctx, (len(out) // self.STRIDE) * self.STRIDE)
            ctx = out[-take:] if take else out[-1:]
            if len(ctx) < self.STRIDE:
                ctx = [0] * (self.STRIDE - len(ctx)) + ctx
            idx = torch.tensor([ctx], dtype=torch.long)
            h, _ = self.forward(idx)                # targets None -> h
            h_last = h[0, -1]
            prev = torch.tensor([[ctx[-1]]], dtype=torch.long)  # (1, 1)
            for g in range(self.STRIDE):
                if len(out) - len(ids) >= max_new:
                    break
                logits = self._sub_logits(h_last[None], prev, g)[0, 0]
                if temperature and temperature > 0:
                    probs = F.softmax(logits / temperature, dim=-1)
                    nxt = int(torch.multinomial(probs, 1).item())
                else:
                    nxt = int(domain_mask(logits).argmax().item())
                out.append(nxt)
                prev = torch.tensor([[nxt]], dtype=torch.long)
        return out[len(ids):]


def get_batch_grouped(data, B, T):
    """x = T bytes, y = T+3 next-bytes (conv model's target layout)."""
    ix = torch.randint(len(data) - T - 4, (B,))
    x = torch.stack([data[i:i + T] for i in ix])
    y = torch.stack([data[i + 1:i + T + 4] for i in ix])
    return x, y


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


def def_offsets(data):
    """Line offsets starting with 'def '/'class ' (byte-prefix match on
    raw bytes — a data-windowing choice like sentence packing, NOT a
    parser or solver). Used by --anchor-def to align training windows
    with the function-completion protocol evaluated in E6."""
    import re
    # data is an int64 tensor of byte values: bytes(data) would box 5M
    # python ints (~3 GB, OOM) — cast to uint8 first (vectorized copy).
    b = data.to(torch.uint8).numpy().tobytes()
    return torch.tensor(
        [m.start() for m in re.finditer(rb"(?m)^(def |class )", b)],
        dtype=torch.long)


def get_batch_anchored(data, B, T, offs, tail=1):
    """Windows that START at a def/class line (train split only)."""
    valid = offs[offs <= len(data) - T - 1 - tail]
    if len(valid) == 0:
        return get_batch(data, B, T)
    ix = valid[torch.randint(len(valid), (B,))]
    x = torch.stack([data[i:i + T] for i in ix])
    y = torch.stack([data[i + 1:i + T + 1 + tail - 1] for i in ix])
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
    ap.add_argument("--anchor-def", action="store_true",
                    help="train windows start at def/class lines "
                         "(format-alignment experiment; val stays random)")
    ap.add_argument("--save-init", action="store_true",
                    help="save the (seeded) initial weights and exit — "
                         "shared-init artifact for sharded workflows")
    ap.add_argument("--arch", choices=["plain", "conv", "convar"],
                    default="plain",
                    help="plain = H3 v0 byte transformer; conv = A1 "
                         "byte-hierarchy conv tokenizer; convar = A1.1 "
                         "conv + micro-AR group head (V2_IDEAS.md)")
    args = ap.parse_args()

    if os.path.dirname(args.out):
        os.makedirs(os.path.dirname(args.out), exist_ok=True)

    if args.aggregate:
        aggregate([p for p in args.aggregate.split(",") if p], args.out)
        return

    # NOTE: init must be IDENTICAL across shards of a round — averaging
    # checkpoints from different random inits is weight-space nonsense
    # (measured: avg val 3.52 vs components 1.48/2.22). Data still
    # differs per shard (round-robin file split); only the RNG for the
    # weights is shared, which is exactly what federated averaging needs.
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    cls = {"plain": ProposerLM, "conv": ConvProposer,
           "convar": ConvARProposer}[args.arch]
    model = cls(d=args.d, layers=args.layers, ctx=args.ctx)
    batch_fn = get_batch if args.arch == "plain" else get_batch_grouped
    if args.init:
        model.load_state_dict(torch.load(args.init, map_location="cpu"))
        print(f"warm start from {args.init}")
    n_params = sum(p.numel() for p in model.parameters())
    print(f"proposer v0[{args.arch}]: {n_params:,} params | shard "
          f"{args.shard}/{args.num_shards}")
    if args.save_init:
        torch.save(model.state_dict(), args.out)
        print(f"saved shared init -> {args.out}")
        return

    train, val = load_code(args.chars, args.shard, args.num_shards)
    print(f"data: {len(train):,} train bytes, {len(val):,} val bytes")
    if args.anchor_def:
        _offs = def_offsets(train)
        _base_fn = batch_fn
        print(f"anchor-def: {len(_offs)} def/class starts in train split")

        def batch_fn(data, B, T, _o=_offs, _f=_base_fn):  # noqa: F811
            if data is train:
                tail = 1 if args.arch == "plain" else 4
                return get_batch_anchored(data, B, T, _o, tail)
            return _f(data, B, T)  # val stays uniformly random
    if len(train) < args.ctx + 2:
        raise SystemExit("shard too small — increase --chars")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps)
    t0 = time.time()
    model.train()
    last = {}
    for step in range(1, args.steps + 1):
        x, y = batch_fn(train, args.B, args.ctx)
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 50 == 0 or step == 1:
            model.eval()
            vx, vy = batch_fn(val, 8, args.ctx)
            with torch.no_grad():
                _, vloss = model(vx, vy)
            model.train()
            rate = step * args.B * args.ctx / (time.time() - t0)
            print(f"step {step:5d}  train {loss.item():.3f}  "
                  f"val {vloss.item():.3f}  {rate:,.0f} tok/s", flush=True)
            last = {"step": step, "train": loss.item(), "val": vloss.item()}
    model.eval()

    torch.save(model.state_dict(), args.out)
    metrics = {"params": n_params, "arch": args.arch, "shard": args.shard,
               "num_shards": args.num_shards, "last": last,
               "wall_s": time.time() - t0, "out": args.out}
    with open(args.out + ".metrics.json", "w") as f:
        json.dump(metrics, f, indent=1)
    print(f"saved {args.out} ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
