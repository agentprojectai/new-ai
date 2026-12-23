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
import re
import time

# pin BEFORE torch initializes its thread pool: parallel arms (sandbox
# matrix, 2-proc runs) thrash 10x slower when two trainings each grab
# every core (observed 1,230 -> 124 tok/s tails). Override explicitly
# with OMP_NUM_THREADS=N for single big runs.
os.environ.setdefault("OMP_NUM_THREADS", "1")

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CODE_DIR = os.path.join(ROOT, "work", "deps", "codecorpus")
DEFAULT_OUT = os.path.join(ROOT, "work", "v2_proposer.pt")

# code domain inside byte-vocab 128: \t \n \r + printable ASCII
CODE_BYTES = [9, 10, 13] + list(range(32, 127))

# AN30: byte 12 (FF) = file-boundary EOS, the decode stop signal our
# raw-byte design lacked (token LMs all have EOS). OFF by default so
# pre-EOS checkpoints keep byte-identical decode (their 12-logits were
# trained never to fire); training --eos inserts 12 between corpus
# files, and eval --eos both decodes 12 and stops on it.
EOS_DECODE = False


def set_eos(on: bool = True):
    global EOS_DECODE
    if on and not EOS_DECODE:
        EOS_DECODE = True
        CODE_BYTES.append(12)
        CODE_BYTES.sort()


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


class SegBlock(nn.Module):
    """Drop-in for nn.TransformerEncoderLayer(norm_first=True, gelu) with
    IDENTICAL state-dict parameter names (blocks.N.self_attn.in_proj_*,
    out_proj.*, linear*, norm*), plus an optional segment-boundary
    gradient cut (arxiv 2605.11744-style credit truncation, but with the
    full forward attention kept everywhere):

        positions attend to ALL past positions (inference-identical);
        gradients into a key/value tensor flow only from queries in the
        SAME segment (positions // seg_grad).

    Implemented as a numerically-identical decomposition:
        scores = q @ k_det.T + same_mask * (q @ (k - k_det).T)
        out    = attn @ v_det + (attn * same_mask) @ (v - v_det)
    since (k - k_det) is exactly 0, the forward pass is bitwise the
    plain path; only the backward graph differs.
    """

    def __init__(self, d, heads, ffn, seg_grad=0):
        super().__init__()
        self.seg_grad = seg_grad
        self.heads = heads
        self.self_attn = nn.Module()
        self.self_attn.in_proj_weight = nn.Parameter(torch.empty(3 * d, d))
        self.self_attn.in_proj_bias = nn.Parameter(torch.empty(3 * d))
        self.self_attn.out_proj = nn.Linear(d, d)
        self.linear1 = nn.Linear(d, ffn)
        self.linear2 = nn.Linear(ffn, d)
        self.norm1 = nn.LayerNorm(d)
        self.norm2 = nn.LayerNorm(d)
        # xavier gain 1.0 == nn.TransformerEncoderLayer / MHA defaults
        # (calculate_gain has no "gelu" entry; they don't use it either)
        nn.init.xavier_uniform_(self.self_attn.in_proj_weight)
        nn.init.zeros_(self.self_attn.in_proj_bias)
        nn.init.xavier_uniform_(self.self_attn.out_proj.weight)
        nn.init.zeros_(self.self_attn.out_proj.bias)
        nn.init.xavier_uniform_(self.linear1.weight)
        nn.init.zeros_(self.linear1.bias)
        nn.init.xavier_uniform_(self.linear2.weight)
        nn.init.zeros_(self.linear2.bias)

    def forward(self, x, src_mask=None, seg_ids=None):
        B, T, d = x.shape
        H = self.heads
        dh = d // H
        # --- pre-LN self attention ---
        h = self.norm1(x)
        qkv = F.linear(h, self.self_attn.in_proj_weight,
                       self.self_attn.in_proj_bias)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(B, T, H, dh).transpose(1, 2)
        k = k.view(B, T, H, dh).transpose(1, 2)
        v = v.view(B, T, H, dh).transpose(1, 2)
        scale = dh ** -0.5
        cut = seg_ids is not None and self.seg_grad
        if cut:
            if seg_ids.dim() == 1:                           # (T,) -> (B,T)
                seg_ids = seg_ids[None, :].expand(B, -1)
            # (B,1,T,T) so it broadcasts over heads alongside (B,H,T,T)
            same = (seg_ids.unsqueeze(2) == seg_ids.unsqueeze(1))[:, None]
            kd, vd = k.detach(), v.detach()
            scores = (torch.matmul(q, kd.transpose(-2, -1)) * scale
                      + same * torch.matmul(
                          q, (k - kd).transpose(-2, -1)) * scale)
        else:
            scores = torch.matmul(q, k.transpose(-2, -1)) * scale
        if src_mask is not None:
            scores = scores.masked_fill(src_mask, float("-inf"))
        attn = F.softmax(scores, dim=-1)
        if cut:
            out = (torch.matmul(attn, vd)
                   + torch.matmul(attn * same, v - vd))
        else:
            out = torch.matmul(attn, v)
        out = out.transpose(1, 2).contiguous().view(B, T, d)
        x = x + self.self_attn.out_proj(out)
        # --- pre-LN feed forward (gelu, matches TransformerEncoderLayer) ---
        x = x + self.linear2(F.gelu(self.linear1(self.norm2(x))))
        return x


class ProposerLM(nn.Module):
    def __init__(self, d=384, layers=6, heads=6, ffn=1536, ctx=256,
                 vocab=128, seg_grad=0, seg_anchor=False):
        super().__init__()
        if d % heads:  # e.g. d=512 with default heads=6 — pick a divisor
            heads = next(h for h in (8, 4, 12, 16, 2) if d % h == 0)
        self.ctx = ctx
        self.seg_grad = seg_grad
        self.seg_anchor = seg_anchor
        self.heads = heads
        self.tok = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(ctx, d)
        if seg_grad:
            self.blocks = nn.ModuleList([
                SegBlock(d, heads, ffn, seg_grad=seg_grad)
                for _ in range(layers)
            ])
        else:
            self.blocks = nn.ModuleList([
                nn.TransformerEncoderLayer(
                    d, heads, ffn, dropout=0.0, batch_first=True,
                    norm_first=True, activation="gelu")
                for _ in range(layers)
            ])
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)

    def forward(self, idx, targets=None, loss_w=None):
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device)
        x = self.tok(idx) + self.pos(pos)[None]
        mask = torch.triu(torch.ones(T, T, device=idx.device), 1).bool()
        seg = None
        if self.seg_grad:
            if self.seg_anchor:
                # COMBO-1: credit segments bounded by def/class line starts.
                # Byte-pattern line scan — the same windowing class as
                # def_offsets/--anchor-def (data presentation, not a parser).
                line_start = torch.zeros(B, T, dtype=torch.bool,
                                         device=idx.device)
                line_start[:, 0] = True
                line_start[:, 1:] = idx[:, :-1] == 10          # after \n
                is_def = torch.zeros(B, T, dtype=torch.bool,
                                     device=idx.device)
                if T >= 4:                                     # b'def '
                    is_def[:, :T - 3] = (
                        (idx[:, :-3] == 100) & (idx[:, 1:-2] == 101) &
                        (idx[:, 2:-1] == 102) & (idx[:, 3:] == 32))
                is_cls = torch.zeros(B, T, dtype=torch.bool,
                                     device=idx.device)
                if T >= 6:                                     # b'class '
                    is_cls[:, :T - 5] = (
                        (idx[:, :-5] == 99) & (idx[:, 1:-4] == 108) &
                        (idx[:, 2:-3] == 97) & (idx[:, 3:-2] == 115) &
                        (idx[:, 4:-1] == 115) & (idx[:, 5:] == 32))
                bound = line_start & (is_def | is_cls)
                seg = bound.cumsum(dim=1) - bound[:, :1].long()
            else:
                seg = torch.arange(T, device=idx.device) // self.seg_grad
        for blk in self.blocks:
            if seg is None:
                x = blk(x, src_mask=mask)
            else:
                x = blk(x, src_mask=mask, seg_ids=seg)
        logits = self.head(self.ln_f(x))
        loss = None
        if targets is not None:
            if loss_w is None:
                loss = F.cross_entropy(
                    logits.view(-1, logits.size(-1)), targets.reshape(-1))
            else:
                # AN20: class-balanced loss — downweight unpredictable
                # prose (strings/comments ~55% top-1), upweight the
                # structural bytes that decide program validity.
                per = F.cross_entropy(
                    logits.view(-1, logits.size(-1)), targets.reshape(-1),
                    reduction="none")
                loss = (per * loss_w.reshape(-1)).mean()
        return logits, loss

    @torch.no_grad()
    def generate(self, ids, max_new=512, temperature=0.0,
                 repenalty=1.0, repen_window=0):
        """KV-cached decode — same greedy/sampling semantics as the naive
        full-window loop, but O(layer) per byte instead of O(ctx) re-forward
        (~100x faster E6/E7 generation). Window policy mirrors
        weft-web/v2-engine.js exactly: sawtooth rebuild of the last
        (ctx - SLIDE) bytes every SLIDE generated bytes with fresh
        window-relative positions, so torch eval and the phone/web engine
        decode identically. Prefill also runs through steps (one code
        path), which keeps float-level behaviour aligned."""
        blk0 = self.blocks[0]
        H = getattr(blk0.self_attn, "num_heads", None) or blk0.heads
        d = self.tok.embedding_dim
        dh = d // H
        dev = next(self.parameters()).device
        cap = self.ctx
        # ctx/2 (min 64): rebuild cost amortizes to ~1x per generated byte
        # (3x for SLIDE=64) while the window never drops below half ctx
        SLIDE = max(64, self.ctx >> 1)
        cache = [{
            "k": torch.zeros(1, H, cap, dh, device=dev),
            "v": torch.zeros(1, H, cap, dh, device=dev),
            "n": 0,
        } for _ in self.blocks]
        hist: list = []

        def _raw(b: int) -> torch.Tensor:
            t = cache[0]["n"]
            x = (self.tok(torch.tensor([b], device=dev)) +
                 self.pos(torch.tensor([t], device=dev)))
            x = x.unsqueeze(0)                      # [1,1,d]
            for li, blk in enumerate(self.blocks):
                c = cache[li]
                h = blk.norm1(x)
                qkv = F.linear(h, blk.self_attn.in_proj_weight,
                               blk.self_attn.in_proj_bias)[0, 0]
                qkv = qkv.view(3, H, dh)
                c["k"][0, :, t, :] = qkv[1]
                c["v"][0, :, t, :] = qkv[2]
                q = qkv[0].view(1, H, 1, dh)
                n = t + 1
                attn = F.scaled_dot_product_attention(
                    q, c["k"][:, :, :n, :], c["v"][:, :, :n, :])
                attn = attn.transpose(1, 2).reshape(1, 1, d)
                x = x + F.linear(attn, blk.self_attn.out_proj.weight,
                                 blk.self_attn.out_proj.bias)
                h2 = blk.norm2(x)
                h2 = F.gelu(F.linear(h2, blk.linear1.weight, blk.linear1.bias))
                x = x + F.linear(h2, blk.linear2.weight, blk.linear2.bias)
            c0 = cache[0]
            c0["n"] = t + 1
            return self.head(self.ln_f(x))[0, 0]    # [vocab]

        def step(b: int) -> torch.Tensor:
            if cache[0]["n"] >= cap:
                win = hist[-(cap - SLIDE):]
                for c in cache:
                    c["n"] = 0
                hist.clear()
                for wb in win:
                    hist.append(wb)
                    _raw(wb)
            hist.append(b)
            return _raw(b)

        start = list(ids[-cap:]) if len(ids) > cap else list(ids)
        logits = None
        for b in start:
            logits = step(b)
        out = []
        while len(out) < max_new:
            if repenalty and repenalty > 1.0:
                # AN26: presence penalty over the visible window
                # (CTRL/llama.cpp repeat_penalty style, sign-aware like
                # HF RepetitionPenalty) — greedy byte LMs collapse into
                # zero-runs / string-repeats without it.
                w = repen_window or cap
                recent = list(set(hist[-w:]))
                if recent:
                    idxs = torch.tensor(recent, device=logits.device)
                    sc = logits[idxs]
                    logits = logits.clone()
                    logits[idxs] = torch.where(
                        sc > 0, sc / repenalty, sc * repenalty)
            if temperature and temperature > 0:
                probs = F.softmax(logits / temperature, dim=-1)
                nxt = int(torch.multinomial(probs, 1).item())
            else:
                nxt = int(domain_mask(logits).argmax().item())
            if EOS_DECODE and nxt == 12:
                break
            out.append(nxt)
            logits = step(nxt)
        return out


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
                if EOS_DECODE and nxt == 12:
                    return out[len(ids):]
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
                if EOS_DECODE and nxt == 12:
                    return out[len(ids):]
                out.append(nxt)
                prev = torch.tensor([[nxt]], dtype=torch.long)
        return out[len(ids):]


def get_batch_grouped(data, B, T):
    """x = T bytes, y = T+3 next-bytes (conv model's target layout)."""
    ix = torch.randint(len(data) - T - 4, (B,))
    x = torch.stack([data[i:i + T] for i in ix])
    y = torch.stack([data[i + 1:i + T + 4] for i in ix])
    return x, y


def load_code(n_bytes: int, shard: int, num_shards: int,
              shuffle_seed: int | None = None,
              dedup: bool = False,
              eos: bool = False,
              eos_func: bool = False) -> torch.Tensor:
    """Concatenate .py files (sorted, deterministic), take a data slice.

    Packs the clamped tensor once to work/deps/codecorpus/_pack_*.pt:
    every training launch and every eval used to re-read + re-clamp
    up to n_bytes from disk (grows with each corpus wave — 65 MB wave-1,
    266 MB wave-3). The pack key fingerprints the file list (count +
    total size of this shard's files), so corpus merges auto-invalidate.
    """
    files = []
    for base, _dirs, fnames in os.walk(CODE_DIR):
        for fn in fnames:
            if fn.endswith(".py"):
                files.append(os.path.join(base, fn))
    files.sort()
    # round-robin file assignment so every shard sees all subdirectories
    mine = files[shard::num_shards]
    if shuffle_seed is not None:
        # AN16: sorted order is prefix-biased (first 5 MB = Python-master +
        # cpython-main, 2 top-level entries). A seeded shuffle samples
        # repos unbiased at fixed byte budget; val becomes the shuffled
        # stream's tail — compare arms via E6, not val NLL (val-slice
        # shift: the w1+w2 slice scores 0.963 vs wave-1's 1.262).
        random.Random(shuffle_seed).shuffle(mine)
    if dedup:
        # AN22: drop byte-identical duplicate files before packing
        # (measured: 12.7% of corpus files are exact copies; repeated
        # boilerplate feeds verbatim/loop behavior at decode).
        import hashlib
        seen = set()
        uniq = []
        for p in mine:
            try:
                with open(p, "rb") as f:
                    h = hashlib.sha1(f.read()).hexdigest()
            except OSError:
                continue
            if h in seen:
                continue
            seen.add(h)
            uniq.append(p)
        mine = uniq
    fp = len(mine)
    for p in mine:
        try:
            fp += os.path.getsize(p)
        except OSError:
            fp += 1
    pack = os.path.join(
        CODE_DIR,
        f"_pack_{n_bytes}_{shard}_{num_shards}_{fp}_{shuffle_seed}"
        f"_{int(dedup)}{'_eosf' if eos_func else ('_eos' if eos else '')}.pt")
    if os.path.exists(pack):
        return torch.load(pack)
    buf = bytearray()
    for path in mine:
        if len(buf) >= n_bytes:
            break
        try:
            with open(path, "rb") as f:
                chunk = f.read(min(200_000, n_bytes - len(buf) + 1)) \
                    .replace(b"\x00", b"")
        except (OSError, UnicodeDecodeError):
            continue
        if (eos or eos_func) and buf and buf[-1] != 12:
            # AN30: byte 12 (FF) marks the file boundary — the decode
            # stop signal (standard EOS practice our raw-byte design
            # dropped; WAVE1_TESTS AN30).
            buf.append(12)
        base = len(buf)
        buf.extend(chunk)
        if eos_func:
            # AN34 (function-EOS): 12 before every top-level def/class —
            # the stream teaches "complete function -> stop", and every
            # training window now spans the docstring->body transition
            # the E6 protocol asks for. Boundaries are syntax (same ISA
            # class as tokenisation), not task knowledge.
            starts = list(re.finditer(
                rb"(?m)^(?:async def |def |class )", chunk))
            for m in reversed(starts):
                pos = base + m.start()
                if pos > 0 and buf[pos - 1] != 12:
                    buf.insert(pos, 12)
    # clamp to the model's byte vocab: any byte >= 128 (UTF-8 multibyte in
    # comments/docstrings) becomes '?' — raw values would crash the 128-vocab
    # embedding with "index out of range in self".
    t = torch.tensor([b if b < 128 else 63 for b in bytes(buf[:n_bytes])],
                     dtype=torch.long)
    n = int(len(t) * 0.99)
    out = (t[:n], t[n:])
    try:
        torch.save(out, pack)
    except OSError:
        pass  # read-only corpus dir — cache is an optimization only
    return out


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


# lexical classes for AN20 class-balanced loss:
# 0=other/identifier 1=whitespace 2=comment 3=string 4=keyword
CW_WEIGHTS = [1.2, 1.0, 0.3, 0.3, 1.5]


def classify_bytes(buf: bytes) -> bytearray:
    """Label every byte of buf with a lexical class id (byte-class
    scanner used by the AN19 diagnostic and the AN20 --cw loss)."""
    n = len(buf)
    cls = bytearray(n)
    i = 0
    in_sq = in_dq = False
    in_trip_d = in_trip_s = False
    line_start = True
    while i < n:
        c = buf[i:i+1]
        if c == b"\n":
            cls[i] = 1
            line_start = True
            in_sq = in_dq = False
            i += 1
            continue
        if line_start and c in (b" ", b"\t"):
            cls[i] = 1
            i += 1
            continue
        if line_start and c == b"#" and not (in_trip_d or in_trip_s):
            while i < n and buf[i:i+1] != b"\n":
                cls[i] = 2
                i += 1
            continue
        line_start = False
        if in_trip_d:
            if buf[i:i+3] == b'"""':
                cls[i:i+3] = bytes([3]) * 3
                i += 3
                in_trip_d = False
                continue
            cls[i] = 3
            i += 1
            continue
        if in_trip_s:
            if buf[i:i+3] == b"'''":
                cls[i:i+3] = bytes([3]) * 3
                i += 3
                in_trip_s = False
                continue
            cls[i] = 3
            i += 1
            continue
        if buf[i:i+3] == b'"""':
            cls[i:i+3] = bytes([3]) * 3
            i += 3
            in_trip_d = True
            continue
        if buf[i:i+3] == b"'''":
            cls[i:i+3] = bytes([3]) * 3
            i += 3
            in_trip_s = True
            continue
        if c == b'"' and not in_sq:
            cls[i] = 3
            i += 1
            while i < n and buf[i:i+1] not in (b'"', b"\n"):
                cls[i] = 3
                i += 1
            if i < n and buf[i:i+1] == b'"':
                cls[i] = 3
                i += 1
            continue
        if c == b"'" and not in_dq:
            cls[i] = 3
            i += 1
            while i < n and buf[i:i+1] not in (b"'", b"\n"):
                cls[i] = 3
                i += 1
            if i < n and buf[i:i+1] == b"'":
                cls[i] = 3
                i += 1
            continue
        if c in (b" ", b"\t"):
            cls[i] = 1
            i += 1
            continue
        matched = False
        for k in (b"def", b"class", b"return", b"if", b"else", b"elif",
                  b"for", b"while", b"import", b"from", b"with", b"try",
                  b"except", b"raise", b"yield", b"lambda", b"not",
                  b"and", b"or", b"in", b"is", b"None", b"True",
                  b"False", b"pass", b"break", b"continue", b"del",
                  b"assert", b"global", b"async", b"await"):
            if buf[i:i+len(k)] == k:
                nxt = buf[i+len(k):i+len(k)+1]
                if nxt and (nxt.isalpha() or nxt == b"_"):
                    continue
                for j in range(i, i+len(k)):
                    cls[j] = 4
                i += len(k)
                matched = True
                break
        if matched:
            continue
        cls[i] = 0
        i += 1
    return cls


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
    ap.add_argument("--seg-grad", type=int, default=0,
                    help="segment-boundary gradient cut in plain blocks "
                         "(0 = off): forward attention stays full, "
                         "backward credit assignment limited to N-byte "
                         "segments (AN1 optimization-vs-capacity test)")
    ap.add_argument("--seg-anchor", action="store_true",
                    help="COMBO-1: place seg-grad credit boundaries at "
                         "def/class line starts instead of fixed strides")
    ap.add_argument("--arch", choices=["plain", "conv", "convar"],
                    default="plain",
                    help="plain = H3 v0 byte transformer; conv = A1 "
                         "byte-hierarchy conv tokenizer; convar = A1.1 "
                         "conv + micro-AR group head (V2_IDEAS.md)")
    ap.add_argument("--shuffle-files", type=int, default=None, metavar="SEED",
                    help="seeded shuffle of the file order before packing "
                         "(AN16: removes the sorted-prefix repo bias)")
    ap.add_argument("--cw", action="store_true",
                    help="AN20: class-balanced loss (downweight string/"
                         "comment prose, upweight keywords/identifiers)")
    ap.add_argument("--dedup", action="store_true",
                    help="AN22: drop byte-identical duplicate files "
                         "before packing the train/val stream")
    ap.add_argument("--eos", action="store_true",
                    help="AN30: insert byte 12 (FF) between corpus files "
                         "as the decode stop signal — checkpoints trained "
                         "with this need eval --eos to decode it")
    ap.add_argument("--eos-func", action="store_true",
                    help="AN34: byte 12 before every top-level def/class "
                         "(file boundaries too) — teaches complete-"
                         "function -> stop; implies eval --eos")
    ap.add_argument("--save-every", type=int, default=0, metavar="N",
                    help="also save {out}.step{N}.pt every N steps — "
                         "bind-probe trajectories (AN32/Z8 phase change)")
    args = ap.parse_args()

    if args.eos or args.eos_func:
        set_eos(True)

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
    kw = {"d": args.d, "layers": args.layers, "ctx": args.ctx}
    if args.arch == "plain" and args.seg_grad:
        kw["seg_grad"] = args.seg_grad
        kw["seg_anchor"] = args.seg_anchor
    model = cls(**kw)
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

    train, val = load_code(args.chars, args.shard, args.num_shards,
                           shuffle_seed=args.shuffle_files,
                           dedup=args.dedup, eos=args.eos,
                           eos_func=args.eos_func)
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
        if args.cw and args.arch == "plain":
            cw_cls = classify_bytes(bytes(y.reshape(-1).tolist()))
            loss_w = torch.tensor([CW_WEIGHTS[c] for c in cw_cls],
                                  dtype=torch.float32).reshape(y.shape)
            _, loss = model(x, y, loss_w=loss_w)
        else:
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
            if args.save_every and step % args.save_every == 0:
                torch.save(model.state_dict(),
                           f"{args.out}.step{step}.pt")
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
