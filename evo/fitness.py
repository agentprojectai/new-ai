"""Algorithmic fitness environment: innate-learning-speed evaluation.

Four synthetic algorithmic task families (pure training signal for the
*innate inductive bias* search — evaluation of the evolved champions on
external benchmarks happens separately, never here):

  vartrack   variable assignment / overwrite recall over long horizons
  nestscope  nested scope / bracket tracking (push-pop depth + identity)
  statemachine  hidden finite-state execution (mod counters, toggles)
  codediff   insert/delete line diffs applied to a rolling buffer

Each candidate is trained from random init for a small fixed step budget
on a mixture, and scored on (a) validation loss SLOPE (how fast it learns)
and (b) end-of-sequence long-range recall accuracy. The fitness vector is
multi-objective: [learning_speed, recall_acc, neg_latency_per_tok].
"""
from __future__ import annotations

import math
import random
import time

import torch
import torch.nn.functional as F

V_SPECIAL = {"pad": 0, "bos": 1, "query": 2, "sep": 3}
V_BASE = 16            # value/var alphabet


def task_vocab():
    return 4 + V_BASE + V_BASE + 2   # specials + vars + values + digits<2>


def _enc_var(i):
    return 4 + i


def _enc_val(i):
    return 4 + V_BASE + i


# ---------------------------------------------------------------- generators
def gen_vartrack(rng: random.Random, T=48):
    """vars get overwritten over time; final query asks the LAST value."""
    nvar = rng.randint(2, 6)
    toks = [V_SPECIAL["bos"]]
    vals = {}
    for v in range(nvar):                    # every var gets an initial value
        x = rng.randrange(V_BASE)
        toks += [_enc_var(v), _enc_val(x)]
        vals[v] = x
    budget = max(4, (T - len(toks) - 2) // 2)   # room for query pair
    for _ in range(rng.randint(4, budget)):
        v = rng.randrange(nvar)
        x = rng.randrange(V_BASE)
        toks += [_enc_var(v), _enc_val(x)]
        vals[v] = x
        if rng.random() < 0.15 and len(toks) < T - 2:
            toks.append(V_SPECIAL["sep"])
    qv = rng.randrange(nvar)
    toks += [V_SPECIAL["query"], _enc_var(qv)]
    # prediction target: at the query position, emit the value token
    inp = toks[:-1]
    tgt = [-100] * (len(toks) - 2) + [_enc_val(vals[qv])]
    return inp, tgt


def gen_nestscope(rng: random.Random, T=48):
    """bracket nesting with named scopes; query = current depth + whether
    the last named scope is still open."""
    toks = [V_SPECIAL["bos"]]
    depth = 0
    maxd = 5
    for _ in range(rng.randint(8, max(8, T - 4))):
        if depth <= 0 or rng.random() < 0.5:
            if depth < maxd:
                toks.append(_enc_var(0))          # open
                depth += 1
            else:
                toks.append(_enc_val(0))          # close
                depth -= 1
        else:
            toks.append(_enc_val(0))              # close
            depth -= 1
    toks.append(V_SPECIAL["query"])
    ans = _enc_val(depth)                          # depth as value token
    inp = toks[:-1]
    tgt = [-100] * (len(toks) - 2) + [ans]
    return inp, tgt


def gen_statemachine(rng: random.Random, T=48):
    """a mod-k accumulator over symbolic ops: predict state after sequence."""
    k = rng.choice([3, 4, 5])
    toks = [V_SPECIAL["bos"]]
    state = 0
    for _ in range(rng.randint(6, max(6, T - 4))):
        op = rng.randrange(V_BASE)
        toks.append(_enc_var(op % 6))
        state = (state + op) % k
    toks.append(V_SPECIAL["query"])
    inp = toks[:-1]
    tgt = [-100] * (len(toks) - 2) + [_enc_val(state)]
    return inp, tgt


def gen_codediff(rng: random.Random, T=48):
    """rolling line buffer under insert/delete ops; query a slot's content."""
    buf = [rng.randrange(V_BASE) for _ in range(4)]
    toks = [V_SPECIAL["bos"]]
    for _ in range(rng.randint(4, max(4, (T - 8) // 3))):
        op = rng.random()
        if op < 0.5:                               # insert at pos
            pos = rng.randrange(len(buf) + 1)
            v = rng.randrange(V_BASE)
            buf.insert(pos, v)
            toks += [_enc_var(1), _enc_val(pos % V_BASE), _enc_val(v)]
        elif op < 0.8 and len(buf) > 2:            # delete at pos
            pos = rng.randrange(len(buf))
            buf.pop(pos)
            toks += [_enc_var(2), _enc_val(pos % V_BASE)]
        else:                                      # overwrite
            pos = rng.randrange(len(buf))
            v = rng.randrange(V_BASE)
            buf[pos] = v
            toks += [_enc_var(3), _enc_val(pos % V_BASE), _enc_val(v)]
    pos = rng.randrange(len(buf))
    toks += [V_SPECIAL["query"], _enc_val(pos % V_BASE)]
    inp = toks[:-1]
    tgt = [-100] * (len(toks) - 2) + [_enc_val(buf[pos])]
    return inp, tgt


def gen_repeatop(rng: random.Random, T=48):
    """(op, count) pairs; the accumulator applies op count times per pair.
    One token pair encodes k state transitions -> rewards graphs that
    iterate internally per token (loop>1) instead of one pass."""
    k = rng.choice([4, 6])
    toks = [V_SPECIAL["bos"]]
    state = 0
    for _ in range(rng.randint(4, max(4, (T - 8) // 3))):
        op = rng.randrange(1, V_BASE)
        cnt = rng.randint(1, 4)
        state = (state + op * cnt) % k
        toks += [_enc_var(op % 6), _enc_val(cnt % V_BASE)]
    toks.append(V_SPECIAL["query"])
    inp = toks[:-1]
    tgt = [-100] * (len(toks) - 2) + [_enc_val(state)]
    return inp, tgt


TASKS = {"vartrack": gen_vartrack, "nestscope": gen_nestscope,
         "statemachine": gen_statemachine, "codediff": gen_codediff,
         "repeatop": gen_repeatop}


def make_batch(rng: random.Random, B=8, T=48, tasks=None):
    """Pad a batch of mixed-task samples to [B, T] inputs + targets."""
    tasks = tasks or list(TASKS)
    xs, ys = [], []
    tries = 0
    while len(xs) < B and tries < B * 8:
        tries += 1
        g = TASKS[rng.choice(tasks)]
        x, y = g(rng, T)
        if len(x) > T or not any(t != -100 for t in y):
            continue                     # overlong or unlabeled: regenerate
        xs.append(x); ys.append(y)
    while len(xs) < B:                   # deterministic safe fallback
        x, y = gen_vartrack(rng, T)
        xs.append(x[:T]); ys.append(y[:T])
    maxlen = max(len(x) for x in xs)
    pad = V_SPECIAL["pad"]
    X = torch.full((B, maxlen), pad, dtype=torch.long)
    Y = torch.full((B, maxlen), -100, dtype=torch.long)
    for i, (x, y) in enumerate(zip(xs, ys)):
        X[i, :len(x)] = torch.tensor(x)
        Y[i, :len(y)] = torch.tensor(y)
    return X, Y


# ---------------------------------------------------------------- scoring
def evaluate_fitness(model, seed: int = 0, steps: int = 90, B: int = 8,
                     T: int = 48, lr: float = 3e-3, record_every: int = 10,
                     log=None, device=None, optimizer: str = "muon") -> dict:
    """Train from random init on the task mixture; return the fitness dict.

    learning_speed = -(median late slope of val loss)  (higher = faster)
    recall_acc     = end-of-sequence next-token accuracy at the end
    """
    rng = random.Random(seed)
    torch.manual_seed(seed)
    dev = device or next(model.parameters()).device
    from .muon import make_optimizer
    opt = make_optimizer(model, optimizer, lr)
    losses = []
    t0 = time.perf_counter()
    ntok = 0
    for step in range(steps):
        X, Y = make_batch(rng, B=B, T=T)
        X, Y = X.to(dev), Y.to(dev)
        loss = model.forward_loss(X, Y)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(float(loss.detach()))
        ntok += B * T
    wall = time.perf_counter() - t0
    # late-window slope (per 10 steps) — learning speed
    k = max(3, steps // 3)
    late = losses[-k:]
    n = len(late)
    sx = list(range(n))
    mx, my = sum(sx) / n, sum(late) / n
    slope = sum((sx[i] - mx) * (late[i] - my) for i in range(n)) / \
        max(1e-9, sum((sx[i] - mx) ** 2 for i in range(n)))
    # recall accuracy: fresh batches, accuracy on non-ignored targets
    correct = total = 0
    with torch.inference_mode():
        for _ in range(4):
            X, Y = make_batch(rng, B=B, T=T)
            X, Y = X.to(dev), Y.to(dev)
            logits = model.forward_stream(X)
            L = min(logits.shape[1], Y.shape[1])
            pred = logits[:, :L].argmax(-1)
            mask = Y[:, :L] != -100
            correct += int((pred[mask] == Y[:, :L][mask]).sum())
            total += int(mask.sum())
    acc = correct / max(1, total)
    init_loss = sum(losses[:3]) / 3
    return {
        "learning_speed": float(-slope),        # negative slope = improving
        "recall_acc": float(acc),
        "final_loss": float(losses[-1]),
        "init_loss": float(init_loss),
        "loss_drop": float(init_loss - losses[-1]),
        "train_secs": wall,
        "tok_per_sec": ntok / max(1e-9, wall),
    }


def fitness_scalar(f: dict) -> float:
    """Scalarized fitness (multi-objective → single). Numerically unstable
    organisms (huge init loss) are heavily discounted, not rewarded: the
    reward is for *learning signal*, not for recovering from explosion."""
    drop = min(5.0, max(0.0, f["loss_drop"]))
    speed = min(10.0, max(0.0, f["learning_speed"]) * 50.0)
    base = drop * 2.0 + speed + 3.0 * f["recall_acc"] + \
        0.05 * math.log10(max(1.0, f["tok_per_sec"]))
    if f.get("init_loss", 0.0) > 50.0 or f.get("init_loss", 0.0) <= 0 or \
            f.get("final_loss", 1.0) <= 0:
        base *= 0.01
    return base
