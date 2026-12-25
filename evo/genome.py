"""Graph genome: an evolvable tensor computation graph.

A genome is a directed graph of primitive tensor operations over a shared
hidden width W. Within one decoding step the induced subgraph is acyclic;
cyclic dependency across tokens is expressed ONLY through fixed-size
persistent state buffers, which is what makes inference memory O(1)
(no KV cache, no growing history — a node that needs the past reads a
state buffer written at the previous step).

Primitive ops (the whole mutation search space):
  lin         y = W x + b                     (per input edge, concat)
  gate        y = x0 * sigmoid(W x1)          (element-wise gating)
  outer_write s <- lambda*s + x0 (x) x1       (associative memory write)
  delta_write s <- l*s - b_r (s_r.k)k + b_r a_r x1
              (gated delta rule: erase each slot's component along the
               normalized key before writing — DeltaNet/Gated DeltaNet/
               RWKV-7 family; one step of test-time gradient descent on
               the associative recall loss, O(1) like outer_write)
  outer_read  y = W_r (s k)                   (read associative memory)
  decay       s <- lambda * s                 (state retention gate)
  norm        y = rmsnorm(x)
  conv        y = sum_i a_i emb[t-i]          (causal FIR over last k inputs)
  nonlin      tanh | gelu | relu | silu
  add / mul   elementwise combine of two inputs

State buffers are declared per genome ({name: shape}); a node with
`state_write: name` replaces that buffer at end of step. `loop: k` on a
node applies its update k times per token (shared weights) — evolution's
route to per-token iterative reasoning. I/O width and vocab are mutable.
"""
from __future__ import annotations

import copy
import json
import math
import random
import re
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------- primitives
OPS = ("lin", "gate", "outer_write", "delta_write", "outer_read", "decay",
       "norm", "conv", "nonlin", "add", "mul")
NONLINS = ("tanh", "gelu", "relu", "silu")
# ops that READ state buffers as a possible input
STATE_READ_OPS = {"outer_read", "decay", "outer_write", "delta_write"}
# ops that WRITE a state buffer
STATE_WRITE_OPS = {"outer_write", "decay", "delta_write"}
N_INPUTS = {"lin": (1, 2), "gate": 2, "outer_write": 2, "outer_read": 2,
            "delta_write": 2, "decay": 0, "norm": 1, "conv": 1, "nonlin": 1,
            "add": 2, "mul": 2}


def _n_in(op):
    v = N_INPUTS[op]
    return v if isinstance(v, tuple) else (v, v)


# ---------------------------------------------------------------- genome
@dataclass
class Genome:
    width: int = 16
    vocab: int = 64
    nodes: list = field(default_factory=list)   # dicts, see module docstring
    states: dict = field(default_factory=dict)  # name -> shape list
    out_node: int | None = None
    rng: random.Random = field(default_factory=lambda: random.Random(0))

    # ---------------- construction ----------------
    def seed(self, ctx_rank=4):
        """Minimal seed graph: embed -> [state write, gate] -> out."""
        W, V = self.width, self.vocab
        self.states = {"m": [ctx_rank, W]}
        self.nodes = [
            {"id": 0, "op": "gate", "inputs": ["x", "x"], "loop": 1},
            {"id": 1, "op": "outer_write", "inputs": ["x", 0],
             "state": "m", "decay": 0.9, "loop": 1},
            {"id": 2, "op": "outer_read", "inputs": ["state:m", 0], "loop": 1},
            {"id": 3, "op": "nonlin", "inputs": [2], "act": "tanh", "loop": 1},
        ]
        self.out_node = 3
        return self

    # ---------------- helpers ----------------
    def node_by_id(self, nid):
        for n in self.nodes:
            if n["id"] == nid:
                return n
        return None

    def upstream_ids(self, nid):
        """ids of nodes that may feed node nid (topo order = list order)."""
        return [m["id"] for m in self.nodes if m["id"] < nid]

    def _input_candidates(self, nid, op):
        cands = ["x"] if op != "conv" else ["x"]
        for name in self.states:
            if op in STATE_READ_OPS:
                cands.append(f"state:{name}")
        cands.extend(self.upstream_ids(nid))
        return cands

    def order(self):
        """Topological execution order: the node list itself (inputs must
        reference earlier ids or states). Validation enforces this."""
        return [n["id"] for n in self.nodes]

    # ---------------- validation ----------------
    def validate(self):
        if self.out_node is None or self.node_by_id(self.out_node) is None:
            return "no output node"
        if self.width < 4 or self.width > 1024:
            return "width out of range"
        if not (8 <= self.vocab <= 4096):
            return "vocab out of range"
        if len(self.nodes) > 64:
            return "too many nodes"
        for n in self.nodes:
            op = n["op"]
            lo, hi = _n_in(op)
            k = len(n["inputs"])
            if not (lo <= k <= hi):
                return f"node {n['id']} op {op} arity {k}"
            for src in n["inputs"]:
                if isinstance(src, str):
                    if src == "x":
                        continue
                    if src.startswith("state:"):
                        if src[6:] not in self.states:
                            return f"node {n['id']} unknown state {src}"
                        if op not in STATE_READ_OPS:
                            return f"node {n['id']} op {op} cannot read state"
                    else:
                        return f"node {n['id']} bad input {src}"
                else:
                    if int(src) >= n["id"]:
                        return f"node {n['id']} forward edge from {src}"
            if op in STATE_WRITE_OPS:
                if n.get("state") not in self.states:
                    return f"node {n['id']} writes unknown state"
            if op == "nonlin" and n.get("act") not in NONLINS:
                return f"node {n['id']} bad act"
            if not (1 <= int(n.get("loop", 1)) <= 8):
                return f"node {n['id']} loop out of range"
        # every state must be written by someone and read by someone
        written = {n.get("state") for n in self.nodes
                   if n["op"] in STATE_WRITE_OPS}
        read = set()
        for n in self.nodes:
            for s in n["inputs"]:
                if isinstance(s, str) and s.startswith("state:"):
                    read.add(s[6:])
        for name in self.states:
            if name not in written:
                return f"state {name} never written"
            if name not in read:
                return f"state {name} never read"
            if self.states[name][-1] != self.width:
                return f"state {name} dim != width"
        return None

    # ---------------- mutations ----------------
    def mutate(self, rng: random.Random):
        g = copy.deepcopy(self)
        g.rng = rng
        ops = [g.m_add_node, g.m_add_node, g.m_drop_node, g.m_mutate_op,
               g.m_rewire, g.m_rewire, g.m_mutate_param, g.m_mutate_width,
               g.m_add_state, g.m_drop_state]
        for _ in range(6):
            fn = rng.choice(ops)
            err = fn(rng)
            if err is None and not g.validate():
                return g
        return None

    def m_add_node(self, rng):
        if len(self.nodes) >= 40:
            return "full"
        nid = max(n["id"] for n in self.nodes) + 1
        op = rng.choice(OPS)
        lo, hi = _n_in(op)
        k = rng.randint(lo, hi)
        ins = []
        for _ in range(k):
            c = self._input_candidates(nid, op)
            if not c:
                return "no cands"
            ins.append(rng.choice(c))
        n = {"id": nid, "op": op, "inputs": ins, "loop": rng.choice([1, 1, 1, 2])}
        if op in STATE_WRITE_OPS:
            n["state"] = rng.choice(sorted(self.states))
            n["decay"] = round(rng.uniform(0.5, 0.99), 3)
        if op == "nonlin":
            n["act"] = rng.choice(NONLINS)
        if op == "conv":
            n["kernel"] = rng.randint(2, 6)
        self.nodes.append(n)
        # small chance to re-route the output through the new node
        if rng.random() < 0.3:
            self.out_node = nid
        return None

    def m_drop_node(self, rng):
        droppable = [n for n in self.nodes
                     if n["id"] != self.out_node
                     and not (n["op"] in STATE_WRITE_OPS
                              and sum(1 for m in self.nodes
                                      if m["op"] in STATE_WRITE_OPS
                                      and m.get("state") == n.get("state")) == 1)]
        if len(droppable) <= 1:
            return "too few"
        victim = rng.choice(droppable)
        repl = victim["inputs"][0] if victim["inputs"] else "x"
        for m in self.nodes:
            m["inputs"] = [repl if s == victim["id"] else s for s in m["inputs"]]
        if self.out_node == victim["id"]:
            self.out_node = (self.nodes[0]["id"])
        self.nodes.remove(victim)
        if not self.validate():
            self.nodes = [n for n in self.nodes]  # keep
        return None

    def m_mutate_op(self, rng):
        n = rng.choice(self.nodes)
        old = n["op"]
        op = rng.choice([o for o in OPS if o != old])
        lo, hi = _n_in(op)
        k = max(lo, min(hi, len(n["inputs"])))
        ins = list(n["inputs"])[:k]
        c = self._input_candidates(n["id"], op)
        while len(ins) < lo:
            ins.append(rng.choice(c))
        n["op"], n["inputs"] = op, ins
        if op in STATE_WRITE_OPS:
            n["state"] = rng.choice(sorted(self.states))
            n.setdefault("decay", round(rng.uniform(0.5, 0.99), 3))
        for key in ("act", "kernel", "state", "decay"):
            if key not in ("state",) or op not in STATE_WRITE_OPS:
                if key in ("act", "kernel") :
                    n.pop(key, None)
        if op == "nonlin":
            n["act"] = rng.choice(NONLINS)
        if op == "conv":
            n["kernel"] = rng.randint(2, 6)
        return None

    def m_rewire(self, rng):
        n = rng.choice(self.nodes)
        if not n["inputs"]:
            return "no inputs"
        i = rng.randrange(len(n["inputs"]))
        c = self._input_candidates(n["id"], n["op"])
        if not c:
            return "no cands"
        n["inputs"][i] = rng.choice(c)
        return None

    def m_mutate_param(self, rng):
        n = rng.choice(self.nodes)
        opts = []
        if n["op"] in STATE_WRITE_OPS:
            opts.append("decay")
        if n["op"] == "conv":
            opts.append("kernel")
        if n["op"] == "nonlin":
            opts.append("act")
        opts.append("loop")
        if self.states and n["op"] in STATE_READ_OPS:
            opts.append("state_ref")
        what = rng.choice(opts)
        if what == "decay":
            n["decay"] = round(min(0.995, max(0.2, n["decay"] + rng.uniform(-0.15, 0.15))), 3)
        elif what == "kernel":
            n["kernel"] = max(2, min(8, n["kernel"] + rng.choice([-1, 1])))
        elif what == "act":
            n["act"] = rng.choice(NONLINS)
        elif what == "state_ref":
            for i, s in enumerate(n["inputs"]):
                if isinstance(s, str) and s.startswith("state:"):
                    n["inputs"][i] = "state:" + rng.choice(sorted(self.states))
                    break
        else:
            n["loop"] = max(1, min(8, int(n.get("loop", 1)) + rng.choice([-1, 1])))
        return None

    def m_add_state(self, rng):
        if len(self.states) >= 6:
            return "stateful enough"
        name = f"s{rng.randrange(1000)}"
        kind = rng.random()
        if kind < 0.5:
            self.states[name] = [rng.choice([2, 4, 8, 16]), self.width]
        else:
            self.states[name] = [self.width]
        # clone a writer so the old state stays written; rewire one reader
        writers = [n for n in self.nodes if n["op"] in STATE_WRITE_OPS]
        readers = [n for n in self.nodes if n["op"] in STATE_READ_OPS]
        if writers:
            src = rng.choice(writers)
            nid = max(n["id"] for n in self.nodes) + 1
            clone = {"id": nid, "op": src["op"],
                     "inputs": list(src["inputs"]), "state": name,
                     "decay": src.get("decay", 0.9), "loop": src.get("loop", 1)}
            self.nodes.append(clone)
        if readers:
            r = rng.choice(readers)
            old_ref = next((x for x in r["inputs"]
                            if isinstance(x, str) and x.startswith("state:")),
                           None)
            # only steal the reader if its old state keeps another reader;
            # otherwise clone the reader too
            steal = False
            if old_ref:
                n_read_old = sum(
                    1 for m in self.nodes
                    for x in m["inputs"]
                    if isinstance(x, str) and x == old_ref)
                steal = n_read_old >= 2
            if steal:
                for i, x in enumerate(r["inputs"]):
                    if isinstance(x, str) and x == old_ref:
                        r["inputs"][i] = f"state:{name}"
                        break
            else:
                nid = max(n["id"] for n in self.nodes) + 1
                clone = {"id": nid, "op": r["op"],
                         "inputs": [f"state:{name}" if isinstance(x, str)
                                    and x.startswith("state:") else x
                                    for x in r["inputs"]],
                         "loop": r.get("loop", 1)}
                if r["op"] == "nonlin":
                    clone["act"] = r.get("act", "tanh")
                if r["op"] == "conv":
                    clone["kernel"] = r.get("kernel", 3)
                self.nodes.append(clone)
        return None

    def m_drop_state(self, rng):
        if len(self.states) <= 1:
            return "need one state"
        name = rng.choice(sorted(self.states))
        others = [n2 for n2 in sorted(self.states) if n2 != name]
        repl = rng.choice(others)
        for n in self.nodes:
            if n["op"] in STATE_WRITE_OPS and n.get("state") == name:
                n["state"] = repl
            for i, x in enumerate(n["inputs"]):
                if isinstance(x, str) and x == f"state:{name}":
                    n["inputs"][i] = f"state:{repl}"
        del self.states[name]
        return None

    def m_mutate_width(self, rng):
        f = rng.choice([0.75, 1.25, 1.5])
        nw = max(8, min(512, int(self.width * f)))
        if nw == self.width:
            return None
        self.width = nw
        # states keep their slot count; their feature dim tracks width
        self.states = {k: ([v[0], nw] if len(v) > 1 else [nw])
                       for k, v in self.states.items()}
        return None

    # ---------------- io ----------------
    def to_dict(self):
        return {"width": self.width, "vocab": self.vocab,
                "nodes": self.nodes, "states": self.states,
                "out_node": self.out_node}

    @staticmethod
    def from_dict(d):
        return Genome(width=d["width"], vocab=d["vocab"], nodes=d["nodes"],
                      states=d["states"], out_node=d["out_node"])

    def to_json(self):
        return json.dumps(self.to_dict(), indent=1, sort_keys=True)

    @staticmethod
    def from_json(s):
        return Genome.from_dict(json.loads(s))

    def to_dot(self, name="g"):
        """Graphviz dot with cross-token state edges shown dashed."""
        L = [f"digraph {name} {{"]
        L.append('  rankdir=TB; node [shape=box, fontsize=10];')
        L.append(f'  x [label="input {self.vocab}→{self.width}", color=blue];')
        for s, shp in self.states.items():
            L.append(f'  s{s} [label="state {s}{shp}", shape=cylinder, color=darkgreen];')
        for n in self.nodes:
            lbl = n["op"]
            if n.get("act"): lbl += f" {n['act']}"
            if n.get("loop", 1) > 1: lbl += f" x{n['loop']}"
            if n.get("decay"): lbl += f" λ={n['decay']}"
            L.append(f'  n{n["id"]} [label="{n["id"]}: {lbl}"];')
        L.append(f'  n{self.out_node} [peripheries=2];')
        for n in self.nodes:
            for s in n["inputs"]:
                if s == "x":
                    L.append(f'  x -> n{n["id"]};')
                elif isinstance(s, str) and s.startswith("state:"):
                    L.append(f'  s{s[6:]} -> n{n["id"]} [style=dashed];')
                else:
                    L.append(f'  n{s} -> n{n["id"]};')
            if n["op"] in STATE_WRITE_OPS:
                L.append(f'  n{n["id"]} -> s{n["state"]} [style=dashed, color=darkgreen];')
        L.append("}")
        return "\n".join(L)


# ---------------------------------------------------------------- executor
class GraphModel(nn.Module):
    """Streaming executor: O(1) memory, one token per step, batched."""

    def __init__(self, genome: Genome):
        super().__init__()
        g = genome
        if g.validate():
            raise ValueError(f"invalid genome: {g.validate()}")
        self.g = g
        W, V = g.width, g.vocab
        self.embed = nn.Embedding(V, W)
        self.head = nn.Linear(W, V)
        self.params_by_node = nn.ModuleDict()
        for n in g.nodes:
            m = self._make_params(n)
            if m is not None:
                self.params_by_node[str(n["id"])] = m
        self.reset_state(1)

    def _make_params(self, n):
        W = self.g.width
        op = n["op"]
        if op in ("lin", "gate", "outer_read", "conv") or \
                op in STATE_WRITE_OPS:
            m = nn.Module()
        else:
            return None
        if op == "lin":
            for i, s in enumerate(n["inputs"]):
                setattr(m, f"w{i}", nn.Linear(W, W))
        elif op == "gate":
            m.w = nn.Linear(W, W)
        elif op == "outer_read":
            m.proj = nn.Linear(W, W)
        elif op == "conv":
            m.a = nn.Parameter(torch.randn(n["kernel"]) * 0.5)
        elif op in STATE_WRITE_OPS:
            shp = self.g.states[n["state"]]
            lam = torch.full(shp, float(math.log(n.get("decay", 0.9) /
                                                 (1 - n.get("decay", 0.9)))))
            m.lam = nn.Parameter(lam)
            if op in ("outer_write", "delta_write"):
                R = shp[0] if len(shp) > 1 else 1
                m.kw = nn.Parameter(
                    torch.randn(R, W) / math.sqrt(W))
                if op == "delta_write":
                    # per-slot write strength, init sigmoid(2.0)=0.88
                    m.beta = nn.Parameter(torch.full((R,), 2.0))
        return m

    # ------- state -------
    def reset_state(self, batch=1, device=None):
        dev = device or self.embed.weight.device
        self.state = {name: torch.zeros(batch, *shp, device=dev)
                      for name, shp in self.g.states.items()}

    def _pair(self, xs):
        """Two operands at compatible shapes (mean-reduce mat to vec)."""
        a, b = xs[0], xs[1]
        if a.shape != b.shape:
            a, b = self._to_vec(a), self._to_vec(b)
            if a.shape != b.shape:
                a = a.expand_as(b) if a.numel() < b.numel() else b.expand_as(a)
        return a, b

    def _to_vec(self, x):
        """Reduce any tensor to [B, W] (mean over slots) for ops that need
        vectors — the general fallback read of a mat-shaped tensor."""
        if x.dim() == 3:
            return x.mean(dim=1)
        return x

    def _src(self, ref, emb, out_cache):
        if ref == "x":
            return emb
        if isinstance(ref, str) and ref.startswith("state:"):
            return self.state[ref[6:]]
        return out_cache[int(ref)]

    # ------- primitive ops -------
    def _apply_node(self, n, xs, emb_hist):
        op = n["op"]
        W = self.g.width
        p = self.params_by_node[str(n["id"])] if str(n["id"]) in \
            self.params_by_node else None
        if op == "lin":
            mats = [x.dim() == 3 for x in xs]
            if all(mats):                     # per-slot linear, stays mat
                y = None
                for i, x in enumerate(xs):
                    B, R, W = x.shape
                    yi = getattr(p, f"w{i}")(x.reshape(B * R, W)).view(B, R, -1)
                    y = yi if y is None else y + yi
                return y
            y = None                          # mixed or all-vec: vec world
            for i, x in enumerate(xs):
                yi = getattr(p, f"w{i}")(self._to_vec(x))
                y = yi if y is None else y + yi
            return y
        if op == "gate":
            a, b = self._pair(xs)
            return a * torch.sigmoid(p.w(b))
        if op == "outer_write":
            s = self.state[n["state"]]
            squeeze_back = s.dim() == 2          # 1-D state [W]
            s4 = s.unsqueeze(1) if squeeze_back else s
            lam = torch.sigmoid(p.lam)
            if squeeze_back:
                lam = lam.unsqueeze(1)           # [1, W] over R=1
            key, val = self._to_vec(xs[0]), self._to_vec(xs[-1])
            kproj = torch.tanh(F.linear(key, p.kw))
            upd = torch.einsum("br,bw->brw", kproj, val)
            out = lam * s4 + upd
            return out.squeeze(1) if squeeze_back else out
        if op == "delta_write":
            s = self.state[n["state"]]
            squeeze_back = s.dim() == 2          # 1-D state [W] -> R=1
            s4 = s.unsqueeze(1) if squeeze_back else s
            lam = torch.sigmoid(p.lam)
            if squeeze_back:
                lam = lam.unsqueeze(1)
            key = self._to_vec(xs[0])
            val = self._to_vec(xs[-1])
            khat = key / (key.norm(dim=-1, keepdim=True) + 1e-6)
            r = torch.einsum("brw,bw->br", s4, khat)      # slot response
            a = torch.tanh(F.linear(khat, p.kw))          # replacement act
            beta = torch.sigmoid(p.beta)
            if squeeze_back:
                beta = beta[:1].unsqueeze(0)
            out = (lam * s4
                   - beta.unsqueeze(-1) * r.unsqueeze(-1)
                     * khat.unsqueeze(1)
                   + (beta * a).unsqueeze(-1) * val.unsqueeze(1))
            return out.squeeze(1) if squeeze_back else out
        if op == "outer_read":
            s = xs[0]
            if s.dim() == 2:                     # vec-shaped state [W]
                s = s.unsqueeze(1)
            elif s.dim() != 3:
                s = self._xs_state_fallback(n)
            k = self._to_vec(xs[1])
            r = torch.einsum("brw,bw->br", s, k)
            R = r.shape[1]
            if R != self.g.width:
                r = r @ self._router(R, r.device, r.dtype)
            return p.proj(r)
        if op == "decay":
            return torch.sigmoid(p.lam) * self.state[n["state"]]
        if op == "norm":
            return F.rms_norm(xs[0], (xs[0].shape[-1],))
        if op == "conv":
            k = p.a.shape[0]
            h = list(emb_hist[-k:])
            while len(h) < k:                     # pad at the start
                h.insert(0, h[0] if h else torch.zeros_like(emb_hist[-1]))
            hist = torch.stack(h, dim=0)          # [k, B, W]
            a = torch.softmax(p.a, dim=0).view(k, 1, 1)
            return (hist * a).sum(0)
        if op == "nonlin":
            a = n["act"]
            return {"tanh": torch.tanh, "gelu": F.gelu,
                    "relu": F.relu, "silu": F.silu}[a](xs[0])
        if op == "add":
            a, b = self._pair(xs)
            return a + b
        if op == "mul":
            a, b = self._pair(xs)
            return a * b
        raise ValueError(op)

    def _router(self, R, device, dtype):
        """Fixed (non-learned) per-R random routing matrix [R, W]."""
        cache = getattr(self, "_router_cache", None)
        if cache is None:
            cache = self._router_cache = {}
        if R not in cache or cache[R].device != device:
            # build on CPU (generators are CPU-bound), move to the compute
            # device, and cache — all under no_grad: tensors created under
            # inference_mode are poisoned for later autograd use (CUDA
            # save-for-backward rejects them), no_grad tensors are normal
            with torch.no_grad():
                gen = torch.Generator().manual_seed(1234 + R)
                t = torch.randn(R, self.g.width, generator=gen) / R ** 0.5
                cache[R] = t.to(device=device, dtype=dtype)
        return cache[R]

    def _xs_state_fallback(self, n):
        """outer_read whose state input was rewired to a vec: use the
        model's buffer for the node's declared state anyway."""
        return self.state.get(n.get("state") or next(iter(self.state)))

    # ------- forward -------
    def forward_loss(self, tokens, targets):
        """Streaming training path: identical computation to forward_stream
        but accumulates the loss per step and never materializes per-token
        outputs — so peak memory is O(1) in sequence length."""
        B, T = tokens.shape
        dev = self.embed.weight.device
        self.reset_state(B, dev)
        total = tokens.new_zeros((), dtype=torch.float)
        ntok = tokens.new_zeros((), dtype=torch.float)
        self.max_abs_seen = 0.0
        hist = []
        for t in range(T):
            emb = self.embed(tokens[:, t])
            hist.append(emb)
            hist = hist[-8:]
            cache = {}
            for nid in self.g.order():
                n = self.g.node_by_id(nid)
                xs = [self._src(s, emb, cache) for s in n["inputs"]]
                nloop = int(n.get("loop", 1))
                if n["op"] in STATE_WRITE_OPS:
                    y = None
                    for _ in range(nloop):
                        y = self._apply_node(n, xs, hist)
                        self.state[n["state"]] = y
                else:
                    y = None
                    for _ in range(nloop):
                        y = self._apply_node(n, xs, hist)
                        if y is None:
                            break
                        xs = [y] + xs[1:] if len(xs) > 1 else [y]
                cache[nid] = y
            with torch.no_grad():
                self.max_abs_seen = max(self.max_abs_seen,
                                        float(cache[self.g.out_node]
                                              .abs().max()))
            tgt = targets[:, t]
            mask = tgt != -100
            if bool(mask.any()):
                out = cache[self.g.out_node]
                if out.dim() == 3:
                    out = out.mean(dim=1)
                logits = self.head(out)
                total = total + F.cross_entropy(
                    logits[mask], tgt[mask], ignore_index=-100,
                    reduction="sum")
                ntok = ntok + mask.sum()
        if float(ntok) == 0.0:
            # no labeled positions: grad-connected zero (harmless step)
            z = sum(p.sum() for p in self.head.parameters()) * 0.0
            return z
        return total / ntok.clamp(min=1.0)

    def forward_stream(self, tokens):
        """tokens: [B, T] long. Returns logits [B, T, V].
        Memory is O(1): only fixed state buffers + a small FIR history."""
        B, T = tokens.shape
        dev = self.embed.weight.device
        self.reset_state(B, dev)
        emb_all = self.embed(tokens)              # [B, T, W] (I/O only)
        outs = []
        hist = []
        for t in range(T):
            emb = emb_all[:, t]
            hist.append(emb)
            hist = hist[-8:]
            cache = {}
            for nid in self.g.order():
                n = self.g.node_by_id(nid)
                xs = [self._src(s, emb, cache) for s in n["inputs"]]
                y = None
                nloop = int(n.get("loop", 1))
                if n["op"] in STATE_WRITE_OPS:
                    for _ in range(nloop):
                        y = self._apply_node(n, xs, hist)
                        self.state[n["state"]] = y
                else:
                    for _ in range(nloop):
                        y = self._apply_node(n, xs, hist)
                        if y is None:
                            break
                        xs = [y] + xs[1:] if len(xs) > 1 else [y]
                cache[nid] = y
            out = cache[self.g.out_node]
            if out.dim() == 3:
                out = out.mean(dim=1)
            outs.append(out)
        return self.head(torch.stack(outs, dim=1))


def quantized_bytes(model: GraphModel):
    """Analytic 4-bit weight bytes + fp32 state bytes (the deployment
    projection used by the profiler gate)."""
    total = 0
    for p in model.parameters():
        total += p.numel()
    w4 = total / 2.0                      # 4-bit weights
    st = 0
    for t in model.state.values():
        st += t.numel() * 4               # fp32 states
    return int(w4), int(st), int(total)
