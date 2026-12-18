"""
WEFT Layer 2 — The Loom: MDL program induction (EXECUTE).

A transduction is learned as a *program* over a generic register machine.
The instruction set contains only domain-agnostic machine operations
(segmentation, string/sequence ALU ops, integer ALU ops, generic loops,
conditional moves) — the same way a CPU's ISA contains only generic
instructions. No operation encodes any task, benchmark, or domain.

Learning = search for the minimum-description-length program consistent
with raw (input, output) demonstrations:

    pi* = argmin_pi  L(pi) + L(D | pi)

where L(pi) is the two-part code length of the program over the observed
constant library and L(D|pi) is the residual (number of demo exceptions).
This is Rissanen's MDL / Solomonoff induction made operational.

The search is enumerative with observational-equivalence pruning and a
beam over exact-demo-match coverage. On top of single programs the Loom
can induce depth-1 decision lists over generic text predicates
(contains-token), which is how instruction-conditioned behaviour
("sort by length" vs "sort alphabetically") emerges from raw demos.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Callable, Dict, List, Optional, Sequence, Tuple

# --------------------------------------------------------------------------
# Working state of the machine
# --------------------------------------------------------------------------

@dataclass
class State:
    s: str                       # raw input string
    units: List[str] = field(default_factory=list)   # sequence register
    n: int = 0                   # integer register
    out: str = ""                # output register
    const: str = ""              # library constant register


Stage = Tuple[str, Tuple]        # (op_name, params)


# --------------------------------------------------------------------------
# Featurisation available to all programs (domain-agnostic text statistics)
# --------------------------------------------------------------------------

_QUOTED_RE = re.compile(r"'([^']*)'|\"([^\"]*)\"")
_NUM_RE = re.compile(r"\d+")
_WORD_RE = re.compile(r"\S+")
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def words_of(s: str) -> List[str]:
    """Whitespace tokenisation keeps tokens like 'it&t' intact."""
    return list(_word_cached(s))


_STOP = frozenset(
    "the and for you your could into then with that this from are was were "
    "have has had not but all any can will just also than them they their "
    "there here when what which while after before please now want need make "
    "some more only other onto each very much such same both its let need "
    "sure how does doing going like get got put".split())


def _clean_words(s: str) -> List[str]:
    """Alpha-only content words (punctuation/JSON noise stripped)."""
    out = []
    for w in words_of(s.lower()):
        w = w.strip('{"\':,.[]()}!?;').strip()
        if len(w) >= 3 and w.isalpha() and w not in _STOP:
            out.append(w)
    return out


def _routing_keywords(demos: List[Tuple[str, str]]) -> List[str]:
    """Candidate routing keywords ranked by subset-purity x idf — words
    whose presence marks a homogeneous target shape (I-13/I-14)."""
    import math as _m
    df: Dict[str, int] = {}
    for i, _t in demos:
        for w in set(_clean_words(i)):
            df[w] = df.get(w, 0) + 1
    N = len(demos)
    scored = []
    for w, c in df.items():
        if c < 2:
            continue
        sub = [(i, t) for i, t in demos if w in i.lower()]
        sk: Dict[str, int] = {}
        for di, t in sub:
            s, _sr = skeleton_of(t, di)
            sk[s] = sk.get(s, 0) + 1
        purity = max(sk.values()) / len(sub) if sub else 0.0
        scored.append((purity * _m.log((N + 1) / (c + 1)), w))
    scored.sort(reverse=True)
    return [w for _sc, w in scored]


@lru_cache(maxsize=16384)
def _word_cached(s: str):
    return tuple(_WORD_RE.findall(s))


def sentences_of(s: str) -> List[str]:
    return list(_sent_cached(s))


@lru_cache(maxsize=16384)
def _sent_cached(s: str):
    parts = _SENT_SPLIT_RE.split(s.strip())
    return tuple(p.strip() for p in parts if p.strip())


def numbers_of(s: str) -> List[str]:
    return list(_num_cached(s))


@lru_cache(maxsize=16384)
def _num_cached(s: str):
    return tuple(_NUM_RE.findall(s))


def quoted_of(s: str) -> List[str]:
    return list(_quoted_cached(s))


@lru_cache(maxsize=16384)
def _quoted_cached(s: str):
    return tuple(a or b for a, b in _QUOTED_RE.findall(s))


def int_value(u: str) -> int:
    m = _NUM_RE.search(u)
    return int(m.group()) if m else 0


_SKEL_TOKEN = re.compile(r"'[^']*'|(?<![\w.])-?\d+(?![\w.])")


def skeleton_of(target: str, inp: str = None):
    """Generalise a demo target into (template, slot sources).

    Every quoted string / number in the target is traced to its origin in
    the demonstration input (I-14 value-source attribution):
      - quoted in the instruction region -> {q1},{q2}... (index among the
        instruction's own quotes; equal values share one slot)
      - found in observation segment k -> {obsk} (cross-turn value flow, B6)
      - number in the instruction -> {n1}...
      - otherwise the value stays a literal constant.
    Pure data-flow inference from the demonstration; domain-agnostic."""
    instr_region = inp or ""
    obs_segments = []
    if inp and "OBS:" in inp:
        instr_region, obs_region = inp.split("OBS:", 1)
        obs_segments = [seg.strip() for seg in obs_region.split("|")]
    instr_quotes = quoted_of(instr_region)
    instr_nums = numbers_of(instr_region)
    q_index = {}   # value -> slot name
    for i, v in enumerate(instr_quotes):
        q_index.setdefault(v, "q%d" % (i + 1))
    n_index = {}
    for i, v in enumerate(instr_nums):
        n_index.setdefault(v, "n%d" % (i + 1))
    srcs: List[str] = []

    def _r(m):
        t = m.group(0)
        if t.startswith("'"):
            val = t[1:-1]
            if val in q_index:
                slot = q_index[val]
            else:
                slot = None
                for k, seg in enumerate(obs_segments):
                    if val and val in seg:
                        slot = "obs%d" % (k + 1)
                        break
                if slot is None:
                    return t  # literal constant: unknown origin
        else:
            val = t
            if val in n_index:
                slot = n_index[val]
            else:
                return t
        if slot not in srcs:
            srcs.append(slot)
        return "{%s}" % slot

    return _SKEL_TOKEN.sub(_r, target), srcs


# --------------------------------------------------------------------------
# Primitive operations (the ISA). Each is generic; none is task-shaped.
# --------------------------------------------------------------------------

def _op_words(st: State, p):      st.units = words_of(st.s)
def _op_chars(st: State, p):      st.units = list(st.s)
def _op_sentences(st: State, p):  st.units = sentences_of(st.s)
def _op_numbers(st: State, p):    st.units = numbers_of(st.s)
def _op_lines(st: State, p):      st.units = [l for l in st.s.split("\n") if l.strip()]

def _op_after_token(st: State, p):
    toks = words_of(st.s)
    t = p[0]
    for i, w in enumerate(toks):
        if w.lower().strip(":,.!?;") == t:
            st.units = toks[i + 1:]
            return
    st.units = toks

def _op_split_on(st: State, p):
    sep = p[0]
    st.units = [u for u in st.s.split(sep) if u != ""]

def _op_lower(st, p):   st.units = [u.lower() for u in st.units]
def _op_upper(st, p):   st.units = [u.upper() for u in st.units]
def _op_rev(st, p):     st.units = [u[::-1] for u in st.units]
def _op_strip(st, p):   st.units = [u.strip() for u in st.units]
def _op_swapends(st, p):
    st.units = [(u[-1] + u[1:-1] + u[0]) if len(u) > 1 else u for u in st.units]

def _op_sort(st, p):
    key = p[0]
    if key == "lex":    st.units.sort()
    elif key == "ci":   st.units.sort(key=str.lower)
    elif key == "len":  st.units.sort(key=len)
    elif key == "intv": st.units.sort(key=int_value)

def _op_revlist(st, p): st.units = st.units[::-1]

def _op_take(st, p):   st.units = st.units[:p[0]]
def _op_tail(st, p):   st.units = st.units[p[0]:]

def _op_filter(st, p):
    pred, k = p
    def keep(u: str) -> bool:
        if pred == "digit":   return any(c.isdigit() for c in u)
        if pred == "alpha":   return u.isalpha()
        if pred == "leneq":   return len(u) == k
        if pred == "lenge":   return len(u) >= k
        if pred == "has":     return k in u.lower()
        return True
    st.units = [u for u in st.units if keep(u)]

def _op_replace(st, p):
    a, b = p
    st.units = [u.replace(a, b) for u in st.units]

def _op_count_filter(st, p):
    pred, k = p
    n = 0
    for u in st.units:
        if pred == "digit" and any(c.isdigit() for c in u): n += 1
        elif pred == "alpha" and u.isalpha(): n += 1
        elif pred == "has" and k in u.lower(): n += 1
        elif pred == "leneq" and len(u) == k: n += 1
    st.n = n

def _op_count(st, p):     st.n = len(st.units)
def _op_sum_int(st, p):   st.n = sum(int_value(u) for u in st.units)
def _op_sum_len(st, p):   st.n = sum(len(u) for u in st.units)
def _op_parse_at(st, p):
    i = p[0]
    if -len(st.units) <= i < len(st.units):
        st.n = int_value(st.units[i])

def _op_addmod2(st, p):   st.n = (st.n + p[0]) % 2
def _op_mod2(st, p):      st.n = st.n % 2

def _op_repjoin(st: State, p):
    """Generic loop: output = body repeated n times (bounded iteration).
    body = units[start:], joined with sep. A general repeat primitive."""
    start, sep = p
    body = sep.join(st.units[start:])
    k = max(0, min(st.n, 32))
    st.out = sep.join([body] * k) if k else ""


def _op_out_join(st, p):
    st.out = p[0].join(st.units)

def _op_out_int(st, p):
    st.out = str(st.n)

def _op_out_if(st, p):
    pred, k, a, b = p
    ok = (st.n == k) if pred == "eq" else (st.n % 2 == 1) if pred == "odd" \
        else (st.n % 2 == 0) if pred == "even" else False
    st.out = a if ok else b

def _op_out_const_if_units(st, p):
    # select constant a or b depending on whether first unit contains k
    k, a, b = p
    u0 = st.units[0].lower() if st.units else ""
    st.out = a if k in u0 else b

def _op_out_slots(st, p):
    """Structured output composition: fill a template's slots from generic
    extractions over the raw input — qN = N-th quoted string of the
    instruction region, nN = N-th number there, obsK = K-th observation
    segment (I-13/I-14)."""
    skel = p[0]
    instr_region = st.s
    obs_segments: List[str] = []
    if "OBS:" in st.s:
        instr_region, obs_region = st.s.split("OBS:", 1)
        obs_segments = [seg.strip() for seg in obs_region.split("|")]
    quoted = quoted_of(instr_region)
    nums = numbers_of(instr_region)
    out = skel
    for src in p[1:]:
        if src[0] == "q":
            i = int(src[1:]) - 1
            v = "'%s'" % quoted[i] if i < len(quoted) else "''"
        elif src[0] == "n":
            i = int(src[1:]) - 1
            v = nums[i] if i < len(nums) else "0"
        elif src.startswith("obs"):
            i = int(src[3:] or "1") - 1
            seg = obs_segments[i] if i < len(obs_segments) else ""
            v = "'%s'" % seg[:200] if seg else "''"
        else:
            v = "''"
        out = out.replace("{%s}" % src, v)
    st.out = out

OPS: Dict[str, Callable] = {
    "words": _op_words, "chars": _op_chars, "sentences": _op_sentences,
    "numbers": _op_numbers, "lines": _op_lines,
    "after_token": _op_after_token, "split_on": _op_split_on,
    "lower": _op_lower, "upper": _op_upper, "rev": _op_rev,
    "strip": _op_strip, "swapends": _op_swapends,
    "sort": _op_sort, "revlist": _op_revlist,
    "take": _op_take, "tail": _op_tail,
    "filter": _op_filter, "replace": _op_replace,
    "count_filter": _op_count_filter,
    "count": _op_count, "sum_int": _op_sum_int, "sum_len": _op_sum_len,
    "parse_at": _op_parse_at,
    "addmod2": _op_addmod2, "mod2": _op_mod2,
    "repjoin": _op_repjoin,
    "out_join": _op_out_join, "out_int": _op_out_int, "out_if": _op_out_if,
    "out_const_if_units": _op_out_const_if_units,
    "out_slots": _op_out_slots,
}


# --------------------------------------------------------------------------
# MDL code length of programs
# --------------------------------------------------------------------------

_ENUM_PARAMS = {"lex", "ci", "len", "intv", "has", "digit", "alpha",
                "leneq", "lenge", "eq", "odd", "even",
                "q1", "q2", "q3", "n1", "n2",
                "obs", "obs1", "obs2", "obs3", "obs4", "obs5"}


def stage_cost(stage: Stage, pool: "ConstPool") -> float:
    op, p = stage
    cost = 2.0  # ~log2(#ops)
    for x in p:
        if isinstance(x, str):
            if x in _ENUM_PARAMS:
                cost += 1.5   # finite alphabet parameter (ISA enum)
            else:
                cost += pool.cost(x)   # data constant
        elif isinstance(x, int):
            cost += 2.5
    return cost


def prog_cost(prog: Sequence[Stage], pool: "ConstPool") -> float:
    return sum(stage_cost(s, pool) for s in prog) + 1.0


# --------------------------------------------------------------------------
# Constant library learned from raw demos
# --------------------------------------------------------------------------

class ConstPool:
    """Constants observed in raw demonstrations. Nothing is hard-coded:
    quoted strings, target strings, short tokens and small ints are all
    harvested from the data itself.

    `cost_fn` (optional) returns the bits required to code a constant in
    the agent's shared language (the trained compressor). This unifies the
    Loom's currency with the compressor's: rare names cost more than common
    words, so programs that latch onto spurious rare tokens are MDL-heavier
    than semantic ones (THEORY §2.3)."""

    def __init__(self, demos: List[Tuple[str, str]], cost_fn=None):
        self.cost_fn = cost_fn
        toks: Dict[str, int] = {}
        strs: Dict[str, int] = {}
        quoted: Dict[str, int] = {}
        for inp, tgt in demos:
            for t in words_of(inp.lower()) + words_of(tgt.lower()):
                toks[t] = toks.get(t, 0) + 1
            for q in quoted_of(inp):
                quoted[q] = quoted.get(q, 0) + 1
            if len(tgt) < 40:
                strs[tgt] = strs.get(tgt, 0) + 1
        self.tokens = [t for t, c in sorted(toks.items(), key=lambda kv: -kv[1])
                       if len(t) >= 2][:64]
        self.quoted = list(quoted.keys())[:32]
        self.target_strs = sorted(strs.keys())[:16] + ["Yes", "No"]
        self.seps = [" ", "", "\n", ", ", ", ", "-"]
        self.small_ints = [0, 1, 2, 3, 4, 5, 6, 7, -1]
        # output skeletons abstracted from demo targets (I-13)
        self.skeletons: List[Tuple[str, Tuple[str, ...]]] = []
        seen_sk = set()
        for inp, tgt in demos:
            sk, srcs = skeleton_of(tgt, inp)
            if sk not in seen_sk and len(sk) < 320:
                seen_sk.add(sk)
                self.skeletons.append((sk, tuple(srcs)))
        self.skeletons = self.skeletons[:16]
        # single-slot variants for every skeleton (obs-flow included)
        for sk, srcs in list(self.skeletons):
            for alt in ("obs1", "obs2", "obs3", "q1", "n1"):
                if len(srcs) == 1 and alt not in srcs:
                    self.skeletons.append((sk, (alt,)))

    def cost(self, x: str) -> float:
        import math
        n = 16 + len(self.tokens) + len(self.quoted) + len(self.target_strs) + 8
        base = math.log2(max(n, 2))
        if self.cost_fn is not None:
            return min(max(base, float(self.cost_fn(x))), 32.0)
        return base


# --------------------------------------------------------------------------
# Program execution
# --------------------------------------------------------------------------

def run_program(inp: str, prog: Sequence[Stage], const: str = "") -> str:
    st = State(s=inp, const=const)
    last_out = ""
    for op, p in prog:
        OPS[op](st, p)
        if st.out:
            last_out = st.out
    return last_out if last_out else (" ".join(st.units) if st.units else str(st.n))


def signature(prog: Sequence[Stage], demos: List[Tuple[str, str]], const: str) -> Tuple:
    return tuple(run_program(i, prog, const) for i, _ in demos)


# --------------------------------------------------------------------------
# Candidate generation (generic, data-driven parameter pools)
# --------------------------------------------------------------------------

def candidates(pool: ConstPool, st: Optional[State] = None) -> List[Stage]:
    cands: List[Stage] = []
    cands += [("words", ()), ("chars", ()), ("sentences", ()),
              ("numbers", ()), ("lines", ())]
    for t in pool.tokens[:24]:
        cands.append(("after_token", (t,)))
    for q in pool.quoted[:12]:
        if q:
            cands.append(("split_on", (q[0],)))
    cands += [("lower", ()), ("rev", ()), ("strip", ()), ("swapends", ()),
              ("sort", ("lex",)), ("sort", ("ci",)), ("sort", ("len",)),
              ("sort", ("intv",)), ("revlist", ())]
    for k in range(1, 6):
        cands.append(("take", (k,)))
        cands.append(("tail", (k,)))
    for t in pool.tokens[:16]:
        cands.append(("filter", ("has", t)))
        cands.append(("count_filter", ("has", t)))
    cands += [("filter", ("digit", 0)), ("filter", ("alpha", 0)),
              ("count_filter", ("digit", 0)), ("count", ()),
              ("sum_int", ()), ("sum_len", ())]
    for i in [0, 1, 2, -1, -2]:
        cands.append(("parse_at", (i,)))
    for i in [1, 2, 3]:
        for sep in [" ", ""]:
            cands.append(("repjoin", (i, sep)))
    cands += [("mod2", ()), ("addmod2", (1,))]
    for q in pool.quoted[:10]:
        for r in pool.quoted[:4] + [""]:
            if q and q != r:
                cands.append(("replace", (q, r)))
    for sep in [" ", ""]:
        cands.append(("out_join", (sep,)))
    cands.append(("out_int", ()))
    for a in pool.target_strs[:8]:
        for b in pool.target_strs[:8]:
            if a != b:
                cands.append(("out_if", ("odd", 1, a, b)))
                cands.append(("out_if", ("eq", 1, a, b)))
                cands.append(("out_if", ("eq", 0, a, b)))
                cands.append(("out_if", ("even", 1, a, b)))
    for t in pool.tokens[:10]:
        for a in pool.target_strs[:4]:
            for b in pool.target_strs[:4]:
                if a != b:
                    cands.append(("out_const_if_units", (t, a, b)))
    # structured output composition over harvested skeletons (I-13)
    for sk, srcs in pool.skeletons:
        cands.append(("out_slots", (sk,) + srcs))
        if len(srcs) == 1:
            cands.append(("out_slots", (sk, "obs")))
        n_srcs = tuple("n%d" % (i + 1) for i in range(len(srcs)))
        if n_srcs != srcs:
            cands.append(("out_slots", (sk,) + n_srcs))
    return cands


# --------------------------------------------------------------------------
# Search: beam over exact-match coverage with MDL tie-break
# --------------------------------------------------------------------------

@dataclass
class Solution:
    prog: List[Stage]
    coverage: int
    cost: float
    is_decision_list: bool = False
    predicate: Optional[str] = None
    branch: Optional["Solution"] = None
    default: Optional["Solution"] = None
    routes: Optional[List[Tuple[str, "Solution"]]] = None
    _route_specs: Optional[dict] = None
    library: Optional[List[Tuple[Tuple[Tuple[str, float], ...], "Solution"]]] = None


def _final_pair(st: State, last_out: str) -> str:
    if st.out:
        last_out = st.out
    return last_out if last_out else (" ".join(st.units) if st.units else str(st.n))


def _init_pair(inp: str):
    return State(s=inp, const=""), ""


def _step_pair(st: State, last_out: str, cand: Stage):
    st2 = State(s=st.s, units=list(st.units), n=st.n, out=st.out, const=st.const)
    op, p = cand
    OPS[op](st2, p)
    return st2, _final_pair(st2, last_out)


def _beam_search(demos: List[Tuple[str, str]], pool: ConstPool,
                 depth: int = 6, beam: int = 128,
                 max_cands: int = 4000) -> Optional[Solution]:
    import math
    n = len(demos)
    best: Optional[Solution] = None
    cands = candidates(pool)

    # incremental chart: per-demo (state, last_out) flows with each frontier
    # program, so extending a program costs one op per demo, not the full
    # pipeline re-run (this is the beam's dominant cost; see ITERATIONS I-13).
    init_pairs = [_init_pair(i) for i, _ in demos]
    frontier: List[Tuple[float, List[Stage], list]] = [(0.0, [], init_pairs)]

    # adaptive budget: wide for tiny demo sets, tight when each signature
    # evaluation is expensive (many/long demos).
    total_bytes = sum(len(i) + len(t) for i, t in demos)
    if total_bytes > 6000 or n > 10:
        schedule = [280, 200, 120, 80, 64, 32]
    else:
        schedule = [800, 600, 400, 200, 100, 64]

    deadline = getattr(_beam_search, "_deadline", None)
    for d in range(depth):
        if deadline and time.time() > deadline:
            break
        nxt: Dict[Tuple, Tuple[float, List[Stage], int, list]] = {}
        for cost, prog, pairs in frontier:
            for cand in cands[:max_cands]:
                nprog = prog + [cand]
                npairs = [_step_pair(st, lo, cand) for st, lo in pairs]
                sig = tuple(lo for st, lo in npairs)
                hits = sum(1 for k, (_, tgt) in enumerate(demos)
                           if sig[k] == tgt)
                ncost = cost + stage_cost(cand, pool)
                key = (sig, hits)
                prev = nxt.get(key)
                if prev is None or ncost < prev[0]:
                    nxt[key] = (ncost, nprog, hits, npairs)
                if best is None or hits > best.coverage or (
                        hits == best.coverage and ncost < best.cost):
                    best = Solution(prog=nprog, coverage=hits,
                                    cost=ncost + 1.0)
        # NOTE: no early return on full coverage — MDL requires the
        # *cheapest* consistent program, which may be deeper than the
        # first consistent one (see docs/ITERATIONS.md I-8).
        # Dual-quota beam: half ranked by (coverage, cost), half by cost
        # alone so cheap intermediate programs survive to grow deeper.
        ranked = sorted(nxt.values(), key=lambda cv: (-cv[2], cv[0]))
        ranked_cost = sorted(nxt.values(), key=lambda cv: cv[0])
        quota = schedule[min(d, 5)]
        half = max(quota // 2, 8)
        keep = ranked[:half] + ranked_cost[:half]
        seen_keep = set()
        frontier = []
        for c, p, h, pr in keep:
            if id(p) not in seen_keep:
                seen_keep.add(id(p))
                frontier.append((c, p, pr))
        frontier = frontier[:quota]
    return best


def _refine(demos: List[Tuple[str, str]], pool: ConstPool,
            sol: Optional[Solution], rounds: int = 4) -> Optional[Solution]:
    """
    Generic local-search refinement over the MDL objective: try inserting,
    replacing, or deleting single stages; accept improvements in
    (coverage, -cost). Finds programs the beam pruned mid-growth.
    """
    if sol is None:
        return None
    best = sol
    cands = candidates(pool)
    n = len(demos)
    for _ in range(rounds):
        improved = False
        prog = best.prog
        for i in range(len(prog)):
            p2 = prog[:i] + prog[i + 1:]
            hits = sum(1 for inp, tgt in demos if run_program(inp, p2) == tgt)
            cost = prog_cost(p2, pool)
            if (hits, -cost) > (best.coverage, -best.cost):
                best = Solution(prog=p2, coverage=hits, cost=cost)
                improved = True
        for pos in range(len(best.prog) + 1):
            for cand in cands:
                p2 = best.prog[:pos] + [cand] + best.prog[pos:]
                hits = sum(1 for inp, tgt in demos
                           if run_program(inp, p2) == tgt)
                cost = prog_cost(p2, pool)
                if (hits, -cost) > (best.coverage, -best.cost):
                    best = Solution(prog=p2, coverage=hits, cost=cost)
                    improved = True
        if not improved:
            break
    return best


def _enum_phased(demos: List[Tuple[str, str]], pool: ConstPool) -> Optional[Solution]:
    """
    Phase-grammar enumeration of complete programs:
        [segmentation] -> [0..1 processing] -> [accumulator] -> [int-mod] -> [output]
    Enumerating *complete* programs by ISA class (rather than growing
    prefixes) guarantees that multi-stage compositions whose intermediate
    outputs never match targets are still evaluated. Signature dedup keeps
    it tractable. Domain-agnostic: the phases are the machine's own types.
    """
    n = len(demos)
    best: Optional[Solution] = None
    cands = candidates(pool)
    segs = [c for c in cands if c[0] in ("words", "chars", "sentences",
                                          "numbers", "lines", "after_token",
                                          "split_on")]
    procs = [c for c in cands if c[0] in ("lower", "upper", "rev", "strip",
                                           "swapends", "sort", "revlist",
                                           "take", "tail", "filter", "replace")]
    accs = [c for c in cands if c[0] in ("count", "count_filter", "sum_int",
                                          "sum_len", "parse_at")]
    intmods = [("mod2", ()), ("addmod2", (1,))]
    outs = [c for c in cands if c[0] in ("out_if", "out_const_if_units",
                                          "out_join", "out_int", "repjoin",
                                          "out_slots")]
    # keep enumeration tractable: prefer data-derived slot templates (the
    # structured-output class), then classic outs
    outs = ([c for c in outs if c[0] == "out_slots"][:40] +
            [c for c in outs if c[0] != "out_slots"][:24])

    deadline = getattr(_enum_phased, "_deadline", None)

    def evaluate(prog):
        nonlocal best
        if deadline and time.time() > deadline:
            return -1
        sig = signature(prog, demos, "")
        hits = sum(1 for k, (_, tgt) in enumerate(demos) if sig[k] == tgt)
        cost = prog_cost(prog, pool)
        if best is None or (hits, -cost) > (best.coverage, -best.cost):
            best = Solution(prog=list(prog), coverage=hits, cost=cost)
        return hits

    # unit-register signatures after seg -> proc
    unit_states: Dict[Tuple, List[Stage]] = {}
    for s in segs:
        unit_states[signature([s], demos, "")] = [s]
        for p in procs:
            prog = [s, p]
            sig = signature(prog, demos, "")
            cur = unit_states.get(sig)
            cost = prog_cost(prog, pool)
            if cur is None or cost < prog_cost(cur, pool):
                unit_states[sig] = prog
    # constant-output route
    for prog in unit_states.values():
        for o in outs:
            if o[0] in ("out_if", "out_int", "repjoin"):
                continue
            evaluate(prog + [o])
    # int-output route (repjoin consumes the int register as repeat count)
    int_states: Dict[Tuple, List[Stage]] = {}
    for prog in unit_states.values():
        for a in accs:
            p2 = prog + [a]
            sig = signature(p2, demos, "")
            cur = int_states.get(sig)
            cost = prog_cost(p2, pool)
            if cur is None or cost < prog_cost(cur, pool):
                int_states[sig] = p2
    for prog in int_states.values():
        for m in [()] + intmods:
            p2 = prog + [m] if m else prog
            for o in outs:
                if o[0] in ("out_if", "out_int", "repjoin"):
                    evaluate(p2 + [o])
    return best


def _set_deadline(sec):
    dl = time.time() + sec if sec else None
    _beam_search._deadline = dl
    _enum_phased._deadline = dl
    _refine._deadline = dl


def _flat(demos: List[Tuple[str, str]], pool: ConstPool,
          depth: int, beam: int) -> Optional[Solution]:
    sol = _beam_search(demos, pool, depth=depth, beam=beam)
    sol2 = _enum_phased(demos, pool)
    if sol2 is not None and (sol is None or (sol2.coverage, -sol2.cost) >
                             (sol.coverage, -sol.cost)):
        sol = sol2
    return _refine(demos, pool, sol)


def _greedy_route(demos: List[Tuple[str, str]], pool: ConstPool,
                  depth: int, beam: int) -> Optional[Solution]:
    """Greedy multi-branch routing: a general decision list over generic
    contains-token predicates, each branch a flat induced program, plus a
    default. Handles heterogeneous instruction->output mappings (e.g. many
    verb classes) that no single predicate can separate (I-13)."""
    if not demos:
        return None
    # one flat induction per candidate keyword subset (the only costly part)
    branches = []  # (keyword, Solution, subset, purity)
    subset_cache = {}
    for w in _routing_keywords(demos)[:16]:
        sub = [(i, t) for i, t in demos if w in i.lower()]
        if len(sub) < 2:
            continue
        # purity: a routing keyword is good if its subset is target-homogeneous
        sk_counts: Dict[str, int] = {}
        for di, t in sub:
            sk, _sr = skeleton_of(t, di)
            sk_counts[sk] = sk_counts.get(sk, 0) + 1
        purity = max(sk_counts.values()) / len(sub)
        if purity < 0.5:
            continue
        branch_meta = (purity, len(w), w)
        key = frozenset(id(d) for d in sub)
        s = subset_cache.get(key)
        if s is None:
            # subsets: beam+refine only (enum is the slow phase; depth-1
            # slot programs are found by the beam directly)
            s = _beam_search(sub, pool, depth=min(depth, 4), beam=beam)
            s = _refine(sub, pool, s)
            subset_cache[key] = s
        if s is not None and s.coverage > 0:
            branches.append((w, s, sub, (purity, len(w))))
    if not branches:
        return None
    # greedy routing with best-match dispatch: at run time an input goes to
    # the matching branch with highest (purity, keyword length) — specific,
    # clean keywords beat generic ones ("list" beats "the").
    remaining = list(demos)
    routes: List[Tuple[str, Solution]] = []
    total_cov = 0
    used = set()
    while remaining and len(routes) < 10:
        best = None
        for w, s, sub, spec in branches:
            if w in used:
                continue
            routed = [(i, t) for i, t in remaining if w in i.lower()]
            if not routed:
                continue
            hits = sum(1 for i, t in routed if run_solution(s, i) == t)
            score = (spec, hits)   # clean, specific keywords first
            if hits > 0 and (best is None or score > best[0]):
                best = (score, w, s)
        if best is None:
            break
        _, w, s = best
        used.add(w)
        routes.append((w, s))
        # best-match dispatch simulation over remaining
        route_specs = {ww: sp for ww, ss, sub2, sp in branches
                       if ww in {r[0] for r in routes}}
        still = []
        for i, t in remaining:
            cands_w = [ww for ww, _, _, _ in branches
                       if ww in {r[0] for r in routes} and ww in i.lower()]
            if cands_w:
                ww = max(cands_w, key=lambda x: route_specs[x])
                sub_s = dict((b[0], b[1]) for b in branches)[ww]
                if run_solution(sub_s, i) == t:
                    total_cov += 1
                # routed demos leave the residual either way (first/best match)
            else:
                still.append((i, t))
        remaining = still
    default = _flat(remaining, pool, depth=min(depth, 4), beam=beam) \
        if remaining else None
    if default is not None:
        total_cov += default.coverage
    cost = (sum(s.cost for _, s in routes) + 4.0 * len(routes) +
            (default.cost if default else 0))
    return Solution(prog=[], coverage=total_cov, cost=cost,
                    routes=routes,
                    default=default if default is not None else
                    Solution(prog=[], coverage=0, cost=8.0),
                    _route_specs={w: sp for w, s, sub, sp in branches
                                  if w in {r[0] for r in routes}})


def _library(demos: List[Tuple[str, str]], pool: ConstPool,
             depth: int, beam: int) -> Optional[Solution]:
    """Library learning (I-14): group demos by output-skeleton, induce one
    fragment per group (each with the full search budget on a small set),
    and route at run time by idf-weighted discriminative keywords. This is
    wake-sleep reuse of induced fragments at the granularity a flat or
    12-branch search cannot reach."""
    import math
    groups: Dict[str, List[Tuple[str, str]]] = {}
    for i, t in demos:
        sk, _ = skeleton_of(t, i)
        groups.setdefault(sk, []).append((i, t))
    if len(groups) < 2:
        return None
    # document frequency over all demo instructions
    df: Dict[str, int] = {}
    for i, _ in demos:
        for w in set(words_of(i.lower())):
            if len(w) >= 3:
                df[w] = df.get(w, 0) + 1
    n = len(demos)
    entries = []
    for sk, grp in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        s = _flat(grp, pool, depth=min(depth, 4), beam=beam)
        if s is None:
            s = Solution(prog=[], coverage=0, cost=8.0)
        tf: Dict[str, int] = {}
        for i, _ in grp:
            for w in set(words_of(i.lower())):
                if len(w) >= 3:
                    tf[w] = tf.get(w, 0) + 1
        scored = sorted(
            tf.items(),
            key=lambda kv: -(kv[1] * math.log((n + 1) / (df.get(kv[0], 1) + 1))))
        kws = tuple(
            (w, math.log((n + 1) / (df.get(w, 1) + 1)))
            for w, _ in scored[:4] if df.get(w, 1) < n)
        if not kws:
            kws = tuple((w, 0.5) for w, _ in scored[:2])
        entries.append((kws, s))
    # best-match dispatch simulation for coverage
    total_cov = 0
    for i, t in demos:
        low = i.lower()
        best = None
        for kws, s in entries:
            score = sum(w for kw, w in kws if kw in low)
            if best is None or score > best[0]:
                best = (score, s)
        if best is not None and run_solution(best[1], i) == t:
            total_cov += 1
    cost = sum(s.cost for _, s in entries) + 4.0 * len(entries)
    return Solution(prog=[], coverage=total_cov, cost=cost,
                    library=entries,
                    default=entries[0][1] if entries else
                    Solution(prog=[], coverage=0, cost=8.0))


def induce(demos: List[Tuple[str, str]], depth: int = 6,
           beam: int = 128, cost_fn=None,
           budget: float = 240.0) -> Optional[Solution]:
    """
    Induce a (possibly decision-list) program from raw demonstrations.
    Returns a Solution whose `prog` runs on the raw input string.
    """
    pool = ConstPool(demos, cost_fn=cost_fn)
    _set_deadline(budget)  # bounded-rationality search budget (I-13)
    sol = _flat(demos, pool, depth=depth, beam=beam)
    best_dl = sol
    if sol is not None and sol.coverage == len(demos):
        best_dl = sol
    else:
        # depth-1 decision list over generic contains-token predicates:
        for w in pool.tokens[:12]:
            left = [(i, t) for i, t in demos if w in i.lower()]
            right = [(i, t) for i, t in demos if w not in i.lower()]
            if not left or not right:
                continue
            sL = _flat(left, pool, depth=depth, beam=beam)
            sR = _flat(right, pool, depth=depth, beam=beam)
            if sL is None or sR is None:
                continue
            cov = sL.coverage + sR.coverage
            cost = sL.cost + sR.cost + 8.0   # two programs + predicate: real premium
            dl = Solution(prog=[], coverage=cov, cost=cost, is_decision_list=True,
                          predicate=w, branch=sL, default=sR)
            if best_dl is None or (cov, -cost) > (best_dl.coverage, -best_dl.cost):
                best_dl = dl
    # greedy multi-branch routing for heterogeneous mappings
    route_sol = _greedy_route(demos, pool, depth=depth, beam=beam)
    if route_sol is not None and (best_dl is None or
            (route_sol.coverage, -route_sol.cost) >
            (best_dl.coverage, -best_dl.cost)):
        best_dl = route_sol
    # library learning for heterogeneous output shapes (I-14)
    lib_sol = _library(demos, pool, depth=depth, beam=beam)
    if lib_sol is not None and (best_dl is None or
            (lib_sol.coverage, -lib_sol.cost) >
            (best_dl.coverage, -best_dl.cost)):
        best_dl = lib_sol
    return best_dl


def run_solution(sol: Solution, inp: str) -> str:
    if sol is None:
        return ""
    if sol.library:
        low = inp.lower()
        best = None
        for kws, sub in sol.library:
            score = sum(w for kw, w in kws if kw in low)
            if best is None or score > best[0]:
                best = (score, sub)
        if best is not None and best[0] > 0:
            return run_solution(best[1], inp)
        return run_solution(sol.default, inp)
    if sol.routes:
        low = inp.lower()
        specs = getattr(sol, "_route_specs", None) or {}
        cands = [(specs.get(w, (0, 0)), w, sub) for w, sub in sol.routes
                 if w in low]
        if cands:
            _, _, sub = max(cands, key=lambda x: x[0])
            return run_solution(sub, inp)
        return run_solution(sol.default, inp)
    if sol.is_decision_list:
        which = sol.branch if sol.predicate in inp.lower() else sol.default
        return run_solution(which, inp)
    return run_program(inp, sol.prog)


def describe(sol: Solution) -> str:
    if sol is None:
        return "<no program found>"
    if sol.library:
        parts = " | ".join(
            f"[{','.join(k for k, _ in kws)}] -> [{describe(s)}]"
            for kws, s in sol.library)
        return f"LIBRARY: {parts} | else [{describe(sol.default)}]"
    if sol.routes:
        parts = " | ".join(f"if '{w}' -> [{describe(s)}]" for w, s in sol.routes)
        return f"ROUTE: {parts} | else [{describe(sol.default)}]"
    if sol.is_decision_list:
        return (f"IF contains('{sol.predicate}') THEN [{describe(sol.branch)}] "
                f"ELSE [{describe(sol.default)}]")
    return " ; ".join(f"{op}{p}" for op, p in sol.prog)
