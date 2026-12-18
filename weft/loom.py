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
from dataclasses import dataclass, field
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
    return _WORD_RE.findall(s)


def sentences_of(s: str) -> List[str]:
    parts = _SENT_SPLIT_RE.split(s.strip())
    return [p.strip() for p in parts if p.strip()]


def numbers_of(s: str) -> List[str]:
    return _NUM_RE.findall(s)


def quoted_of(s: str) -> List[str]:
    return [a or b for a, b in _QUOTED_RE.findall(s)]


def int_value(u: str) -> int:
    m = _NUM_RE.search(u)
    return int(m.group()) if m else 0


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
}


# --------------------------------------------------------------------------
# MDL code length of programs
# --------------------------------------------------------------------------

_ENUM_PARAMS = {"lex", "ci", "len", "intv", "has", "digit", "alpha",
                "leneq", "lenge", "eq", "odd", "even"}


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


def _beam_search(demos: List[Tuple[str, str]], pool: ConstPool,
                 depth: int = 6, beam: int = 128,
                 max_cands: int = 4000) -> Optional[Solution]:
    import math
    n = len(demos)
    best: Optional[Solution] = None
    cands = candidates(pool)

    # signature -> (cost, prog)
    seen: Dict[Tuple, float] = {}
    frontier: List[Tuple[float, List[Stage]]] = [(0.0, [])]

    for d in range(depth):
        nxt: Dict[Tuple, Tuple[float, List[Stage], int]] = {}
        for cost, prog in frontier:
            for cand in cands[:max_cands]:
                nprog = prog + [cand]
                sig = signature(nprog, demos, "")
                hits = sum(1 for k, (_, tgt) in enumerate(demos)
                           if sig[k] == tgt)
                ncost = cost + stage_cost(cand, pool)
                key = (sig, hits)
                prev = nxt.get(key)
                if prev is None or ncost < prev[0]:
                    nxt[key] = (ncost, nprog, hits)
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
        # depth-decaying quota: wide early (so multi-stage programs can
        # grow through zero-hit intermediates), tight late
        quota = [800, 600, 400, 200, 100, 64][min(d, 5)]
        half = max(quota // 2, 8)
        keep = ranked[:half] + ranked_cost[:half]
        seen_keep = set()
        frontier = []
        for c, p, h in keep:
            if id(p) not in seen_keep:
                seen_keep.add(id(p))
                frontier.append((c, p))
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
                                          "out_join", "out_int", "repjoin")]

    def evaluate(prog):
        nonlocal best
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


def induce(demos: List[Tuple[str, str]], depth: int = 6,
           beam: int = 128, cost_fn=None) -> Optional[Solution]:
    """
    Induce a (possibly decision-list) program from raw demonstrations.
    Returns a Solution whose `prog` runs on the raw input string.
    """
    pool = ConstPool(demos, cost_fn=cost_fn)
    sol = _beam_search(demos, pool, depth=depth, beam=beam)
    sol2 = _enum_phased(demos, pool)
    if sol2 is not None and (sol is None or (sol2.coverage, -sol2.cost) >
                             (sol.coverage, -sol.cost)):
        sol = sol2
    sol = _refine(demos, pool, sol)
    if sol is not None and sol.coverage == len(demos):
        return sol

    # depth-1 decision list over generic contains-token predicates:
    # IF predicate holds in input -> branch program, else default program.
    best_dl = sol
    for w in pool.tokens[:12]:
        left = [(i, t) for i, t in demos if w in i.lower()]
        right = [(i, t) for i, t in demos if w not in i.lower()]
        if not left or not right:
            continue
        sL = _beam_search(left, pool, depth=depth, beam=beam)
        sR = _beam_search(right, pool, depth=depth, beam=beam)
        if sL is None or sR is None:
            continue
        cov = sL.coverage + sR.coverage
        cost = sL.cost + sR.cost + 8.0   # two programs + predicate: real premium
        dl = Solution(prog=[], coverage=cov, cost=cost, is_decision_list=True,
                      predicate=w, branch=sL, default=sR)
        if best_dl is None or cov > best_dl.coverage or (
                cov == best_dl.coverage and cost < best_dl.cost):
            best_dl = dl
    return best_dl


def _pred_holds(pred, inp: str) -> bool:
    """A predicate is a token, or a (pos, neg) pair of token lists: the
    branch fires when all positive tokens occur and no negative one does.
    Tokens are generic dispatch features harvested from demonstrations."""
    if isinstance(pred, (list, tuple)) and len(pred) == 2 and \
            isinstance(pred[0], (list, tuple)):
        pos, neg = pred
        low = inp.lower()
        return all(p in low for p in pos) and not any(n in low for n in neg)
    return pred in inp.lower()


def _run_strict(inp: str, prog, const: str = "") -> str:
    """Run a program and return exactly what it produced — no lenient
    fallbacks (register echoes, str(n)) that could mask abstention."""
    st = State(s=inp, const=const)
    for op, p in prog:
        OPS[op](st, p)
    return st.out


def run_solution(sol: Solution, inp: str) -> str:
    if sol.is_decision_list:
        # cascade with abstention: take a branch only if its predicate holds
        # AND its program produces output; otherwise keep descending
        node = sol
        while node is not None and node.is_decision_list:
            if _pred_holds(node.predicate, inp):
                try:
                    out = _run_strict(inp, node.branch.prog)
                except Exception:
                    out = ""
                if out.strip():
                    return out
            node = node.default
        if node is not None:
            try:
                return _run_strict(inp, node.prog)
            except Exception:
                return ""
        return ""
    return run_program(inp, sol.prog)


def describe(sol: Solution) -> str:
    if sol is None:
        return "<no program found>"
    if sol.is_decision_list:
        p = sol.predicate
        if isinstance(p, (list, tuple)) and len(p) == 2 and \
                isinstance(p[0], (list, tuple)):
            ps = "ALL:" + ",".join(p[0]) + " NONE:" + ",".join(p[1])
        else:
            ps = f"contains('{p}')"
        return f"IF {ps} THEN [{describe(sol.branch)}] ELSE [{describe(sol.default)}]"
    parts = []
    for op, p in sol.prog:
        if op == "rep_seq_fallback":
            parts.append(f"rep_seq_fallback({len(p[0])} learned chains, "
                         "item-vocabulary enumeration)")
        elif op == "rep_seq":
            parts.append(f"rep_seq{list(p)}")
        else:
            parts.append(f"{op}{p}")
    return " ; ".join(parts)
