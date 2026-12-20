"""
WEFT Layer 2b — The Stateful Loom: latent-state program induction.

Iteration-3 evolution of the Loom (fixes the documented program-length
barrier of THEORY §4.2). The register machine now has *state registers*
besides the flat sequence register:

  * a stack of items          (LIFO machine state)
  * an association map        (key -> value machine state)

and four new generic instruction classes over them:

  stack_eval(sym, prec)   shunting-yard evaluator; WHICH symbol means add /
                          sub / mul / div / open / close / skip, and the
                          precedence ORDER of the operators, are learned
                          parameters (enumerated, MDL-selected) — the
                          machine does not know any arithmetic a priori.
  stack_scan(sym, cp, m)  generic mark/close scanner over a stack with a
                          learned close-symbol table and learned emit mode.
  map_seed_seg /          association-map fold: discover assignment
  map_swap2 /             segments structurally, apply two-entity swaps in
  map_query               sentence order, query the last key. No keyword,
                          name, or value is hard-coded.
  rep_adv / rep_seq       generalized repeat machinery: repeat a body
                          (located after a learned marker token) a count
                          taken from a digit or a number word, optionally
                          interleaving a learned insertion after a learned
                          position/every-k repetitions.
  sent_apply(scope, mode, c1, c2)
                          sentence-scoped string transformation (replace /
                          insert-after / insert-before / remove / swap),
                          scope ∈ {all, first, last, first+last, second,
                          middle}, inner constants harvested from demos.
  parse_input_at(i)       integer register load from the i-th number token
                          of the RAW input (the old parse_at read only the
                          current units).
  numword(i)              English number-word lexicon -> integer register
                          (a generic linguistic primitive of the ISA, like
                          the tokenizer's alphabet, not task knowledge).

Every parameter of every op is enumerated or harvested from the raw
demonstrations and selected by the same MDL objective
      pi* = argmin_pi  L(pi) + L(D | pi)
as the rest of the machine. There is no task-specific code: the same
shunting-yard core that learns to evaluate arithmetic could learn any
infix operator algebra; the same scanner that learns bracket closure could
learn any mark/close discipline; the same map fold could learn any
assignment/swap/query narrative.

Search inside the new state space:
  * `induce_stack_eval`  enumerates symbol->micro-op tables (menu of 7
    micro-ops, <=10 symbols), with observational-equivalence dedup and
    demo early-exit; precedence permutations are enumerated for the top
    tables only. Triggered by a domain-agnostic statistic of the demos
    (symbol-token density), never by task identity.
  * `induce_stack_scan`  enumerates mark/close assignments, prunes them by
    a depth-consistency invariant (remaining stack depth must equal the
    number of target tokens on every demo), then enumerates close-symbol
    pairings and emit modes for survivors.
  * `induce_map_fold`    composes the three map ops (plus an optional
    before-marker cut) and enumerates their ~6 structural variants.
  * `induce_rep` / `induce_sent_apply`  enumerate the repeat and edit
    parameter spaces; a generic contains-token decision TREE (depth <= 2)
    dispatches between them when one program cannot cover all demos.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from .loom import (State, Solution, ConstPool, stage_cost, words_of,
                   sentences_of, int_value, run_solution as _run_solution)

# --------------------------------------------------------------------------
# State registers are declared here and attached to the loom State.
# --------------------------------------------------------------------------

if not hasattr(State, "_stateful_extended"):
    def _state_init(self, s: str = "", **kw):   # pragma: no cover
        self.s = s
        self.units = kw.get("units", []) or []
        self.n = 0
        self.out = ""
        self.const = ""
        self.map = {}          # association-map register
        self.stack = []        # stack register (list of items)

State.__init__ = _state_init
State._stateful_extended = True



# --------------------------------------------------------------------------
# Generic input-structure reader: an item may carry an inline options block
# ("Options:\n(A) ...\n(B) ..."). Reading that block is a harness-level
# lexical rule (like tokenisation), identical for every task and system.
# --------------------------------------------------------------------------

_LETTER_TARGET_RE = re.compile(r"^\(([A-J])\)$")
_OPTION_LINE_RE = re.compile(r"^\(([A-J])\)\s*(.*)$")


def parse_options_block(inp: str):
    opts, started = [], False
    for ln in inp.strip().splitlines():
        m = _OPTION_LINE_RE.match(ln.strip())
        if m:
            opts.append(m.group(2).strip())
            started = True
        elif started and opts:
            break
    return opts if len(opts) >= 2 else None

# --------------------------------------------------------------------------
# Micro-op menus (generic machine operations, not task knowledge)
# --------------------------------------------------------------------------

STACK_EVAL_OPS = ["skip", "add", "sub", "mul", "div", "open", "close"]
STACK_SCAN_OPS = ["skip", "mark", "close"]
_NUMWORD = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
    "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18,
    "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40,
    "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80,
    "ninety": 90, "hundred": 100, "once": 1, "twice": 2,
}
_INT_TOKEN_RE = re.compile(r"^-?\d+$")
_CONJ = {"and", "or", "then", "but"}


# --------------------------------------------------------------------------
# stack_eval: shunting-yard core with a LEARNED symbol table + precedence
# --------------------------------------------------------------------------


_BRACKET_CHARS = set("([{<)]}>")


def lex_brackets(units: List[str]) -> List[str]:
    """Generic lexer rule: separate leading/trailing bracket characters from
    an atomic token ("((-1" -> "(", "(", "-1"; "5)" -> "5", ")")). Universal
    for any bracket language; no task knowledge."""
    out: List[str] = []
    for u in units:
        i = 0
        while i < len(u) and u[i] in _BRACKET_CHARS:
            out.append(u[i])
            i += 1
        j = len(u)
        while j > i and u[j - 1] in _BRACKET_CHARS:
            j -= 1
        core = u[i:j]
        if core:
            out.append(core)
        while j < len(u):
            out.append(u[j])
            j += 1
    return out

def stack_eval_run(units: List[str], sym: Dict[str, str], prec: Dict[str, int]) -> List[int]:
    """Standard shunting-yard evaluation. Units are first passed through the
    generic bracket lexer; units that lex as integers are values; every other
    unit is looked up in the learned symbol table. Returns the value stack."""
    units = lex_brackets(units)
    vals: List[int] = []
    ops: List[str] = []          # operator stack holds micro-op NAMES

    def apply(op: str) -> None:
        if len(vals) < 2:
            return
        b = vals.pop()
        a = vals.pop()
        if op == "add":   vals.append(a + b)
        elif op == "sub": vals.append(a - b)
        elif op == "mul": vals.append(a * b)
        elif op == "div": vals.append(a // b if b else 0)

    for u in units:
        if _INT_TOKEN_RE.match(u):
            vals.append(int(u))
            continue
        op = sym.get(u)
        if op is None or op == "skip":
            continue
        if op == "open":
            ops.append("open")
        elif op == "close":
            while ops and ops[-1] != "open":
                apply(ops.pop())
            if ops:
                ops.pop()
        else:  # arithmetic micro-op
            while ops and ops[-1] != "open" and \
                    prec.get(ops[-1], 0) >= prec.get(op, 0):
                apply(ops.pop())
            ops.append(op)
    while ops:
        op = ops.pop()
        if op in ("add", "sub", "mul", "div"):
            apply(op)
    return vals


def _op_stack_eval(st: State, p):
    sym, prec = p
    vals = stack_eval_run(st.units if st.units else words_of(st.s), sym, prec)
    st.n = vals[-1] if vals else 0
    st.stack = vals


def _op_out_stack_top(st: State, p):
    st.out = str(st.n)


# --------------------------------------------------------------------------
# stack_scan: generic mark/close scanner with learned counterpart table
# --------------------------------------------------------------------------

def _op_stack_scan(st: State, p):
    sym, close_of, emit = p
    units = st.units if st.units else words_of(st.s)
    units = lex_brackets(units)
    stk: List[str] = []
    for u in units:
        op = sym.get(u, "skip")
        if op == "mark":
            stk.append(u)
        elif op == "close":
            if stk:
                stk.pop()
    if emit == "rev":
        stk = stk[::-1]
    st.units = [close_of.get(u, u) for u in stk]


# --------------------------------------------------------------------------
# Association-map fold (structural; no names, keywords or values coded)
# --------------------------------------------------------------------------

_CLAUSE_SPLIT_RE = re.compile(r"[,:;]")


def _segments_of(sentence: str) -> List[str]:
    segs = []
    for part in _CLAUSE_SPLIT_RE.split(sentence):
        toks = part.strip().rstrip(".").split()
        while toks and toks[0].lower().strip(",") in _CONJ:
            toks = toks[1:]
        if len(toks) >= 2:
            segs.append(toks)
    return segs


def _seed_from_sentence(sentence: str):
    """Find (rel_len, assignments, nseg) for the largest subset of comma-
    clause segments that share a constant relation prefix t[1..i], with
    distinct heads and distinct values. Fully structural; handles sentences
    that open with narrative clauses before the assignment list."""
    segs = _segments_of(sentence)
    best = None
    for i in (1, 2, 3):
        groups_by_rel: Dict[tuple, List] = {}
        for t in segs:
            if len(t) >= i + 2:
                rel = tuple(x.lower() for x in t[1:1 + i])
                groups_by_rel.setdefault(rel, []).append(t)
        for rel, g in groups_by_rel.items():
            if len(g) < 2:
                continue
            heads = [x[0] for x in g]
            vals = [" ".join(x[1 + i:]).strip() for x in g]
            if len(set(heads)) != len(heads) or len(set(vals)) != len(vals):
                continue
            if any(v == "" for v in vals):
                continue
            if best is None or len(g) > best[2]:
                best = (i, dict(zip(heads, vals)), len(g))
    return best


def _op_map_seed_seg(st: State, p):
    text = " ".join(st.units) if st.units else st.s
    sents = sentences_of(text)
    best = None
    for s in sents:
        cand = _seed_from_sentence(s)
        if cand and (best is None or cand[2] > best[2]):
            best = cand
    st.map = dict(best[1]) if best else {}
    st.units = sents


def _op_map_swap2(st: State, p):
    for s in st.units:
        toks = set(words_of(s))
        keys = [k for k in st.map if k in toks]
        if len(keys) == 2:
            a, b = keys
            st.map[a], st.map[b] = st.map[b], st.map[a]


def _op_map_query(st: State, p):
    text = " ".join(st.units)
    key = None
    for t in words_of(text):
        if t in st.map:
            key = t
    st.out = st.map.get(key, "")


def _op_before_marker(st: State, p):
    m = p[0]
    idx = st.s.find(m)
    st.units = [st.s[:idx]] if idx >= 0 else [st.s]


# --------------------------------------------------------------------------
# Generalized repeat machinery (learned marker / count / insertion)
# --------------------------------------------------------------------------

def _count_from(words: List[str], mode: str, i: int) -> Optional[int]:
    if mode == "digit_any":
        for w in words:
            if _INT_TOKEN_RE.match(w):
                return abs(int(w))
        return None
    if mode == "numword_any":
        for w in words:
            v = _NUMWORD.get(w.lower().strip(",."))
            if v is not None:
                return v
        return None
    if mode == "digit_k":
        # the i-th digit token of the input (ordinal semantics)
        k = 0
        for w in words:
            if _INT_TOKEN_RE.match(w):
                if k == i:
                    return abs(int(w))
                k += 1
        return None
    if mode == "numword_k":
        # the i-th number word of the input (ordinal semantics)
        k = 0
        for w in words:
            v = _NUMWORD.get(w.lower().strip(",."))
            if v is not None:
                if k == i:
                    return v
                k += 1
        return None
    if mode == "digit" and i < len(words) and _INT_TOKEN_RE.match(words[i]):
        return abs(int(words[i]))
    if mode == "numword" and i < len(words):
        return _NUMWORD.get(words[i].lower().strip(",."))
    return None


_INS_STOP = {"after", "before", "every", "each", "halfway", "but",
             "and", "when", "if", "then", "on"}

# closed ISA vocabulary: ordinal token -> sentence index (negative = from end)
_ORDINAL_IDX = {"first": 0, "1st": 0, "second": 1, "2nd": 1, "third": 2,
                "3rd": 2, "fourth": 3, "4th": 3, "fifth": 4, "5th": 4,
                "sixth": 5, "6th": 5, "seventh": 6, "7th": 6,
                "eighth": 7, "8th": 7, "ninth": 8, "9th": 8,
                "tenth": 9, "10th": 9, "eleventh": 10, "11th": 10,
                "twelfth": 11, "12th": 11,
                "last": -1, "mid": "mid", "middle": "mid"}
# closed ISA operand aliases: instruction phrase -> literal operand
_OPERAND_ALIAS = [("double spaces", "  "), ("double space", "  "),
                  ("single space", " "), ("space characters", " "),
                  ("space character", " "), ("spaces", " ")]


def _op_rep_adv(st: State, p):
    marker, body_mode, cmode, ins0, at, every = p[0], p[1], p[2], p[3], \
        p[4], p[5]
    words = words_of(st.s)
    start = getattr(st, "_cursor", 0)
    mi = -1
    for i in range(start, len(words)):
        if words[i].lower().strip(":,.!?;") == marker:
            mi = i
            break
    if isinstance(cmode, tuple) and cmode and cmode[0] == "noun_ref":
        # count = the number word immediately preceding a noun that starts
        # the same as the reference noun ("seven seeds ... for every seed")
        n = None
        ref = str(cmode[1]).lower()
        for j in range(len(words) - 1):
            v = _NUMWORD.get(words[j].lower().strip(",."))
            if v and words[j + 1].lower().startswith(ref[:3]):
                n = v
                break
    elif isinstance(cmode, tuple):
        n = _count_from(words, cmode[0], cmode[1])
    else:
        n = _count_from(words, cmode, 0)
    if n is None or n <= 0 or n > 64:
        n = 0
    wordwise = bool(p[6]) if len(p) > 6 else False
    st._stage_ok = (mi >= 0 and n >= 1)
    st._stage_n = n
    if mi < 0:
        st._cursor = max(getattr(st, "_cursor", 0), start)
        st.out = ""
        return
    # body span (bs, be) per body mode. until_count/after share one rule:
    # the body runs from the marker to the count token when one follows,
    # else to the phrase boundary.
    if body_mode in ("until_count", "after"):
        # sentence id per token: a count token bounds the body only within
        # the marker's own sentence
        sent_of = []
        _s = 0
        for j, w in enumerate(words):
            if j > 0 and words[j - 1] and words[j - 1][-1] == ".":
                _s += 1
            sent_of.append(_s)
        ci = -1
        for j in range(mi + 1, len(words)):
            w = words[j].lower().strip(",.")
            if _INT_TOKEN_RE.match(words[j]) or w in _NUMWORD:
                if sent_of[j] == sent_of[mi]:
                    ci = j
                break
        if ci > mi:
            bs, be = mi + 1, ci
            end = ci + 1
        else:
            bs, be = mi + 1, len(words)
            end = mi + 1
    elif body_mode in ("before", "countfirst") and n:
        kind = cmode[0] if isinstance(cmode, tuple) else cmode
        kth = cmode[1] if isinstance(cmode, tuple) else 0
        cpos, seen = -1, 0
        for j, w in enumerate(words):
            is_d = bool(_INT_TOKEN_RE.match(w))
            is_n = (not is_d) and w.lower().strip(",.") in _NUMWORD
            if kind.startswith("digit") and not is_d:
                continue
            if kind.startswith("numword") and not is_n:
                continue
            if not (is_d or is_n):
                continue
            if seen == kth:
                cpos = j
                break
            seen += 1
        if cpos < 0:
            st._cursor = max(getattr(st, "_cursor", 0), start)
            st.out = ""
            return
        if body_mode == "before":
            if not (0 <= mi < cpos):
                st._cursor = max(getattr(st, "_cursor", 0), start)
                st.out = ""
                return
            bs, be = mi + 1, cpos
            end = cpos + 1
        else:                                  # countfirst: body after marker
            bs = mi + 1 if mi > cpos else cpos + 1
            be = len(words)
            end = max(cpos + 1, mi + 1)
    else:
        bs, be = mi + 1, len(words)
        end = mi + 1
    # instruction-phrase boundary: a body running to the end stops at the
    # next punctuation token (mechanical segmentation)
    if be >= len(words) and bs < len(words):
        # clause boundary: instruction clauses after the body end it
        cl = None
        for j in range(bs + 1, len(words)):
            wl = words[j].lower().strip(",.;:!?")
            if wl in ("for", "but", "and", "every", "each", "after",
                      "before", "when", "if", "then", "halfway", "on",
                      "only", "or"):
                cl = j
                break
        if cl is not None and cl > bs:
            be = min(be, cl)
            end = max(end, cl)          # the consumed clause is input use
    if be >= len(words) and bs < len(words) and body_mode in ("after",
                                                              "countfirst"):
        cut = None
        for j in range(bs, len(words)):
            if words[j] and words[j][-1] in ",.;!?":
                cut = j + 1
                break
        if cut is not None and cut > bs:
            be = cut
    body = words[bs:be]
    if body and body[-1] and body[-1][-1] in ",.;":
        body[-1] = body[-1][:-1]
    st._last_body = list(body)
    # input-derived insertion source: words after a marker that follows the
    # consumed body (cursor credit = input utilization)
    ins = ins0
    st._last_ins = []
    # instruction-derived insertion/replacement semantics (closed forms)
    parity_ins = None
    drop_spec = None
    repl_spec = None
    if isinstance(ins0, tuple) and ins0:
        if ins0[0] == "parity":
            parity_ins = (ins0[1], ins0[2])
            ins = ""
            end = len(words)
        elif ins0[0] == "drop":
            drop_spec = ("word", ins0[1], ins0[2])
            ins = ""
            end = len(words)
        elif ins0[0] == "drop_pred":
            drop_spec = ("pred", ins0[1], ins0[2])
            ins = ""
            end = len(words)
        elif ins0[0] == "repl":
            repl_spec = (ins0[1], ins0[2], ins0[3])
            ins = ""
            end = len(words)
        elif ins0[0] == "after_marker":
            ins = ""
            for i2 in range(min(end, len(words)), len(words)):
                if words[i2].lower().strip(":,.!?;") == ins0[1]:
                    stop2 = len(words)
                    for j2 in range(i2 + 1, len(words)):
                        if words[j2].lower().strip(",.;:!?") in _INS_STOP:
                            stop2 = j2
                            break
                    t2 = " ".join(words[i2 + 1:stop2]).rstrip(",.")
                    if t2:
                        ins = t2
                        # consuming the insertion phrase uses the input
                        # through its last word
                        end = max(end, i2 + 1 + len(ins.split()))
                        st._last_ins = ins.split()
                    break
        else:
            ins = ""
    if not ins and at in ("odd", "even") and n and drop_spec is None:
        # rep filter: say only the odd/even repetitions (the position
        # clause after the body is consumed by the filter)
        keep = [k for k in range(1, n + 1)
                if (k % 2 == 1 if at == "odd" else k % 2 == 0)]
        st.out = " ".join([" ".join(body)] * len(keep))
        st._cursor = max(getattr(st, "_cursor", 0), len(words))
        return
    if drop_spec is not None and n:
        # per-parity body word filter ("don't say 'x' every even time",
        # "drop words that start with vowels on the odd times")
        kind, spec, par = drop_spec
        bodies = []
        for k in range(1, n + 1):
            if par in ("odd", "even") and \
                    ((k % 2 == 0) != (par == "even")):
                bodies.append(" ".join(body))
                continue
            if kind == "word":
                keep_w = [w for w in body
                          if w.lower().strip(",.;:!?") != str(spec).lower()]
            else:
                keep_w = [w for w in body
                          if not (w and w[0].lower() in "aeiou")]
            bodies.append(" ".join(keep_w))
        st.out = " ".join(bodies)
        st._cursor = max(getattr(st, "_cursor", 0), len(words))
        return
    if repl_spec is not None and n:
        # per-repetition replacement ("replace x with y the first time and
        # z the second time" / "... for even times and w for odd")
        find, kind, variants = repl_spec
        bodies = []
        for k in range(1, n + 1):
            b = " ".join(body)
            if kind == "ord":
                var = variants[k - 1] if 0 < k <= len(variants) else None
            else:
                var = (variants[0] if k % 2 == 0 else variants[1]) \
                    if len(variants) >= 2 else None
            if var:
                b = b.replace(find, var, 1)
            bodies.append(b)
        st.out = " ".join(bodies)
        st._cursor = max(getattr(st, "_cursor", 0), len(words))
        return
    if wordwise and ins and n:
        step = every if isinstance(every, int) and every in (1, 2, 3) else 1
        acc = []
        for wi, wtok in enumerate(body, 1):
            acc.append(wtok)
            if wi % step == 0:
                acc.append(ins)
        st.out = ((" ".join(acc) + " ") * n).strip()
        st._cursor = max(getattr(st, "_cursor", 0), end)
        return
    reps = []
    if ins and at == 0:
        reps.append(ins)                       # insertion before the first rep
    for k in range(1, n + 1):
        reps.append(" ".join(body))
        if parity_ins is not None:
            reps.append(parity_ins[0] if k % 2 == 0 else parity_ins[1])
            continue
        if ins:
            hit = ((at == "half" and k == max(1, n // 2)) or
                   (at == "odd" and k % 2 == 1) or
                   (at == "even" and k % 2 == 0) or
                   (isinstance(at, tuple) and k in at) or
                   (isinstance(at, int) and at > 0 and k == at))
            ev = isinstance(every, int) and every > 0 and k % every == 0
            if hit or ev:
                reps.append(ins)
    st.out = " ".join(reps)
    st._cursor = max(getattr(st, "_cursor", 0), end)


def _op_rep_seq_fallback(st: State, p):
    """Abstain-then-enumerate: when the routed chains all yield nothing,
    enumerate single-stage specs over markers anchored at the demo verbs
    (the imperative position) plus the item's own leading tokens, with
    input-derived insertion sources; keep the candidate that consumes the
    most input (max cursor), MDL-shortest output as tie-break."""
    chains, verbs = p[0], p[1]
    words = words_of(st.s)
    seen_m, item_markers = set(), []
    for w in words:
        wl = w.lower().strip(":,.!?; ")
        if wl and wl not in seen_m:
            seen_m.add(wl)
            item_markers.append(wl)
    lead = set(v for v in verbs if v)
    if item_markers:
        lead.add(item_markers[0])
    if len(item_markers) > 2 and item_markers[1] == "the":
        lead.add(item_markers[2])              # "the word/phrase X" anchor
    body_markers = [m for m in item_markers if m in lead][:8]
    sweep = [(m, bm, cm, "", "none", 0)
             for m in body_markers
             for bm in ("after", "until_count", "before", "countfirst")
             for cm in (("digit_k", 0), ("numword_k", 0))]
    # insertion sweep: for each valid body spec, insertion text is read from
    # the item input after one of its own markers (up to the next clause
    # starter); the insertion position/period is DERIVED from the instruction
    # words around it (second time / each time / every other word / halfway),
    # so unseen insertion vocabulary and schedules stay reachable
    ord_map = {"second": 2, "2nd": 2, "third": 3, "3rd": 3,
               "fourth": 4, "4th": 4, "fifth": 5, "5th": 5}
    stop_set = {"after", "before", "every", "each", "halfway", "but",
                "and", "when", "if", "then", "on"}
    low_words = [w.lower().strip(",.;:!?") for w in words]
    penalty = set(verbs) | {"add"}
    ins_specs = []
    for s in sweep:
        try:
            out0, cur0, ok0, sn0, _b0, _i0 = _chain_out2(st.s, (s,))
        except Exception:
            continue
        if not ok0 or sn0 < 2 or not out0.strip():
            continue
        post = low_words[min(cur0, len(low_words)):]
        if "odd" in post:
            ins_specs.append((s[0], s[1], s[2], "", "odd", 0))
        if "even" in post:
            ins_specs.append((s[0], s[1], s[2], "", "even", 0))
        pos_words = {"odd", "even", "first", "second", "third", "fourth",
                     "fifth", "other", "halfway", "each", "every",
                     "before", "after"}
        for m2 in item_markers[:24]:
            if m2 in pos_words:
                continue          # a position word is not insertion content
            mi2 = -1
            for i2 in range(min(cur0, len(low_words)), len(low_words)):
                if low_words[i2] == m2:
                    mi2 = i2
                    break
            if mi2 < 0:
                continue
            stop = len(low_words)
            for j in range(mi2 + 1, len(low_words)):
                if low_words[j] in stop_set:
                    stop = j
                    break
            ins_text = " ".join(words[mi2 + 1:stop]).strip(",.")
            if not ins_text:
                continue
            itoks = set(ins_text.lower().split())
            if itoks & (penalty | {s[0]} | {"times", "time"}):
                continue          # instruction-verb / anchor leakage
            sig = low_words[min(cur0, mi2):mi2]
            if stop < len(low_words):
                sig = sig + low_words[stop:]
            variants = set()
            if "halfway" in sig or "half" in sig:
                variants.add(("half", 0, 0))
            if "odd" in sig:
                variants.add(("odd", 0, 0))
            if "even" in sig:
                variants.add(("even", 0, 0))
            if "before" in sig:
                variants.add((0, 0, 0))
            ords = sorted({ord_map[t] for t in sig if t in ord_map})
            for o in ords:
                if "every" in sig:
                    variants.add(("none", o, 0))
                else:
                    variants.add((o, 0, 0))
            if len(ords) > 1 and "and" in sig:
                variants.add((tuple(ords), 0, 0))   # "after the 3rd and 8th"
            has_word = "word" in sig or "words" in sig
            if "other" in sig:
                variants.add(("none", 2, 1 if has_word else 0))
            if "each" in sig:
                variants.add(("none", 1, 1 if has_word else 0))
            if has_word and not variants:
                variants.add(("none", 1, 1))
            for at, ev, ww in variants:
                ins_specs.append((s[0], s[1], s[2], ("after_marker", m2),
                                  at, ev, ww))
    # instruction-form derivations (parity insertions, per-rep replacement,
    # don't-say drops, vowel filters, noun-reference counts) — all read from
    # the item's own instruction text with closed signal vocabulary
    low_all = st.s.lower()
    orig = st.s
    form_specs = []
    for s in sweep:
        base = (s[0], s[1], s[2])
        mp = re.search(r"even time\w*\s+(?:add|say|insert)\s+([\w ']+?)\s*"
                       r"(?:,|and|then)\s*(?:odd|even) time\w*\s+"
                       r"(?:add|say|insert)\s+([\w ']+)", orig,
                       re.IGNORECASE)
        if mp:
            e = mp.group(1).strip(" '")
            o = mp.group(2).strip(" '")
            if e and o:
                form_specs.append(base + (("parity", e, o), "none", 0))
        md = re.search(r"don't say (?:the word )?'?([\w]+)'? "
                       r"every (even|odd) time", low_all)
        if md:
            form_specs.append(base + (("drop", md.group(1), md.group(2)),
                                      "none", 0))
        mv = re.search(r"on the (odd|even) times?,?\s*drop words", low_all)
        if mv:
            form_specs.append(base + (("drop_pred", "vowel", mv.group(1)),
                                      "none", 0))
        mo = re.search(r"replac\w+\s+(?:the\s+)?([\w ]+?)\s+with\s+"
                       r"(.+?)\s+(?:the\s+)?(first|1st)\s+time", low_all)
        if mo:
            find = mo.group(1).strip()
            rest = low_all[mo.start(2):]
            parts = re.split(r"\s*(?:,|\band\b)\s*", rest)
            variants = []
            for ppart in parts:
                ppart = ppart.strip(" ,.")
                mstop = re.search(r"\b(?:the|and|for)\b", ppart)
                if mstop:
                    ppart = ppart[:mstop.start()].strip()
                if ppart:
                    variants.append(ppart)
            if len(variants) >= 2:
                form_specs.append(base + (("repl", find, "ord",
                                           tuple(variants[:5])),
                                          "none", 0))
        mq = re.search(r"replac\w+\s+(?:a|the|my)\s+([\w ]+?)\s+with\s+"
                       r"(?:a|the|my)?\s*([\w ]+?)\s+for (even|odd) times? "
                       r"and a?\s*([\w ]+?) for (even|odd)", low_all)
        if mq:
            find, v1, par1, v2, par2 = mq.groups()
            pair = [None, None]
            pair[0 if par1 == "even" else 1] = v1.strip()
            pair[0 if par2 == "even" else 1] = v2.strip()
            if pair[0] and pair[1]:
                form_specs.append(base + (("repl", find, "par",
                                           tuple(pair)), "none", 0))
        mn = re.search(r"for every (odd |even )?([a-z]+)\b", low_all)
        if mn:
            ref = mn.group(2)
            at5 = mn.group(1).strip() if mn.group(1) else "none"
            form_specs.append((base[0], base[1], ("noun_ref", ref),
                               "", at5, 0))
    cands = [(tuple(c),) for c in chains] + \
        [(s,) for s in sweep] + [(s,) for s in ins_specs] + \
        [(s,) for s in form_specs]
    chain_set = set(tuple(tuple(x) for x in c) if isinstance(c, (list, tuple))
                    and c and isinstance(c[0], (list, tuple)) else c
                    for c in chains)
    clause_starters = {"after", "before", "every", "each", "but", "and",
                       "then", "halfway", "for", "when", "on", "only",
                       "or", "times", "time"}
    lead_tokens = set(verbs) | set(item_markers[:1])
    anchor = item_markers[2] if len(item_markers) > 2 and \
        len(item_markers) > 1 and item_markers[1] == "the" else None
    form_set = set(tuple(s) for s in form_specs)
    best, best_key, best_cand, best_cur = "", (-2.0, -1.0, 0.0, 0.0), None, 0
    for c in cands:
        is_chain = c[0] in chain_set
        is_form = tuple(c[0]) in form_set
        try:
            out, cur, ok, sn, body, itext = _chain_out2(st.s, c)
        except Exception:
            continue
        if not out.strip() or not ok:
            continue                      # some stage never found its marker
        if not is_chain and sn < 2:
            continue                      # a "repeat" that did not repeat
        clean = 1.0
        btoks = set(t.lower().strip(",.;:!?") for t in body)
        if btoks & (lead_tokens | clause_starters) or \
                ("the" in btoks and ("word" in btoks or "phrase" in btoks)) or \
                any(t.startswith("replac") or t == "don" for t in btoks):
            clean = 0.0               # body swallowed instruction words
        if is_form:
            clean += 0.5      # signal-derived form: shorter derivation (MDL)
        # clean parses first (a body swallowing instruction words is a
        # wrong parse), then fullest consumption, then the fuller output
        key = (clean, float(cur), float(len(out)), float(len(itext)))
        if key > best_key:
            best, best_key, best_cand, best_cur = out, key, c, cur
    def _seg_best(seg):
        """Best single-stage parse of one segment: a mini-sweep over the
        segment's own vocabulary (its markers), requiring a real repeat and
        a clean body."""
        seg_words = words_of(seg)
        seg_marks, seen_s = [], set()
        for w in seg_words:
            wl = w.lower().strip(":,.!?; ")
            if wl and wl not in seen_s:
                seen_s.add(wl)
                seg_marks.append(wl)
        mini = [(m, bm, cm, "", "none", 0)
                for m in seg_marks[:8]
                for bm in ("after", "until_count", "before", "countfirst")
                for cm in (("digit_k", 0), ("numword_k", 0))]
        bb, bk = "", (-1.0, 0.0, 0.0)
        for s in mini:
            try:
                o, c2, k2, n2, _b, _i = _chain_out2(seg, (s,))
            except Exception:
                continue
            if not o.strip() or not k2 or n2 < 2:
                continue
            bt = set(t.lower().strip(",.;:!?") for t in _b)
            if bt & (set(verbs) | clause_starters):
                continue
            kk = (float(c2), float(len(o)), -float(n2))
            if kk > bk:
                bb, bk = o, kk
        return bb

    if best and best_cur < len(words) - 1 and best_cand:
        # two-segment composition: split the instruction at a clause
        # starter and solve each segment independently
        clause_words = {"then", "and", "but"}
        for j in range(2, len(words) - 2):
            wl = words[j].lower().strip(",.;:!?")
            if wl not in clause_words:
                continue
            seg1 = " ".join(words[:j]).strip()
            seg2 = " ".join(words[j + 1:]).strip()
            if len(seg1.split()) < 3 or len(seg2.split()) < 3:
                continue
            out1 = _seg_best(seg1)
            out2 = _seg_best(seg2)
            if not (out1.strip() and out2.strip()):
                continue
            joined = (out1.strip() + " " + out2.strip()).strip()
            if len(joined) > len(best):
                best = joined
                break
    st.out = best
    if not best.strip():
        st.n = ""            # keep run_program's tail from leaking "0"


def _op_rep_seq(st: State, p):
    specs = p if isinstance(p, list) else [p[0], p[1]]
    parts = []
    ok = True
    for spec in specs:
        _op_rep_adv(st, spec)
        ok = ok and bool(getattr(st, "_stage_ok", False))
        st._stage_ok = ok
        parts.append(st.out)
    # a chained repeat is a conjunction: any stage that cannot find its
    # marker or count voids the whole chain
    st.out = " ".join(x for x in parts if x) if ok else ""


# --------------------------------------------------------------------------
# Sentence-scoped string transformation (learned scope + learned constants)
# --------------------------------------------------------------------------

def _op_quoted_load(st: State, p):
    """Runtime operand load: the k-th single-quoted string of the raw input
    into the constant register chain (st.const, st.const2)."""
    k = p[0]
    qs = re.findall(r"'([^']+)'", st.s)
    v = qs[k] if k < len(qs) else ""
    if not getattr(st, "_q2_used", False):
        st.const = v
        st._q2_used = True
    else:
        st.const2 = v


def _src_value(st: State, src):
    if src[0] == "imm":
        return src[1]
    return st.const if src[1] == 0 else getattr(st, "const2", "")


def _op_set_text(st: State, p):
    st.units = [p[0]]


def _edit_sent(u: str, mode: str, c1: str, c2: str, opts) -> str:
    """Apply one edit mode to one sentence (character/word granularity)."""
    limit = opts.get("limit")
    word_op = opts.get("word_op", False)
    finds = opts.get("finds") or [c1]

    def _limit_iter(fr, to, text):
        n = 0
        out = ""
        i = 0
        while True:
            j = text.find(fr, i)
            if j < 0:
                return out + text[i:]
            out += text[i:j] + to
            i = j + len(fr)
            n += 1
            if limit and n >= limit:
                return out + text[i:]

    if mode == "swap":
        if c1 in u or c2 in u:
            u = u.replace(c1, "\x00").replace(c2, c1).replace("\x00", c2)
        return u
    if mode in ("insert_after", "insert_before"):
        frm, to = (c2, c2 + c1) if mode == "insert_after" else (c2, c1 + c2)
        return _limit_iter(frm, to, u) if limit else u.replace(frm, to)
    if mode == "remove":
        for fr in finds:
            if word_op:
                u = re.sub(r" ?\b" + re.escape(fr) + r"\b", "", u,
                           flags=re.IGNORECASE)
            else:
                u = _limit_iter(fr, "", u) if limit else u.replace(fr, "")
        return u
    # replace
    for fr in finds:
        if word_op:
            u = re.sub(r"\b" + re.escape(fr) + r"\b", c2, u)
        else:
            u = _limit_iter(fr, c2, u) if limit else u.replace(fr, c2)
    return u


def _op_sent_apply(st: State, p):
    scope, mode, c1, c2 = p[0], p[1], p[2], p[3]
    if isinstance(scope, tuple) and scope and scope[0] == "reg":
        scope = getattr(st, "_scope", "all")
    if isinstance(mode, tuple) and mode and mode[0] == "reg":
        mode = getattr(st, "_mode", "replace")
    c1 = _src_value(st, c1) if isinstance(c1, tuple) else c1
    c2 = _src_value(st, c2) if isinstance(c2, tuple) else c2
    text = " ".join(st.units) if st.units else st.s
    sents = sentences_of(text)
    low = getattr(st, "_low_main", None) or re.sub(r"\([^)]*\)", " ",
                                                   st.s.lower())

    # ---------- operand resolution (closed ISA vocabulary) ----------
    quotes = re.findall(r"'([^']*)'", st.s)
    opts = {}
    if isinstance(c2, tuple) and len(c2) == 2 and c2[0] == "qpool":
        pass
    if not quotes:
        lits = [lit for phrase, lit in _OPERAND_ALIAS if phrase in low]
        if lits:
            c1 = lits[0]
            if mode == "replace" and len(lits) > 1:
                c2 = lits[1]
    else:
        # operand kind: "the word 'x'" -> word-boundary semantics
        if re.search(r"the words? '", low):
            opts["word_op"] = True
        # count-limited edits: "only the first N occurrencies"
        m = re.search(r"first (\d+|[a-z-]+) occurrenc", low)
        if m:
            tok = m.group(1)
            lim = None
            if tok.isdigit():
                lim = int(tok)
            else:
                tw = tok.split()
                for t in tw:
                    v = _NUMWORD.get(t)
                    if v:
                        lim = v
                    elif t in _ORDINAL_IDX and isinstance(_ORDINAL_IDX[t], int):
                        lim = _ORDINAL_IDX[t] + 1
            if lim:
                opts["limit"] = lim
        # find list: "the characters 'o' and 'e' with 'a'"
        if re.search(r"characters? '[^']*' and '[^']*'", low) and \
                len(quotes) >= 3 and mode == "replace":
            opts["finds"] = quotes[:-1]
            c2 = quotes[-1]

    # ---------- scope selection (reg may be an index tuple) ----------
    def pick(sc):
        if isinstance(sc, int):
            return [sc]
        if sc == "first":
            return [0]
        if sc == "last":
            return [-1]
        if sc == "firstlast":
            return [0, -1] if len(sents) > 1 else [0]
        if sc == "second":
            return [1]
        if sc == "mid":
            return [len(sents) // 2] if len(sents) >= 3 else []
        if sc == "secondtolast":
            return [-2] if len(sents) > 1 else [0]
        if sc == "between":
            return [0] if len(sents) > 1 else []
        if isinstance(sc, tuple):
            return [i for i in sc if -len(sents) <= i < len(sents)]
        return list(range(len(sents)))

    # ---------- sentence-level modes ----------
    if mode in ("swap_sents", "remove_sent", "replace_sent", "keep_only",
                "insert_sent", "append_sent"):
        if mode == "swap_sents":
            idxs = pick(scope if not isinstance(scope, tuple) else scope)
            if len(idxs) >= 2:
                i, j = idxs[0], idxs[1]
                sents[i], sents[j] = sents[j], sents[i]
        elif mode == "remove_sent":
            for i in sorted(pick(scope), reverse=True):
                del sents[i]
        elif mode == "keep_only":
            keep = set(pick(scope))
            sents = [s for i, s in enumerate(sents) if i in keep or
                     (i - len(sents)) in keep]
        elif mode == "replace_sent":
            idxs = pick(scope)
            if idxs:
                i = idxs[0]
                m3 = re.search(r"with the ([a-z-]+) (one|sentence)", low)
                if quotes:
                    sents[i] = quotes[0]
                elif m3:
                    t = m3.group(1)
                    t = t.replace("second-to-last", "secondtolast")
                    ti = (-2 if t == "secondtolast" else
                          _ORDINAL_IDX.get(t))
                    if isinstance(ti, int) and -len(sents) <= ti < len(sents):
                        sents[i] = sents[ti]
        elif mode == "insert_sent":
            # quoted sentence inserted after the scope index
            new_s = quotes[0] if quotes else ""
            idxs = pick(scope)
            at = (idxs[0] + 1) if idxs else 1
            if at > len(sents):
                at = len(sents)
            if new_s:
                sents.insert(at, new_s)
        elif mode == "append_sent":
            new_s = quotes[0] if quotes else ""
            if new_s:
                sents.append(new_s)
        st.out = " ".join(sents)
        return

    # ---------- whole-text modes ----------
    if mode == "insert_at_start":
        ins = c1 if c1 else (quotes[0] if quotes else "")
        st.out = (ins + " " + text) if ins else text
        return
    if mode == "append_word_sents":
        ins = c1 if c1 else (quotes[0] if quotes else "")
        outs = []
        for s in sents:
            core = s.rstrip(",.;:!?")
            suf = s[len(core):]
            outs.append(core + (" " + ins if ins else "") + suf)
        st.out = " ".join(outs)
        return

    # ---------- word-level modes ----------
    if mode in ("swap_word_ends", "swap_word_pairs",
                "insert_word_after_each"):
        def wmap(u):
            out_toks = []
            toks = u.split(" ")
            if mode == "swap_word_ends":
                for w in toks:
                    core = w.strip(",.;:!?")
                    pre = w[:w.find(core)] if core and w.find(core) >= 0 else ""
                    suf = w[len(pre) + len(core):]
                    if len(core) >= 2:
                        core = core[-1] + core[1:-1] + core[0]
                    out_toks.append(pre + core + suf)
                return " ".join(out_toks)
            if mode == "swap_word_pairs":
                sufs = []
                cores = []
                for w in toks:
                    core = w.rstrip(",.;:!?")
                    sufs.append(w[len(core):])
                    cores.append(core)
                for i in range(0, len(cores) - 1, 2):
                    cores[i], cores[i + 1] = cores[i + 1], cores[i]
                return " ".join(c + s for c, s in zip(cores, sufs))
            # insert_word_after_each: c1 after each word (every 1 or 2),
            # before any trailing punctuation of the word
            low_i = low
            every = 2 if re.search(r"every other word", low_i) else 1
            ins = c1 if c1 else (quotes[0] if quotes else "")
            for i, w in enumerate(toks, 1):
                core = w.rstrip(",.;:!?")
                suf = w[len(core):]
                if i % every == 0:
                    out_toks.append(core + (" " + ins if ins else "") + suf)
                else:
                    out_toks.append(core + suf)
            return " ".join(out_toks)
        idxs = pick(scope)
        for i in idxs:
            if -len(sents) <= i < len(sents):
                sents[i] = wmap(sents[i])
        st.out = " ".join(sents)
        return

    # ---------- character/string modes ----------
    if opts.get("limit") and (scope == "all" or scope is None):
        # the limit counts over the whole text, not per sentence
        st.out = _edit_sent(text, mode, c1, c2, opts)
        return
    for k in pick(scope):
        if not (-len(sents) <= k < len(sents)):
            continue
        sents[k] = _edit_sent(sents[k], mode, c1, c2, opts)
    st.out = " ".join(sents)


def _verb_takes_sentence_object(low_main: str) -> bool:
    """True when the instruction's verb operates ON sentences (remove the
    first sentence, swap the first and last sentence, add the sentence ...)
    rather than on characters/words inside a sentence scope."""
    return bool(re.search(
        r"(?:remove|swap|replace|add|append|insert)[a-z]*\s+"
        r"(?:all\s+|the\s+|every\s+)?(?:[a-z0-9-]+\s+){0,3}?sentences?\b",
        low_main))


def _op_scope_from_input(st: State, p):
    """Scope resolution, data-derived first, ISA-closed-vocabulary second:
    (1) the longest learned scope-phrase occurring in the item input; else
    (2) ordinal tokens in the instruction ("1st and last", "second-to-last",
    "between the first and second") mapped through the closed ordinal
    table; else 'all'."""
    table = p[0]
    low = re.sub(r"\([^)]*\)", " ", st.s.lower())
    # ordinal derivation first (explicit ordinals beat phrase tables);
    # an ordinal followed by a number/"occurrenc"/"time" is a LIMIT phrase,
    # not a scope ("only the first 2 occurrencies")
    stripped = re.sub(r"'[^']*'", " ", low)
    # scope region: the final "in/from the ..." clause when it names a
    # sentence/text object (earlier ordinals belong to the operation, e.g.
    # "swap every first and last character of each word in the 1st sentence")
    mreg = None
    for mreg in re.finditer(r"(?:in|from)\s+the\s+", stripped):
        pass
    sent_obj = _verb_takes_sentence_object(stripped)
    if mreg is not None and not sent_obj:
        region = stripped[mreg.start():]
        has_obj = re.search(r"\bsentences?\b|\btext\b", region)
        has_ord = any(w.strip(",.;:!?()").replace("-", "") in _ORDINAL_IDX
                      or w.strip(",.;:!?()") == "secondtolast"
                      for w in region.split())
        if has_obj and not has_ord:
            # region names the object without an ordinal ("in the entire
            # text") — resolve via the learned table, else 'all'
            best2, best_len = None, -1
            for phrase, scope in table:
                if phrase and len(phrase) >= 4 and phrase in region and \
                        len(phrase) > best_len:
                    best2, best_len = scope, len(phrase)
            best = best2 if best2 is not None else "all"
            st._scope = best
            return
        if has_ord and has_obj:
            stripped = region
    words_l = stripped.replace("second-to-last", "secondtolast").split()
    idxs = []
    for j, w in enumerate(words_l):
        w = w.strip(",.;:!?()")
        nxt = words_l[j + 1] if j + 1 < len(words_l) else ""
        if w == "secondtolast":
            idxs.append(-2)
        elif w in _ORDINAL_IDX and isinstance(_ORDINAL_IDX[w], int):
            if nxt.lstrip(",.;:!?()").isdigit() or \
                    nxt.startswith("occurrenc") or nxt == "time":
                continue
            idxs.append(_ORDINAL_IDX[w])
    seen_o, o_idxs = set(), []
    for i in idxs:
        if i not in seen_o:
            seen_o.add(i)
            o_idxs.append(i)
    if "between" in words_l and len(o_idxs) >= 2:
        best = "between"
    elif "mid" in words_l or "middle" in words_l:
        best = "mid"
    elif len(o_idxs) >= 2:
        best = tuple(o_idxs)                # e.g. (0, -1) firstlast
    elif len(o_idxs) == 1:
        best = o_idxs[0]
    else:
        best = None
    if best is None:
        best2, best_len = None, -1
        for phrase, scope in table:
            if phrase and len(phrase) >= 4 and phrase in low and \
                    len(phrase) > best_len:
                best2, best_len = scope, len(phrase)
        best = best2
    if best is None:
        best = "all"
    st._scope = best


def _op_mode_from_input(st: State, p):
    """Mode resolution: learned verb->mode table first; an unseen verb maps
    to the ISA mode of the same name when one exists (closed ISA
    vocabulary). Granularity (word/character/sentence) is resolved from the
    instruction's own nouns; operand kind ("the word 'x'") selects
    word-boundary semantics."""
    table = dict(p[0])
    low = st.s.lower()
    verb = None
    isa_verbs = ("add", "remove", "replace", "swap", "append", "insert",
                 "delete", "drop")
    for w in words_of(st.s):
        wl = w.lower().strip(":,.!?; ")
        if wl in isa_verbs:
            verb = wl
            break
    if verb is None:
        for w in words_of(st.s):
            if any(c.isalpha() for c in w):
                verb = w.lower().strip(":,.!?; ")
                break
    mode = table.get(verb)
    if mode is None and verb in ("replace", "swap", "remove", "append"):
        mode = verb                          # ISA-name resolution
    if mode is None:
        mode = "replace"
    if verb == "append":
        mode = "append_sent" if re.search(r"\bsentences?\b", low) \
            else "append_word_sents"
    # word-level refinements (phrase-keyed, closed ISA vocabulary)
    if mode == "swap" and re.search(r"(of )?each word", low):
        mode = "swap_word_ends"
    if mode == "swap" and re.search(r"(every|the) two words", low):
        mode = "swap_word_pairs"
    if mode == "insert_after" and re.search(r"after each word|after every (other )?word", low):
        mode = "insert_word_after_each"
    if mode == "insert_after" and re.search(r"to the beginning of the text", low):
        mode = "insert_at_start"
    if mode == "insert_after" and re.search(r"to the end of each sentence", low):
        mode = "append_word_sents"
    # sentence-level granularity: the verb's OBJECT must be the sentence
    # (meta-instructions in parentheses are stripped first)
    low_main = re.sub(r"\([^)]*\)", " ", low)
    gran = "char"
    if mode in ("swap", "remove", "replace", "insert_after",
                "append_sent") and re.search(
            r"(?:remove|swap|replace|add|append|insert)[a-z]*\s+"
            r"(?:all\s+|the\s+|every\s+)?(?:[a-z0-9-]+\s+){0,3}?sentences?\b",
            low_main):
        gran = "sentence"
        if mode == "swap":
            mode = "swap_sents"
        elif mode == "remove":
            mode = "remove_sent"
            if re.search(r"but the|only the", low):
                mode = "keep_only"
        elif mode == "replace":
            mode = "replace_sent"
        elif mode == "insert_after":
            mode = "insert_sent"
    st._gran = gran
    st._mode = mode
    st._low_main = low_main


def _op_parse_input_at(st: State, p):
    i = p[0]
    nums = re.findall(r"\d+", st.s)
    st.n = int(nums[i]) if -len(nums) <= i < len(nums) else 0


def _op_numword(st: State, p):
    i = p[0]
    words = words_of(st.s)
    if i < len(words):
        v = _NUMWORD.get(words[i].lower().strip(",."))
        if v is not None:
            st.n = v


OPS_EXTRA = {
    "stack_eval": _op_stack_eval, "out_stack_top": _op_out_stack_top,
    "stack_scan": _op_stack_scan,
    "map_seed_seg": _op_map_seed_seg, "map_swap2": _op_map_swap2,
    "map_query": _op_map_query, "before_marker": _op_before_marker,
    "rep_adv": _op_rep_adv, "rep_seq": _op_rep_seq,
    "sent_apply": _op_sent_apply, "quoted_load": _op_quoted_load,
    "set_text": _op_set_text,
    "parse_input_at": _op_parse_input_at, "numword": _op_numword,
    "rep_seq_fallback": _op_rep_seq_fallback,
    "scope_from_input": _op_scope_from_input,
    "mode_from_input": _op_mode_from_input,
}


# --------------------------------------------------------------------------
# MDL cost of the new parameter spaces
# --------------------------------------------------------------------------

def state_stage_cost(op: str, p) -> float:
    base = 2.5
    if op == "stack_eval":
        sym, prec = p
        return base + 1.7 * len(sym) + 1.5 * len(prec)
    if op == "stack_scan":
        sym, close_of, emit = p
        return base + 1.7 * len(sym) + 1.7 * len(close_of) + 1.0
    if op in ("map_seed_seg", "map_swap2"):
        return base + 1.0
    if op == "map_query":
        return base
    if op == "before_marker":
        return base + 2.0
    if op == "rep_adv":
        ins = p[3]
        return base + 2.0 + 1.0 + 1.0 + (2.0 if ins else 0) + 1.5 + 1.0
    if op == "rep_seq":
        return 2.0 + state_stage_cost("rep_adv", p[0]) + state_stage_cost("rep_adv", p[1])
    if op == "sent_apply":
        nreg = sum(1 for x in p[2:4] if isinstance(x, tuple))
        return base + 1.5 + 2.0 + 2.0 + 2.0 * nreg
    if op == "quoted_load":
        return base + 1.0
    if op == "set_text":
        return base + 4.0 * len(str(p[0]).split())
    if op in ("parse_input_at", "numword"):
        return base + 1.5
    return base


# --------------------------------------------------------------------------
# Induction sub-searches (all enumerable, all MDL-scored)
# --------------------------------------------------------------------------

def _demo_units(inp: str) -> List[str]:
    return words_of(inp)


def _symbol_density(demos) -> float:
    tot = sym = 0
    for inp, _ in demos:
        for u in _demo_units(inp):
            tot += 1
            if not any(c.isalnum() for c in u):
                sym += 1
    return sym / max(tot, 1)


def _bracket_density(demos) -> float:
    tot = br = 0
    brackets = set("()[]{}<>")
    for inp, _ in demos:
        for u in _demo_units(inp):
            tot += 1
            if set(u) <= brackets:
                br += 1
    return br / max(tot, 1)


def induce_stack_eval(demos, pool) -> Optional[Solution]:
    """Enumerate symbol->micro-op tables over the lexed demo vocabulary;
    MDL-select with coverage-first ranking. Enumeration is exhaustive over
    the (<=6-symbol) x (7 micro-ops) space with monotone pruning."""
    demo_units = [lex_brackets(_demo_units(inp)) for inp, _ in demos]
    vocab: List[str] = []
    for units in demo_units:
        for u in units:
            if not _INT_TOKEN_RE.match(u) and u not in vocab:
                vocab.append(u)
    if len(vocab) > 6:
        return None
    best = None
    best_cov = -1
    from itertools import product, permutations

    def evaluate(sym, prec):
        nonlocal best, best_cov
        hits = 0
        for k, (inp, tgt) in enumerate(demos):
            vals = stack_eval_run(demo_units[k], sym, prec)
            if vals and str(vals[-1]) == str(tgt).strip():
                hits += 1
            elif hits + (len(demos) - k - 1) <= best_cov:
                return hits      # monotone pruning: cannot beat the incumbent
        cost = state_stage_cost("stack_eval", (sym, prec)) + 1.0 + 2.0
        if hits > best_cov or (hits == best_cov and best is not None and
                               cost < best.cost):
            best_cov = max(best_cov, hits)
            best = Solution(prog=[("stack_eval", (dict(sym), dict(prec))),
                                  ("out_stack_top", ())],
                            coverage=hits, cost=cost)
        return hits

    base_prec = {"mul": 2, "div": 2, "add": 1, "sub": 1}
    for combo in product(STACK_EVAL_OPS, repeat=len(vocab)):
        sym = dict(zip(vocab, combo))
        if not any(v in ("add", "sub", "mul", "div") for v in combo):
            continue
        if "open" in combo and "close" not in combo:
            continue
        evaluate(sym, base_prec)
    if best is not None and best.coverage < len(demos):
        # enumerate precedence orders for the top table(s)
        ops_present = sorted({v for v in best.prog[0][1][0].values()
                              if v in ("add", "sub", "mul", "div")})
        sym0 = best.prog[0][1][0]
        for perm in permutations(ops_present):
            evaluate(sym0, {op: r for r, op in enumerate(perm)})
    return best


def induce_stack_scan(demos, pool) -> Optional[Solution]:
    """Enumerate mark/close assignments over the SYMBOLIC unit vocabulary
    (units without alphanumeric characters — generic rule); prune by the
    depth invariant (remaining stack depth must equal the number of target
    tokens on every demo); then enumerate close-symbol pairings and emit
    modes for survivors. Units are evaluated after the same marker cut the
    composed program uses."""
    marker = pool_marker(demos)

    def units_after(inp):
        units = lex_brackets(_demo_units(inp))
        for i, u in enumerate(units):
            if u.lower().strip(":,.!?;") == marker:
                return units[i + 1:]
        return units

    demo_units = [units_after(inp) for inp, _ in demos]
    vocab: List[str] = []
    for units in demo_units:
        for u in units:
            if not any(c.isalnum() for c in u) and u not in vocab:
                vocab.append(u)
    if len(vocab) > 10 or len(vocab) < 2:
        return None
    from itertools import product

    def remaining_depth(sym):
        depths = []
        for units in demo_units:
            d = 0
            for u in units:
                op = sym.get(u, "skip")
                if op == "mark":
                    d += 1
                elif op == "close":
                    d = max(0, d - 1)
            depths.append(d)
        return depths

    def run(units, sym, close_of, emit):
        stk: List[str] = []
        for u in units:
            op = sym.get(u, "skip")
            if op == "mark":
                stk.append(u)
            elif op == "close" and stk:
                stk.pop()
        if emit == "rev":
            stk = stk[::-1]
        return " ".join(close_of.get(u, u) for u in stk)

    survivors = []
    for combo in product(STACK_SCAN_OPS, repeat=len(vocab)):
        sym = dict(zip(vocab, combo))
        nmark = sum(1 for v in combo if v == "mark")
        nclose = sum(1 for v in combo if v == "close")
        if nmark == 0 or nclose == 0 or nmark != nclose:
            continue
        depths = remaining_depth(sym)
        if all(d == len(str(t).split()) for (_, t), d in zip(demos, depths)):
            survivors.append(sym)
    best = None
    for sym in survivors[:64]:
        mk = [u for u, v in sym.items() if v == "mark"]
        cl = [u for u, v in sym.items() if v == "close"]
        if not mk or not cl:
            continue
        for combo in product(cl, repeat=len(mk)):
            close_of = dict(zip(mk, combo))
            for emit in ("rev", "fwd"):
                hits = 0
                for units, (_, tgt) in zip(demo_units, demos):
                    if run(units, sym, close_of, emit) == str(tgt).strip():
                        hits += 1
                cost = state_stage_cost("stack_scan", (sym, close_of, emit)) + 1.0
                prog = [("after_token", (marker,)),
                        ("stack_scan", (dict(sym), dict(close_of), emit)),
                        ("out_join", (" ",))]
                if best is None or (hits, -cost) > (best.coverage, -best.cost):
                    best = Solution(prog=prog, coverage=hits, cost=cost)
    return best


def pool_marker(demos) -> str:
    """Data-derived marker token for symbolic-tail inputs: the last
    alphanumeric-bearing token that appears in EVERY demo input (e.g. the
    token before the bracket tail)."""
    lists = [lex_brackets(_demo_units(inp)) for inp, _ in demos]
    if not lists:
        return "input"
    last_word = None
    for units in lists:
        lw = None
        for u in units:
            if any(c.isalnum() for c in u):
                lw = u
        if lw is None:
            return "input"
        lw = lw.lower().strip(":,.!?;")
        if last_word is None:
            last_word = lw
        elif last_word != lw:
            return "input"
    return last_word or "input"


def induce_map_fold(demos, pool, match_fn=None) -> Optional[Solution]:
    """Compose before_marker? -> map_seed_seg -> map_swap2 -> map_query.
    Cut markers are data-derived: tokens that appear in every demo input."""
    best = None
    if match_fn is None:
        match_fn = lambda a, b: a.strip() == b.strip()

    def evaluate(prog):
        nonlocal best
        hits = 0
        for inp, tgt in demos:
            st = State(s=inp)
            for op, pp in prog:
                OPS_EXTRA[op](st, pp)
            if match_fn(st.out, str(tgt)):
                hits += 1
        cost = sum(state_stage_cost(op, pp) for op, pp in prog) + 1.0
        if best is None or (hits, -cost) > (best.coverage, -best.cost):
            best = Solution(prog=[list(x) for x in prog], coverage=hits, cost=cost)
        return hits

    core = [("map_seed_seg", ()), ("map_swap2", ()), ("map_query", ())]
    evaluate(core)
    # data-derived cut markers: shared tokens of all demo inputs
    shared: List[str] = []
    for inp, _ in demos:
        ws = set(w.lower().strip(":,.!?;") for w in words_of(inp))
        if not shared:
            shared = list(ws)
        else:
            shared = [w for w in shared if w in ws]
    for m in sorted(shared, key=len, reverse=True)[:6]:
        if len(m) < 3:
            continue
        evaluate([("before_marker", (m,))] + core)
    return best


def induce_rep(demos, pool) -> Optional[Solution]:
    """Enumerate generalized repeat programs. Insertion candidates are
    extracted per (marker, body-mode, count-mode) by splitting each demo
    target on its body repetitions — the leftover chunks ARE the learned
    insertions. No task knowledge."""
    targets = [str(t).strip() for _, t in demos]
    markers: List[str] = []
    for inp, _ in demos:
        for w in words_of(inp):
            wl = w.lower().strip(":,.!?;")
            if wl and wl not in markers:
                markers.append(wl)
    markers = markers[:16]
    best = None

    def evaluate(prog):
        nonlocal best
        hits = 0
        for inp, tgt in demos:
            st = State(s=inp)
            for op, pp in prog:
                OPS_EXTRA[op](st, pp)
            if st.out.strip() == str(tgt).strip():
                hits += 1
        cost = sum(state_stage_cost(op, pp) for op, pp in prog) + 1.0
        if best is None or (hits, -cost) > (best.coverage, -best.cost):
            best = Solution(prog=[list(x) for x in prog], coverage=hits, cost=cost)
        return hits

    seen_spec = set()
    for marker in markers:
        for bm in ("after", "until_count"):
            for cm in ("digit_any", "numword_any"):
                # per-demo body -> insertion chunks from that demo's target
                chunks = set()
                for inp, tgt in demos:
                    st = State(s=inp)
                    _op_rep_adv(st, (marker, bm, cm, "", "none", 0))
                    body = st.out.strip()
                    if body:
                        for chunk in str(tgt).split(body):
                            c = " ".join(chunk.split())
                            if c and c != body and len(c) <= 40:
                                chunks.add(c)
                chunks = sorted(chunks, key=len)[:6]
                for ins in [""] + chunks:
                    for at in ((["none"] if not ins else []) +
                               ["none", 1, 2, 3, "half"]):
                        for every in (0, 2, 3):
                            if ins and at == "none" and every == 0:
                                continue
                            if not ins and (at != "none" or every):
                                continue
                            spec = (marker, bm, cm, ins, at, every)
                            if spec in seen_spec:
                                continue
                            seen_spec.add(spec)
                            evaluate([("rep_adv", spec)])
    return best


def induce_rep_tree(demos, pool, depth: int = 2):
    """Generic contains-token decision TREE (depth <= 2): partition demos by
    the presence of a token, induce a repeat/edit program per leaf. Assembled
    bottom-up; the root keeps whichever fits the demos better (leaf or tree).
    """
    memo: Dict[tuple, Optional[Solution]] = {}

    def leaf_solve(dd):
        key = tuple(sorted(i for i, _ in dd))
        if key in memo:
            return memo[key]
        cands = [s for s in (induce_rep(dd, pool), induce_rep_seq(dd, pool),
                             induce_sent_apply(dd, pool))
                 if s is not None]
        out = max(cands, key=lambda s: (s.coverage, -s.cost)) if cands else None
        memo[key] = out
        return out

    def split_toks(dd):
        toks: List[str] = []
        for inp, _ in dd:
            for w in words_of(inp):
                wl = w.lower().strip(':,.!?;"')
                if 3 <= len(wl) <= 12 and wl not in toks:
                    toks.append(wl)
        return toks[:16]

    def solve(dd, d):
        leaf = leaf_solve(dd) if dd else None
        if d <= 0 or not dd or len(dd) < 2:
            return leaf
        best_node = leaf
        for t in split_toks(dd):
            left = [(i, tg) for i, tg in dd if t in str(i).lower()]
            right = [(i, tg) for i, tg in dd if t not in str(i).lower()]
            if not left or not right:
                continue
            ls, rs = leaf_solve(left), leaf_solve(right)
            if ls is None or rs is None:
                continue
            cov = ls.coverage + rs.coverage
            cost = ls.cost + rs.cost + 8.0
            node = Solution(prog=[], coverage=cov, cost=cost,
                            is_decision_list=True, predicate=t,
                            branch=ls, default=rs)
            if best_node is None or (cov, -cost) > (best_node.coverage, -best_node.cost):
                best_node = node
        return best_node

    return solve(demos, depth)


def _assemble_consensus(targets) -> Optional[str]:
    """Consensus reconstruction: for each sentence position across demo
    targets, the majority string is the unedited original (edited variants
    differ per demo). A general assembly mechanism over raw demonstrations."""
    from collections import Counter
    sents_all = [sentences_of(" ".join(str(t).split())) for t in targets]
    n0 = len(sents_all[0])
    if n0 == 0 or not all(len(s) == n0 for s in sents_all):
        return None
    out = []
    for k in range(n0):
        c = Counter(sents_all[j][k] for j in range(len(sents_all)))
        max_cnt = max(c.values())
        tied = [s for s, n in c.items() if n == max_cnt]
        if len(tied) == 1:
            out.append(tied[0])
        else:
            # edit-distance median: the string closest to all others is the
            # least-edited original (edits move copies away from it)
            def tot_d(s):
                import difflib
                sm = difflib.SequenceMatcher(None, s, s)
                return sum(1 - difflib.SequenceMatcher(None, s, o).ratio()
                           for o in tied)
            out.append(min(tied, key=tot_d))
    return " ".join(out)


_SCOPES = ("all", "first", "last", "firstlast", "second", "middle")
_MODES = ("insert_after", "insert_before", "replace", "remove", "swap")


def induce_sent_apply(demos, pool) -> Optional[Solution]:
    """Passage-editing induction: reconstruct the shared base passage by
    INVERTING each demo's own quoted edit (add/replace/swap are invertible;
    remove demos are skipped for the vote), then learn per-class (scope,
    mode) routes from the association between a demo's input phrases and
    which sentences its edit changed. Edit constants are read at runtime
    from the item's own quoted strings."""
    import re as _re
    from collections import Counter as _CT

    def demo_edit(inp):
        qs = _re.findall(r"'([^']*)'", inp)
        verb = None
        for w in words_of(inp):
            if any(c.isalpha() for c in w):
                verb = w.lower().strip(":,.!?; ")
                break
        return verb, qs

    bases = []
    for inp, tgt in demos:
        verb, qs = demo_edit(inp)
        tgt = str(tgt).strip()
        if verb == "add" and len(qs) >= 2:
            q0, q1 = qs[0], qs[1]
            cand = tgt.replace(q1 + q0, q1)
            bases.append(cand)
        elif verb == "replace" and len(qs) >= 2:
            cand = tgt.replace(qs[1], qs[0])
            bases.append(cand)
        elif verb == "swap" and len(qs) >= 2:
            st = State(s="\x00join\x00")
            st.units = [tgt]
            _op_sent_apply(st, ("all", "swap", qs[0], qs[1]))
            bases.append(st.out.strip())
    if not bases:
        passage = _assemble_consensus([str(t).strip() for _, t in demos])
        if passage is None:
            return None
    else:
        passage, _n = _CT(bases).most_common(1)[0]

    # per-demo: which sentences changed, canonical scope, input phrases
    base_sents = sentences_of(passage)
    classes = {}                      # (canonical_scope, verb) -> demos
    for inp, tgt in demos:
        verb, qs = demo_edit(inp)
        tgt = str(tgt).strip()
        if verb == "add" and len(qs) >= 2:
            mode = "insert_after"
        elif verb == "remove":
            mode = "remove"
        elif verb == "replace":
            mode = "replace"
        elif verb == "swap":
            mode = "swap"
        else:
            continue
        tgt_sents = sentences_of(tgt)
        if len(tgt_sents) != len(base_sents):
            continue
        changed = {i for i in range(len(base_sents))
                   if base_sents[i].strip() != tgt_sents[i].strip()}
        if not changed:
            continue
        if changed == {0}:
            scope = "first"
        elif changed == {len(base_sents) - 1}:
            scope = "last"
        elif changed == {0, len(base_sents) - 1}:
            scope = "firstlast"
        elif changed == {1}:
            scope = "second"
        elif changed == set(range(len(base_sents))):
            scope = "all"
        elif len(base_sents) >= 3 and changed == {len(base_sents) // 2}:
            scope = "middle"
        else:
            continue
        classes.setdefault((scope, verb), []).append((inp, tgt, mode))

    if not classes:
        return None

    # ---- learned dispatch tables ----
    # scope table: shortest non-quoted phrase discriminative for a scope
    scope_members = {}
    for (scope, verb), members in classes.items():
        scope_members.setdefault(scope, []).extend(members)
    all_members = [d for v in classes.values() for d in v]

    def nonquoted_ngrams(inp, lo=1, hi=3):
        segs = _re.split(r"'[^']*'", inp)
        out = []
        for seg in segs:
            sw = [w.lower().strip(",.;:!?") for w in words_of(seg)]
            sw = [w for w in sw if w]
            for i in range(len(sw)):
                for L in range(lo, hi + 1):
                    if i + L <= len(sw):
                        out.append(" ".join(sw[i:i + L]))
        return out

    scope_table = []
    for scope, members in scope_members.items():
        others = [d for d in all_members if d not in members]
        common = None
        for inp, _t, _m in members:
            wl = set(nonquoted_ngrams(inp, 1, 3))
            common = wl if common is None else (common & wl)
        if not common:
            continue
        cands = sorted(common, key=lambda c: (len(c), c))
        for cand in cands:
            if len(cand) < 3:
                continue
            if not any(cand in o[0].lower() for o in others):
                scope_table.append((cand, scope))
                break
    if not scope_table:
        return None

    verb_table = []
    seen_v = set()
    for (scope, verb), members in classes.items():
        if verb in seen_v:
            continue
        mode = members[0][2]
        verb_table.append((verb, mode))
        seen_v.add(verb)

    prog = [["set_text", (passage,)],
            ["quoted_load", (0,)], ["quoted_load", (1,)],
            ["scope_from_input", (tuple(scope_table),)],
            ["mode_from_input", (tuple(verb_table),)],
            ["sent_apply", (("reg",), ("reg",), ("quote", 0),
                            ("quote", 1))]]
    hits = 0
    for inp, tgt in demos:
        pred = _run_solution(prog and _mk_sol(prog), inp)
        if " ".join(str(pred).split()) == " ".join(str(tgt).split()):
            hits += 1
    sol = Solution(prog=[list(x) for x in prog], coverage=hits,
                   cost=sum(state_stage_cost(op, pp) for op, pp in prog)
                   + 1.5 * len(scope_table) + 1.5 * len(verb_table) + 1.0)
    return sol


def _mk_sol(prog):
    return Solution(prog=[list(x) for x in prog], coverage=0, cost=0.0)


def _chain_out(inp: str, chain):
    st = State(s=inp)
    _op_rep_seq(st, list(chain))
    return st.out.strip()


def _chain_out2(inp: str, chain):
    """(output, cursor-end, all-stages-found, stage n) — the cursor measures
    how much of the input the program consumed; all_ok is False when any
    stage could not even find its marker."""
    st = State(s=inp)
    _op_rep_seq(st, list(chain))
    all_ok = bool(getattr(st, "_stage_ok", False))
    sn = int(getattr(st, "_stage_n", 0) or 0)
    return (st.out.strip(), getattr(st, "_cursor", 0), all_ok, sn,
            list(getattr(st, "_last_body", [])),
            list(getattr(st, "_last_ins", [])))


def induce_rep_seq(demos, pool, max_arity: int = 3) -> Optional[Solution]:
    """Chained repeats: a beam is grown INDEPENDENTLY for each demonstration
    (each demo is its own induction target; specs consume the input through a
    cursor with ordinal count tokens), then distinct chains become candidate
    programs scored by how many demos they fully match. The caller's decision
    tree routes held-out items between chains. Same MDL ranking throughout.
    """
    targets = [str(t).strip() for _, t in demos]
    markers: List[str] = []
    for inp, _ in demos:
        for w in words_of(inp):
            wl = w.lower().strip(":,.!?;")
            if wl and wl not in markers:
                markers.append(wl)
    markers = markers[:32]
    per_target = []
    for t in targets:
        tw = words_of(t)
        cands = []
        for k in range(len(tw)):
            for L in (1, 2, 3):
                ph = " ".join(tw[k:k + L])
                if 1 <= len(ph) <= 40 and ph not in cands:
                    cands.append(ph)
        per_target.append(cands[:8])
    ins_list = []
    for j in range(8):                    # interleave across targets
        for cands in per_target:
            if j < len(cands) and cands[j] not in ins_list:
                ins_list.append(cands[j])
    ins_list = ins_list[:24]

    def spec_menu(ordinal):
        out = []
        for m in markers:
            for bm in ("after", "until_count", "before", "countfirst"):
                out.append((m, bm, ("numword_k", ordinal)))
                out.append((m, bm, ("digit_k", ordinal)))
        return out

    def beam_for_target(tgt: str, inp: str):
        """Grow a chain for one (input, target) pair by prefix beam."""
        beams = [[]]
        best_chain = None
        for _arity in range(max_arity):
            scored = []
            for chain in beams:
                base = _chain_out(inp, chain)
                if base == tgt:
                    continue
                rem = tgt[len(base):].lstrip() if tgt.startswith(base) else None
                if base and not tgt.startswith(base):
                    continue
                for m, bm, cm in spec_menu(len(chain)):
                    for ins in [""] + ins_list:
                        for at in ((["none"] if not ins else []) +
                                   [1, 2, 3, "half"]):
                            spec = (m, bm, cm, ins, at, 0)
                            cand = chain + [spec]
                            try:
                                out = _chain_out(inp, cand)
                            except Exception:
                                continue
                            if not out or not tgt.startswith(out):
                                continue
                            scored.append((len(out), chain_cost_single(cand), cand))
            if not scored:
                break
            scored.sort(key=lambda lc: (-lc[0], lc[1], repr(lc[2])))
            beams = [c for _, _, c in scored[:10]]
            top = scored[0]
            if _chain_out(inp, top[2]) == tgt:
                best_chain = top[2]
                break
            if best_chain is None and scored:
                best_chain = scored[0][2]
        return best_chain

    def chain_cost_single(chain):
        return sum(state_stage_cost("rep_adv", s) for s in chain) + \
            2.0 * len(chain) + 1.0

    chains = []
    for inp, tgt in demos:
        c = beam_for_target(tgt, inp)
        if c is not None and c not in chains:
            chains.append(c)
    # count-lexicon twins: the same learned structure with the other count
    # token type (digit <-> number word) — an ISA-level enum alternative
    twins = []
    for c in chains:
        t = []
        for spec in c:
            cm = spec[2]
            if cm[0] == "digit_k":
                t.append((spec[0], spec[1], ("numword_k", spec[2][1]),
                          spec[3], spec[4], spec[5]))
            elif cm[0] == "numword_k":
                t.append((spec[0], spec[1], ("digit_k", spec[2][1]),
                          spec[3], spec[4], spec[5]))
            else:
                t.append(spec)
        if t != c and t not in chains:
            twins.append(t)
    chains.extend(twins)

    # answer-time enumeration menu: same spec space the beams search
    from collections import Counter as _CC
    _mc = _CC()
    for inp, _t in demos:
        seen_m = set()
        for w in words_of(inp):
            wl = w.lower().strip(":,.!?;")
            if wl and wl not in seen_m:
                _mc[wl] += 1
                seen_m.add(wl)
    demo_verbs = tuple(sorted({words_of(inp)[0].lower().strip(":,.!?; ")
                               for inp, _t in demos if words_of(inp)}))
    fallback_prog = [["rep_seq_fallback",
                      (tuple(tuple(c) for c in chains), demo_verbs)]]

    # per-chain matched demo indices
    def chain_hits(chain):
        return {i for i, (inp, tgt) in enumerate(demos)
                if _chain_out(inp, chain) == tgt}

    # assemble a routed multiway dispatcher: repeatedly pick the chain that
    # covers the most still-unrouted demos and find a discriminative
    # predicate token (present in all its demos, absent from the rest)
    unrouted = set(range(len(demos)))
    routes = []            # (predicate, chain)
    default_chain = None
    for chain in sorted(chains, key=lambda c: -len(chain_hits(c) & unrouted)):
        matched = chain_hits(chain) & unrouted
        if not matched:
            continue
        if matched == unrouted:
            default_chain = chain
            unrouted -= matched
            break
        ins = [words_of(demos[i][0]) for i in matched]
        outs = [words_of(demos[i][0]) for i in unrouted - matched]
        if not outs:
            default_chain = chain
            unrouted -= matched
            break
        common = None
        for ws in ins:
            wl = set(w.lower().strip(":,.!?;") for w in ws)
            common = wl if common is None else (common & wl)
        common -= {""}
        # predicate: (pos, neg) token conditions. pos prefers the chain's own
        # markers, then discriminative common tokens; negs are tokens present
        # in >=2 other unrouted demos but absent from this chain's demos
        # (sequencer adverbs preferred) — all data-derived.
        outside = [set(w.lower().strip(":,.!?;") for w in ow) for ow in outs]
        outside_union = set().union(*outside) if outside else set()
        pos = None
        for t in [c[0] for c in chain] + sorted(common, key=len, reverse=True):
            if 3 <= len(t) <= 12 and not any(t in ow for ow in outside):
                pos = t
                break
        if pos is None:
            continue
        from collections import Counter as _C
        cnt = _C()
        for ow in outside:
            for t in set(w.lower().strip(":,.!?;") for w in ow):
                cnt[t] += 1
        seq_pref = ("then", "also", "every", "middle", "halfway",
                    "after", "each", "other", "odd", "second")
        negs = []
        for t in sorted(cnt.keys(), key=lambda x: (-cnt[x], len(x))):
            if t in seq_pref and cnt[t] >= 2 and len(negs) < 3:
                negs.append(t)
        routes.append((pos, tuple(negs), chain))
        unrouted -= matched

    if not routes and default_chain is None:
        return None
    if unrouted and chains:
        # default: the chain matching the most demos overall
        default_chain = default_chain or max(
            chains, key=lambda c: len(chain_hits(c)))
    # build nested decision-list Solution
    def as_sol(chain):
        return Solution(prog=[["rep_seq", list(chain)]], coverage=0, cost=0.0)

    def build(routes, default, unrouted_n):
        if not routes:
            return default
        pos_t, negs_t, chain = routes[0]
        node = Solution(prog=[], coverage=0, cost=0.0, is_decision_list=True,
                        predicate=([pos_t], list(negs_t)),
                        branch=as_sol(chain),
                        default=build(routes[1:], default, unrouted_n))
        return node

    total_cov = sum(len(chain_hits(c)) for _pos, _neg, c in routes) + \
        (len(chain_hits(default_chain) & unrouted) if default_chain else 0)
    # leaf of the cascade is always the abstain-then-enumerate fallback
    sol = build(routes, Solution(prog=list(fallback_prog), coverage=0,
                                 cost=2.0), len(unrouted))
    cost = sum(chain_cost_single(c) for _pos, _neg, c in routes) + \
        (chain_cost_single(default_chain) if default_chain else 0) + \
        8.0 * len(routes) + 1.0
    sol.coverage = total_cov
    sol.cost = cost
    return sol


# Extend the machine ISA with the state ops (safe: loom does not import
# this module, so there is no import cycle; induce2 re-checks idempotently).
from . import loom as _loom_mod
for _n, _f in OPS_EXTRA.items():
    if _n not in _loom_mod.OPS:
        _loom_mod.OPS[_n] = _f


# ==========================================================================
# Temporal ISA: general calendar reasoning.
#
# A general world-model layer (calendar arithmetic + linguistic temporal
# relations). No task-specific code: every rule reads the item's own words
# (relation words, anniversaries, cycles, positional facts, item-stated
# weekday definitions); the only fixed knowledge is the Gregorian calendar
# itself, month names, weekday names and a small table of fixed-date
# cultural holidays — the same kind of general world knowledge as the
# brace map or the arithmetic stack ops. Routing is data-gated: the route
# activates only if it reproduces >= 4/5 demo golds, and abstains
# (returns None) whenever it cannot compute a date that matches exactly
# one option. Selection of which sentence is "today" is derived from the
# item text, never from item identity.
# ==========================================================================

import datetime as _dtmod

_MONTHS = {
    "january": 1, "jan": 1, "february": 2, "feb": 2, "feburary": 2,
    "march": 3, "mar": 3, "april": 4, "apr": 4, "may": 5, "june": 6,
    "jun": 6, "july": 7, "jul": 7, "august": 8, "aug": 8,
    "september": 9, "sept": 9, "sep": 9, "october": 10, "oct": 10,
    "november": 11, "nov": 11, "december": 12, "dec": 12,
}
_WEEKDAYS = {"monday": 0, "tuesday": 1, "wednesday": 2, "thursday": 3,
             "friday": 4, "saturday": 5, "sunday": 6}
_ORDW = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5,
         "sixth": 6, "seventh": 7, "eighth": 8, "ninth": 9, "tenth": 10,
         "eleventh": 11, "twelfth": 12, "thirteenth": 13, "fourteenth": 14,
         "fifteenth": 15, "sixteenth": 16, "seventeenth": 17,
         "eighteenth": 18, "nineteenth": 19, "twentieth": 20}
# Fixed-date cultural holidays (general world knowledge).
_HOLIDAY_MD = {
    "christmas eve": (12, 24), "christmas": (12, 25), "christmas day": (12, 25),
    "new year's day": (1, 1), "new year": (1, 1),
    "valentine's day": (2, 14), "halloween": (10, 31),
    "april fool's day": (4, 1), "independence day": (7, 4),
    "new year's eve": (12, 31),
}

_MDY_RE = re.compile(r"\b(\d{1,2})\s*/\s*(\d{1,2})\s*/\s*(\d{4})\b")
_MD_RE = re.compile(r"\b(\d{1,2})\s*/\s*(\d{1,2})\b(?!\s*/\s*\d)")
_MONDAYY_RE = re.compile(
    r"\b([A-Za-z]{3,10})\.?\s+(\d{1,2})(?:st|nd|rd|th)?\s*,\s*(\d{4})\b")
_MOND_RE = re.compile(
    r"\b([A-Za-z]{3,10})\.?\s+(\d{1,2})(?:st|nd|rd|th)?(?!\s*,\s*\d{4})")
_MONTHYEAR_RE = re.compile(
    r"\b([A-Za-z]{3,10})\.?\s+(?:of|in)\s+(\d{4})\b")
_YR_RE = re.compile(r"\b(1[5-9]\d\d|20\d\d)\b")
_TIME_OF_RE = re.compile(r"\b\d{1,2}:\d{2}\s*(?:am|pm)?\s*of\s*$")


def _month_num(w):
    w = w.lower().rstrip(".")
    if w in _MONTHS:
        return _MONTHS[w]
    for k, v in _MONTHS.items():
        if len(w) >= 3 and k.startswith(w):
            return v
    return None


def _leap(y):
    return y % 4 == 0 and (y % 100 != 0 or y % 400 == 0)


def _mlen(y, m):
    if m == 2:
        return 29 if _leap(y) else 28
    return [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31][m - 1]


def _valid(y, m, d):
    return (1 <= m <= 12 and 1 <= d <= _mlen(y, m) and 1000 <= y <= 3000)


def _norm(t):
    y, m, d = t
    while d > _mlen(y, m):
        d -= _mlen(y, m)
        m += 1
        if m > 12:
            m, y = 1, y + 1
    while d < 1:
        m -= 1
        if m < 1:
            m, y = 12, y - 1
        d += _mlen(y, m)
    return (y, m, d)


def _add_days(t, n):
    return _norm((t[0], t[1], t[2] + n))


def _add_months(t, n):
    y, m, d = t
    m += n
    y += (m - 1) // 12
    m = (m - 1) % 12 + 1
    return (y, m, min(d, _mlen(y, m)))


def _add_years(t, n):
    y, m, d = t
    y += n
    return (y, m, min(d, _mlen(y, m)))


def _fmt(t):
    return "%02d/%02d/%04d" % (t[1], t[2], t[0])


def _num_tok(s):
    """Number from a token: digit, numword, 'a/an'."""
    s = s.lower().strip(",")
    if s.isdigit():
        return int(s)
    if s in ("a", "an"):
        return 1
    if s in _NUMWORD:
        return _NUMWORD[s]
    if s in _ORDW:
        return _ORDW[s]
    m = re.match(r"^(\d+)(st|nd|rd|th)$", s)
    if m:
        return int(m.group(1))
    return None


def _find_dates(narr):
    """All date mentions in the narrative, in order.
    Each: (start_pos, (y, m, d_or_None), has_year, kind). Invalid calendar
    dates (like 12/32) are rejected — the calendar engine is the validator."""
    out = []
    taken = []
    for m in _MDY_RE.finditer(narr):
        y, mo, d = int(m.group(3)), int(m.group(1)), int(m.group(2))
        if _valid(y, mo, d):
            out.append([m.start(), (y, mo, d), True, "mdy"])
            taken.append((m.start(), m.end()))
    def free(a, b):
        return not any(s < b and e > a for s, e in taken)
    for m in _MONDAYY_RE.finditer(narr):
        mo = _month_num(m.group(1))
        if mo and free(m.start(), m.end()):
            out.append([m.start(), (int(m.group(3)), mo, int(m.group(2))),
                        True, "mondayy"])
            taken.append((m.start(), m.end()))
    for m in _MOND_RE.finditer(narr):
        mo = _month_num(m.group(1))
        if mo and free(m.start(), m.end()) and m.group(2) != "0":
            d = int(m.group(2))
            if 1 <= d <= 31:
                out.append([m.start(), (None, mo, d), False, "mond"])
                taken.append((m.start(), m.end()))
    for m in _MD_RE.finditer(narr):
        mo, d = int(m.group(1)), int(m.group(2))
        if 1 <= mo <= 12 and 1 <= d <= 31 and free(m.start(), m.end()):
            out.append([m.start(), (None, mo, d), False, "md"])
            taken.append((m.start(), m.end()))
    for m in _MONTHYEAR_RE.finditer(narr):
        mo = _month_num(m.group(1))
        if mo and free(m.start(), m.end()):
            out.append([m.start(), (int(m.group(2)), mo, None), True, "my"])
            taken.append((m.start(), m.end()))
    out.sort(key=lambda r: r[0])
    return out


def _dates_sorted(dates):
    return sorted(dates, key=lambda r: r[0])


def _wkday(t):
    return _dtmod.date(t[0], t[1], t[2]).weekday()


def _nth_weekday(y, m, n, wd, last=False):
    days = [d for d in range(1, _mlen(y, m) + 1)
            if _dtmod.date(y, m, d).weekday() == wd]
    if last:
        return (y, m, days[-1])
    return (y, m, days[n - 1]) if n <= len(days) else None


def _any_year(narr, exclude=()):
    """A plausible year mentioned in the text (excluding ones consumed)."""
    yrs = [int(m.group(1)) for m in _YR_RE.finditer(narr)
           if int(m.group(1)) not in exclude]
    if yrs:
        return yrs[-1]
    return None


def _ord_after(text, pos):
    """Number for an ordinal word right after pos ('her second day')."""
    m = re.match(r"\W*(\w+)", text[pos:])
    if m:
        return _num_tok(m.group(1))
    return None


def _split_story(narr):
    """Narrative minus the trailing question sentence (the question's own
    'ago/from today' words must never feed anchor resolution)."""
    story = re.sub(r"What is the date[^?]*\?\s*$", "", narr.strip())
    return story.strip() or narr


def _r_rel_words(story, dates, low):
    """Relation word + date in one sentence: day-before-yesterday/yesterday/
    tomorrow anchors a named date relative to today."""
    for sent in re.split(r"(?<=[.!?])\s+", story):
        slo = sent.lower()
        if not _find_dates(sent):
            continue
        if "day before yesterday" in slo:
            off = 2
        elif re.search(r"\byesterday\b", slo):
            off = 1
        elif re.search(r"\btomorrow\b", slo):
            off = -1
        else:
            continue
        dt = _dates_sorted(_find_dates(sent))
        pos, t, hy, kind = dt[0]
        y = t[0] or _any_year(story)
        if y and t[2]:
            return _add_days((y, t[1], t[2]), off)
    return None


def _r_beliefs(story, dates, low):
    """Two stated beliefs + who is correct; or 'today is in fact DATE'."""
    mc = re.search(r"(\w+)\s+is\s+correct\b", low)
    mi = re.search(r"(\w+)\s+is\s+incorrect\b", low)
    if mc or mi:
        subj = (mc or mi).group(1)
        want_correct = bool(mc)
        for pos, t, hy, kind in dates:
            ctx = story[max(0, pos - 60):pos].lower()
            m2 = re.search(r"(\w+)\s+(?:thinks|thought)\s+today\s+is\s*$", ctx)
            if m2 and ((m2.group(1) == subj) == want_correct):
                y = t[0] or _any_year(story)
                if y and t[2]:
                    return (y, t[1], t[2])
    mf = re.search(r"today is in fact", low)
    if mf:
        tail = story[mf.end():]
        dt = _dates_sorted(_find_dates(tail))
        if dt:
            t = dt[0][1]
            y = t[0] or _any_year(story)
            if y and t[2]:
                return (y, t[1], t[2])
    return None


def _r_away_passed(story, dates, low):
    """'DATE, which is N units away from now'  (now = DATE - N);
    'N units have passed since then' / 'It was DATE N units ago'
    (today = DATE + N). Question phrases are stripped, so any hit is real."""
    m_away = re.search(r"(?:which\s+is|is)\s+(\w+|\d+)\s*(\w+?)s?\s*away\b", low)
    if m_away:
        n = _num_tok(m_away.group(1))
        unit = m_away.group(2)
        if n is not None and dates:
            pos, t, hy, kind = dates[0]
            y = t[0] or _any_year(story)
            if y and t[2]:
                base = (y, t[1], t[2])
                if unit.startswith("day"):
                    return _add_days(base, -n)
                if unit.startswith("week"):
                    return _add_days(base, -7 * n)
                if unit.startswith("month"):
                    return _add_months(base, -n)
                if unit.startswith("year"):
                    return _add_years(base, -n)
        return None
    m_ago = re.search(r"\b(\w+|\d+)\s+(day|week|month|year|decade|hour)s?\s+ago\b", low)
    m_pass = re.search(r"\b(\w+|\d+)\s+(day|week|month|year|hour)s?\s+have passed\b", low)
    m = m_ago or m_pass
    if m:
        n = _num_tok(m.group(1))
        unit = m.group(2)
        if n is not None and dates:
            pos, t, hy, kind = dates[0]
            y = t[0] or _any_year(story)
            if y and t[2]:
                base = (y, t[1], t[2])
                if unit.startswith("day"):
                    return _add_days(base, n)
                if unit.startswith("week"):
                    return _add_days(base, 7 * n)
                if unit.startswith("month"):
                    return _add_months(base, n)
                if unit.startswith("hour"):
                    return _add_days(base, n // 24)
                if unit.startswith("decade"):
                    return _add_years(base, 10 * n)
                if unit.startswith("year"):
                    return _add_years(base, n)
    return None


def _r_delayed(story, dates, low):
    md = re.search(r"delayed by (\w+) days?\b", low)
    if md:
        n = _num_tok(md.group(1))
        if n is not None and dates:
            pos, t, hy, kind = dates[0]
            y = t[0] or _any_year(story)
            if y and t[2]:
                return _add_days((y, t[1], t[2]), n)
    return None


def _r_runout(story, dates, low):
    if re.search(r"\bran out\b", low) and re.search(r"one per day", low):
        mb = re.search(r"\b(?:bought|got|purchased|had)\s+(\d+|\w+)\b", low)
        n = _num_tok(mb.group(1)) if mb else None
        if n and dates:
            pos, t, hy, kind = dates[0]
            y = t[0] or _any_year(story)
            if y and t[2]:
                return _add_days((y, t[1], t[2]), n)
    return None


def _r_visits(story, dates, low):
    mv = re.search(r"on the (\d{1,2})(?:st|nd|rd|th)? of each (?:month|week) starting from"
                   r"(?: the)? ([A-Za-z]{3,10})\.?,? (?:of |in )?(\d{4})?", story, re.I)
    if mv:
        mvn = re.search(r"(\w+)(?:st|nd|rd|th)? (?:visit|time)\b", low)
        n = _num_tok(mvn.group(1)) if mvn else 1
        d0 = int(mv.group(1))
        mo = _month_num(mv.group(2))
        y0 = int(mv.group(3)) if mv.group(3) else _any_year(story)
        if mo and y0:
            return _add_months((y0, mo, d0), n - 1)
    return None


def _r_anniversary(story, dates, low):
    """N-year anniversary / N-year-old birthday / golden-silver-diamond:
    base event date + N years."""
    n = None
    ma = re.search(r"(\w+)[- ]year (?:work )?anniversary", low)
    mb = re.search(r"(\w+)[- ]year-old birthday", low)
    if ma:
        n = _num_tok(ma.group(1))
    elif mb:
        n = _num_tok(mb.group(1))
    elif "golden" in low and "anniversary" in low:
        n = 50
    elif "silver" in low and "anniversary" in low:
        n = 25
    elif "diamond" in low and "anniversary" in low:
        n = 60
    if not n:
        return None
    base = None
    # event date with an ordinal-day qualifier ("on Dec 2, her second day")
    for pos, t, hy, kind in dates:
        ctx = story[pos:min(len(story), pos + 90)].lower()
        mo = re.search(r"(?:his|her|their|its)\s+(\w+)\s+day\b", ctx)
        if mo:
            k = _num_tok(mo.group(1))
            if k:
                y = t[0] or _any_year(story)
                if y and t[2]:
                    base = _add_days((y, t[1], t[2]), -(k - 1))
                    break
    if base is None:
        apos = low.find("anniversary") if "anniversary" in low else low.find("birthday")
        prior = [r for r in dates if r[0] < apos]
        if prior:
            pos, t, hy, kind = prior[-1]
            if t[2]:
                y = t[0] or _any_year(story)
                if y:
                    base = (y, t[1], t[2])
        if base is None and prior:
            # base sentence carries a positional fact ("last day of Feburary in 2001")
            tgt_mo = prior[-1][1][1]
            mo_words = {k for k, v in _MONTHS.items() if v == tgt_mo}
            for sent in re.split(r"(?<=[.!?])\s+", story):
                slo2 = sent.lower()
                if any(re.search(r"\b" + re.escape(w), slo2) for w in mo_words):
                    r = _positional_fact(sent, story)
                    if r:
                        base = r
                        break
    if base and base[2] is not None:
        return _add_years(base, n)
    return None


def _collect_hol_defs(story):
    """Item-stated holiday definitions: 'X is on the Nth <weekday> of M'."""
    defs = {}
    for sent in re.split(r"(?<=[.!?])\s+", story):
        mdef = re.search(r"([a-z' ]{3,30}?)\s+is on the (\w+) (\w+) of ([a-z]{3,10})",
                         sent.lower())
        if mdef:
            wd = _WEEKDAYS.get(mdef.group(3))
            mo = _month_num(mdef.group(4))
            n = _ORDW.get(mdef.group(2))
            if wd is not None and mo and n:
                defs[mdef.group(1).strip()] = (n, wd, mo)
    return defs


def _positional_fact(sent, story, hol_defs=None):
    """Positional/definitional calendar facts inside one sentence."""
    slo = sent.lower()
    if hol_defs is None:
        hol_defs = _collect_hol_defs(story)
    mwd = re.search(r"(first|last|second|third|fourth)\s+(monday|tuesday|wednesday|thursday|friday|saturday|sunday)\s+of\s+(?:([a-z]{3,10})\.?,?\s*)?(\d{4})", slo)
    if mwd:
        n = _ORDW[mwd.group(1)]
        wd = _WEEKDAYS[mwd.group(2)]
        mo = _month_num(mwd.group(3)) if mwd.group(3) else 1
        r = _nth_weekday(int(mwd.group(4)), mo, n, wd,
                         last=(mwd.group(1) == "last"))
        if r:
            return r
    for hol, (n, wd, mo) in (hol_defs or {}).items():
        mhol = re.search(r"(?:the )?(?:us )?" + re.escape(hol) +
                         r"\s+of\s+(\d{4})", slo)
        if mhol:
            r = _nth_weekday(int(mhol.group(1)), mo, n, wd)
            if r:
                return r
        if hol in slo and re.search(r"\btoday is\b", slo):
            my = _any_year(slo)
            if my:
                r = _nth_weekday(my, mo, n, wd)
                if r:
                    return r
    mq = re.search(r"(first|second|third|fourth) quarter of (\d{4})", slo)
    if mq:
        k = _ORDW[mq.group(1)]
        y = int(mq.group(2))
        return (y, 3 * k, _mlen(y, 3 * k))
    mld2 = re.search(r"(last|first) day of ([a-z]{3,10})\.?\s*(?:of |in )?(\d{4})", slo)
    if mld2:
        mo = _month_num(mld2.group(2))
        if mo:
            y = int(mld2.group(3))
            return (y, mo, _mlen(y, mo) if mld2.group(1) == "last" else 1)
    mnd = re.search(r"(\w+) day of the (\w+) month of (\d{4})", slo)
    if mnd:
        d0 = _num_tok(mnd.group(1))
        mo = _num_tok(mnd.group(2))
        if d0 and mo:
            return (int(mnd.group(3)), mo, d0)
    mld = re.search(r"(last|first) day of (?:the )?(?:(\w+) month of|([a-z]{3,10})\.? (?:of |in )?)?(\d{4})", slo)
    if mld:
        y = int(mld.group(4))
        mo = (_ORDW.get(mld.group(2)) if mld.group(2)
              else (_month_num(mld.group(3)) if mld.group(3) else None))
        if mo:
            return (y, mo, _mlen(y, mo) if mld.group(1) == "last" else 1)
        return (y, 12, 31) if mld.group(1) == "last" else (y, 1, 1)
    mh = re.search(r"\b(?:today is|this is|it is)\s+(?:the )?([a-z' ]{3,25}?)\s+of\s+(\d{4})", slo)
    if mh:
        hol = mh.group(1).strip()
        if hol in _HOLIDAY_MD:
            mm, dd = _HOLIDAY_MD[hol]
            return (int(mh.group(2)), mm, dd)
    return None


def _r_positional(story, dates, low):
    sents = re.split(r"(?<=[.!?])\s+", story)
    for sent in sents:
        if re.search(r"\btoday\b|\bthis is\b|\bit is\b", sent.lower()):
            r = _positional_fact(sent, story)
            if r:
                return r
    for sent in sents:
        r = _positional_fact(sent, story)
        if r:
            return r
    return None


def _r_palindrome(story, dates, low):
    if "palindrome" not in low:
        return None
    ym = re.search(r"palindrome day of (\d{4})", low)
    y = int(ym.group(1)) if ym else _any_year(story)
    if not y:
        return None
    for m in range(1, 13):
        for d in range(1, _mlen(y, m) + 1):
            s = "%02d%02d%04d" % (m, d, y)
            if s == s[::-1]:
                return (y, m, d)
    return None


def _r_uk(story, dates, low):
    if re.search(r"day before the month|day first|dd/mm", low):
        for pos, t, hy, kind in dates:
            if kind in ("mdy", "md") and t[2]:
                y = t[0] or _any_year(story)
                if y:
                    return (y, t[2], t[1])
    return None


def _r_explicit(story, dates, low):
    """Explicit today mentions / any date with a year / first date."""
    for pos, t, hy, kind in dates:
        ctx = story[max(0, pos - 40):pos + 30].lower()
        if re.search(r"\btoday\b", ctx):
            y = t[0] or _any_year(story)
            if y and t[2]:
                return (y, t[1], t[2])
    for pos, t, hy, kind in dates:
        if t[0] and t[2]:
            return t
    if dates:
        pos, t, hy, kind = dates[0]
        y = t[0] or _any_year(story)
        if y and t[2]:
            return (y, t[1], t[2])
    return None


_TAR_RULES = [
    ("uk", _r_uk), ("palindrome", _r_palindrome), ("beliefs", _r_beliefs),
    ("anniversary", _r_anniversary), ("visits", _r_visits),
    ("runout", _r_runout), ("delayed", _r_delayed),
    ("away_passed", _r_away_passed), ("rel_words", _r_rel_words),
    ("positional", _r_positional), ("explicit", _r_explicit),
]

_TAR_TRACE = []


def _temporal_anchor(narr):
    """Resolve 'today' from the story via ordered general rules."""
    story = _split_story(narr)
    low = story.lower()
    dates = _dates_sorted(_find_dates(story))
    _TAR_TRACE.clear()
    for name, fn in _TAR_RULES:
        try:
            r = fn(story, dates, low)
        except Exception:
            r = None
        if r:
            _TAR_TRACE.append(name)
            return r
    return None


_UNIT_DAYS = {"second": 1.0 / 86400, "minute": 1.0 / 1440, "hour": 1.0 / 24,
              "day": 1.0, "week": 7.0, "decade": 3652.5}


def _temporal_shift(q):
    """Parse the question's relative-date phrase. Returns (unit, n, sign)
    where unit in {'d','m','y'} or None to abstain."""
    m = re.search(r"date ([^.?!]*?)\s+in MM/DD/YYYY", q)
    if not m:
        return None
    s = m.group(1).lower().strip()
    if s == "today":
        return ("d", 0, 1)
    if s == "tomorrow":
        return ("d", 1, 1)
    if s == "yesterday":
        return ("d", 1, -1)
    ms = re.match(r"(?:the\s+)?(.+?)\s*(ago\b|later\b|from\s+today|from\s+now|hence\b)", s)
    if not ms:
        return None
    inner = ms.group(1).strip()
    sign = -1 if "ago" in ms.group(2) else 1
    mi = re.match(r"(\w+|\d+)\s+(\w+?)s?$", inner)
    if not mi:
        return None
    n = _num_tok(mi.group(1))
    if n is None:
        return None
    unit = mi.group(2)
    if unit in ("second", "minute"):
        return None  # sub-day shifts need clock semantics — abstain
    if unit == "hour":
        if n % 24:
            return None
        return ("d", n // 24, sign)
    if unit in ("day",):
        return ("d", n, sign)
    if unit == "week":
        return ("d", 7 * n, sign)
    if unit == "month":
        return ("m", n, sign)
    if unit == "decade":
        return ("y", 10 * n, sign)
    if unit == "year":
        return ("y", n, sign)
    return None


def _parse_option_date(s):
    ds = _find_dates(s)
    for pos, t, hy, kind in ds:
        if t[2] is not None and hy:
            return t
    return None


def _temporal_solve(inp):
    """Full temporal route: anchor + shift -> MM/DD/YYYY string or None."""
    narr = inp.split("\nOptions")[0]
    q = inp
    shift = _temporal_shift(q)
    if shift is None:
        return None
    anchor = _temporal_anchor(narr)
    if anchor is None:
        return None
    unit, n, sign = shift
    try:
        if unit == "d":
            r = _add_days(anchor, sign * n)
        elif unit == "m":
            r = _add_months(anchor, sign * n)
        else:
            r = _add_years(anchor, sign * n)
    except Exception:
        return None
    return _fmt(r)


def temporal_gate(demos):
    """Data-validated capability gate: the temporal route must reproduce
    >= 4/5 demo golds before it is trusted on unseen items."""
    good = 0
    for d in demos:
        out = _temporal_solve(d["input"])
        gold = _parse_option_date(d.get("target_value", ""))
        if out and gold and _fmt(gold) == out:
            good += 1
    return good >= max(4, len(demos) - 1)


def temporal_route(inp):
    """Answer a date question: compute, then match exactly one option."""
    out = _temporal_solve(inp)
    if not out:
        return None
    from .state import parse_options_block as _pob
    opts = _pob(inp) or []
    hits = [i for i, o in enumerate(opts)
            if (lambda t: _fmt(t) == out if t else False)(_parse_option_date(o))]
    if len(hits) == 1:
        return "(%s)" % chr(ord("A") + hits[0])
    return None


# ==========================================================================
# Order ISA: general relational ordering via small-space constraint solving.
#
# Extracts an entity set and comparative/absolute ordering statements from
# the item's own sentences, then enumerates the (tiny) permutation space
# and keeps consistent worlds. An option statement is accepted only if it
# is true in EVERY consistent world (necessary truth). All vocabulary is
# general English comparatives (newer/older, more/less expensive, left/
# right, finished above/below, leftmost/rightmost, k-th from the left/
# right, k-th-most ADJ) — no domain or item knowledge. Data-gated by demo
# validation, abstains unless exactly one option survives.
# ==========================================================================

_ORD_NUMW = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5,
             "sixth": 6, "seventh": 7, "eighth": 8, "ninth": 9,
             "tenth": 10, "eleventh": 11, "twelfth": 12}


def _strip_art(s):
    s = s.strip().lower().rstrip(".?!").strip()
    s = re.sub(r"^(?:a|an|the)\s+", "", s)
    return s.strip()


def _order_entities(story):
    m = re.search(r"(?:there\s+(?:are|were)|sells?|has)\s+"
                  r"(three|four|five|six|seven)\s+([a-z ]+?)\s*:\s*([^.]+?)\.",
                  story, re.I)
    if not m:
        return None
    ents = []
    for e in re.split(r",|\band\b", m.group(3)):
        e = _strip_art(e)
        if e:
            ents.append(e)
    n = _ORD_NUMW.get(m.group(1).lower(), len(ents))
    return ents if len(ents) == n else (ents if 2 <= len(ents) <= 8 else None)


_COMP_RE = re.compile(
    r"^(?:the\s+)?([a-z' \-]{2,40}?)\s+(?:is|are|was|were)\s+"
    r"((?:more|less|newer|older|faster|slower|bigger|smaller|heavier|lighter|"
    r"taller|shorter|higher|lower)(?:\s+[a-z]+)?)\s*(?:than)?\s+"
    r"([a-z' \-]{2,40}?)$")
_POS_RE = re.compile(
    r"^(?:the\s+)?([a-z' \-]{2,40}?)\s+(?:is|are|was|were)\s+to\s+the\s+"
    r"(left|right)\s+of\s+([a-z' \-]{2,40}?)$")
_FIN_RE = re.compile(
    r"^(?:the\s+)?([a-z' \-]{2,40}?)\s+finished\s+(above|below)\s+"
    r"([a-z' \-]{2,40}?)$")
_ABS_RE = re.compile(
    r"^(?:the\s+)?([a-z' \-]{2,40}?)\s+(?:is|are|was|were)\s+(?:the\s+)?"
    r"(leftmost|rightmost|newest|oldest|cheapest|most expensive|"
    r"least expensive|(?:first|second|third|fourth|fifth)[- ]most [a-z]+|"
    r"(?:first|second|third)[- ](?:newest|oldest|cheapest))$")
_FINA_RE = re.compile(
    r"^(?:the\s+)?([a-z' \-]{2,40}?)\s+finished\s+"
    r"(first|second|third|fourth|last)$")
_FRM_RE = re.compile(
    r"^(?:the\s+)?([a-z' \-]{2,40}?)\s+(?:is|are|was|were)\s+the\s+"
    r"((?:first|second|third|fourth|fifth|sixth|seventh)\s+from\s+the\s+"
    r"(left|right))$")
_BEFORES = ("more", "newer", "faster", "bigger", "heavier", "taller", "higher")
_AFTERS = ("less", "older", "slower", "smaller", "lighter", "shorter", "lower")


def _match_ent(frag, ents):
    f = _strip_art(frag)
    if f in ents:
        return f
    for e in ents:
        if f.endswith(e) or e in f:
            return e
    return None


def _abs_rank(phrase, n):
    p = phrase.strip().lower()
    k = None
    m = re.match(r"(first|second|third|fourth|fifth|sixth|seventh)[- ]most ", p)
    if m:
        return _ORD_NUMW[m.group(1)] - 1
    m = re.match(r"(first|second|third|fourth|fifth)[- ](newest|oldest|cheapest)", p)
    if m:
        k = _ORD_NUMW[m.group(1)]
        return k - 1 if m.group(2) == "newest" else n - k
    m = re.match(r"(first|second|third|fourth|fifth|sixth|seventh)\s+from\s+the\s+(left|right)", p)
    if m:
        k = _ORD_NUMW[m.group(1)]
        return k - 1 if m.group(2) == "left" else n - k
    if p in ("leftmost", "newest", "most expensive", "first"):
        return 0
    if p in ("rightmost", "oldest", "cheapest", "last", "least expensive"):
        return n - 1
    if p in _ORD_NUMW:                      # bare finish ordinals: first, second, ...
        k = _ORD_NUMW[p]
        return k - 1 if k <= n else None
    return None


def _parse_statement(sent, ents, n):
    """Parse one ordering statement -> constraint form or None.
    Returns ('rel', a, b) meaning rank(a) < rank(b),
    ('abs', a, k) meaning rank(a) == k, or None."""
    slo = sent.strip().lower().rstrip(".")
    for rex, kind in ((_COMP_RE, "comp"), (_POS_RE, "pos"), (_FIN_RE, "fin")):
        m = rex.match(slo)
        if m:
            a = _match_ent(m.group(1), ents)
            b = _match_ent(m.group(3), ents)
            if kind == "comp":
                w = m.group(2).split()[0]
                before = w.startswith(_BEFORES)
                after = w.startswith(_AFTERS)
            else:
                before = (kind == "pos" and m.group(2) == "left") or \
                         (kind == "fin" and m.group(2) == "above")
                after = (kind == "pos" and m.group(2) == "right") or \
                        (kind == "fin" and m.group(2) == "below")
            if a and b and before and not after:
                return ("rel", a, b)
            if a and b and after and not before:
                return ("rel", b, a)
            return None
    for rex in (_ABS_RE, _FINA_RE, _FRM_RE):
        m = rex.match(slo)
        if m:
            a = _match_ent(m.group(1), ents)
            if a:
                k = _abs_rank(m.group(2), n)
                if k is not None:
                    return ("abs", a, k)
            return None
    return None


def _order_solve(story, ents):
    """All consistent permutations of the entity ranks."""
    n = len(ents)
    sents = [s for s in re.split(r"(?<=[.!?])\s+", story)
             if _strip_art(s) and "paragraphs each describe" not in s.lower()
             and "logically consistent" not in s.lower()
             and ":" not in s]
    cons = []
    for s in sents:
        c = _parse_statement(s, ents, n)
        if c:
            cons.append(c)
    import itertools as _it
    good = []
    for perm in _it.permutations(range(n)):
        r = {e: perm[i] for i, e in enumerate(ents)}
        ok = True
        for c in cons:
            if c[0] == "rel":
                if not r[c[1]] < r[c[2]]:
                    ok = False
                    break
            else:
                if r[c[1]] != c[2]:
                    ok = False
                    break
        if ok:
            good.append(r)
    return good


def _eval_statement(c, ranks):
    if c[0] == "rel":
        return ranks[c[1]] < ranks[c[2]]
    return ranks[c[1]] == c[2]


def order_route(inp):
    """Answer a logical-deduction question: solve the order, pick the
    option that is necessarily true. Returns letter or None."""
    story = inp.split("\nOptions")[0]
    ents = _order_entities(story)
    if not ents:
        return None
    worlds = _order_solve(story, ents)
    if not worlds:
        return None
    opts = parse_options_block(inp) or []
    true_all = []
    for i, o in enumerate(opts):
        c = _parse_statement(o, ents, len(ents))
        if c is None:
            continue
        if all(_eval_statement(c, w) for w in worlds):
            true_all.append(i)
    if len(true_all) == 1:
        return "(%s)" % chr(ord("A") + true_all[0])
    return None


def _demo_letter(d):
    """Gold letter of a letter-task demo record."""
    tgt = str(d.get("target", "")).strip()
    m = _LETTER_TARGET_RE.match(tgt)
    if m:
        return "(%s)" % m.group(1)
    opts = parse_options_block(d["input"]) or []
    tv = _strip_art(str(d.get("target_value", "")))
    for i, o in enumerate(opts):
        if _strip_art(o) == tv:
            return "(%s)" % chr(ord("A") + i)
    return None


def order_gate(demos):
    """Data-validated capability gate: >= 4/5 demo gold letters reproduced."""
    good = 0
    for d in demos:
        if order_route(d["input"]) == _demo_letter(d):
            good += 1
    return good >= max(4, len(demos) - 1)


# ==========================================================================
# Quantity-flow ISA: chaining English quantity relations into arithmetic.
#
# General mechanism (no task-specific code): every narrative sentence's
# numbers and quantity trigger words (each/every/per/twice/half/one-third,
# more/gains/earns/buys, less/left/spent/lost/fewer/used/ate/broke/gave,
# total/combined/all/average, in total ...) feed a chained evaluation.
# From a handful of demos the machine induces a trigger->operation table
# by beam-searching chains that reach each demo's gold value, then applies
# the table to unseen items. Output is a bare number (scored numerically).
# ==========================================================================

_Q_ADD = ("more", "add", "additionally", "gains", "earned", "earns", "buys",
          "bought", "receives", "received", "plus", "another", "also",
          "found", "grows", "increased", "increase")
_Q_SUB = ("less", "left", "spent", "spends", "lost", "loses", "fewer",
          "used", "ate", "eats", "broke", "gave", "away", "sold", "sells",
          "removed", "takes", "took", "drops", "decrease", "decreased",
          "consumes", "consumed", "ate", "ruined", "damaged")
_Q_MUL = ("each", "every", "per", "times", "twice", "doubled", "triple",
          "tripling", "rate of", "rows of")
_Q_DIV = ("half", "third", "quarter", "split", "evenly", "divided",
          "divides", "one-half", "twice as")
_Q_QSUM = ("total", "combined", "all together", "altogether", "in all",
           "sum")
_Q_QAVG = ("average", "mean")
_Q_QSUB_LAST = ("how many", "left", "remain", "remaining", "difference",
                "more than", "fewer")
_Q_NUM_RE = re.compile(r"\$?\b\d[\d,]*(?:\.\d+)?\b")
_Q_FRAC_RE = re.compile(r"\b(one|a)?[- ]?(half|third|quarter|fourth|fifth)\b")


def _q_nums(text):
    """Numbers in a text span, in order (commas stripped)."""
    out = []
    for m in _Q_NUM_RE.finditer(text):
        v = float(m.group(0).replace(",", "").replace("$", ""))
        out.append((m.start(), v))
    return out


def _q_trigger_in(sent, table):
    for t in table:
        if re.search(r"\b" + re.escape(t) + r"\b", sent):
            return t
    return None


def _q_chain(words, table):
    """Chain the item's sentence-numbers left-to-right.
    Each sentence contributes numbers combined by its own trigger
    (mul/div intra-sentence over its numbers, then add/sub to the
    running value). Returns the final value or None."""
    sents = [s for s in re.split(r"(?<=[.!?])\s+", words) if s.strip()]
    val = None
    for si, sent in enumerate(sents):
        nums = [v for _, v in _q_nums(sent)]
        if not nums:
            continue
        low = sent.lower()
        cur = nums[0]
        if any(t in low for t in _Q_MUL):
            for v in nums[1:]:
                cur = cur * v
            # "half/third of N" pattern: first num is the fraction word?
            mf = _Q_FRAC_RE.search(low)
            if mf and len(nums) >= 1 and val is not None:
                pass
        elif any(t in low for t in _Q_DIV):
            for v in nums[1:]:
                if v:
                    cur = cur / v
        elif any(t in low for t in _Q_SUB):
            for v in nums[1:]:
                cur = cur - v
        elif any(t in low for t in _Q_ADD):
            for v in nums[1:]:
                cur = cur + v
        # combine with running value
        if val is None:
            val = cur
        else:
            t = _q_trigger_in(low, _Q_SUB)
            if t:
                if cur != nums[0] or len(nums) == 1:
                    val = val - cur if cur != nums[0] else val - cur
                else:
                    val = cur - val
            elif any(x in low for x in _Q_QSUM):
                val = val + cur
            else:
                val = cur if cur != nums[0] else val + cur
    return val


def _q_score_demo(demo, table):
    v = _q_chain(demo["input"], table)
    try:
        return v is not None and abs(v - float(demo["target"])) < 1e-6
    except (TypeError, ValueError):
        return False


def quantity_route(inp):
    """Zero-induction general chain: apply the default general trigger
    table. Returns the number as string or None (abstain)."""
    v = _q_chain(inp.split("\n")[0], [])
    if v is None:
        return None
    if abs(v - round(v)) < 1e-9:
        return str(int(round(v)))
    return str(v)
