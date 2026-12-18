"""
WEFT induction orchestrator (iteration 3): merges the original Loom search
(beam + phased enumeration + refinement + decision lists) with the Stateful
Loom searches (stack_eval / stack_scan / map fold / repeat / sentence-edit)
under the single MDL objective. Also extends the machine ISA with the new
generic ops (idempotent).

Gating is domain-agnostic: the stateful sub-searches fire on *statistics of
the demonstration data* (symbol-token density, bracket density, target and
input size), never on task identity.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

from . import loom
from .loom import Solution, ConstPool
from .state import (OPS_EXTRA, _symbol_density, _bracket_density,
                    induce_stack_eval, induce_stack_scan, induce_map_fold,
                    induce_rep_tree, induce_sent_apply)

# extend the ISA with the state-machine ops (idempotent at import time)
for _name, _fn in OPS_EXTRA.items():
    if _name not in loom.OPS:
        loom.OPS[_name] = _fn


def _value_match(pred: str, tgt: str) -> bool:
    """Deployment-semantics matcher for option-value targets: normalized
    equality or unique-side containment (handles article/period drift)."""
    a = " ".join(str(pred).split()).strip(" .").lower()
    b = " ".join(str(tgt).split()).strip(" .").lower()
    if not a:
        return False
    return a == b or b in a or a in b


def _stateful_search(demos: List[Tuple[str, str]], pool: ConstPool,
                     match_fn=None) -> Optional[Solution]:
    if not demos:
        return None
    sols: List[Solution] = []
    sd = _symbol_density(demos)
    bd = _bracket_density(demos)
    max_tgt = max(len(str(t)) for _, t in demos)
    max_inp = max(len(i) for i, _ in demos)

    if sd >= 0.25:                       # symbolic-token demos (e.g. infix)
        s = induce_stack_eval(demos, pool)
        if s is not None:
            sols.append(s)
    if bd >= 0.2:                        # bracket-structured demos
        s = induce_stack_scan(demos, pool)
        if s is not None:
            sols.append(s)
    if max_tgt < 120 and max_inp < 1200:  # short transductions
        s = induce_map_fold(demos, pool, match_fn=match_fn)
        if s is not None:
            sols.append(s)
        # repeat / edit families: generated-text targets (multi-word),
        # not single option-letters or numbers
        mean_words = (sum(len(str(t).split()) for _, t in demos) /
                      max(len(demos), 1))
        if max_tgt < 200 and mean_words >= 3:
            s = induce_rep_tree(demos, pool)
            if s is not None:
                sols.append(s)
    if max_tgt < 2000 and max_inp < 6000:  # sentence-scoped text edits
        s = induce_sent_apply(demos, pool)
        if s is not None:
            sols.append(s)
    if not sols:
        return None
    return max(sols, key=lambda s: (s.coverage, -s.cost))


def induce_full(demos: List[Tuple[str, str]], depth: int = 6,
                beam: int = 128, cost_fn=None,
                match_fn=None) -> Optional[Solution]:
    """The machine's single entry point: MDL over all induction families."""
    sol = loom.induce(demos, depth=depth, beam=beam, cost_fn=cost_fn)
    pool = ConstPool(demos, cost_fn=cost_fn)
    s2 = _stateful_search(demos, pool, match_fn=match_fn)
    if s2 is not None and (sol is None or
                           (s2.coverage, -s2.cost) > (sol.coverage, -sol.cost)):
        sol = s2
    return sol
