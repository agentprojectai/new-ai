# Independent AI research — phase 1 brainstorming

Status: hypotheses and questions only. Nothing in this file is an empirical
result or a claim that a new paradigm has been discovered.

## Constraints that shape the search

- Final capabilities must come from general learning on raw data; no
  task-specific parsers, symbolic calculators, or hand-written solvers.
- Final evaluation must use external datasets (BBH, MMLU-Redux, GSM8K,
  BIG-bench), never a self-written toy benchmark as the final judge.
- The target compute boundary is free GitHub Actions ARM64 CPU. Any GPU
  result is exploratory and cannot satisfy the physical constraint.
- MiniCPM5-2B must be profiled independently before claiming a speed,
  memory, or intelligence advantage.

## Questions for the first five hours

1. What is the smallest general state-transition representation that can
   acquire reasoning behavior without assuming a standard neural layer?
2. Can the learning rule itself be evolved, rather than only weights or
   graph topology, under a strict memory and energy budget?
3. What would count as a genuinely domain-general capability rather than
   a solver hidden inside an evaluation task?
4. Which external datasets can provide decisive, reproducible evidence?

## Speculative directions to investigate (not adopted)

- **Learned dynamical operator fields:** evolution searches for general
  local update rules and their composition, with capabilities emerging
  from raw sequences. Falsify if performance requires task-specific rules.
- **Self-organizing memory dynamics:** learn what to retain, erase, and
  reuse as part of one general learning process. Falsify if memory is
  manually designed around individual tasks.
- **Energy-aware program induction:** make computation cost part of the
  evolutionary objective and search for compact general transition
  programs. Falsify if the search cannot scale on ARM64 CPU.
- **Cross-domain invariant discovery:** seek invariants that transfer
  across external reasoning datasets without task-specific labels or
  hand-coded features. Falsify if gains do not transfer.

## Phase plan

- Hours 0–5: brainstorming, first-principles analysis, and hypothesis
  selection. No iterative model tests.
- Hours 5–7: focused web research on MiniCPM5-2B, efficient architectures,
  and the required external evaluation sources.
- Hours 7–8: only if the earlier phases are complete, choose the smallest
  falsifiable experiment, pre-register metrics, and preserve raw logs.

A direction is rejected unless it produces reproducible external-benchmark
evidence and measured speed/memory results under the stated constraints.
