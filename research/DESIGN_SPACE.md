# First-principles design space — hypotheses, not results

This document expands the phase-1 brainstorming. It does not claim that
any candidate is novel, superior, or empirically validated. Every candidate
must eventually be tested against external datasets and measured against
an independently profiled MiniCPM5-2B baseline.

The deeper research pass is recorded in `DEEP_THINKING.md`; it distinguishes
architecture search, learning-rule discovery, and deployment engineering.

## A. Design axes

Instead of starting with a standard model template, separate the problem
into independent choices:

1. **State representation:** continuous tensors, symbolic transition
   programs, distributed agents, or another representation discovered
   from data.
2. **Update law:** fixed by a human, learned by gradient descent, or
   selected/evolved as part of the search.
3. **Memory policy:** fixed-size buffers, adaptive retention, learned
   compression, or learned erasure.
4. **Computation schedule:** synchronous steps, event-driven updates,
   learned halting, or variable-depth computation.
5. **Objective:** next-state prediction alone, or prediction plus
   compression, memory, latency, and energy constraints.
6. **Search unit:** weights, architecture, update laws, numerical
   representation, or the learning rule itself.

The important question is not which axis sounds sophisticated, but
whether a capability emerges from general learning on raw data without a
task-specific solver.

## B. Candidate paradigms to investigate

### B1. Evolved computation laws

- **Hypothesis:** a small collection of differentiable state-update laws
  can be evolved alongside the model, allowing the learning mechanism
  itself to change under data and hardware pressure.
- **ARM rationale:** local, fixed-size state operations may avoid the
  memory growth of attention/KV-cache designs.
- **Falsification:** if fixed update laws match or beat evolved laws at
  equal external-benchmark performance and compute cost, reject this
  direction.
- **Anti-cheating control:** no hand-written task solver may be embedded
  in the genome or fitness function; synthetic tasks are only an
  evolution environment, never the final evaluation.

### B2. Learned memory algebra

- **Hypothesis:** write, read, erase, and retain operations can themselves
  be discovered as general algebraic rules rather than assumed from a
  particular published architecture.
- **ARM rationale:** a compact state representation could support long
  contexts with bounded memory.
- **Falsification:** if manually designed memory updates outperform the
  learned algebra after equal training and evaluation, reject it.
- **Required evidence:** raw-data learning curves, memory footprint,
  and external reasoning results with seeds and logs.

### B3. Energy-aware variable computation

- **Hypothesis:** a model can learn when to perform additional state
  transitions and when to stop, making computation cost part of the
  learned policy rather than a fixed architectural constant.
- **ARM/phone rationale:** fewer transitions may reduce latency and energy
  while preserving reasoning quality.
- **Falsification:** if early stopping consistently damages external
  reasoning accuracy or provides no meaningful speed/memory benefit,
  reject it.
- **Metrics:** external accuracy plus tokens/second, peak RSS, model
  bytes, and an explicitly defined compute proxy.

### B4. Joint architecture and numerical-representation evolution

- **Hypothesis:** precision, sparsity, state layout, and computation graph
  should be co-evolved instead of chosen independently by a human.
- **ARM/phone rationale:** the search can optimize the actual deployment
  constraints rather than assuming full precision is always necessary.
- **Falsification:** if fixed precision and a fixed graph match the
  co-evolved system at equal external performance, reject the added
  search complexity.
- **Required evidence:** measured ARM latency/memory, not only theoretical
  parameter counts.

### B5. Self-organizing compression as computation

- **Hypothesis:** learning a minimal sufficient state for future
  prediction may itself provide reasoning and memory efficiency, with
  compression emerging from a general rate–distortion objective.
- **Falsification:** if compression removes information needed for external
  reasoning tasks or fails to improve the compute/memory tradeoff, reject.
- **Anti-cheating control:** the objective must be domain-general and
  trained on raw data, not tuned to individual benchmark answers.

### B6. Population of generalist micro-agents

- **Hypothesis:** tiny general learners with evolved communication rules
  might solve harder problems through cooperation while remaining small
  individually.
- **ARM rationale:** the 20 runners can be used for evolution; a final
  distilled single-agent model could be tested for phone feasibility.
- **Falsification:** if communication/distillation overhead eliminates the
  benefit or no single-agent distillation survives external evaluation,
  reject.
- **Scope caution:** this is a research hypothesis, not a promise of a
  phone-ready system.

## C. Common falsification protocol

Before any candidate is called a new paradigm:

1. Profile MiniCPM5-2B independently for intelligence, speed, and memory.
2. Pre-register external datasets, splits, prompts, metrics, and seeds.
3. Train from raw data with no task-specific hardcoded solver.
4. Report raw predictions/logs and failure cases, including negative
   results.
5. Compare at equal compute and memory budgets.
6. Reject the hypothesis if it cannot decisively outperform the baseline
   or if its advantage depends on forbidden task-specific machinery.

Synthetic tasks may assist evolution only as an environment. They cannot
substitute for the required external final evaluation.
