# RESEARCH RADIANT — cross-domain idea generation pass (2026-12-21 evening)

Protocol: generate FIRST (this document), search for prior art SECOND
(batches 10+ in V2_IDEAS.md), keep only non-existing ideas, then test
small-scale. Every idea names (a) the foreign domain it is imported
from, (b) the core beef it attacks — data starvation, context tax,
agentic failure, ARM efficiency, small-model intelligence — and
(c) my prior on novelty (must be confirmed by search).

## The five beefs (fixed targets)

1. **Data starvation**: 204 MB raw code vs billions used by the bar model.
2. **Context tax**: byte sequences are ~4× longer; attention O(T²) hurts twice.
3. **Agentic failure**: E6 0/164, E7 0/3 — no API knowledge, no instruction format, repetition collapse.
4. **ARM efficiency**: Snapdragon 460 CPU; decode must be fast; ≤400 MB total.
5. **Small-model intelligence**: 10–100M params must behave smart, not pattern-repeat.

---

## Group A — compute allocation (beef 4: ARM efficiency)

### A1. Entropy-Gated Cascade ("laminar vs turbulent bytes")
- **Source**: CPU branch prediction / speculative pipelines; fluid dynamics
  (laminar flow needs no correction); Veritate's measured byte-entropy
  distribution (64 % of positions < 1 bit, top 36 % hold 80 % of uncertainty).
- **Mechanism**: a 2-layer "fast lane" runs first; its own max-probability
  gates whether the remaining layers run for this byte. Train with
  stochastic lane-dropping so both exits stay calibrated. Expected decode
  cost ≈ 0.65·fast + 0.35·full with (hopefully) no quality loss.
- **Beef**: 4 directly.
- **Novelty prior**: adaptive early-exit decoding almost surely exists
  (CALM, confidence-adaptive LM). Expect STRUCK as claimed novelty;
  possibly adoptable as engineering if it wins.

### A2. State-Keyed Specialist Routing (structural MoE)
- **Source**: mainframe channel controllers / network QoS — cheap
  deterministic state classifiers dispatch to specialists; also compiler
  lexer states (in-string, in-comment, indent depth).
- **Mechanism**: a single generic byte-scan (whitespace/quote/bracket
  counters — statistics, not a solver) produces a context-state id; a
  router sends each byte to one of K specialist FFN blocks (shared
  attention). Prior knowledge about code STRUCTURE enters as bias without
  spending data.
- **Beef**: 1, 3, 5 (inductive bias substitutes for missing data).
- **Novelty prior**: syntax/structure-routed transformers may exist
  ("structure-aware MoE for code"). NEEDS SEARCH.

### A3. Stochastic/Bipolar Arithmetic Deployment Core
- **Source**: stochastic computing (multiplication = AND of random
  bitstreams), Ising machines, DSP saturating arithmetic.
- **Mechanism**: inference-only: activations quantized to bit-serial
  streams, multiply-accumulate = popcount/XNOR (NEON has vcnt). Training
  unchanged in fp32.
- **Beef**: 4.
- **Novelty prior**: BitNet family already owns low-bit inference;
  stochastic NNs are old. Expect STRUCK (deployment variant of known
  ideas).

## Group B — representation & memory (beefs 2, 3)

### B1. Hyperdimensional Agent Workspace (HDC)
- **Source**: Kanerva/Plate hyperdimensional computing — binding
  (elementwise multiply), bundling (majority), unbinding for associative
  recall in fixed ~3000-dim bipolar vectors; used for analogy and
  one-shot learning outside deep learning.
- **Mechanism**: byte LM + a fixed hypervector store: each agentic turn
  binds (task, attempt, error-signature) into the workspace; the next
  prompt is assembled from unbound summaries instead of raw history.
  Multi-turn context becomes O(1) instead of O(turns) — directly attacks
  E7-style context truncation; retrieval is popcount-fast on ARM.
- **Beef**: 2, 3, 4.
- **Novelty prior**: HDC hybrids with transformers have appeared
  ("hypermemory", HDC-LLM papers?). NEEDS SEARCH.

### B2. Prototype Attention (compressed global memory)
- **Source**: vector/product quantization in ANN search; residual
  quantization; codebook methods in audio (VQ-VAE).
- **Mechanism**: instead of attending over all T history rows, compress
  history into K ≪ T prototype slots (online VQ of K/V rows); attention
  reads prototypes + a small recent window. Kills the context tax's
  quadratic term.
- **Beef**: 2, 4.
- **Novelty prior**: quantized memory for transformers exists
  (VQ-memory, landmark/clustered attention — likely STRUCK).

### B3. Complementary Learning Systems (fast episodic + slow weights)
- **Source**: McClelland hippocampus/neocortex — one system stores
  episodes instantly, the other extracts statistics slowly.
- **Mechanism**: gradient LM + immediate-write exemplar index over raw
  windows; predictions log-linearly mixed. Rare API snippets are never
  forgotten; in-context examples behave like episodic recall.
- **Beef**: 1, 3.
- **Novelty prior**: this is essentially kNN-LM (Khandelwal 2020) +
  memory-augmented nets. Expect STRUCK.

### B4. Pushdown Discipline for Code Scopes
- **Source**: parsing theory — code is generated by a pushdown
  automaton (scopes nest).
- **Mechanism**: learned differentiable stack whose top-of-stack state
  conditions the next bytes; scope-exit pops are learned, not counted.
- **Beef**: 3, 5 (structure prior).
- **Novelty prior**: differentiable stacks/pushdown nets (Graves 2014,
  neural PCFGs) exist. Expect STRUCK.

## Group C — learning signal (beef 1: data starvation)

### C1. Multi-Scale Consistency Training (renormalization-group idea)
- **Source**: renormalization group in physics — the same system must
  look self-similar under coarse-graining; wavelet multiresolution
  analysis.
- **Mechanism**: one model predicts next-byte, next-4-byte and
  next-16-byte distributions simultaneously; a consistency term ties
  them (pooled fine ≈ coarse, KL both directions). All labels come for
  free from raw data. Hypothesis: under data starvation this is extra
  supervision that also teaches long-range structure — and our convar
  head already predicts groups, so the plumbing exists.
- **Beef**: 1, 5.
- **Novelty prior**: architectural multi-scale exists (MegaByte/BLT —
  struck); CONSISTENCY-TIED objectives across scales for byte LMs are
  less obvious. NEEDS SEARCH (strongest candidate in this group).

### C2. Online Hard-Example Curriculum (loss-proportional sampling)
- **Source**: curriculum learning, focal loss, OHEM — sample windows
  with probability ∝ the model's current loss on them.
- **Mechanism**: a shadow pass estimates per-region loss; batches
  re-weight toward high-loss regions of the 204 MB corpus.
- **Beef**: 1.
- **Novelty prior**: hard-example mining and perplexity-based data
  selection are thoroughly occupied. STRUCK as novelty; possible
  engineering trial.

### C3. Structural Auxiliary Targets (indent depth, delimiter balance)
- **Source**: program verification / abstract interpretation — cheap
  static properties of source text.
- **Mechanism**: auxiliary heads predict indent-depth deltas and
  bracket balance of the next bytes (labels: generic byte counters,
  nothing task-specific). Forces internal state to track program
  structure.
- **Beef**: 3, 5.
- **Novelty prior**: structural objectives for code models exist in
  some form (search: "structural auxiliary loss code language model").
  NEEDS SEARCH.

### C4. Context-Tree Weighting Backbone + Neural Residual
- **Source**: classical compression — CTW/PPM achieve provably optimal
  finite-order prediction with zero gradient training; PAQ mixes many
  context models.
- **Mechanism**: order-0..4 count models (weightless, online, free)
  provide a log-probability prior; the neural model learns only the
  RESIDUAL (its loss target becomes the count-prior-corrected
  distribution). Cold-start quality jumps before any training.
- **Beef**: 1, 4 (counts are O(1) and free).
- **Novelty prior**: hybrid statistical+neural LMs = decades old
  interpolation. Expect STRUCK in pure form; residual-target twist is
  thin.

## Group D — training systems (beef: training-server limitation)

### D1. Depth-Sharded20-VM Training with Synthetic Gradients
- **Source**: Decoupled Neural Interfaces (Jaderberg 2016), pipeline
  parallelism (GPipe), optimistic/pipelined backprop.
- **Mechanism**: instead of data-sharding (done — FedAvg exists), shard
  DEPTH: each VM owns a layer-group, trains locally, and exchanges only
  synthetic gradient predictions at boundaries. One model, 20× deeper
  than any single VM could finish, trained in the same wall time.
- **Beef**: the compute limitation head-on; enables the bigger models
  the ≤400 MB budget allows.
- **Novelty prior**: components all exist (DNI, pipeline). The
  contribution would be the SYSTEM + the empirical question "does it
  work for byte-LMs on CPU collectives" — engineering-of-existing-
  science. Candidate for system paper, NOT architectural claim.

### D2. Evaluation Sharding (20-VM eval)
- **Source**: map-reduce.
- **Mechanism**: E6's 164 tasks split across 20 matrix jobs (offset
  ranges), merged by the collector. Eval wall time ÷ 20. Also E7 task
  fan-out via `--tasks`.
- **Beef**: iteration speed (step 5 of the 7-step loop).
- **Novelty**: pure engineering, no claim — but directly uses the 20-VM
  potential the user demands. BUILD THIS.

## Group E — decode & objective (beefs 3, 5)

### E1. Iterative Refinement Decode (turbo-code style)
- **Source**: turbo codes / belief propagation — decode by repeatedly
  revising beliefs with exchanged information.
- **Mechanism**: generate a draft, then run K refinement passes where
  each position re-scores itself conditioned on the draft (masked
  bidirectional polish). Discrete diffusion LMs own the general idea.
- **Novelty prior**: discrete diffusion / iterative refinement LMs
  exist (RADD/SEDD). Expect STRUCK.

### E2. Predictive-Coding Error-Only Forward Pass
- **Source**: Rao–Ballard cortical microcircuits — layers predict
  upward, only prediction errors propagate.
- **Mechanism**: each layer predicts the next layer's input; upward
  messages are residuals; inference can stop early (anytime output).
- **Novelty prior**: predictive-coding networks exist; PC-transformers
  published. Likely STRUCK as mechanism.

### E3. Verification-Guided Byte Scheduling inside the model
- **Source**: constraint programming — spend search where constraints
  are tight.
- **Mechanism**: an internal head marks bytes that must satisfy
  hard constraints (delimiter match); those get extra refinement
  compute (re-scoring with more layers) while free bytes pass through.
- **Novelty prior**: overlaps A1 (confidence gating) + constrained
  decoding (occupied). Likely STRUCK.

## Summary of search targets (ordered by my prior excitement)

1. **C1 multi-scale consistency objective** — best shot at a real
   architectural claim; plumbing already exists (convar group head).
2. **B1 HDC agent workspace** — attacks E7 context growth with a
   completely foreign formalism; if no byte-LM+HDC paper exists, this is
   ours.
3. **A2 state-keyed specialist routing** — generic structural features
   as MoE keys; if not occupied for code LMs, strong candidate.
4. **D1 depth-sharded synthetic-gradient training** — system
   contribution enabling deep models on 20 VMs.
5. **D2 eval sharding** — build regardless (engineering).
6. A1/B2/B3/B4/C2/C3/C4/E1/E2 — expect strikes; confirm honestly.

## Known inefficiencies in our current model (to fix, independent of novelty)

- I1: JS decode ~9–12 tok/s (naive loops, per-step allocations) —
  micro-opt + consider WASM path later.
- I2: corpus re-read + re-clamped on every training start (walk65→204 MB
  each launch) — pack once to a cached tensor file.
- I3: head not tied to input embedding (≈4 % params, small).
- I4: eval scripts don't pin OMP threads → contention when parallel
  (observed 66 s/task vs 13 s/task).
- I5: greedy decode recomputes full vocab dot-product per byte — fine at
  vocab 1209, revisit if vocab grows.
- I6: training samples windows uniformly — (cf. C2, struck as novelty,
  may still trial as engineering).
