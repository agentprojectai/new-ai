# Cross-Domain Genesis — mining unrelated fields for architectural leaps

Method (user directive, 2026-12-22): (1) list domains unrelated to AI that
I know well; (2) mine each DEEPLY for transfer mechanisms, not metaphors;
(3) collect every candidate — the failure mode to avoid is *missing* the
good one; (4) novelty-search each candidate (exists → discard); (5) survivors
enter the 7-step cycle; (6) only high-benefit candidates — each must attack
a named beef issue.

## Beef issues (candidates MUST map to one)

- **B1 capability wall**: E6 = 0/164 at every val level (AN7); byte model
  loops docstrings, never emits function bodies.
- **B2 val ≠ capability**: next-byte NLL does not predict task success.
- **B3 data breadth**: single-slice overfitting vs federated breadth (AN13);
  corpus growth finally engaged (AN9 fix).
- **B4 agentic multi-step**: E7 0-1/3; needs API knowledge + tool protocol.
- **B5 efficiency**: CPU-only training (20-VM fleet), decode speed, ≤400 MB
  hard cap (allows ~100M int8 params, AN11).
- **B6 context**: ctx inversion (AN1), prompt fit, cheap long context.
- **B7 distribution**: novel 20-VM federated machinery (ours, keep winning).

## Domain inventory (unrelated to AI; honest confidence)

| # | Domain | Confidence | Why I know it |
|---|---|---|---|
| D1 | Fluid dynamics / turbulence | high | canonical physics, CFD algorithms |
| D2 | Ceramics / kiln craft | medium-high | materials/process knowledge |
| D3 | Music theory / audio engineering | high | acoustics, DSP, composition |
| D4 | Cartography / geodesy / TDA | medium-high | projections, topology |
| D5 | Cardiology / hemodynamics / ECG | medium | conduction, Windkessel |
| D6 | Structural engineering / fatigue | medium | trusses, Miner's rule, vibration |
| D7 | Chemistry: chromatography, kinetics | medium | separation, catalysis |
| D8 | Fermentation / brewing | medium | staged process control |
| D9 | Horology (watchmaking) | medium | gear trains, escapement |
| D10 | Optics / fiber optics | medium | aberration, graded index |
| D11 | Typography / calligraphy | medium | optical sizes, kerning |
| D12 | Ecology / succession | medium | pioneer→climax, keystones |
| D13 | Geology / stratigraphy / erosion | medium | sorting, superposition |
| D14 | Aerodynamics of sailing | medium | lift, Kutta condition |
| D15 | Ornithology / bird flight | medium | formation upwash |
| D16 | Concert-hall acoustics | medium | RT60, room modes |
| D17 | Cooking / Maillard / emulsions | medium | reaction thresholds |
| D18 | Bookbinding / paper engineering | low-medium | signatures, grain |
| D19 | Locksmithing / mechanical locks | low-medium | pin tumbler constraints |
| D20 | Epidemiology (SIR) | medium | compartment flow |

---

## Deep mining by domain (transfer mechanism stated, not vibes)

### D1 Fluid dynamics / turbulence — the richest vein
1. **Kolmogorov cascade**: energy injected at scale L transfers conservatively
   through an inertial range, dissipated only at η. Transfer is local in
   wavenumber and conservative (in = out).
   → *Transfer*: computation as a spectrum of sequence resolutions with
   conservative coarse↔fine exchange (restrict/prolongate). Vanishing
   gradient = dissipation at the wrong scale; a cascade makes scale-to-scale
   transfer explicit. **→ Candidate C1 (multigrid cascade).**
2. **Multigrid V-cycle** (CFD's workhorse solver): solve on coarse grid,
   prolongate the residual correction to fine grid, iterate — O(n) solve.
   → *Transfer*: coarse stream computes a low-res "solution" of the byte
   stream; fine stream receives the RESIDUAL (surprise) guidance each step;
   fine stream's error feeds back as restriction. Directly attacks B1
   (coarse stream sees function structure at 1/16 resolution — a 256-byte
   window becomes 16 coarse tokens covering 4 KB) and B6 (long context
   nearly free at coarse scale) and B5 (coarse stream is tiny).
   **→ C1 again — multigrid is the concrete mechanism of the cascade.**
3. **Helmholtz decomposition** (potential + solenoidal): any field splits
   into irrotational (cheap, global, scalar potential) + divergence-free
   (local rotations).
   → *Transfer*: attention output = low-rank global potential part + sparse
   local rotational part → hybrid linear+local attention. Likely occupied
   (linear attention hybrids). **→ C2 (weak).**
4. **Reynolds decomposition (mean + fluctuation)**: slow mean carries
   content, fast fluctuation carries detail.
   → *Transfer*: slow/fast hidden paths — occupied (fast/slow weights).
   **→ C3 (weak).**
5. **Boundary layers / no-slip**: gradients concentrate near walls;
   thinner with higher Re.
   → *Transfer*: nothing testable for a byte LM. Archive only.
6. **Windkessel (pulsatile→steady elastic buffering)**: aorta converts
   heartbeat pulses into steady capillary flow.
   → *Transfer*: elastic buffer between pulsed gradients and steady weight
   updates = gradient accumulation/momentum. **→ C4 (occupied).**

### D2 Ceramics / kiln craft
1. **Kiln ramp–soak–cool schedules**: soak = hold for uniformity.
   → LR plateau schedules. **→ C5 (occupied: ReduceLROnPlateau).**
2. **Coil building: score-and-slip joints** or the pot cracks at seams.
   → *Transfer*: stitching pretrained modules needs interface training —
   model stitching literature. **→ C6 (occupied).**
3. **Grog addition**: coarse aggregate in fine clay reduces shrinkage
   cracks, improves thermal-shock resistance.
   → *Transfer*: mix coarse (downsampled) structure into fine training as
   crack-resistance = multi-res training again → feeds **C1**.
4. **Reduction vs oxidation atmosphere**: same clay, different environment,
   different product (conditional processing). → FiLM/AdaLN. **→ C7
   (occupied).**
5. **Slow-cool annealing (glass)**: differential cooling locks in stress.
   → differential LR per layer = layer-wise LR decay. **→ C8 (occupied).**
6. **Clay memory / elastic recoil**: worked clay remembers and cracks on
   re-bending → hysteresis of training path. No mechanism. Archive.

### D3 Music theory / audio engineering
1. **Feedback Delay Networks**: N delays + orthogonal mixing = dense
   response, lossless = stable infinite memory from finite state.
   → orthogonal/unitary RNNs. **→ C9 (occupied).**
2. **Sidechain compression**: one signal gates another's gain in time.
   → GLU/MoE gating. **→ C10 (occupied).**
3. **Source–filter model** (glottal source × vocal tract filter): content ×
   style disentanglement. → AdaIN/FiLM. **→ C11 (occupied).**
4. **Counterpoint / canon independence** (no parallel fifths): head
   diversity — struck already (batch-12 X4, diversity loss 2209.06096).
   **→ C12 (struck).**
5. **Dolby pre-emphasis/de-emphasis**: boost before noise floor, inverse at
   playback. → loss reweighting by frequency = focal/class weighting.
   **→ C13 (occupied).**
6. **Equal temperament**: compromise tuning occupying all keys poorly-but-
   evenly → quantization to compromise grid = VQ/product quant (OVQ
   struck). **→ C14 (struck).**
7. **Polyrhythm (3:4)**: two clocks at incommensurate rates → multi-rate
   processing — same family as C1 (multi-rate) and rotary oscillator banks
   (X3 struck). Archive.

### D4 Cartography / geodesy / topology
1. **Map projections (Theorema Egregium)**: a curved manifold cannot be
   flattened without distortion — choose what to preserve (conformal vs
   equal-area).
   → *Transfer*: constrain embedding Jacobians to scaled-rotations
   (Cauchy–Riemann) = conformal layers. Prior art likely (isometric/
   orthogonal constraints). **→ C15 (search).**
2. **Persistent homology / contour simplification**: features that persist
   across scales are real; transient bumps are noise — the standard
   topological denoising rule.
   → *Transfer*: keep parameters/units whose contribution PERSISTS across
   training epochs/scales; prune transient ones. Persistence as saliency.
   **→ C16 (search — pruning by training-dynamics persistence).**
3. **Slippy-map quadtree tiling**: multi-resolution tiles, zoom = pick
   resolution adaptively. → multi-resolution streams → feeds **C1**.
4. **Great-circle geodesics**: shortest path on curved surface. → Riemannian
   ML. **→ C17 (occupied).**

### D5 Cardiology / hemodynamics / ECG
1. **AV-node delay**: atria fire, 100 ms pause, ventricles fire after
   filling — deliberate pipeline delay so execution runs on filled context.
   → two-pass plan-then-execute = CoT/plan-and-solve prompting (occupied).
   **→ C18 (occupied).**
2. **Absolute refractory period**: a fired node cannot re-fire immediately —
   hard refractory window.
   → *Transfer*: refractory gating on computation triggers (an event unit
   cannot retrigger for K steps) → stabilizes sparse triggering. Combined
   with event-triggered processing = **C19 (search)** — but the base idea
   (adaptive sparse computation) is crowded (mixture-of-depths etc.).
3. **Isoelectric baseline**: ECG is sparse events on a flat line — most
   samples cheap.
   → cheap-path/expensive-trigger = sparse computation. Same as C19.
4. **Baroreflex**: negative-feedback homeostasis → adaptive optimizers
   (occupied). **→ C20 (occupied).**

### D6 Structural engineering / fatigue / vibration
1. **Topology optimization (SIMP)**: material migrates to stress paths;
   below-density material is penalized → bone-like optimum.
   → gradient-based growth = SRigL (struck batch-12 X5). **→ C21 (struck).**
2. **Miner's rule (fatigue damage accumulation)**: each stress cycle
   consumes a fraction of life; damage sums to 1 → failure.
   → *Transfer*: per-unit fatigue accounting — a neuron/connection's
   cumulative "stress dose" (activation magnitude × frequency × gradient
   variance) tracked over training; units near damage limit are retired
   or rested. Novelty uncertain — activity-based pruning exists; the
   Miner-style cumulative dose formula may not. **→ C22 (search, B5).**
3. **Tacoma resonance**: forced oscillation at natural frequency destroys
   structure → **loss oscillation can resonance-lock to data-epoch
   periodicity** (our t7 val swings 1.75↔2.07 at ~epoch cadence!). Not an
   architecture — a diagnosable training anomaly (B2/B3). **→ C23
   (experiment, not architecture).**
4. **Prestressed concrete**: precompression keeps material in safe regime.
   → weight standardization / bias operating point. **→ C24 (occupied).**

### D7 Chemistry — chromatography / catalysis
1. **Chromatographic separation**: components travel at affinity-dependent
   speeds through a column; over distance, MIXTURES separate into bands.
   → *Transfer*: content-dependent propagation SPEED through depth —
   features that "stick" to early layers separate from fast ones.
   = adaptive depth/token routing (mixture-of-depths, early exit —
   occupied). **→ C25 (occupied).**
2. **Catalysis (lower E_a, unchanged)**: tiny side-species unlock hard
   transitions. → hypernetworks/adapters. **→ C26 (occupied).**
3. **Autocatalysis**: product catalyzes its own formation → self-distillation
   (STaR, struck batch-13 Y3). **→ C27 (struck).**
4. **Buffer solutions**: absorb strong shocks, release them weakly →
   gradient clipping. **→ C28 (occupied).**

### D8 Fermentation / brewing
1. **Mashing temperature windows**: SAME grain bill, different temperature
   extracts different products (β-amylase → fermentable sugar at 62 °C;
   α-amylase → body at 72 °C).
   → *Transfer*: same data, a "temperature" schedule parameter selects WHAT
   objective is extracted (next-byte vs long-range vs coarse-res losses)
   at different training phases. Multi-objective curriculum — related work
   exists (objective mixtures, mask-rate schedules). **→ C29 (search, weak).**
2. **Diacetyl rest (late warm-up to clean up off-flavors)**: final phase
   deliberately removes early byproducts. → cleanup fine-tune phase
   (continued pretraining). **→ C30 (occupied).**
3. **Pitch rate / culture diversity**: enough diverse yeast → robust
   fermentation. → run diversity (systems). Archive.

### D9 Horology
1. **Escapement**: continuous mainspring energy released in DISCRETE
   regulated quanta at a fixed frequency. → gated updates / critical
   batching (occupied). **→ C31 (occupied).**
2. **Tourbillon**: rotate the escapement to AVERAGE systematic directional
   bias. → *Transfer*: periodically rotate/permutate systematic biases in
   training (data sharding rotation, positional offset cycling) — our
   federation already rotates shards; marginal novelty. **→ C32 (weak).**
3. **Jewel bearings**: hard low-friction interfaces ONLY at high-wear
   pivots — spend material where friction concentrates.
   → bottleneck adapters at high-traffic points (occupied). **→ C33.**
4. **Going barrel (constant torque despite spring relaxation)**: constant
   learning delivery. → LR machinery (occupied). Archive.

### D10 Optics / fiber
1. **Graded-index fiber**: refractive index varies parabolically so
   higher-order modes (longer paths) travel FASTER — all modes arrive
   together; modal dispersion eliminated.
   → *Transfer*: path-length equalization — processing speed inversely
   scaled to path difficulty so all computation "modes" converge aligned.
   = adaptive depth (mixture-of-depths occupied). **→ C34 (occupied).**
2. **Aberration-correcting doublets**: two elements with complementary
   defects. → residual correction (the network itself). Archive.
3. **Diffraction limit / PSF deconvolution**: image = scene * PSF;
   deconvolution recovers → denoising autoencoders. **→ C35 (occupied).**

### D11 Typography / calligraphy
1. **Optical sizes**: the SAME typeface ships with different masters for
   display vs text sizes — size-conditioned weights.
   → *Transfer*: sequence-length-conditioned weights (text-mode @ short
   ctx, display-mode @ long ctx) as an explicit attack on the ctx inversion
   (AN1/B6): the model literally switches personality by regime instead of
   failing at one of them. Prior art: conditional computation by length
   (some occupant likely — length-adaptive conditioning). **→ C36 (search,
   B6).**
2. **Kerning (pairwise glyph optimization)**: pairs need joint fitting →
   bilinear embedding interactions (occupied). **→ C37.**

### D12 Ecology
1. **Succession (pioneer→climax)**: cheap pioneers enrich the substrate
   for later complex life → staged pretraining (occupied). **→ C38.**
2. **Keystone removal**: single-node collapse → critical-unit analysis
   (occupied). Archive.
3. **Niche partitioning**: coexistence by resource split → MoE (occupied).
   **→ C39.**

### D13 Geology / stratigraphy / erosion
1. **Alluvial sorting**: flow slows → material DEPOSITS sorted by grain
   size (coarse first, fine far) — natural coarse-to-fine deposition along
   transport distance. → same convergent intuition as C1 (features sort by
   resolution along depth). Feeds C1.
2. **Unconformities (missing strata)**: explicit record of data gaps →
   gap-aware data pipeline (weak). Archive.

### D14 Aerodynamics of sailing
1. **Kutta condition**: a constraint that SELECTS the unique physical
   solution (smooth trailing-edge departure) from infinitely many potential
   flows. → *Transfer*: a generation-boundary smoothness constraint that
   selects among equivalent continuations — vague for LMs. Archive.
2. **Ensemble forecasting (perturbed ICs)**: spread = uncertainty → deep
   ensembles (occupied). **→ C40.**

### D15 Ornithology / flight
1. **V-formation upwash riding**: followers harvest the leader's wasted
   energy at a phase-locked position. → cascade evaluation / self-
   speculative reuse (occupied: self-speculative decoding, early-exit
   cascades). **→ C41 (occupied).**

### D16 Concert-hall acoustics
1. **Early reflections vs late reverb**: quick local echoes = clarity,
   diffuse late field = envelopment. → local skips + global attention mix
   (occupied). Archive.
2. **Room modes / bass traps**: low-frequency energy accumulates at walls;
   traps absorb it THERE. → DC/low-frequency drift traps in recurrent
   state (our model is non-recurrent; weak for us). **→ C42 (weak).**

### D17 Cooking / Maillard
1. **Emulsion stabilization**: interfacial surfactant prevents droplet
   coalescence → interface training (same as C6, occupied). Archive.
2. **Maillard threshold kinetics**: reaction needs T+reactants above a
   threshold → thresholded units (ReLU lineage, occupied). Archive.

### D18 Bookbinding / paper
1. **Nested signatures**: one sheet recursively folded into a book →
   recursive sequence folding / pyramid pooling (occupied). **→ C43.**
2. **Paper grain**: fold WITH the grain or it cracks → structure-aligned
   windowing — we already do anchor-def windowing (ours). Archive.

### D19 Locksmithing
1. **Pin tumbler key**: a key is a spatial profile simultaneously
   satisfying N stack constraints — no mechanism transfer. Archive.
2. **Combination order-dependence**: sequence matters — generic. Archive.

### D20 Epidemiology
1. **SIR compartment flow**: rates between compartments → gated routing
   (MoE occupied). **→ C44.**
2. **Herd threshold (R₀<1)**: nonlinear phase transition under contact
   reduction → sparsity phase transitions (exists: prunability at critical
   sparsity — occupied-ish). Archive.

---

## Complete candidate collection (the "don't miss" archive)

| ID | Candidate | Domain | Beef | Tier |
|---|---|---|---|---|
| C1 | **Multigrid cascade: parallel byte streams at 1, 1/4, 1/16 resolution with conservative restrict/prolongate exchange, loss at all scales** | D1/D4/D13 | B1 B5 B6 | **T1** |
| C16 | **Persistence pruning: keep units whose contribution persists across epochs/scales (topological simplification rule), prune transient** | D4 | B5 | **T1** |
| C23 | **Resonance diagnosis: loss oscillation locked to data-epoch periodicity (Tacoma); test spectral coherence + fix via order/LR decoupling** | D6 | B2 B3 | **T1 (experiment)** |
| C36 | **Optical-size conditioning: sequence-length-conditioned weights — explicit text-mode/display-mode regimes for the ctx inversion** | D11 | B6 | T2 (search) |
| C19 | **Refractory event-triggered computation: cheap isoelectric path, structural events trigger full pass, hard refractory window** | D5 | B5 | T2 (search) |
| C22 | **Miner-dose fatigue accounting per unit: cumulative stress dose → retire/rest** | D6 | B5 | T2 (search) |
| C15 | **Conformal (Cauchy–Riemann) embedding constraints** | D4 | B5 | T2 (search) |
| C29 | **Mashing-temperature objective schedule (same data, time-varying extraction objective)** | D8 | B2 | T3 (weak) |
| C2 | Helmholtz potential+rotational attention split | D1 | B5 | T3 |
| C3 | Reynolds mean/fluctuation dual path | D1 | — | T3 |
| C6 | Scored-slip joint fine-tuning at module seams | D2 | B7 | T3 (stitching occupied) |
| C32 | Tourbillon bias rotation (shard/position cycling) | D9 | B7 | T3 |
| C42 | DC-drift bass traps on state | D16 | B5 | T3 (non-recurrent model) |
| C5,C7,C8,C9,C10,C11,C13,C14,C17,C18,C20,C21,C24,C25,C26,C27,C28,C30,C31,C33,C34,C35,C37,C38,C39,C40,C41,C43,C44 | (occupied families listed above) | — | — | STRUCK a priori |

## Tier-1 novelty searches (next step)
1. C1 multigrid/coarse-to-fine byte sequence model — search rigorously.
2. C16 persistence-based pruning — search rigorously.
3. C23 resonance experiment — no prior art needed (diagnosis); check
   "loss oscillation epoch periodicity" literature for context.
4. C36, C19, C22, C15 — second pass searches.

---
## Round-2 mining (2026-12-22) — structural objects with no AI analog
Domains: virology (quasi-equivalence capsids), crystallography (Scherrer
peak broadening), printing (halftone/moiré dithering), pharmacokinetics
(loading vs maintenance dose), seismology (dual-speed P/S Δt coding),
paleomagnetism (record-at-deposition), radio (heterodyne mixing),
coral symbiosis, hydrology (aquifer baseflow), adaptive optics (guide-star
control variates), entomology (raft self-assembly), paleontology (index
fossils), mycology (hyphal tip growth), tides (Doodson constituents),
double-entry accounting (conservation ledgers), sonar (phased-array
beamforming), archaeology (stratigraphic superposition).
Verdict: every structural object maps to a mature ML area (conditional
computation, control variates, momentum, dithering, slow/fast weights,
bilinear gating, MoE...). Round-2 contributes 0 new Tier-1 candidates;
moiré/dither insight absorbed into C23 (data-order jitter as resonance
breaker).

## Combination space (standing conclusion: claim space = combinations)
- **COMBO-1 (t8): anchor-aligned credit segments** — segment-boundary
  gradient cut (SegBlock, ours) with boundaries placed at `def`/`class`
  line starts (byte scan, same windowing class as --anchor-def) instead
  of fixed 128-byte strides. Credit-atomic function bodies: backward
  credit never crosses a function boundary, forward attention unchanged.
  Both components ours (unpublished); combo has no prior art. Tests B1.
  Arms: t6 (anchor windows, no cut) vs t8 (anchor + anchor-cut).
- COMBO-2 = wave-3 (shared-init federation × breadth) — running on GH.
- COMBO-3: anchor × long-ctx (t6@512) — parked until t6 signal exists.

## Batch-15 (2026-12-22): combo space after COMBO-1
- **C24 / COMBO-2 — credit cuts at surprisal/uncertainty boundaries
  (place SegBlock cuts where information flow is low, or at
  high-surprisal transitions): STRUCK.** Occupants: Segmental Advantage
  Estimation (arXiv 2601.07320, Jan 2026 — low-probability tokens as
  segment boundaries for advantage/credit computation in RL), AutoCompressors
  surprisal-threshold dynamic segmentation (OpenReview W9PYwtUbKh),
  EM-LLM surprise-level event boundaries (ICLR 2025), H-Net/DHSA
  learned boundary predictors (2507.07955 / 2510.24606). The
  boundary-by-uncertainty space is fully mined; COMBO-1's syntactic
  (def/class) instantiator survives only as a byte-scan windowing
  variant, which the matrix (t6/t8) now tests empirically.

## Round-4 ideation (2026-12-22, epidemiology / compilers / databases /
distributed systems / version control / signal processing)
- Epidemiology: contact-tracing → token influence (TracIn occupied);
  ring vaccination → targeted regularization (focal-adjacent); herd
  immunity, SIR — no mechanism transfer.
- Compilers: register allocation, SSA, inline caching — no clean
  transfer; peephole data augmentation → broad code-augmentation space
  occupied (identifier renaming etc.); type-guided loss → type-aware
  pretraining family exists.
- Databases: cost-based optimization, MVCC versioning (= EWC-ish),
  materialized views (= conv features) — nothing new.
- Distributed: gossip (= distributed SGD), backpressure (= adaptive
  LR), Raft — no transfer.
- VCS: three-way merge (= model soups/task vectors), bisect, cherry-
  pick (= progressive layers) — occupied/weak.
- Signal processing: matched filter (whitening, learned), delta
  modulation (= residual coding), echo cancellation (= repetition
  penalty, struck), OFDM — no transfer.
- **Standing conclusion after 4 rounds (60+ candidates across 34
  domains): mechanism-space mining is exhausted at current novelty
  bar.** The productive directions are exactly the live bets: the A-J
  skill matrix, data breadth (waves 3-5, AN16), measurement (AN14/19),
  and combos of our own mechanisms (COMBO-1 tested by t6 vs t8).

## Batch-16 (2026-12-22): post-recovery candidates
- **C25 — loss-based window/sample importance sampling (upweight
  high-loss training windows): STRUCK.** Occupants: Predictive Batch
  Scheduling (arXiv 2602.17066 — loss-aware sample prioritization for
  LM training, Feb 2026), Dynamic Loss-Based Sample Reweighting
  (124M–7B, LinUpper/quadratic shaping, Sep 2025), Katharopoulos &
  Fleuret variance-reduction importance sampling (2018), DSIR data
  selection (NeurIPS 2023), self-paced learning (Kumar 2010).
- **C26 — doctest-anchored windows (start windows at `>>> ` lines so
  the model learns call→output prediction, the same question→answer
  shape E6 demands): PARKED pending t6/t8 signals.** Adjacent family
  populated (PANGU-CODER function-level docstring objectives, CodeT5
  NL↔code, DocChecker) but no exact doctest-windowing occupant found
  in first pass; per decision rules, no second windowing variant arms
  until single-factor windowing shows signal.

## Batch 19 — 10-domain mining + novelty sweep (2026-12-22, recovery morning)

**Collection (process: mine domains first, collect ALL candidates, then search):**
10 unrelated domains mined: compilers/PL, DSP/audio, distributed systems,
information theory/coding, cartography, typography, cryptography,
bioinformatics sequence alignment, control theory, clinical trials.
Candidates collected before any filtering:

| ID | Domain | Idea | Verdict (novelty search) |
|----|--------|------|--------------------------|
| D27 | compilers | keep-signature/body-only corruption (skeleton→fill) | **STRUCK** — standard FIM (Bavarian 2022, already in strike table), InCoder causal masking (2204.05999), T5/CodeT5 span corruption; even skeleton-vs-solution mode study exists (2611.39436) |
| C32 | bioinformatics MSA | align near-identical function variants → train on consensus | **STRUCK** — dedup family settled (MinHash collapse-to-one; Lee 2022; Stack/StarCoder); "semantic deduplication" (Abbas 2023) is the accepted frontier; consensus-training no benefit evidence |
| C33 | ECC/parity | aux static-analysis property prediction (complexity/lint/compile) as training objective | **STRUCK** — Cummins et al. 2309.07062 (aux instruction-count + IR tasks improve main task), CodeT5 MIP/IT, Karmakar-Robbes probing suite |
| C34 | typography Knuth-Plass | difficulty-balanced batch composition | **STRUCK** — PBS 2602.17066 (C25), DACL in-batch reallocation (MDPI 2026), partitioned batch sampling 2507.09758, pacing-function LM pretraining 2506.11300 |
| C35 | clinical trials | sequential/alpha-spending testing protocol for matrix arms | **ADOPT as methodology** — standard statistics, not a novelty claim; use proper stopping rules for arm decisions |
| C36 | cartographic generalization | train on simplified targets, easy programs first | **STRUCK** — Generative Curriculum Learning 2612.04319 (Code-Synth:4-stage intro-course code progression, Dec 2026), Curriculum Learning for Small Code LMs 2407.10194 (OM=CC+HD), dataset decomposition 2602.20296; plus replicated NEGATIVE results (easy-first ≈ uniform) |
| C37 | compiler peephole | semantics-preserving rewrite augmentation | **STRUCK** — SPAT (18 proven rules, 2022), ICSE-2022 bridging (transform+curriculum+TTA), InvPT 2608.15412 (invariant PRETRAINING), GenCode 2402.15769 |

**Yield: 0 novel mechanisms survived; 1 methodology adoption (C35).**
Consistent with the standing prediction that most candidates exist.
Observed saturation map: training-data organization (dedup/curriculum/
augmentation/loss-weighting) and auxiliary objectives are fully occupied.
Open territory from this sweep's evidence: (a) the byte-level regime
itself — no byte model publishes HumanEval (batch-17); (b) anything
outside data-organization/aux-objective axes; (c) scale — Codex curve
(batch-16) says data volume binds before mechanism does.

### anchor-def prior-art pass (2026-12-22, after t6's +54pp loop result)
- What we do: `--anchor-def` presents training windows anchored at
  `def`/`class` line starts in the byte-file stream (3,519 anchors in
  the train split) — function-aligned window sampling.
- Adjacent prior art found: (a) function-level examples in code
  pretraining (CodeSearchNet-era models train on functions as units);
  (b) newline-as-semantic-anchor CLMs (Pang et al. ACL-2024 findings,
  Ge 2023, Zhang 2024); (c) LCLM line-start [sot] anchors +
  line-staggered positions (2609.07129); (d) AnLLM/AnSAN anchor
  tokens (2402.07616, attention-routing — different mechanism);
  (e) AnchorTree/AnCoder AST-hierarchy anchors (2602.17688, diffusion
  — different mechanism).
- No verbatim occupant of "def-line-anchored window starts in a
  concatenated byte stream" found in this pass. Verdict: **PARKED
  (adjacent family dense)** — deeper search before any novelty claim;
  the empirical result (loop 43% -> 97.5%) stands independently.

## Batch 20 — C26 deep search (2026-12-22, per parked status)

**C26 general form (train on docstring<->code / execution pairs): STRUCK.**
Dense, named prior art:
- PANGU-CODER (2207.11280): stage-2 docstring-code pairs,
  Code-CLM/Docstr-MLM objectives.
- Modality-relative pretraining (EACL 2024): docstring/code as
  modalities, CODE-CLM conditioned on docstring.
- **SemCoder + PyX (NeurIPS 2024)**: forward/backward execution
  monologues — code + inputs + verified outputs as training text.
- **TRACED (2306.07487)**: execution-aware pretraining (states,
  coverage); **FuzzPretrain (2309.09980)**: fuzzed I/O matching;
  **CodeI/O (2502.07316)**: 3.5M code->I/O prediction instances;
  TREX: trace-masked execution semantics.
- CodeExp/DocChecker: code-docstring corpora and consistency.

**Surviving narrow sliver C26' (parked, anchor-family): doctest/example-
anchored windowing under ctx truncation.** Rationale: all prior systems
either need LLM annotation, execution harnesses at scale, or
bidirectional/encoder models. Our plain byte-CLM ALREADY sees
`>>> input` / `output` adjacency in-stream, but ctx=256 windows split
many pairs (context truncation = standing beef issue) — windows
anchored so an example pair is always complete is the unoccupied
mechanical variant. Same novelty family as anchor-def (parked).

**New mechanistic insight from t6's data**: anchor-def windows START at
`def`, which EXCLUDES the preceding docstring — likely why t6's
structure rose (loop +54pp) while val fell (2.23 vs 1.79): we traded
docstring->code conditioning for position salience. Candidate **t12 =
docstring-anchored windows** (retain [docstring .. def .. body]) —
merges C26' with anchor-def. Queue behind t8's combo signal.

## Batch 21 (2026-12-22): library science + saturation statement
| # | candidate | source domain | verdict |
|---|---|---|---|
| C38 | concordance / usage-clustered packing (group windows sharing identifiers) | library science (concordances) | **STRUCK** — In-Context Pretraining (2310.10638) reorders documents so each context holds related docs (NN-graph traversal; semantic linking > clustering > random), plus ClusterClip (ACL-2024 Findings), Cluster-BTM (2303.14177), CLIMB (2504.13161) |
| C39 | byte-LM termination mechanisms (beyond plain EOS) | (AN30 follow-up) | **CLOSED** — ByT5 reserves pad/EOS/UNK specials for byte models; standard EOS adoption is the fix (AN30), nothing novel to search further |

**Saturation statement (batches 19-21, yield 0)**: the data-organization
axis (packing, windowing, clustering, curriculum, ordering, dedup, quality)
and the aux-objective axis are fully mined at the "likely most benefit"
bar — every candidate maps to a named system or is an unoccupied
mechanical variant already parked (C26'). Ideation continues to be
driven by EXPERIMENT-EXPOSED gaps (t12 docstring-anchor hypothesis;
AN30 stop-signal; AN28/AN29 inefficiencies) rather than domain mining,
which is the correct yield profile this deep into a saturated search.
Open territories remain: byte-regime capability (our whole model),
capability-per-byte vs MiniCPM5, and scale (waves A/B).
