# Batch 12 — cross-domain generation pass (2026-12-22, pre-search)

Protocol: generate FIRST, write down, THEN search each for prior art.
Domains deliberately NOT yet mined in batches 1–11: acoustics/control
(howl prevention), music (harmonic series), signal processing (ICA /
cocktail party), solid-state physics (band theory), evolutionary
biology (recombination/horizontal gene transfer), geomorphology
(erosion), cryptography (sponge functions), long-context training
recipes. Ranked by distance from measured beefs (G3 repetition, AN1
ctx inversion, beef 4 ARM efficiency, beef 1 data starvation).

## Candidates (generation only — verdicts come after the searches)

### X1. Segment-Boundary KV Detach (source: truncated BPTT + our KV-cache machinery)
- **Mechanism**: train with FULL inference-time attention, but cut the
  gradient at segment boundaries: for a window cut into segments of S
  bytes, position p attends to position q with `K_used = where(same
  segment, K, K.detach())` — gradient credit assignment is limited to
  S bytes while the forward pass (and inference) sees the whole context.
  Values are numerically identical to normal training; only the
  backward graph changes.
- **Beef**: AN1 — @512 val worse than @256 at equal budget. Batch-11
  hypothesis says *optimization* (credit assignment length), not
  capacity. This is the direct falsification experiment: if
  seg-detach@512 recovers ~@256 val, inversion is optimization; if
  not, it is capacity/data and the ctx lever stays closed at this
  scale.
- **Novelty prior (to verify)**: chunked/TBPTT training exists;
  whether *KV-detach with full attention for LMs* is published needs a
  search. Even if occupied, the experiment itself is the science.

### X2. Resonance-Damp / Lag-Inhibition Pathway (source: acoustic howl
### prevention + control theory)
- **Mechanism**: repetition collapse (`_comptextextext…`, G3/AN3,
  independently corroborated by Veritate at 256–512 B) is a positive-
  feedback loop at a fixed lag. Add a small *inhibition pathway*: an
  auxiliary head scores how self-similar the current hidden state is
  to the hidden states at lags 1..L (learned similarity), and its
  output modulates (subtracts from) the LM logits through a learned
  gate trained jointly with CE. All parameters learned; no
  hand-written n-gram rule; domain-agnostic (applies to any byte
  stream, not to code specifically).
- **Beef**: G3/AN3 — the #1 measured failure of E6 completions.
- **Novelty prior (to verify)**: copy-suppression heads exist as an
  *interpretability finding* (Elhage et al. IOI); repetition penalties
  exist as *decode rules*; whether a trained inhibitory pathway with
  its own loss is published needs a search.

### X3. Harmonic Coupled-Oscillator Positional Encoding (source:
### music/acoustics — partials of a fundamental)
- **Mechanism**: instead of independent per-head rotary frequencies
  (RoPE) or fixed linear slopes (ALiBi), head frequencies sit on a
  harmonic series (f, 2f, 3f…) with *learned coupling* pulling phases
  of related heads together — a shared clock with overtones; cheap
  (two mults per rotation), CPU/ARM friendly, relative by
  construction.
- **Beef**: 4 (efficiency) + long-context structure for AN1 follow-ups.
- **Novelty prior (to verify)**: FIRE (Fourier PE) and the RoPE
  variants are the expected occupants; coupling across heads may or
  may not be taken.

### X4. Head-Independence (cocktail-party) Regularizer (source:
### auditory scene analysis / ICA)
- **Mechanism**: auxiliary loss penalizing statistical dependence
  between attention-head output groups (off-diagonal covariance /
  HSIC-style), forcing heads to cover different "sources" in the byte
  stream instead of redundant copies. Cheap (covariance of head
  outputs, batch-level).
- **Beef**: G3-adjacent (redundancy → collapse) + general efficiency
  of capacity at 10–40M params.
- **Novelty prior (to verify)**: head-diversity/orthogonality
  regularizers are expected to exist.

### X5. Dynamic Sparse Update Training (source: geomorphology — river
### erosion carving channels where flow is strongest)
- **Mechanism**: only the top-k fraction of weights (by gradient
  magnitude) get updated per step; masks evolve (RigL-style). Cuts
  CPU training cost per step substantially at 27–100M params.
- **Beef**: 4 (training-server CPU bottleneck).
- **Novelty prior (to verify)**: RigL/SET family expected to own it —
  then it becomes an *engineering* option for wave-3, not a claim.

### X6. Sponge Absorb/Squeeze Streaming State (source: cryptographic
### sponge functions — absorb rate vs capacity)
- **Mechanism**: fixed-size state absorbs bytes at a fixed rate and
  squeezes predictions — constant-memory context for the phone.
- **Beef**: 2/4 (context growth on device).
- **Novelty prior (to verify)**: SSM/Mamba family is the expected
  occupant of "fixed recurrent state over bytes" — likely STRUCK.

### X7. Sibling Model Recombination (source: evolutionary biology —
### crossover / horizontal gene transfer; enabled by OUR shared-init
### federated setup)
- **Mechanism**: the 20 shard models share init (permutations stay
  aligned), so *block crossover* between siblings is well-defined:
  offspring = layer-blocks swapped between two shard models, no
  re-alignment needed. 20 VMs evaluate crossover candidates (merge +
  val) in parallel — an evolutionary search over weight space at the
  cost of evals only, no retraining.
- **Beef**: 1+4 (get more capability per training-FLOP from the
  fleet).
- **Novelty prior (to verify)**: model merging/soups/Git Re-Basin own
  *averaging*; population-based training owns *hyperparameter*
  evolution; whether sibling *weight-block crossover* is published
  needs a search. Even if struck, it is a cheap engineering trial on
  the already-trained 20 shards (artifacts exist).

### Dropped at generation (recorded so they are not re-attempted)
- greedy-rollout phase-2 training → batch 11 already assigned AN4 to
  data(anchor)+harness(byte-format); scheduled-sampling family owns
  the mechanism.
- 20-shard expert ensemble with routing → 20×40 MB = 800 MB violates
  the 400 MB budget on-device.
- sponge/novelty/OOD heads → evidential UQ owns it; logits already
  give confidence for free.
- byte-anatomy factorized head → hierarchical softmax (2005); vocab
  1209 is not the bottleneck (I5).
- tessellated multi-window augmentation → standard augmentation.
- constrained-decode verification scheduling → E3 already
  self-assessed as overlapping A1 + constrained decoding.
