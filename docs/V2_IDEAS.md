# V2 — Creative Architecture Ideas (research agenda)

Status: living document. Every idea is a *hypothesis*, not a decision.
Rule: an idea earns its place in the model only by winning a controlled
experiment against the current baseline (plain byte-transformer, H3 v0)
on the same data, same budget, same eval. Losers are struck out with
the reason. Nothing here may become a task-specific solver — all
learning is domain-agnostic gradient descent on raw bytes.

Hard constraints (from charter): ≤ 400 MB weights (target ≈ 25 MB),
CPU-only training on GitHub Actions ARM64 (≤ 4 cores × 6 h/run),
inference interactive on Snapdragon 460 (no GPU), runs in PocketPal /
offline-Firefox, beats MiniCPM5-2B on genuine external benchmarks.

---

## A. Candidate architectural leaps

### A1. Byte-Hierarchy Conv-Tokenizer (sub-word emergence, no vocabulary)
**Claim.** Raw bytes are the honest input, but *stride-4/stride-8
learned convolutions* create a pseudo-word timescale for free; the
sequence the transformer attends over is 4–8× shorter → quadratic
attention cost drops 16–64×, effective context at same FLOPs grows
4–8×. Vocabulary stays 128 (no tokenizer, no OOV), yet the model gets
something like BPE's efficiency.
**Novelty axis.** Most byte-level models (ByT5) pay the full length;
this bakes hierarchy into the *front end* while keeping byte-exact
decoding.
**Falsify.** Train H3-with-conv-front vs H3-plain, equal token budget;
compare val loss *per FLOP* and HumanEval pass@1. Win = lower loss at
equal wall-clock AND no decode regression. Lose = strike (conv smears
rare byte n-grams that code needs).

### A2. Error-Event Learning (predictive-coding loss, not next-token)
**Claim.** Humans don't backprop every keystroke — prediction *errors*
are the teaching signal. Replace uniform next-byte CE with a loss
weighted by a running estimate of surprise (teacher-forced entropy):
easy bytes get weight → ε, surprising bytes get weight 1. Same model,
same data; gradient budget concentrates on informative events.
**Novelty axis.** Loss reweighting by *learned* surprise (a tiny
exponential model of the model's own errors), not by hand rules.
**Falsify.** Equal steps, compare held-out bits-per-byte on code AND
prose. Win = better bpb at equal compute (esp. rare identifiers).
Lose = strike (self-referential weighting destabilizes — measure KL
spikes).

### A3. Twin-System Decoder (fast path + deliberation path)
**Claim.** Intelligence needs two clocks. A 1.5 M-param *fast path*
(layer-shared, stride-compressed, ≤ 2 ms/token) handles syntax,
formatting, local continuation; a *deliberation path* (the full model)
is invoked only at branch points — detected by the fast path's own
uncertainty (entropy gate, learned, not hand-thresholded). Agentic
tasks are ~90 % boilerplate code; paying deliberation only at the
10 % that matters gives 5–10× effective speed at equal intelligence.
**Novelty axis.** The gate is *learned jointly* (a scalar head trained
to predict whether the slow path would change the argmax) — no
hand-coded "difficulty detector".
**Falsify.** Measure accuracy-vs-latency Pareto vs single-path model.
Win = strictly better Pareto (same accuracy, ≥3× fewer slow-path
tokens). Lose = strike (gate errors compound — measure recovery rate
on HumanEval).

### A4. Weight-Tied Recurrent Depth (run-time depth, constant params)
**Claim.** Depth buys hierarchy, width buys memory — but parameters
buy neither if we *iterate the same block* with a learned halting
signal (ACT-style ponder). A 6-block model run k∈[2,12] times
(adaptively, per sequence) behaves like a 12–72-block deep net with
6-block parameters: depth for free, under 25 MB.
**Novelty axis.** Per-token adaptive depth on a *byte* model with a
ponder head trained end-to-end (prior art: ACT/Universal
Transformers exist — the claim here is that adaptive depth specifically
pays off at ≤25 MB where depth is the scarcest resource).
**Falsify.** Fixed-depth-12 vs tied-6-iterative at equal params.
Win = better loss/HumanEval per MB. Lose = strike (iteration cost
erases the win at CPU speeds — measure tok/s).

### A5. External Differentiable Scratchpad (memory, not weights)
**Claim.** Intelligence ≠ parameters. A differentiable key-value
scratchpad (linear-attention associative memory, ~2 MB) lets the model
*store* intermediate results across a 100 KB program context without
growing the window. Trained by next-token loss with a write-gate head.
This is the "agent remembers what it tried" mechanism — the thing a
25 MB model otherwise lacks.
**Novelty axis.** Scratchpad written by the *decoder* during code
execution traces (trained on raw (state, action) traces from running
real programs — no labels), read by attention at every layer.
**Falsify.** Long-context code repair task (bugs at offset 50 k).
Win = fixes that require remembering early state. Lose = strike
(memory writes noise the gradient — measure).

### A6. Forward-Forward on CPU (no backprop through time)
**Claim.** Backprop-through-256-timestep sequences is the CPU
bottleneck. Forward-Forward (Hinton 2022) trains layer-local with
positive/negative passes — 2–3× cheaper per step on ARM, trivially
parallel across shards (each layer's statistics aggregate across
machines without locking). Hypothesis: at equal wall-clock it beats
BP on small models.
**Falsify (cheap!).** Train identical H3 with FF vs BP, 1 h each.
Win = within 5 % of BP val loss at ≥2× step rate → adopt for the
sharded regime. Lose = strike (documented — FF lags on hierarchy).

### A7. Bit-Serial / ternary runtime (efficiency, not intelligence)
**Claim.** Snapdragon 460 (Kryo 240, no INT8 path of note) runs
*ternary × ternary* matmuls via LUT at ~4× int8 throughput and 1/4
memory traffic. Post-training Ternary Weight Network + learned
scale-per-channel: 25 MB → 8 MB at ≤2 % loss regression (verify!).
**Falsify.** Quantize trained H3 to {-1,0,1} per row; measure bpb +
HumanEval delta + measured ARM tok/s (in-sandbox proxy: numpy LUT).
Win = ≥1.5× tok/s at <2 % bpb cost. Strike otherwise.

### A8. Retrieval-Wrapped Reasoning (the E2 result, promoted)
**Claim.** Already empirically supported: E2 (retrieval over frozen
text8) scored 23.3 % MMLU + 2/2 probes with *zero* training while E3
(dense, same CPU budget) scored 22.5 % + 0/2. External memory beats
internal weights at this scale. Promote retrieval from "baseline" to
*architectural component*: every agentic step may query the scratchpad
index (code docs, prior traces) before decoding.
**Falsify (next).** Agentic PDF task with/without retrieval over the
python docs — measure task success rate.

---

## B. Agentic evaluation (the user-facing test)

`scripts/v2_agentic_eval.py` — normal-prompt agent loop, both
backends, same tools:

1. **PDF edit**: "Make page 2 of this PDF landscape and stamp
   'DRAFT' on it" — model sees the file, writes Python (pypdf),
   execution feedback loops up to N turns, official-ness = output PDF
   verified programmatically (page rotation + watermark text present).
2. **Data wrangling**: CSV → filtered/sorted/derived columns, verified
   against held-out expected output.
3. **Multi-file refactor**: rename a function across files, tests pass.

Score = tasks solved / tasks, plus turns-to-solve, plus tokens burned.
MiniCPM5-2B vs proposer — identical harness, temperature 0.

---

## C. Order of experiments (next)

1. **E6** HumanEval: MiniCPM baseline (running) → proposer v0 → table.
2. **E7** agentic PDF head-to-head (B1) — the "real coding with a
   normal prompt" demonstration.
3. **A1 conv-tokenizer** — cheapest architectural leap, biggest
   compute win if it holds (16–64× attention saving).
4. **A4 tied-depth** — the ≤25 MB depth lever.
5. **A6 forward-forward** — only if sharded wall-clock becomes the
   binding constraint.
6. **A8 retrieval-in-the-loop** for agentic tasks (already evidenced).

Struck ideas will be recorded here with their failure numbers.
