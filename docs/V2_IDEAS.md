# V2 — Creative Architecture Ideas (research agenda)

Status: living document. Every idea is a *hypothesis*, not a decision.
Rule: an idea earns its place in the model only by winning a controlled
experiment against the current baseline (plain byte-transformer, H3 v0)
on the same data, same budget, same eval. Losers are struck out with
the reason. Nothing here may become a task-specific solver — all
learning is domain-agnostic gradient descent on raw bytes.

## Novelty protocol (user directive, 2026-12-21)

Ideas are generated first, then **web-searched for prior art before
being used**. If it exists, it is struck — we do not present existing
architecture as new. Most generated ideas DO exist (they came from the
same literature the idea-generator was trained on); finding the
non-existing ones is itself a research project, run continuously
alongside training. Audit log below; new batches get appended.

### Audit log — batch 1 (original A-set), searched 2026-12-21

| idea | verdict | closest prior art |
|---|---|---|
| A1 conv byte-hierarchy, 4-bytes/step | **STRUCK** | MegaByte (Yu et al. 2023, fixed-stride patches); BLT (Meta, arXiv 2412.09871, entropy patches + local encoder/decoder) |
| A1.1 micro-AR group head | **STRUCK** | EvaByte (HKU 2025, multi-byte heads + self-speculative decode); Dynamic Multi-Byte Prediction / Latent Causal Attention (arXiv 2608.15454, 2026); MegaByte local decoder |
| A2 surprise-weighted loss | **STRUCK** | uncertainty-weighted curriculum learning (VideoQA/NMT literature), SPL re-weighting |
| A3 twin-system entropy gate | **STRUCK** | AMOR (arXiv 2602.13215, entropy gate SSM→attention), Mixture-of-Depths, TriRoute, dual-path deep/wide gating (2605.30202) |
| A4 weight-tied adaptive depth | **STRUCK** | ACT (Graves 2016), Universal Transformers, PonderNet, Mixture-of-Recursions |
| A5 differentiable scratchpad | **STRUCK** (as mechanism) | NTM/DNC, Memory Transformer, Unlimiformer; tool-scratchpads are widespread in agents |
| A6 forward-forward training | **STRUCK** | Hinton 2022 + Scalable FF (2501.03176) and follow-ups |
| A7 ternary/LUT runtime | **STRUCK** | TWN/XNOR/BitNet family (BitNet-b1.58 mobile deployments documented) |
| A8 retrieval-wrapped reasoning | not new as mechanism (RAG/RETRO); **kept only as a SYSTEM component**, never claimed as an invention | RAG, RETRO, retrieval heads |

### Audit log — batch 2 (generated during first training run)

| idea | verdict | closest prior art |
|---|---|---|
| online self-extending vocabulary during training | **STRUCK** | Vocabulary Curriculum Learning (arXiv 2502.17910), AVocaDo (2021), I-BPE |
| multi-horizon anticipatory loss | **STRUCK** | Multi-Token Prediction (Gloeckle 2024; DeepSeek-V3 MTP) |
| differentiable structural positions (indent/paren depth from raw bytes, no parser) | weak — tree-based PE exists (Tree-Enhanced CodeBERTa 2507.04003, Tree-Transformer, DASTT) but all require **tree-sitter parsers**; the no-parser differentiable stream is unverified | keep as candidate component, test only, no novelty claim |
| run-length/byte-duration head for whitespace runs | unverified (no exact hit; compression↔prediction essays only) | candidate component, needs deeper search |
| on-policy self-generated data mixing, verification-gradient, model soup, gradient routing, registers, adaptive span, self-speculative, TTT, contrastive LM, cycle consistency, latent stacks… | **STRUCK** en bloc | each has an established family (STaR/ReST; RLVR; SWA/soup; Gradient Routing; registers; Sukhbaatar span; spec-decoding; TTT; CPC; cycle-consistency; neural stacks) |

### Audit log — batch 3 (generated during big-round training)

| idea | verdict | closest prior art |
|---|---|---|
| federated CPU training recipe (shards + checkpoint averaging) | **STRUCK as mechanism** | FedAvg (McMahan 2017) and its many LLM applications (EuroHPC federated 27B training, FedLoRA guides, serverless FedAvg arXiv 2604.22072). Retained only as our *measured recipe* (incl. the shared-init failure finding), not as an invention |
| per-layer / adaptive-depth multi-token deep supervision | **STRUCK** | AdaMTP (arXiv 2608.00434), block-local NTP deep supervision (arXiv 2610.04867), MTP heads (Gloeckle/DeepSeek-V3) |
| byte-level mobile niche (tokenizer-free, ≤25 MB, agentic, Snapdragon) | **UNOCCUPIED** (verified: mobile tiny models are all tokenized; byte-level stops at 6.5 B research models — EvaByte) | this is a positioning claim, not a mechanism claim |

Cumulative verdict after three batches: **mechanism-level novelty in
LM architecture is essentially saturated** — every single-mechanism
idea generated so far has a close prior. The project's honest novelty
resides in (1) the unoccupied system niche, (2) empirical findings at
this scale (federated-init failure, A1 quality gap, context-starvation
measurements), and (3) continued search — batches 4+ run with each new
training cycle until a genuinely unclaimed mechanism survives a deep
search.

### Positioning finding (survives the audit)

The mechanism space of *large* LMs is saturated, but the **niche** is
not: no existing model is a **tokenizer-free byte-level agentic coder
under ~25 MB, trained federated-CPU, targeting Snapdragon-class
phones** (mobile tiny models are all tokenized: FunctionGemma 270M,
LFM2.5-350M, TinyChat15M, BitNet — byte-level work stops at 6.5 B
research models). Our claim to novelty will rest on (a) this unoccupied
system design, (b) the measured federated-CPU training recipe
(shared-init averaging and its failure mode), and (c) whichever
*components* survive controlled experiments — presented as components,
never as first-in-world mechanisms unless a deeper search confirms.

**Future bar (user, 2026-12-21):** after beating MiniCPM5-2B
*reliably*, the target moves to **MiniCPM5-15B-A2.5B** for agentic
tasks — its runtime must use the **dedicated minicpm5 tool-call
parser**. Same size constraints (phone, Snapdragon 460) still apply.
Recorded here so the escalation is pre-registered before it begins.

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

---

# Batch 4 — deeper search (2026-12-21, during big round)

Protocol followed strictly: generate first, then search each with
multiple phrasings; strike on any solid prior art. Five candidates,
five strikes — but with much stronger specific neighbours than
batch 1–3 found (these document *where* the remaining white space is).

| # | idea (first-principles form) | verdict | decisive prior art |
|---|---|---|---|
| B4-1 | **(byte, run-length) output alphabet** — the LM emits `(b, k)` pairs so one forward pass writes k identical bytes; code's whitespace runs would shrink decode passes ~2× | **STRUCK** (occupied class) | H-Net dynamic chunking (2507.07955, learned end-to-end chunking matching BPE at >1B — the radical form of this idea); RLT run-length tokenization (2411.05222, NeurIPS'24, input side, video); RLE output tokens for segmentation (2602.21627, Pix2Seq); PCAP-LM motif RLE (2607.28100) |
| B4-2 | **asymmetric-precision I/O** — cheap/quantized input side, full-precision output head | **STRUCK** | mixed-precision architectures are standard practice (BitNet hybrids keep embeddings/head BF16/FP8 while body is ternary; Muse-Glimmer NVFP4/INT4 schemes; BitEmbed multi-precision outputs) |
| B4-3 | **optimizer-velocity as inference memory** — AdamW first moments carried into decode as session memory/fast weights | **STRUCK** | TTT family (2505.23884 LaCT; E²-TTT explicitly closes over fast-weight *momentum* states); Plastic Transformers (Hebbian/gradient plastic FFNs, meta-trained two-timescale loop, TMLR submission) |
| B4-4 | **auxiliary reverse-direction loss** — every position also supervised to predict its LEFT context, densifying the training signal 2× | **STRUCK** | Meet-in-the-Middle (Microsoft — forward+backward LM agreement regularizer); REDER duplex bidirectional training (NeurIPS'21); reverse-modeling pretraining (2410.09817); reversal-invariance analysis (2511.00341) |
| B4-5 | **next-occurrence-distance auxiliary head** — head predicts how far until each byte repeats, giving explicit copy pointers | **STRUCK** | Token Order Prediction (2508.19228) — auxiliary ListNet head ranking upcoming tokens by next-occurrence distance; MTP/adaptive-MTP heads (2608.00434) cover the offset-prediction class |

## Cumulative verdict after batch 4 (30+ ideas searched)

Mechanism-level saturation confirmed under deeper search: every
single-mechanism architecture/training idea struck within 1–3
searches of specific, often recent, prior art. The strongest prior
art found (H-Net, TTT/momentum-TTT, MIM, TOP, mixed-precision
native-BitNet, EvaByte/LCA) now maps the boundary precisely:

* **tokenization-free modeling** → H-Net owns the learned-chunking form;
* **adaptive compute / test-time state** → TTT, ACT/MoD, CALM own it;
* **bidirectional + multi-horizon supervision** → MIM, MTP/TOP own it;
* **quantization-native mixed precision** → BitNet family owns it;
* **what remains unoccupied** = the *system niche*: tokenizer-free
  byte-level ≤25 MB agentic coder, trained federated-across-CPU-VMs,
  running on Snapdragon-class phones — plus our empirical findings
  (shared-init federated failure, A1 falsification, context-starvation
  diagnosis) and the weak-but-live C3 (parser-free structural positions).

Batch 5 candidates to generate next cycle: attack corners NOT adjacent
to the five occupied families above (e.g. communication-constrained
training schemes specific to artifact-only VM clusters; phone-side
runtime/accuracy co-design; corpus-traversal orders).

---

# Batch 5 — non-adjacent corners (2026-12-21)

Candidates deliberately drawn OUTSIDE the five occupied families:

| # | idea | verdict | decisive prior art |
|---|---|---|---|
| B5-1 | **newline-derived (line, col) 2D positions** — parser-free two-axis positions from `\n` bytes only, for code structure without tree-sitters | **STRUCK** | 2D-RoPE (2607.16072: newline as row separator, (row,col) RoPE, + learned Auto-2D-RoPE); BiPE (He et al. 2024: segment boundaries from full stops/line breaks, abs-PE within + RoPE across); CoDE (ACL 2025: code as lines×tokens with SAE line-anchor dependency encoding) |
| B5-2 | **line-hierarchical attention** — shallow layers model within-line tokens, deep layers model line-to-line | **STRUCK** | Bugsplorer (2312.11889: two-level token/line transformers); DeepLineDP/BAFLineDP (Bi-GRU + line pooling); CoDE layer split (shallow in-line, deep inter-line); H-Net covers the generative form |
| B5-3 | **artifact-mediated 20-runner training cluster** — VMs exchange state only via CI artifacts (high-latency bus), FedAvg over checkpoints | **STRUCK** (system) | NeuralMesh (github SouthPaw302/NeuralMesh): 20 parallel GitHub Actions runners ×2 waves, artifact checkpoint exchange, cross-run continuation — explicitly a distributed-learning-on-Actions prototype; mechanism underneath = FedAvg (Wikipedia/SC'25 epoch-end weight averaging) |

## Cumulative verdict after batch 5 (35+ ideas searched)

Even the *non-adjacent* corners are occupied — including the exact
system pattern this project uses (20 Actions runners + artifacts
exists as a prototype elsewhere). NeuralMesh's own headline result
is a negative one (peer distillation +0.48% MSE, no promotion),
independently echoing our shared-init federated failure finding.

Standing conclusion (unchanged, now with 5 batches of evidence):
the publishable core = (a) the unoccupied *combination* — tokenizer-free
byte-level ≤25 MB agentic coder trained federated-on-CI for Snapdragon,
(b) empirical findings + falsifications, (c) benchmark wins vs
MiniCPM5-2B → MiniCPM5-15B-A2.5B. Novel single-mechanism claims are
not available; stop claiming them, keep testing components on merit.
