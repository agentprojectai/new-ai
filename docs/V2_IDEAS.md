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

# Batch 6 — beef-facing candidates (2026-12-21, during ctx-ablation tests)

| # | idea | verdict | decisive prior art |
|---|---|---|---|
| B6-1 | **context-length curriculum** — train short→long (128→256→512→1024) within a run, cheap tokens first | **STRUCK** | GrowLength (Jin et al. 2023: staged sequence-length pretraining, same-token budget, faster convergence); staged 4K→32K→128K→1M adaptation is standard long-context practice (CMU 11-768 notes; Llama-3; ProLong two-stage 64K→512K) |
| B6-2 | **barrier-free rolling aggregation** — shards upload partial checkpoints continuously; coordinator averages whatever exists (no round barriers) | **STRUCK** | FedFa (2404.11015: fully async, sliding-window buffered aggregation, no barriers); FedAsync (staleness-weighted); Meta async FL @100M devices; Hogwild |

Note for next batches: recipe/curriculum and async-FL corners are as
saturated as architecture corners. Remaining untested-in-our-project
levers are empirical, not novel: ctx operating point (test matrix T1
running), A1.1 convar decode (test arm pending RAM), corpus
composition (wave 2), retrieval value (needs trained models).

---

# Batch 7 — corpus traversal order (2026-12-21)

| # | idea | verdict | decisive prior art |
|---|---|---|---|
| B7-1 | **file-sequential / curriculum-ordered corpus traversal** instead of uniform-random windows | **STRUCK** (as claim) | temporal-order vs shuffled pretraining (2605.22769, 6B models); developmental-order curriculum (moral-os paper); systematic curriculum study (2506.11300: 200+ models, compression-ratio pacing −39.5% steps, ordering beats same-subset shuffle) |

Practical note: the field says ORDER MATTERS (up to ~3.5% final gain,
17–40% fewer steps) — compression-ratio pacing is the best-supported
metric. Revisit as an engineering trial (wave 3) if T1/T2/Actions
signals say data efficiency is still the binding constraint; do not
claim it as novel.

---

## Batch 8 — niche confirmation & narrowing (2026-12-21, while wave-1 trains)

**N8a — byte-level small coding agent on consumer/ARM hardware (the
differentiator claim).** Prior art found:
- **Veritate / Carpathian** (carpathian.ai, Jul 2026): byte-level 85M
  and 800M models, tokenizer discarded, trained on a single M3 Ultra.
  Direct occupant of "byte-level LM on consumer hardware". Crucially
  they report **"streaming-attention-sink collapsed into repetitive
  byte loops at sequence lengths 256–512 bytes on our 85M"** —
  independent corroboration of our G3 repetition-collapse finding at
  small byte-model scale (cite in results write-up; our diagnosis adds
  the def-signature-truncation cause for E6 specifically).
- ByteFlow Net (ICLR 2026, arxiv 2603.03583): adaptive coding-rate
  chunking — occupies learned byte segmentation (same family as H-Net,
  already struck).
- **FederatedBytes (arxiv 2610.22906)**: tokenizer-free byte-level
  small LMs **with federated learning** — occupies "byte + federated".
  Niche narrows to: *agentic coding competence* (E6/E7) at ≤25 MB with
  empirical agentic findings (def-window alignment, ctx operating
  point, byte-format multi-turn repair) — not the bare combination.

**N8b — self-supervised tool/API use.** Toolformer (arxiv 2302.04761)
occupies inline `<API>` token insertion filtered by loss reduction
(needs ≥775M params for tools to emerge; 5–8 demos per API). Our E7
angle is adjacent but distinct: **API competence written as ordinary
code** (no call tokens, no demos — pypdf/reportlab knowledge from raw
library source). Verdict: partially open; do not claim "self-supervised
tool learning", claim "API competence from raw library source alone".

**Survivor adjustments**: the umbrella niche statement in batch 7 must
drop "byte-level federated" (FederatedBytes) and "byte-level on
consumer hardware" (Veritate) as claimed novelties; keep agentic
coding @ ≤25 MB + empirical findings + ARM federation *engineering*.

---

## Batch 9 — execution-feedback self-improvement (2026-12-21) — STRUCK

Candidate: train the byte LM to self-repair from execution feedback
(own the E7 retry loop as a learning mechanism, not just a harness).

Prior art (all occupy it):
- **Self-Debug / SelfEvolve / iterative self-repair** — prompt-based
  repair with execution results is standard (arxiv 2604.10508 shows
  prompt-only repair working at 8B across 7 models; cites Self-Debug,
  Olausson self-generated tests, CYCLE 350M–3B self-refine fine-tuning,
  LeDex SFT+RL self-debug).
- **CTRL** (arxiv 2502.03492): critic trained via GRPO on execution
  feedback; critique×3 lifts pass@1 substantially.
- **SRT** (ACL 2024): Self-Refinement Tuning from natural-language
  feedback, two-stage SFT+DPO.
- **Test-time Recursive Thinking** (arxiv 2602.03094): rollout
  self-ranking + execution-based test selection, no external feedback.
- **Self-Execution Simulation** (arxiv 2604.03253): SFT on execution
  traces + RL with verifiable rewards.

Verdict: mechanism claimed nowhere by us. E7's feedback loop stays a
**system component** (like A8 RAG): byte-format retry harness around
the model, documented as engineering, not a research contribution.

---

## Batch 10 — RADIANT brainstorm strikes (2026-12-21 evening, 15 candidates)

Source list: `docs/RESEARCH_RADIANT.md` (cross-domain generation pass).
Every candidate searched; **all 15 struck**. Durable landscape facts:

| candidate (source domain) | occupied by |
|---|---|
| entropy-gated cascade / early exit (CPU branch pred.) | **CALM** NeurIPS'22 (confidence thresholds, state propagation, 3× decode) |
| state-keyed specialist routing (lexer states → MoE) | MoE family + arxiv 2606.14398 (syntactic-template task routing); emergent syntactic specialization documented |
| HDC agent workspace (Kanerva VSA) | Kanerva 2026 (2503.23608) agent-memory-with-HDC + HN/2026 VSA agent-memory builds |
| prototype/VQ compressed attention (ANN search) | **VQ-attention** (Lingle'23), **OVQ-attention** Zyphra 2602.03922, Transformer-VQ 2309.16354, SCOUT 2509.00935 |
| multi-scale consistency objective (RG physics) | vision cross-scale KL (MSA-ViT/MGLL/HCL) + **PHOTON** 2512.20687 (recursive consistency), **HiLP** 2608.05806 (multi-scale aux → HumanEval 8.77→11.33), **LCA/MBP** 2608.15454 |
| structural auxiliary targets (program verification) | SAT 2404.07471, CodeT5/GraphCodeBERT structural pretraining |
| synthetic-gradient depth-shard 20-VM (DNI) | **DNI** Jaderberg 2016 explicitly for distributed/multi-machine training |
| kNN/episodic dual memory (hippocampus) | kNN-LM 2020, memory-augmented NNs |
| differentiable stack for scopes (parsing) | Graves neural stacks, neural PCFGs |
| iterative refinement decode (turbo codes) | discrete diffusion LMs (RADD/SEDD), TRT |
| predictive-coding error-only pass (cortex) | predictive-coding networks, PC-transformers |
| edit/diff pretraining (version control) | **Coeditor** ICLR'24 (PyCommits), AST-FIM 2506.00204, GitHub Copilot unified edit model 2611.33314 |
| exact-match cache recall (chess transposition) | cache LMs (Rosenfeld'96), LLM exact/semantic caching systems |
| count-prior + neural residual (compression) | **EMNLP'22 residual n-gram↔neural logits learning**, MODLM 2016, logit-injection 2601.16224 |
| hard-example curriculum (OHEM/focal) | data-selection-for-LM literature |

**Implication**: single-mechanism architectural claims are mined out at
2026 saturation. Surviving claim space = (i) the *niche* (tiny
tokenizer-free byte agentic coder), (ii) *systems* (20-VM federated +
byte-format harness + KV engine parity), (iii) *findings* (ctx inversion
at 10.8M, equal-budget tradeoffs, repetition corroboration), (iv)
*combinations* nobody has assembled for this niche. Continue generating
in fresh batches (11+) — per protocol the search must keep running.

---

## Batch 11 — assumption-flip pass + anomaly-derived hypotheses (2026-12-21 evening)

**Generation strategy (c): flip every standing assumption** of our own
setup and check the flipped version: predict-previous-byte (→ FIM/BERT,
struck), one-model→committee (→ MoE, struck), gradient→kernel/kNN-LM
(struck), left-to-right→outside-in (→ syntax-guided, struck), corpus→
memory (→ RAG, struck), uniform loss→execution-criticality (→ RLVR,
struck), fixed→growing architecture (→ NAS, struck), model→tests-first
(test-driven generation, struck), attention→future (→ diffusion/TRT,
struck), single window→session state (→ Transformer-XL/streaming,
struck). **All ten flips land on occupied ground** — recorded so they
are not re-attempted.

**Generation strategy (d): mine OUR OWN anomalies into hypotheses**
(step 1→2 of the 7-step cycle):

| anomaly (measured) | hypothesis | test |
|---|---|---|
| AN1: @512 val worse than @256 at equal budget | optimization-speed issue (longer credit assignment at fixed lr/steps), not capacity | replicate inversion (t1 pair retraining); then @512 with 2x steps |
| AN3/AN4: repetition collapse + `def` emitted 111/164 but 0 bodies parse | argmax decode has no anti-repetition pressure; training never sees its own rollouts | scheduled-sampling-style rollout penalty is RL-family (struck) → keep as diagnosis, attack via data (anchor) + harness (byte-format retries) |
| AN5: in-train val ~1.9 vs common-slice val ~2.4-2.6 | slice-position distribution shift: train slice sits in early-alphabet files (cpython), eval slice in late (django/requests) — absolute NLL inflated, relative comparisons still valid | measure per-subdir NLL of the eval slice (methodology note for the paper) |
| AN6: production run 22/30 for a long stretch | r2 shards genuinely slower (2500 steps) vs stuck | job-level poll; timeout 240 min is the backstop |

**Strategy (e): mine stated open problems** of frontier papers (HiLP:
adaptive lookahead horizon + latent-collapse diagnostics; Efficiency
Gap in Byte Modeling2605.12928: *structural biases against byte
context-fragility* = their explicit open problem; Veritate: attention-
sink retry at 1B): the fixes they suggest (hierarchical masking, FIM,
adaptive patching) are already owned (FIM/BLT/H-Net) → the OPEN part
usable by us is (i) their *measurement* tools (emergent-segmentation
entropy probe — becomes a FINDING candidate for our model) and (ii)
byte-robustness training which reduces to occupied augmentation families.

---

## Batch 12 — cross-domain generation pass, all searched (2026-12-22)

Source list: `docs/BATCH12_GENERATION.md` (7 candidates generated
first, then searched). **All 7 struck.** Cumulative tally batches 10–12:
**29 candidates → 0 single-mechanism survivors.**

| # | candidate (source domain) | occupied by |
|---|---|---|
| X1 | segment-boundary KV detach, full forward attention | **arxiv 2605.11744** (training–inference consistent segmented execution: forward sees all past KV, gradient only through carried KV, TBPTT K=1) + CST 2609.09157 (boundary credit scaling γ) + textbook TBPTT |
| X2 | trained lag-inhibition pathway vs repetition loops | **ARC/CF-HoT** (HF: ~50K-param learned repetition-risk predictor + targeted decode intervention, 48% repetition reduction), **DITTO** 2206.02369 (trained pseudo-repetition penalty), copy suppression 2310.04625/ACL'24, inhibition heads 2406.09519, repetition neurons (2025), Mahaut & Franzon 2504.01100 |
| X3 | harmonic coupled-oscillator PE | RoPE already = "bank of complex oscillators, geometrically spaced" (2602.10959 phase-modulation analysis, Nyquist bound on base); sinusoidal = rotating wheels; FIRE = learned per-head relative functions; coupling = shared-across-layer convention |
| X4 | head-independence / ICA regularizer | **disagreement regularization** (Zhao et al. 2018: subspace/position/output disagreement losses) + diversity loss 2209.06096 (orthogonal attention probabilities, λ-weighted) |
| X5 | dynamic sparse update training | **RigL/SRigL** 2305.02299 (structured DST, 3.4× CPU linear-layer speedup at 90% sparsity — kept as engineering option for inference) |
| X6 | sponge absorb/squeeze fixed-state streaming | linear-attention/SSM family (Mamba-2, Gated DeltaNet), **Born Attention** (constant-state decoding, O(Td²), even byte-level PG-19 numbers), PRECOG 2608.02560 (O(1) SSM state injection), MSLA |
| X7 | sibling weight-block crossover (shared-init federated) | block-wise crossover of weight arrays (Lopes 2005.04153), **stitching for neuroevolution** (competing-conventions + stitch layers), Wordle module crossover, EXAMM/NEAT weight inheritance — shared-init removes the stitching need but the crossover family is old; kept as *optional eval-only engineering trial* on the 20 shard artifacts |

**Standing conclusion (3 consecutive batches)**: single-mechanism
architectural claims are exhausted for this niche at 2026 saturation.
Claim space remains: (i) niche — tiny tokenizer-free byte agentic
coder, (ii) systems — 20-VM federated training/eval + byte-format
harness + KV engine parity, (iii) findings — ctx inversion, equal-
budget tradeoffs, repetition corroboration, scale curves, (iv)
combinations nobody assembled for this niche. Research effort shifts
to *measurement-driven* work: AN1 falsification arms (t7 2× steps,
seg-detach prototype), size lever (t4 d512), wave-3 data lever
(20-VM run 50971666381), and inefficiency fixes.

## Batch 13 (2026-12-22) — targeted at the AN7 E6 pathology

| # | Candidate | Prior art found | Verdict |
|---|---|---|---|
| Y1 | Docstring→body curriculum / loss weighting at docstring boundaries | AST-weighted loss (SQL/SVRF T5 2507.00352), AST-T5 structural weights, TreeDiff AST masking 2508.01473, AST-PAC 2602.13240 | STRUCK — syntax/AST-weighted objectives fully occupied |
| Y2 | FIM for byte-LM without special tokens (comment sentinels) | Bavarian 2022 (canonical FIM: PSM/SPM, 50–90% rate, char-level splits), StarCoder/CodeLlama/DeepSeek-Coder variants, byte-level FIM sampling (Phan 2024, Byte-Token Lemma) | STRUCK (AN3 reaffirmed with deeper search) — **flagged tension: FIM is the textbook fix for our exact E6 failure mode; excluded only by the novelty protocol, not by evidence** |
| Y3 | Self-distillation on passed E6 completions (STaR-style) | STaR 2203.14465, ReST family | STRUCK |
| Y4 | Decode-time repetition penalty for byte loops | CTRL repetition penalty 1909.05858 + successors | STRUCK (existing → excluded by protocol) |

Standing: batches 1–13 = 33 candidates, 0 survivors.

## Batch 14 (2026-12-22) — cross-domain genesis (docs/CROSS_DOMAIN_GENESIS.md)

20 unrelated domains mined (fluid dynamics, ceramics, music/audio,
cartography/TDA, cardiology, structures/fatigue, chemistry, brewing,
horology, optics, typography, ecology, geology, sailing, ornithology,
hall acoustics, cooking, bookbinding, locksmithing, epidemiology);
44 candidates collected in the genesis archive; Tier-1/Tier-2 searched:

| ID | Candidate | Prior art found | Verdict |
|---|---|---|---|
| C1 | Multigrid cascade: parallel byte streams @1,1/4,1/16 + conservative restrict/prolongate, loss at all scales | MegaByte 2023, MBLM 2502.14553, DeepMem 2611.05255 (TWO parallel streams, dyadic hierarchy, cross-scale gating — near-verbatim), ByteFlow ICLR'26, FlexiTokens/HNet/BLT, Garg multi-scale transformers 2005.00581; V-cycle-in-network: UGrid 2408.04846, learnable multigrid GNN 2608.29082, neural multigrid 2402.05563, CTAL 2612.31040 | STRUCK (occupied from both directions) |
| C16 | Persistence pruning (topological simplification rule) | neural persistence Rieck 1812.09764, T-IMP 2206.06563, temporal-persistence pruning (BSP, Hu frequency, Wegner, one-cycle stability 2501.13439), B-PAS | STRUCK |
| C36 | Optical-size conditioning (length-conditioned weights, text/display modes) | LAIN 2601.19142 (length-conditioned prompts + length-modulated attention), Length-Adaptive Transformer ACL'21, ASEntmax 2506.16640 | STRUCK |
| C19 | Refractory event-triggered computation | Eventful Transformers (token gating, top-r events), Event-Driven LMs 2608.30439, Event Transformer 2204.03355, mixture-of-depths family | STRUCK |
| C15 | Cauchy-Riemann conformal layer constraints | CR Regularization 2612.17177 (differentiable CR residual — direct occupant), isometric regularization ICLR'25 | STRUCK |
| C22 | Miner-dose cumulative fatigue accounting per unit | no exact occupant, but temporal-importance family adjacent; benefit = B5 only (marginal) | PARKED T3 |
| C23 | Resonance diagnosis: loss oscillation locked to data-epoch cadence (Tacoma transfer) | experiment, not an architecture — no prior-art barrier | **PROCEED (7-step experiment)** |

Batch 14: 7 candidates, 0 architectural survivors. Batches 10–14: 36
candidates, 0 survivors. Standing conclusion strengthened: cross-domain
mining re-discovers the same occupied regions from new directions —
claim space remains niche+systems+findings; measurement-driven work and
C23-style anomaly experiments are the live research path.

## Batch 15 (2026-12-23) — post-matrix pass targeting the content wall

Generated first (7 candidates), searched second, depth 2, multiple
query phrasings. All struck as single-mechanism claims:

| # | Candidate (source) | Prior art found | Verdict |
|---|---|---|---|
| Z1 | test-file pairing: pack `module.py` adjacent to its `test_*.py` so bodies are followed by their assertions (raw-data spec→behavior linkage) | **CAT-LM** arXiv 2310.01602 (Rao et al.): pretraining on aligned code-test file pairs with a pair-separator token — direct occupant; also Jain CMU thesis (source-test coupling in pretraining/fine-tuning) | STRUCK |
| Z2 | import-graph / dependency-ordered stream (callers before callees) | data-ordering curriculum family thoroughly occupied: Beyond Random Sampling 2506.11300 (200 models, 18-45% step reduction), Curriculum Dynamics 2601.21698; no verbatim import-graph occupant but the ordering family is the claim | STRUCK (family) |
| Z3 | spec-gated loss: no loss on docstring interior, full loss on body given spec | **PanGu-Coder CODE-CLM** 2207.11280 (loss only on code subsequence, docstring = conditioning prefix) + Text-to-Code modality-relative pretraining EACL'24 (identical mechanism) + response-only loss SFT convention | STRUCK (verbatim) |
| Z4 | HDC hypervector agent workspace: bind (task, attempt, error) per turn, unbind for O(1) multi-turn context | context-compression-for-agents family occupied (Context Bookmarking AAAI'27 2612.12493 etc.); HDC+LLM hybrids exist in adjacent form; leverage limited to E7 (3 tasks) anyway | STRUCK (family + low leverage) |
| Z5 | doctest-stream packing: extract `>>>` blocks next to their source functions (I/O behavioral pairs from raw data) | no verbatim occupant surfaced, but pairing/alignment family = CAT-LM territory; weak novelty, medium benefit | STRUCK (family) |
| Z6 | PPM/WEFT syntax prior mixed into byte-LM logits at decode (weightless+neural hybrid decode) | **Veritate** (carpathian.ai byte-LM study): n-gram corpus prior at logits = 36% perplexity regression + induced looping ("a static corpus prior overrides the model's own plan"); matches our AN26/AN29 read | STRUCK (evidence-backed) |
| Z7 | byte-LM function-completion niche itself (claim check) | occupied niche: tiny-python-llm-14m (HF: 14M params, HumanEval 0.6%, same repetition/docstring-continuation pathologies), Veritate 85M, ByT5/BLT/MambaByte | niche = prior art; claim space stays systems+findings |

**Tally batches 10-15: 43 candidates, 0 single-mechanism survivors.**
Standing conclusion reaffirmed for the sixth consecutive batch.

**Survivors are combinations/diagnostics/systems, not mechanisms:**
1. **t13 = anchor-def @ ctx512** — sanctioned winner-combo (t6 structure
   signal × t7 context win); running in the sandbox (chain: train 4000
   steps → E6-40 → analyzer).
2. **AN32 failure taxonomy** (`scripts/e6_failure_taxonomy.py`) —
   jsonl-only capability-chain measurement; found the bind wall (below).
3. **Arm-hunt workflow** — fan experiment ARMS across the 20-VM fleet
   (matrix over configs, 1-2 shards each) so the sandbox's sequential
   chains become fleet-parallel; the "new way" of splitting work the
   user asked for. Systems claim, no prior-art barrier.

**Niche audit note (from Z7's search):** independent confirmation of our
pathologies exists in tiny-python-llm-14m (54% line-repetition,
"after an MBPP docstring it writes imports, the way its training files
begin", never trained on task→solution pairs) — and its stated remedy
(direction: instruction-style training) is excluded by our raw-data
protocol; our levers must stay data-format/windowing/scale.

## Batch 16 (2026-12-23) — bind-wall deep search (2 candidates, depth 2)

| # | Candidate | Prior art found | Verdict |
|---|---|---|---|
| Z8 | "induction-guided scaling": adopt the induction-head account of in-context copy ([A][B]…[A]→B, 2-layer minimum, phase-change emergence, ~quadratic in context length — Olsson 2209.11895, mechanistic 2404.07129, subspace analysis 2511.01033) as the CAUSAL MODEL of AN32's bind wall: our 6-layer byte-LM should form byte-level induction circuits given enough data/steps; bind failure = circuits not yet formed | Established science, not claimed as ours. Nothing occupied on the byte-level instantiation (matching byte-prefixes of identifiers mid-token is a harder IH substrate than token IHs) | **PROCEED as measurement**: bind-probe trajectory through training should show the phase change; if it does, the scale lever (Wave E) is confirmed mechanistically. Findings-claim, not mechanism-claim. |
| Z9 | the failure itself: "code LMs don't bind signature parameters into bodies" as a measurable, named capability link | search for the measurement returned only compiler-tooling noise (transpiler rename bugs, Roslyn issues) — no ML paper owns this diagnostic | **PROCEED as findings**: AN32 taxonomy + bind-probe = our measurement. No occupant. |

Standing: batches 10-16 = 45 candidates → 0 mechanism survivors;
2 measurement/diagnostic survivors (Z8, Z9). The claim space is now
clearly: (i) systems (20-VM arm hunt, EOS, federation), (ii) findings
(bind wall + phase-change trajectory + ctx/val inversions), (iii) the
niche (tiny tokenizer-free byte agentic coder on ARM CI).

## Arm-hunt wave-1 design (2026-12-23, dispatch after Wave E + shard-eval)

Fleet arms (JSON for `v2-arm-hunt.yml`, corpus = same waves as Wave E
so the background is the controlled constant):

| arm | config (over t7 baseline: steps4000/chars4.95M/ctx512) | question |
|---|---|---|
| w1-cap512 | d512, steps2000, chars4.95M, ctx512 | capacity binding at the winning ctx (t4's E6 never landed — chains died) |
| w1-seg512 | extra `--seg-grad 128`, steps2000 | does segmental credit add anything at ctx512 (t5 never landed) |
| w1-eos | eos:true, steps2000 | EOS at real scale: val move? decode stops fire? (mechanics validated; learning needs scale) |
| w1-seed1 | seed 1, baseline config | reliability gate for t7's stmt>0 (decision rule: ×3 seeds) |
| w1-seed2 | seed 2, baseline config | same |
| w1-dedup | extra `--dedup`, steps2000 | AN22: do byte-dups feed the run pathology at stmt level? |

Local (sandbox, one training at a time, after t13): t9-shuffle
(decision rule pending), then bind-probe trajectories on t13/t9/wave-E
checkpoints (Z8 phase-change test).
