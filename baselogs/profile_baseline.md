# E-1 — MiniCPM5-2B baseline profile (independent, in-sandbox)

Date: 2026-12-17. Hardware: 2 vCPU x86-64, 3.9 GB RAM, no GPU.

## Model identity (independently established)

* OpenBMB **MiniCPM5-2B**, released 2026-09-07 (OpenBMB/MiniCPM,
  `openbmb/MiniCPM5-2B` model card): dense LlamaForCausalLM,
  **2,516,756,480 parameters** (1,981,982,720 non-embedding), 42 layers,
  GQA 16 Q / 2 KV heads, 131,072 context, Apache-2.0.
* Vendor-reported capability: avg **53.9** across 34 benchmarks (2B-class
  SOTA, above Qwen3.5-4B's 51.1); MMLU-Pro 70.8, AIME-2025 86.5,
  LiveCodeBench v6 69.1, GPQA-Diamond 70.2. Trained with deep-thinking SFT
  (400B tokens) + RL + on-policy distillation.
* Execution artifact in this sandbox: `MiniCPM5-2B-Q4_K_M.gguf`,
  1,561,318,368 bytes, **sha256 verified** against the mirror manifest
  (`ec2d5801...602fd`), run in llama.cpp (master @ 2026-12, CPU, 2 threads).

## Measured profile (same harness as the battery)

| metric | value |
|---|---|
| model load time | 5.57 s |
| prompt eval | **26.79 tok/s** (13-token prompt, 37.3 ms/token) |
| generation | **8.79 tok/s** (113.8 ms/token) |
| peak RSS (llama-server, Q4_K_M, ctx 4096) | **2,750,328 kB (2.62 GiB)** |
| model bytes on disk | 1,561,318,368 (1.45 GiB) |
| response to MC probe ("capital of France", 4 options) | 8.9 s → correct letter |
| deep-thinking behavior | `reasoning_content` stream; a single GSM8K probe spent 512 tokens (66.5 s) *without finishing the thought* |

## Behaviour notes

* The chat template exposes `enable_thinking` (Jinja kwarg). Direct mode
  (`enable_thinking=false`) answers immediately (MC ~0.6 s, sorting ~2 s);
  deep-thinking mode is 30-100× slower per answer on this CPU and is
  evaluated on a subset in E-6.
* Benchmark runs therefore report **both** configurations; the comparison
  against WEFT uses the stronger of the two per task.

Raw commands and outputs: `baselogs/profile_baseline.log` (this file is the
transcription; the harness prints timings per item into
`baselogs/llm_direct.json.items.jsonl`).
