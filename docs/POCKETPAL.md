# PocketPal integration — the GGUF deliverable

Status: **stage 1 done** (model file), **stage 2 planned** (runtime).
PocketPal-ai (<https://github.com/a-ghorbani/pocketpal-ai>) is a
React-Native app that runs GGUF models locally via `llama.rn` /
`llama.cpp`. Its model picker enumerates the architectures its bundled
llama.cpp implements; the GGUF container itself is generic, so any file
we ship must satisfy two separate requirements:

1. **be a valid GGUF** — importable, inspectable, downloadable (stage 1);
2. **be executable** — the app's engine must implement WEFT (stage 2).

## Stage 1 — `weft.gguf` (implemented, `scripts/export_gguf.py`)

Exports the trained weightless state into a standard GGUF v3 container
with `general.architecture = "weft"`:

| section | contents |
|---|---|
| KV `general.architecture` | `"weft"` |
| KV `weft.order`, `weft.discount`, `weft.total_tokens`, … | training hyperparameters + provenance |
| KV `weft.vocab` | string array — the token inventory |
| tensor `weft.unigram` | `u32[vocab]` unigram counts |
| tensor `weft.counts_o<k>` | `i64[...]` flat records `[n_ctx, ctx…, tok, count]` |

The file is a legitimate GGUF by any standard parser — but stock llama.cpp
refuses unknown architectures (`unsupported architecture`), which is
correct behaviour: no fixed ggml graph executes induced programs. So a
`weft.gguf` in PocketPal's picker fails at load time until stage 2 lands.

## Stage 2 — running WEFT inside the app (design)

Three viable routes, in order of effort:

**A. llama.cpp architecture fork (recommended path).**
`llama.cpp` already hosts hybrid architectures (`mamba2`, `rwkv7`,
`granite-hybrid`, `maple`) — each is a *graph builder* in
`src/llama-arch.cpp` + a compute backend in `src/llama-model.cpp`. Add
`LLM_ARCH_WEFT` whose "layers" are the weightless objects:

* `llama-weft.cpp`: port of the CPython core — PPM interpolation over the
  flat `counts_o<k>` tensors, PMI scoring, and the loom's program VM
  (induction runs at *load time* over the imported demonstrations, i.e.
  once, not per token);
* token generation: sample from the loom's active program output / PMI
  answer distribution — WEFT is not an autoregressive LM, so the
  `llama_decode` contract is satisfied by producing one *answer* per query
  rather than one token at a time (the `eval_arith`/`words()`/PMI paths
  already work this way in Python);
* build with CMake option `GGML_BACKEND_WEFT=ON`, reuse llama.cpp's GGUF
  reader, the CLI (`./llama-cli -m weft.gguf`) and — by vendoring the same
  patch — `llama.rn`.

**B. llama.rn / PocketPal fork.** `llama.rn` is a thin RN binding over
llama.cpp; fork it with the WEFT-enabled build, then fork PocketPal to
point at the fork (or upstream both once validated). The app's chat screen
then works unchanged: it sends the user's message + system prompt as the
"prompt", WEFT treats it as the query, and returns the answer string.

**C. Stock-app fallback (no fork).** Ship a *second*, conventional model
trained on **the same raw corpora** with the free CI CPU budget, as a
≤400 MB llama-arch GGUF that loads in stock PocketPal today. This
forfeits the weightless paradigm inside the app but satisfies
"import a file and chat" end-to-end; the weightless engine remains the
research deliverable and the beater of MiniCPM.

Recommendation: implement **A** on desktop first (`llama-cli` proving
`weft.gguf` end-to-end), then carry the patch through `llama.rn` into a
PocketPal build; keep **C** as the guaranteed-runnable fallback.

## Deliverable links (stage 1)

* Model file: **GitHub Release asset `weft.gguf`** on
  <https://github.com/agentprojectai/new-ai/releases> (direct link in the
  release notes).
* Export: `python3 scripts/export_gguf.py --out work/models/weft.gguf --verify`
  (the `--verify` pass re-parses the container and checks every tensor
  against a freshly trained system).
* Note: `.gitignore` excludes `*.gguf`, so releases — not the repo tree —
  carry the binary.
