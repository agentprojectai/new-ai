# Experiments — protocol, provenance, environment

## 1. Environment (measured in the Arena sandbox, x86-64)

| resource | value |
|---|---|
| CPU | 2 vCPU (x86-64), no GPU |
| RAM | 3.9 GB total |
| disk | 20 GB |
| OS / Python | Debian 12 / CPython 3.11 |
| target CI | GitHub-hosted ARM64 `ubuntu-24.04-arm` (4 vCPU, 16 GB, free) |

The sandbox is *tighter* than the target CI, so anything validated here fits
the ARM64 runner. The `.github/workflows/arm64-battery.yaml` pipeline runs
the identical scripts on ARM64.

## 2. Baseline: MiniCPM5-2B (profiled independently)

* identity: OpenBMB MiniCPM5-2B, dense 2,516,756,480-param LlamaForCausalLM,
  42 layers, GQA 16Q/2KV, released 2026-09-07, Apache-2.0.
* executed as `MiniCPM5-2B-Q4_K_M.gguf` (1,561,318,368 bytes,
  sha256 `ec2d5801640099e97d8d7e8003ad4d81f336e757811f03a26173dddf386602fd`,
  from the split-file GitHub mirror `silviosalviati/checkpay`, assembled from
  34 parts and verified against the mirror's manifest) in llama.cpp
  (master, CPU build, 2 threads).
* the model is a deep-thinking chat model (`reasoning_content` stream,
  `enable_thinking` template switch). The battery runs the **direct mode**
  (`enable_thinking=false`, its designed non-thinking mode) at full size,
  plus a **deep-thinking subset** (15 items × 4 hard tasks, 1024-token
  budget) so the baseline is also shown at its best setting.

## 3. Benchmark battery — genuine external datasets only

Every item is a verbatim record of a published benchmark; nothing is
synthetic or self-generated.

| task | source | type | n | metric |
|---|---|---|---|---|
| word_sorting | BIG-Bench-Hard (Suzgun 2022) | gen | 250 | exact match |
| web_of_lies | BIG-Bench-Hard | gen | 250 | exact match |
| multistep_arithmetic_two | BIG-Bench-Hard | gen | 250 | exact match |
| date_understanding | BIG-Bench-Hard | MC | 369 | accuracy |
| logical_deduction_three_objects | BIG-Bench-Hard | MC | 250 | accuracy |
| tracking_shuffled_objects_three_objects | BIG-Bench-Hard | MC | 250 | accuracy |
| simple_text_editing | BIG-bench (Srivastava 2022) | gen | 47 | exact match |
| repeat_copy_logic | BIG-bench | gen | 32 | exact match |
| mmlu_redux | MMLU-Redux (Gema 2024) | MC | 300 stratified | accuracy |
| gsm8k | GSM8K (Cobbe 2021) | gen | 100 | numeric match |

## 4. Shared protocol (identical for both systems)

* BIG-bench / BBH gen tasks: `k=5` demonstrations selected from the first 12
  raw items by output-diversity (general active-learning rule; same demos
  for both systems), rest scored.
* MC tasks: zero-shot. GSM8K: zero-shot with the `####` final-answer
  instruction.
* Decoding: temperature 0 for the LLM; the WEFT machine is deterministic.
* Scoring: exact match after whitespace normalisation; GSM8K numeric match
  of the final extracted number.
* Speed: wall-clock per item inside the same harness; profile numbers from
  llama.cpp's own instrumentation (`prompt eval time`, `eval time`).
* Memory: peak RSS of the server process (`/proc/<pid>/status VmHWM`) for
  the LLM; peak RSS + serialized model size for WEFT.

## 5. Anti-leakage

The WEFT compressor trains **only** on raw literature (Gutenberg, Brown,
Shakespeare, Plato) — never on any benchmark evaluation item. Demonstration
items shown to both systems are excluded from scoring for both.

## 6. Raw logs

All raw per-item logs land in `baselogs/`:

* `llm_direct.json(.items.jsonl)` — MiniCPM5-2B direct-mode battery
* `llm_think.json(.items.jsonl)` — MiniCPM5-2B deep-thinking subset
* `weft.json(.items.jsonl)` — the weightless machine
* `llama_bench.txt` — llama.cpp pp/tg profile (CI run)
* `profile_baseline.md` — sandbox profiling of MiniCPM5-2B (E-1)

## 7. Experiment index

* **E-1** baseline profiling (load time, tok/s, RSS) → `baselogs/profile_baseline.md`
* **E-2** Loom induction smoke: word_sorting 36/40 held-out (beam fix) 
* **E-3** web_of_lies evidence-poverty failure & demo-diversity fix
* **E-4** multistep_arithmetic_two program-length barrier (predicted, confirmed)
* **E-5** full battery: WEFT vs MiniCPM5-2B → `baselogs/*.json`
* **E-6** deep-thinking subset → `baselogs/llm_think.json`
* **E-7** stateful-loom completion campaign (I-13): repeat_copy 0→55.6%,
  text_editing 0→28.6%, arithmetic/dyck/tracking/word_sorting/web_of_lies
  100% via cursor-chains, routed dispatch, abstain-then-enumerate fallback
  and passage-reconstruction; protocol unchanged (k=5 excluded, exact match)
  → `baselogs/weft.json(.items.jsonl)`, `results.json`
* **E-8** ISA growth round II (I-14): text_editing 28.6→**97.6%**, repeat_copy
  55.6→**81.5%** via scope/mode/operand ISA growth and derived-insertion
  repeat forms; all general mechanisms, no task-specific code; protocol
  unchanged → `baselogs/weft_v4.json(.items.jsonl)` (promoted to
  `weft.json`), `results.json` (macro 81.1% vs 16.7%)
* **E-9** ARM64 CI root-cause (runs #15-#17): fetch step failed at ~60 s on
  every re-dispatch. Cause: `scripts/build_corpus.py` (merged from an earlier
  session) hardcoded `/home/user/new-ai/...` paths — on GitHub runners it
  tried `mkdir /home/user` → PermissionError; masked as "transient" until a
  `bash -x` log was committed back to the branch by an `if: failure()` step.
  Fixes: repo-root-relative paths in build_corpus.py / eval/datasets.py /
  eval/run_battery.py; explicit llama.cpp clone in fetch_baseline.sh (the
  workflow previously only worked via a warm actions-cache); cache key
  decoupled from script hash. Run #18+ passes fetch/build/server.
* **E-10** ISA growth round III (I-15): temporal + order register families —
  logical_deduction 33.1→**100%** (permutation constraint solver, necessarily-
  true option selection), date_understanding 18.0→**93.1%** (general calendar
  engine + linguistic anchor/shift extraction, demo-gated with abstention);
  reasoning macro 81.1→**96.9%** vs LLM 16.4% (5.9×); protocol unchanged →
  `baselogs/weft_v5.json(.items.jsonl)` (promoted), `results.json`
* **E-11** contamination audit: corpus 8-grams vs 2,369 benchmark items →
  zero shared spans (`scripts/contamination_audit.py`,
  `baselogs/contamination_audit.json`)
* **E-12** anti-overfitting eval: BIG-bench supersets (date 97.5% on 119
  unseen, word_sorting 100% on 1,650 unseen, dyck 100% on 750 unseen) +
  sibling transfer (logical_5obj 95.1%, logical_7obj 81.6%, tracking_5obj
  100%, tracking_7obj 100%) → `eval/superset_eval.py`,
  `baselogs/superset_eval.json`, `docs/VALIDATION.md`
* **E-13** gsm8k quantity-flow chain probe: 4% zero-shot; confirms the 0%
  battery score is abstention + missing semantic parsing, not broken
  arithmetic (`weft/state.py` quantity-flow ISA, `docs/VALIDATION.md` §4)
