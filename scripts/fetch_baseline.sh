#!/usr/bin/env bash
# Fetch the baseline model + genuine external benchmark datasets + raw
# training corpus. Works on GitHub-hosted runners AND inside the Arena
# sandbox (which only allows github.com / codeload / api.github.com /
# npm / pypi hosts). Everything is fetched from GitHub mirrors as ordinary
# git objects or tarballs; checksums are verified where provided.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p work/deps work/models work/corpus

# fetch <url> <out>: retry with backoff (shared-egress flakiness)
fetch() {
  local url="$1" out="$2" attempt
  for attempt in 1 2 3 4 5; do
    if curl -sfL --connect-timeout 30 --max-time 900 -o "$out" "$url"; then
      return 0
    fi
    echo "  fetch attempt $attempt failed for $url; retrying in $((attempt*20))s"
    sleep $((attempt*20))
  done
  echo "FATAL: could not fetch $url" >&2
  return 1
}

echo "== 0. llama.cpp (source for the ARM CPU build) =="
if [ ! -d work/deps/llama.cpp/.git ]; then
  rm -rf work/deps/llama.cpp
  for attempt in 1 2 3; do
    if git clone --depth 1 https://github.com/ggml-org/llama.cpp.git work/deps/llama.cpp; then
      break
    fi
    echo "  llama.cpp clone attempt $attempt failed; retrying"
    sleep 20
  done
  [ -d work/deps/llama.cpp/.git ] || { echo "FATAL: llama.cpp clone failed" >&2; exit 1; }
fi

echo "== 1. MiniCPM5-2B Q4_K_M GGUF (split mirror, sha256-verified) =="
if [ ! -f work/models/MiniCPM5-2B-Q4_K_M.gguf ]; then
  rm -rf work/checkpay
  git clone --filter=blob:none --no-checkout --depth 1 \
    https://github.com/silviosalviati/checkpay.git work/checkpay
  cd work/checkpay
  git sparse-checkout set llm-de-borda/partes/MiniCPM5-2B-Q4_K_M
  git checkout
  cd ../..
  cat work/checkpay/llm-de-borda/partes/MiniCPM5-2B-Q4_K_M/MiniCPM5-2B-Q4_K_M.gguf.parte-0[0-3]* \
    > work/models/MiniCPM5-2B-Q4_K_M.gguf
  echo "ec2d5801640099e97d8d7e8003ad4d81f336e757811f03a26173dddf386602fd  work/models/MiniCPM5-2B-Q4_K_M.gguf" \
    | sha256sum -c -
fi

echo "== 2. MMLU-Redux =="
if [ ! -d work/deps/mmlu_redux ]; then
  fetch https://codeload.github.com/aryopg/mmlu-redux/tar.gz/refs/heads/main work/deps/mmlu_redux.tar.gz
  tar xzf work/deps/mmlu_redux.tar.gz -C work/deps
  mv work/deps/mmlu-redux-main work/deps/mmlu_redux
fi

echo "== 3. BIG-Bench-Hard =="
if [ ! -d work/deps/bbh ]; then
  fetch https://codeload.github.com/suzgunmirac/BIG-Bench-Hard/tar.gz/refs/heads/main work/deps/bbh.tar.gz
  tar xzf work/deps/bbh.tar.gz -C work/deps
  mv work/deps/BIG-Bench-Hard-main work/deps/bbh
fi

echo "== 4. GSM8K =="
if [ ! -d work/deps/gsm8k ]; then
  fetch https://codeload.github.com/openai/grade-school-math/tar.gz/refs/heads/master work/deps/gsm8k.tar.gz
  tar xzf work/deps/gsm8k.tar.gz -C work/deps
  mv work/deps/grade-school-math-master work/deps/gsm8k
fi

echo "== 5. BIG-bench tasks (sparse blob:none clone - no API rate limits) =="
if [ ! -f work/deps/bigbench/bigbench/benchmark_tasks/simple_text_editing/task.json ] \
   || [ ! -f work/deps/bigbench/bigbench/benchmark_tasks/repeat_copy_logic/task.json ]; then
  rm -rf work/bigbench-clone
  cloned=0
  for attempt in 1 2 3; do
    if git clone --filter=blob:none --no-checkout --depth 1 \
        https://github.com/google/BIG-bench.git work/bigbench-clone; then
      cloned=1
      break
    fi
    echo "  BIG-bench clone attempt $attempt failed; retrying"
    sleep 30
  done
  if [ "$cloned" = "0" ]; then echo "FATAL: BIG-bench clone failed" >&2; exit 1; fi
  ( cd work/bigbench-clone \
      && git sparse-checkout set bigbench/benchmark_tasks/simple_text_editing bigbench/benchmark_tasks/repeat_copy_logic bigbench/benchmark_tasks/date_understanding bigbench/benchmark_tasks/word_sorting bigbench/benchmark_tasks/dyck_languages \
      && git checkout )
  mkdir -p work/deps/bigbench/bigbench/benchmark_tasks
  cp -r work/bigbench-clone/bigbench/benchmark_tasks/simple_text_editing \
        work/bigbench-clone/bigbench/benchmark_tasks/repeat_copy_logic \
        work/bigbench-clone/bigbench/benchmark_tasks/date_understanding \
        work/bigbench-clone/bigbench/benchmark_tasks/word_sorting \
        work/bigbench-clone/bigbench/benchmark_tasks/dyck_languages \
        work/deps/bigbench/bigbench/benchmark_tasks/
fi

echo "== 6. Raw training corpus (Project Gutenberg, Brown, Shakespeare, Plato) =="
if [ ! -f work/corpus/raw.txt ]; then
  fetch https://codeload.github.com/karpathy/char-rnn/tar.gz/refs/heads/master work/deps/char-rnn.tar.gz
  tar xzf work/deps/char-rnn.tar.gz -C work/deps
  fetch https://codeload.github.com/jeffysam6/Language-model-for-text-generation/tar.gz/refs/heads/master work/deps/plato.tar.gz
  tar xzf work/deps/plato.tar.gz -C work/deps
  mv work/deps/Language-model-for-text-generation-master work/deps/plato
  fetch https://codeload.github.com/sobalgi/NLU1/tar.gz/refs/heads/master work/deps/nlu1.tar.gz
  tar xzf work/deps/nlu1.tar.gz -C work/deps
  mv work/deps/NLU1-master work/deps/nlu1
  python3 scripts/build_corpus.py
fi

echo "== done =="
