#!/usr/bin/env bash
# Fetch the baseline model + genuine external benchmark datasets + raw
# training corpus. Works on GitHub-hosted runners AND inside the Arena
# sandbox (which only allows github.com / codeload / api.github.com /
# npm / pypi hosts). Everything is fetched from GitHub mirrors as ordinary
# git objects or tarballs; checksums are verified where provided.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p work/deps work/models work/corpus

retry() {
  local n=0
  until "$@"; do
    n=$((n+1))
    [ $n -ge 4 ] && return 1
    echo "retry $n: $*" >&2
    sleep $((5 * n))
  done
}

echo "== 1. MiniCPM5-2B Q4_K_M GGUF (split mirror, sha256-verified) =="
if [ ! -f work/models/MiniCPM5-2B-Q4_K_M.gguf ]; then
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
  retry git clone --depth 1 https://github.com/aryopg/mmlu-redux.git work/deps/mmlu_redux
fi


echo "== 3. BIG-Bench-Hard =="
if [ ! -d work/deps/bbh ]; then
  retry git clone --depth 1 https://github.com/suzgunmirac/BIG-Bench-Hard.git work/deps/bbh
fi


echo "== 4. GSM8K =="
if [ ! -d work/deps/gsm8k ]; then
  retry git clone --depth 1 https://github.com/openai/grade-school-math.git work/deps/gsm8k
fi


echo "== 5. BIG-bench tasks (sparse git clone; api.github.com is quota-limited on shared runner IPs) =="
if [ ! -f work/deps/bigbench/bigbench/benchmark_tasks/simple_text_editing/task.json ]; then
  retry git clone --filter=blob:none --no-checkout --depth 1 \
    https://github.com/google/BIG-bench.git work/deps/bigbench_src
  cd work/deps/bigbench_src
  mkdir -p ../bigbench/bigbench/benchmark_tasks/simple_text_editing \
           ../bigbench/bigbench/benchmark_tasks/repeat_copy_logic
  # extract exactly the needed blobs (worktree-independent, version-proof)
  retry git show HEAD:bigbench/benchmark_tasks/simple_text_editing/task.json \
    > ../bigbench/bigbench/benchmark_tasks/simple_text_editing/task.json
  retry git show HEAD:bigbench/benchmark_tasks/repeat_copy_logic/task.json \
    > ../bigbench/bigbench/benchmark_tasks/repeat_copy_logic/task.json
  cd ../../..
  ls -la work/deps/bigbench/bigbench/benchmark_tasks/simple_text_editing/
fi

echo "== 6. Raw training corpus (Project Gutenberg, Brown, Shakespeare, Plato) =="
if [ ! -f work/corpus/raw.txt ]; then
  [ -d work/deps/char-rnn ] || retry git clone --depth 1 https://github.com/karpathy/char-rnn.git work/deps/char-rnn
  [ -d work/deps/plato ] || retry git clone --depth 1 https://github.com/jeffysam6/Language-model-for-text-generation.git work/deps/plato
  [ -d work/deps/nlu1 ] || retry git clone --depth 1 https://github.com/sobalgi/NLU1.git work/deps/nlu1
  python3 scripts/build_corpus.py
fi

echo "== 7. BFCL v4 (gorilla) for agentic tool-use battery =="
if [ ! -d work/deps/gorilla_repo/berkeley-function-call-leaderboard ]; then
  retry git clone --filter=blob:none --no-checkout --depth 1 \
    https://github.com/ShishirPatil/gorilla.git work/deps/gorilla_repo
  cd work/deps/gorilla_repo
  git sparse-checkout init --cone
  git sparse-checkout set berkeley-function-call-leaderboard/bfcl_eval/data \
    berkeley-function-call-leaderboard/bfcl_eval/eval_checker \
    berkeley-function-call-leaderboard/bfcl_eval/constants \
    berkeley-function-call-leaderboard/bfcl_eval/utils.py
  git checkout
  cd ../../..
fi

echo "== 8. llama.cpp source (build toolchain target) =="
if [ ! -d work/deps/llama.cpp/CMakeLists.txt ] && [ ! -f work/deps/llama.cpp/CMakeLists.txt ]; then
  retry git clone --depth 1 https://github.com/ggml-org/llama.cpp.git work/deps/llama.cpp
fi

echo "== done =="
