#!/usr/bin/env bash
# Fetch the baseline model + genuine external benchmark datasets + raw
# training corpus. Works on GitHub-hosted runners AND inside the Arena
# sandbox (which only allows github.com / codeload / api.github.com /
# npm / pypi hosts). Everything is fetched from GitHub mirrors as ordinary
# git objects or tarballs; checksums are verified where provided.
set -euo pipefail
# Pinpoint failures: emit the failing line/command as a GitHub check
# annotation (annotations are readable through the checks API even when
# log downloads are unreachable from restricted networks).
trap 'rc=$?; echo "::error title=fetch_baseline failed::line ${LINENO}: ${BASH_COMMAND} (exit ${rc})"; exit $rc' ERR
cd "$(dirname "$0")/.."
mkdir -p work/deps work/models work/corpus

# WEFT_CORPUS_ONLY=1 → skip model + benchmark datasets, fetch only the
# raw training corpus (used by the GGUF-publish workflow).
if [ -z "${WEFT_CORPUS_ONLY:-}" ]; then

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
  curl -sL -o work/deps/mmlu_redux.tar.gz \
    https://codeload.github.com/aryopg/mmlu-redux/tar.gz/refs/heads/main
  tar xzf work/deps/mmlu_redux.tar.gz -C work/deps
  mv work/deps/mmlu-redux-main work/deps/mmlu_redux
fi

echo "== 3. BIG-Bench-Hard =="
if [ ! -d work/deps/bbh ]; then
  curl -sL -o work/deps/bbh.tar.gz \
    https://codeload.github.com/suzgunmirac/BIG-Bench-Hard/tar.gz/refs/heads/main
  tar xzf work/deps/bbh.tar.gz -C work/deps
  mv work/deps/BIG-Bench-Hard-main work/deps/bbh
fi

echo "== 4. GSM8K =="
if [ ! -d work/deps/gsm8k ]; then
  curl -sL -o work/deps/gsm8k.tar.gz \
    https://codeload.github.com/openai/grade-school-math/tar.gz/refs/heads/master
  tar xzf work/deps/gsm8k.tar.gz -C work/deps
  mv work/deps/grade-school-math-master work/deps/gsm8k
fi

echo "== 5. BIG-bench tasks (task.json via contents API) =="
mkdir -p work/deps/bigbench/bigbench/benchmark_tasks
for t in simple_text_editing repeat_copy_logic; do
  d=work/deps/bigbench/bigbench/benchmark_tasks/$t
  if [ ! -f "$d/task.json" ]; then
    mkdir -p "$d"
    # authenticated fetch (unauthenticated contents API is rate-limited on
    # shared IPs); gh is preinstalled on GitHub-hosted runners
    auth_hdr=""
    if [ -n "${GITHUB_TOKEN:-}" ]; then auth_hdr="Authorization: Bearer $GITHUB_TOKEN"
    elif [ -n "${GH_TOKEN:-}" ]; then auth_hdr="Authorization: Bearer $GH_TOKEN"; fi
    if [ -n "$auth_hdr" ]; then
      curl -s -H "$auth_hdr" \
        "https://api.github.com/repos/google/BIG-bench/contents/bigbench/benchmark_tasks/$t/task.json" \
        | python3 -c "import json,sys,base64; d=json.load(sys.stdin); open('$d/task.json','wb').write(base64.b64decode(d['content']))"
    else
      gh api repos/google/BIG-bench/contents/bigbench/benchmark_tasks/$t/task.json --jq .content \
        | base64 -d > "$d/task.json"
    fi
    test -s "$d/task.json"
  fi
done

echo "== 5b. llama.cpp source (needed to build the baseline on cache misses) =="
if [ ! -d work/deps/llama.cpp/.git ]; then
  git clone --depth 1 https://github.com/ggml-org/llama.cpp.git \
    work/deps/llama.cpp
fi

fi  # WEFT_CORPUS_ONLY

# (I-15 experiment, reverted — see docs/ITERATIONS.md: a text8 Wikipedia
# layer from github.com/danlm/text8 was fetched and tested here; it did
# not move any capability and is not part of the default pipeline.)

echo "== 6. Raw training corpus (Project Gutenberg, Brown, Shakespeare, Plato) =="
if [ ! -f work/corpus/raw.txt ]; then
  curl -sL -o work/deps/char-rnn.tar.gz \
    https://codeload.github.com/karpathy/char-rnn/tar.gz/refs/heads/master
  tar xzf work/deps/char-rnn.tar.gz -C work/deps
  curl -sL -o work/deps/plato.tar.gz \
    https://codeload.github.com/jeffysam6/Language-model-for-text-generation/tar.gz/refs/heads/master
  tar xzf work/deps/plato.tar.gz -C work/deps
  mv work/deps/Language-model-for-text-generation-master work/deps/plato
  curl -sL -o work/deps/nlu1.tar.gz \
    https://codeload.github.com/sobalgi/NLU1/tar.gz/refs/heads/master
  tar xzf work/deps/nlu1.tar.gz -C work/deps
  mv work/deps/NLU1-master work/deps/nlu1
  python3 scripts/build_corpus.py
fi

echo "== done =="
