#!/usr/bin/env bash
# Fetch the proposer's training corpus: raw Python sources from public
# GitHub repositories (cpython, django, requests, flask) — genuine code,
# no benchmark text. Works on GitHub-hosted runners and in the Arena
# sandbox (codeload.github.com is an allowed host).
set -euo pipefail
trap 'rc=$?; echo "::error title=fetch_code_corpus failed::line ${LINENO}: ${BASH_COMMAND} (exit ${rc})"; exit $rc' ERR
cd "$(dirname "$0")/.."
OUT=work/deps/codecorpus
mkdir -p "$OUT"
cd "$OUT"
for r in python/cpython psf/requests pallets/flask django/django; do
  n=$(basename "$r")
  if [ ! -d "$n" ]; then
    echo "== fetching $r =="
    curl -sL "https://codeload.github.com/$r/tar.gz/refs/heads/main" -o "$n.tgz"
    tar xzf "$n.tgz"
    rm -f "$n.tgz"
  fi
done
N=$(find . -name '*.py' | wc -l)
B=$(find . -name '*.py' -print0 | xargs -0 cat 2>/dev/null | wc -c)
echo "code corpus: $N python files, $B bytes"
