#!/usr/bin/env bash
# Wave-3 corpus growth: additional large, pure-Python public repos via
# codeload (allowed host). Additive — never touches wave-1/2 dirs; merge
# with MERGE=1 only at a wave boundary (val comparability discipline).
# curl -sfL + main/master fallback (the 404-HTML lesson).
set -euo pipefail
trap 'rc=$?; echo "::error title=fetch_code_corpus_w3 failed::line ${LINENO}: ${BASH_COMMAND} (exit ${rc})"; exit $rc' ERR
cd "$(dirname "$0")/.."
OUT=work/deps/codecorpus_extra3
MERGE="${MERGE:-0}"
mkdir -p "$OUT"
cd "$OUT"
REPOS="
numpy/numpy
pandas-dev/pandas
scikit-learn/scikit-learn
matplotlib/matplotlib
pallets/jinja
pallets/click
psf/urllib3
encode/httpx
pytest-dev/pytest
sympy/sympy
scrapy/scrapy
tornadoweb/tornado
apache/airflow
pytorch/pytorch
tensorflow/tensorflow
sphinx-doc/sphinx
pycqa/flake8
psf/black
Textualize/rich
sqlalchemy/sqlalchemy
"
for r in $REPOS; do
  n=$(basename "$r")
  if [ ! -d "$n" ]; then
    echo "== fetching $r =="
    curl -sfL "https://codeload.github.com/$r/tar.gz/refs/heads/main" -o "$n.tgz" \
      || curl -sfL "https://codeload.github.com/$r/tar.gz/refs/heads/master" -o "$n.tgz" \
      || { echo "skip $r (no main/master)"; rm -f "$n.tgz"; continue; }
    tar xzf "$n.tgz" && rm -f "$n.tgz"
  fi
done
N=$(find . -name '*.py' | wc -l)
B=$(find . -name '*.py' -print0 | xargs -0 cat 2>/dev/null | wc -c)
echo "wave-3 extra: $N python files, $B bytes"
if [ "$MERGE" = "1" ]; then
  cp -r "$OUT"/* ../codecorpus/ 2>/dev/null || true
  echo "merged into work/deps/codecorpus"
fi
