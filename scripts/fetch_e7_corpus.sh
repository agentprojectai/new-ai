#!/usr/bin/env bash
# Wave-2 corpus expansion: E7-relevant libraries + algorithmic Python.
# Downloads into work/deps/codecorpus_extra WITHOUT touching the
# wave-1 corpus (codecorpus), so in-flight val comparisons stay valid.
# At wave-2 launch:  cp -r work/deps/codecorpus_extra/* work/deps/codecorpus/
# (or re-run this script with MERGE=1).
#
# Why: E7's pdf task requires correct pypdf/reportlab API usage — the
# model cannot invent APIs it has never seen (MiniCPM hallucinated
# pypdf.constants.PageLayout and add_annotation() on the same task).
# Library source = general public code, NOT benchmark text.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=work/deps/codecorpus_extra
mkdir -p "$OUT"
cd "$OUT"
# reportlab has no GitHub mirror (codeload 404s) -> PyPI sdist source.
if [ ! -d reportlab-* ]; then
  echo "== fetching reportlab (PyPI sdist) =="
  pip download reportlab --no-binary :all: --no-deps -d /tmp/rl_sdist -q
  tar xzf /tmp/rl_sdist/reportlab-*.tar.gz -C .
fi
for r in py-pdf/pypdf TheAlgorithms/Python; do
  n=$(basename "$r")
  if [ ! -d "$n" ]; then
    echo "== fetching $r =="
    curl -sfL "https://codeload.github.com/$r/tar.gz/refs/heads/main" -o "$n.tgz" \
      || curl -sfL "https://codeload.github.com/$r/tar.gz/refs/heads/master" -o "$n.tgz"
    tar xzf "$n.tgz"
    rm -f "$n.tgz"
  fi
done
N=$(find . -name '*.py' | wc -l)
B=$(find . -name '*.py' -print0 | xargs -0 cat 2>/dev/null | wc -c)
echo "extra corpus: $N python files, $B bytes"
if [ "${MERGE:-0}" = "1" ]; then
  cp -r "$OUT"/* ../codecorpus/ 2>/dev/null || true
  echo "merged into work/deps/codecorpus"
fi
