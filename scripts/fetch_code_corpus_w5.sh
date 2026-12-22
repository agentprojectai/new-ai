#!/usr/bin/env bash
# Wave-5 corpus growth: 20 more large, pure-Python public repos via
# codeload (allowed host), no overlap with waves 1-4. Additive — never
# touches existing dirs; merge with MERGE=1 only at a wave boundary
# (val comparability discipline). curl -sfL + main/master fallback.
set -euo pipefail
trap 'rc=$?; echo "::error title=fetch_code_corpus_w5 failed::line ${LINENO}: ${BASH_COMMAND} (exit ${rc})"; exit $rc' ERR
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
OUT="$ROOT/work/deps/codecorpus_extra5"
MERGE="${MERGE:-0}"
mkdir -p "$OUT"
cd "$OUT"
REPOS="
langchain-ai/langchain
huggingface/transformers
scipy/scipy
dbt-labs/dbt-core
mlflow/mlflow
dagster-io/dagster
prefecthq/prefect
ray-project/ray
python-poetry/poetry
pypa/setuptools
pypa/virtualenv
pallets/werkzeug
encode/starlette
python-attrs/attrs
marshmallow-code/marshmallow
pylint-dev/pylint
nedbat/coveragepy
bokeh/bokeh
mwaskom/seaborn
tox-dev/tox
"
for r in $REPOS; do
  n=$(basename "$r")
  # codeload extracts to <repo>-<branch> — check for THAT, not <repo>
  if ! compgen -G "${n}-*" > /dev/null; then
    echo "== fetching $r =="
    curl -sfL "https://codeload.github.com/$r/tar.gz/refs/heads/main" -o "$n.tgz" \
      || curl -sfL "https://codeload.github.com/$r/tar.gz/refs/heads/master" -o "$n.tgz" \
      || { echo "skip $r (no main/master)"; rm -f "$n.tgz"; continue; }
    tar xzf "$n.tgz" && rm -f "$n.tgz"
  fi
done
N=$(find . -name '*.py' | wc -l)
B=$(find . -name '*.py' -print0 | xargs -0 cat 2>/dev/null | wc -c)
echo "wave-5 extra: $N python files, $B bytes"
if [ "$MERGE" = "1" ]; then
  # ABSOLUTE paths (the wave-3 no-op lesson): this script cd'd into $OUT.
  cp -r "$OUT"/. "$ROOT/work/deps/codecorpus/"
  echo "merged into work/deps/codecorpus"
fi
