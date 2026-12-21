#!/usr/bin/env bash
# V2 sharded training round — sandbox twin of v2-shard-train.yml.
# Runs N shard jobs in parallel (torch threads split across cores),
# waits, averages the checkpoints (federated round), prints metrics.
#
#   bash scripts/v2_train_round.sh <arch> <steps> <chars> <N> [init] [prefix] [B] [ctx]
#     arch    plain | conv
#     steps   optimizer steps per shard
#     chars   bytes per shard
#     N       parallel shards (<= nproc recommended for speed; RAM ~1.5 GB/shard)
#     init    optional warm-start checkpoint (round r-1 average)
#     prefix  output prefix (default work/v2_round)
#     B       batch size (default 16; plain@256 uses 8, conv@1024 uses 2)
#     ctx     context window (default 256; conv@1024 passes 1024)
#
# Resume-friendly: skips a shard whose checkpoint already exists.
set -euo pipefail
cd "$(dirname "$0")/.."

ARCH=${1:?arch}
STEPS=${2:?steps}
CHARS=${3:?chars}
N=${4:?shards}
INIT=${5:-}
PREFIX=${6:-work/v2_round}
B=${7:-}
CTX=${8:-}
PY=${PY:-/tmp/tv/bin/python}
THREADS=$(( $(nproc) / N )); [ "$THREADS" -ge 1 ] || THREADS=1

mkdir -p "$(dirname "$PREFIX")"
echo "round: arch=$ARCH steps=$STEPS chars=$CHARS shards=$N threads/shard=$THREADS"

pids=()
for i in $(seq 0 $((N - 1))); do
  out="${PREFIX}_s${i}.pt"
  if [ -f "$out" ]; then
    echo "shard $i: exists, skipping ($out)"
    continue
  fi
  OMP_NUM_THREADS=$THREADS "$PY" scripts/v2_train_proposer.py \
    --arch "$ARCH" --shard "$i" --num-shards "$N" \
    --steps "$STEPS" --chars "$CHARS" \
    ${B:+--B "$B"} ${CTX:+--ctx "$CTX"} \
    ${INIT:+--init "$INIT"} --out "$out" \
    > "${PREFIX}_s${i}.log" 2>&1 &
  pids+=($!)
done

rc=0
for p in "${pids[@]:-}"; do
  wait "$p" || rc=1
done
[ "$rc" -eq 0 ] || { echo "SHARD FAILED — see ${PREFIX}_s*.log"; exit 1; }

CKPTS=$(ls "${PREFIX}_s"*.pt | paste -sd,)
"$PY" scripts/v2_train_proposer.py --arch "$ARCH" \
  --aggregate "$CKPTS" --out "${PREFIX}_avg.pt"

echo "--- shard metrics ---"
for f in "${PREFIX}_s"*.metrics.json; do
  [ -e "$f" ] && echo "$f: $(grep -o '"val": [0-9.]*' "$f" | tail -1)"
done
echo "round done -> ${PREFIX}_avg.pt"
