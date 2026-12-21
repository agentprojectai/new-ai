#!/usr/bin/env bash
# Wave-1 autonomous chain (runs in background; nothing to babysit):
#   1. wait t1_c256.pt -> val eval it (done immediately if present)
#   2. launch t2_anchor512 (def-anchored windows, same config as c512)
#   3. wait t1_c512.pt -> val eval it
#   4. launch t3_convar1024 (A1.1 micro-AR group head, equal bytes)
#   5. wait t2 + t3 -> final 4-way val comparison -> work/wave1_val.txt
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-/tmp/tv/bin/python}
log() { echo "[orch $(date +%H:%M:%S)] $*"; }
log "wave-1 orchestrator started"

# 1. c256 val (file already exists in current run)
if [ -f work/t1_c256.pt ]; then
  log "val t1_c256"
  $PY scripts/v2_val_eval.py --ckpt work/t1_c256.pt:plain:256 \
    >> work/wave1_val.txt 2>&1 || log "val c256 FAILED"
fi

# 2. anchored arm (needs one free slot; c512 still running = 2 procs max)
if [ ! -f work/t2_anchor512.pt ] && [ ! -f work/t2_started ]; then
  touch work/t2_started
  log "launch t2_anchor512"
  OMP_NUM_THREADS=1 $PY scripts/v2_train_proposer.py --arch plain \
    --ctx 512 --B 4 --steps 2000 --chars 5000000 --shard 0 --num-shards 1 \
    --anchor-def --out work/t2_anchor512.pt \
    > work/t2_anchor512.log 2>&1 &
fi

# 3. wait for c512 then val it
while [ ! -f work/t1_c512.pt ]; do sleep 15; done
log "val t1_c512"
$PY scripts/v2_val_eval.py --ckpt work/t1_c512.pt:plain:512 \
  >> work/wave1_val.txt 2>&1 || log "val c512 FAILED"

# 4. convar arm (t2 running = 2 procs)
if [ ! -f work/t3_convar1024.pt ] && [ ! -f work/t3_started ]; then
  touch work/t3_started
  log "launch t3_convar1024"
  OMP_NUM_THREADS=1 $PY scripts/v2_train_proposer.py --arch convar \
    --ctx 1024 --B 2 --steps 2000 --chars 5000000 --shard 0 --num-shards 1 \
    --out work/t3_convar1024.pt > work/t3_convar1024.log 2>&1 &
fi

# 5. wait for all, final comparison
while [ ! -f work/t2_anchor512.pt ] || [ ! -f work/t3_convar1024.pt ]; do
  sleep 30
done
log "all arms trained — final 4-way val comparison"
$PY scripts/v2_val_eval.py \
  --ckpt work/t1_c256.pt:plain:256 \
  --ckpt work/t1_c512.pt:plain:512 \
  --ckpt work/t2_anchor512.pt:plain:512 \
  --ckpt work/t3_convar1024.pt:convar:1024 \
  > work/wave1_final_val.txt 2>&1
cat work/wave1_final_val.txt
log "WAVE1_DONE"
echo "WAVE1_DONE $(date -Is)" >> work/wave1_val.txt
