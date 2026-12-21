#!/usr/bin/env bash
# V2 autonomous pipeline — runs the full evaluation sequence after the
# big plain round finishes, then trains the long-context conv model and
# evaluates it too. One unattended driver; every stage writes its own
# log; failures are recorded but do not stop later stages (|| true).
#
# Stages:
#   1  wait for work/round_big.log ROUND_BIG_EXIT marker
#   2  common-protocol val eval (big vs plain2 vs conv3)
#   3  E6 HumanEval — big plain model
#   4  conv-big training round (2 shards, 40 MB/shard, ctx 1024)
#   5  val eval + E6 — conv-big model
#   6  E7 agentic — both big models
# Marker: work/pipeline_done.marker
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-/tmp/tv/bin/python}
log() { echo "[pipeline $(date +%H:%M:%S)] $*"; }

log "stage 1: waiting for round_big"
while ! grep -q ROUND_BIG_EXIT work/round_big.log 2>/dev/null; do sleep 60; done
log "round_big finished: $(grep ROUND_BIG_EXIT work/round_big.log)"

log "stage 2: common val eval"
$PY scripts/v2_val_eval.py \
  --ckpt work/v2_big_avg.pt:plain:256 \
  --ckpt work/v2_plain2_avg.pt:plain:256 \
  --ckpt work/v2_conv3_avg.pt:conv:1024 \
  > work/val_big.log 2>&1
cat work/val_big.log

log "stage 3: E6 big plain"
$PY scripts/v2_humaneval_eval.py --backend proposer --arch plain \
  --ctx 256 --checkpoint work/v2_big_avg.pt \
  --out work/e6_proposer_bigplain.jsonl \
  > work/e6_proposer_bigplain.log 2>&1
grep FINAL work/e6_proposer_bigplain.log || true

log "stage 4: conv-big round (2 x 40 MB, ctx 1024)"
PY=$PY bash scripts/v2_train_round.sh conv 20000 40000000 2 \
  "" work/v2_convbig 2 1024 > work/round_convbig.log 2>&1
grep "round done" work/round_convbig.log || true

log "stage 5: val + E6 conv-big"
$PY scripts/v2_val_eval.py \
  --ckpt work/v2_convbig_avg.pt:conv:1024 \
  >> work/val_big.log 2>&1
tail -n 2 work/val_big.log
$PY scripts/v2_humaneval_eval.py --backend proposer --arch conv \
  --ctx 1024 --checkpoint work/v2_convbig_avg.pt \
  --out work/e6_proposer_convbig.jsonl \
  > work/e6_proposer_convbig.log 2>&1
grep FINAL work/e6_proposer_convbig.log || true

log "stage 6: E7 agentic, both big models"
$PY scripts/v2_agentic_eval.py --backend proposer --arch plain \
  --ctx 256 --checkpoint work/v2_big_avg.pt --max-tokens 1200 \
  --out work/e7_proposer_big.jsonl \
  > work/e7_proposer_big.log 2>&1
grep FINAL work/e7_proposer_big.log || true
$PY scripts/v2_agentic_eval.py --backend proposer --arch conv \
  --ctx 1024 --checkpoint work/v2_convbig_avg.pt --max-tokens 1200 \
  --out work/e7_proposer_convbig.jsonl \
  > work/e7_proposer_convbig.log 2>&1
grep FINAL work/e7_proposer_convbig.log || true

log "ALL STAGES COMPLETE"
echo "PIPELINE_DONE $(date -Is)" > work/pipeline_done.marker
