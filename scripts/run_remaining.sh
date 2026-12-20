#!/usr/bin/env bash
# Remaining MiniCPM5-2B battery tasks (part 1 died on a socket timeout,
# items up to that point are preserved in llm_direct.json.items.jsonl).
# Order: high-value MC block first; zero-signal multistep last.
set -u
cd "$(dirname "$0")/.."
python3 -u eval/run_battery.py --backend llama \
  --tasks date_understanding,logical_deduction_three_objects,tracking_shuffled_objects_three_objects \
  --out baselogs/llm_mc1.json
python3 -u eval/run_battery.py --backend llama \
  --tasks mmlu_redux,gsm8k \
  --out baselogs/llm_mc2.json
python3 -u eval/run_battery.py --backend llama \
  --tasks repeat_copy_logic,simple_text_editing \
  --out baselogs/llm_gen2.json
python3 -u eval/run_battery.py --backend llama \
  --tasks multistep_arithmetic_two --max-items 60 \
  --out baselogs/llm_multistep.json
echo ALL_DONE
