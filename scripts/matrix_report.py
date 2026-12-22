#!/usr/bin/env python3
"""Matrix scoreboard: for every SCR jsonl in docs/, report pass/parse/
stmt/def/loop (via e6_analyze), and pull each arm's final val NLL from
work/*.log when available. One table for the whole A-J matrix."""
import glob, os, re, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from e6_analyze import analyze
from human_eval.data import read_problems

PROBES = read_problems()

SCR2CKPT = {
    "SCR_E6_prod.jsonl": ("prod", "work/prod/proposer_r2_avg.pt"),
    "SCR_E6_t1w2.jsonl": ("t1w2", "work/t1w2.pt"),
    "SCR_E6_t4.jsonl": ("t4-d512", "work/t4_d512.pt"),
    "SCR_E6_t7.jsonl": ("t7-steps", "work/t7.pt"),
    "SCR_E6_t6anchor.jsonl": ("t6-anchor", "work/t6_anchor.pt"),
    "SCR_E6_t5seg.jsonl": ("t5-seg", "work/t5_seg.pt"),
    "SCR_E6_t8combo.jsonl": ("t8-combo1", "work/t8_combo1.pt"),
    "SCR_E6_t9shuffle.jsonl": ("t9-shuffle", "work/t9_shuffle.pt"),
}

def final_val(log):
    try:
        vals = re.findall(r"val ([\d.]+)", open(log).read())
        return vals[-1] if vals else "-"
    except OSError:
        return "-"

print(f"{'arm':14s} {'final-val':>9s}  E6 line")
for path in sorted(glob.glob("docs/SCR_E6_*.jsonl")):
    name = os.path.basename(path)
    arm = SCR2CKPT.get(name, (name, ""))[0]
    log = {"t1w2": "work/t1w2.log", "t4-d512": "work/t4.log",
           "t7-steps": "work/t7.log", "t6-anchor": "work/t6.log",
           "t5-seg": "work/t5.log", "t8-combo1": "work/t8.log",
           "t9-shuffle": "work/t9.log"}.get(arm)
    fv = final_val(log) if log else "-"
    analyze(path, PROBES)
    print(f"  ^ {arm}  final-val={fv}")
