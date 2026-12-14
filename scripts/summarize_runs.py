#!/usr/bin/env python3
"""Summarize experiment result_*.json files into a Markdown comparison table."""

from __future__ import annotations

import glob
import json
import sys
from pathlib import Path


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: summarize_runs.py <logs_dir>")
        sys.exit(1)

    log_dir = Path(sys.argv[1])
    files = sorted(glob.glob(str(log_dir / "result_*.json")))
    if not files:
        print(f"No result_*.json found in {log_dir}")
        return

    rows = []
    for f in files:
        with open(f) as fh:
            d = json.load(fh)
        st = d["arch_stats"]
        ev = d["final_eval"]
        rows.append(
            {
                "name": d["run_name"],
                "arch": d.get("machine", "?"),
                "total_M": st["total_params"] / 1e6,
                "active_M": st["active_params"] / 1e6,
                "mobile_MB": st["packed_mobile_mb"],
                "kv_KB": st["kv_state_kb_at_1024"],
                "steps": d["steps_completed"],
                "tok_M": d["tokens_seen"] / 1e6,
                "ppl_500k": d.get("ppl_at_500k_tok"),
                "final_ppl": ev["val_ppl"],
                "recall_ppl": ev["recall_ppl"],
                "act_sp": st["mean_act_sparsity"] * 100.0,
                "wt_zero": st["mean_ternary_weight_zeros"] * 100.0,
                "train_s": d["train_seconds"],
                "pt_tok_s": d.get("pytorch_cpu_bench", {}).get("pytorch_cpu_gen_tok_s", 0.0),
            }
        )

    rows.sort(key=lambda r: r["final_ppl"])

    lines = [
        f"# Experiment Summary: `{log_dir.name}`",
        "",
        "| Model | Total (M) | Active (M) | Mobile RAM (MB) | KV@1K (KB) | Tokens (M) | PPL@500K | Final Val PPL | Entity Recall PPL | Act Sparsity | Wt Zeros | PyTorch ARM tok/s | Train (s) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        p500 = f"{r['ppl_500k']:.2f}" if r["ppl_500k"] is not None else "—"
        lines.append(
            f"| `{r['name']}` | {r['total_M']:.2f} | {r['active_M']:.2f} | "
            f"{r['mobile_MB']:.2f} | {r['kv_KB']:.1f} | {r['tok_M']:.2f} | {p500} | "
            f"**{r['final_ppl']:.2f}** | {r['recall_ppl']:.2f} | {r['act_sp']:.1f}% | "
            f"{r['wt_zero']:.1f}% | {r['pt_tok_s']:.1f} | {r['train_s']:.0f} |"
        )

    lines.append("")
    lines.append("## Qualitative Generation Samples")
    lines.append("")
    for f in files:
        with open(f) as fh:
            d = json.load(fh)
        lines.append(f"### `{d['run_name']}` (Final Val PPL: {d['final_eval']['val_ppl']:.2f})")
        for s in d.get("samples", [])[:2]:
            clean = s["generation"].replace("\n", " ").strip()
            lines.append(f"- **Prompt:** `{s['prompt']}` -> {clean}")
        lines.append("")

    md = "\n".join(lines)
    (log_dir / "SUMMARY.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
