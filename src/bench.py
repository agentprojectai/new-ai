"""
Benchmark inference for TDR-Net vs baseline transformer.

Measures:
- model size (params, fp32 bytes, ternary-packed estimate)
- single-thread tokens/sec (prefill + decode)
- peak RSS memory (Linux)
- per-token latency

Designed to run on ARM64 GitHub Actions runners (phone-class ISA).
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import resource
import sys
import time
from pathlib import Path

import torch

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from tdr_net import build_model
from baseline_transformer import build_baseline


def rss_mb() -> float:
    # Linux: ru_maxrss is in kB
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return r / (1024 * 1024)
    return r / 1024


def bench_model(model, name: str, is_tdr: bool, seq_len: int, gen_tokens: int, warmup: int = 5, iters: int = 20):
    device = torch.device("cpu")
    model.to(device)
    model.eval()

    # --- prefill / forward latency ---
    idx = torch.randint(0, 256, (1, seq_len), dtype=torch.long, device=device)
    with torch.no_grad():
        for _ in range(warmup):
            if is_tdr:
                model(idx)
            else:
                model(idx)

    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(iters):
            if is_tdr:
                model(idx)
            else:
                model(idx)
    t1 = time.perf_counter()
    forward_ms = (t1 - t0) / iters * 1000

    # --- generation latency (decode) ---
    prompt = torch.randint(0, 256, (1, 16), dtype=torch.long, device=device)
    # warmup
    with torch.no_grad():
        model.generate(prompt, max_new_tokens=warmup, temperature=1.0, top_k=0)

    gc.collect()
    rss_before = rss_mb()
    t0 = time.perf_counter()
    with torch.no_grad():
        out = model.generate(prompt, max_new_tokens=gen_tokens, temperature=1.0, top_k=0)
    t1 = time.perf_counter()
    rss_after = rss_mb()

    gen_s = t1 - t0
    tok_per_s = gen_tokens / gen_s
    ms_per_tok = gen_s / gen_tokens * 1000

    n_params = sum(p.numel() for p in model.parameters())
    fp32_bytes = n_params * 4
    ternary_bytes = model.estimate_ternary_bytes() if is_tdr else None

    return {
        "name": name,
        "is_tdr": is_tdr,
        "n_params": n_params,
        "fp32_bytes": fp32_bytes,
        "fp32_mb": round(fp32_bytes / 1e6, 3),
        "ternary_estimate_bytes": ternary_bytes,
        "ternary_estimate_mb": round(ternary_bytes / 1e6, 3) if ternary_bytes else None,
        "seq_len_prefill": seq_len,
        "prefill_ms": round(forward_ms, 2),
        "prefill_tokens_per_sec": round(seq_len / (forward_ms / 1000), 1),
        "gen_tokens": gen_tokens,
        "gen_time_s": round(gen_s, 3),
        "decode_tokens_per_sec": round(tok_per_s, 2),
        "decode_ms_per_tok": round(ms_per_tok, 2),
        "rss_before_mb": round(rss_before, 1),
        "rss_after_mb": round(rss_after, 1),
        "rss_delta_mb": round(rss_after - rss_before, 1),
        "output_len": out.shape[1],
    }


def system_info():
    info = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_threads": torch.get_num_threads(),
        "cpu_count": os.cpu_count(),
    }
    # try to read cpu model on linux
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if "model name" in line.lower() or "hardware" in line.lower():
                    info.setdefault("cpu_model", line.split(":", 1)[1].strip())
                if "Model name" in line:
                    info["cpu_model"] = line.split(":", 1)[1].strip()
    except Exception:
        pass
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", default="tiny,small")
    ap.add_argument("--seq-len", type=int, default=128)
    ap.add_argument("--gen-tokens", type=int, default=128)
    ap.add_argument("--threads", type=int, default=1, help="1 = single-thread (phone-like)")
    ap.add_argument("--out", default="results/bench")
    ap.add_argument("--models", default="tdr,transformer")
    args = ap.parse_args()

    if args.threads > 0:
        torch.set_num_threads(args.threads)
        try:
            torch.set_num_interop_threads(1)
        except Exception:
            pass

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    info = system_info()
    print("=== SYSTEM ===")
    for k, v in info.items():
        print(f"  {k}: {v}")
    print()

    results = []
    sizes = [s.strip() for s in args.sizes.split(",") if s.strip()]
    model_types = [m.strip() for m in args.models.split(",") if m.strip()]

    for size in sizes:
        for mt in model_types:
            if mt == "tdr":
                model = build_model(size)
                name = f"tdr-{size}"
                is_tdr = True
            elif mt == "transformer":
                model = build_baseline(size)
                name = f"transformer-{size}"
                is_tdr = False
            else:
                print(f"unknown model type: {mt}")
                continue

            print(f"--- benchmarking {name} ---")
            r = bench_model(model, name, is_tdr, args.seq_len, args.gen_tokens)
            r["size_name"] = size
            results.append(r)
            print(f"  params: {r['n_params']:,}")
            print(f"  fp32:   {r['fp32_mb']} MB")
            if r["ternary_estimate_mb"] is not None:
                print(f"  ternary:{r['ternary_estimate_mb']} MB")
            print(f"  prefill ({args.seq_len} tok): {r['prefill_ms']:.2f} ms  ({r['prefill_tokens_per_sec']:.1f} tok/s)")
            print(f"  decode: {r['decode_tokens_per_sec']:.2f} tok/s  ({r['decode_ms_per_tok']:.2f} ms/tok)")
            print(f"  rss: {r['rss_after_mb']:.1f} MB (delta {r['rss_delta_mb']:.1f} MB)")
            print()
            del model
            gc.collect()

    payload = {
        "system": info,
        "bench_config": vars(args),
        "results": results,
    }
    with open(out_dir / "bench.json", "w") as f:
        json.dump(payload, f, indent=2)

    # markdown table
    lines = []
    lines.append("# Benchmark results\n")
    lines.append("## System\n")
    for k, v in info.items():
        lines.append(f"- **{k}**: {v}")
    lines.append("")
    lines.append("## Results\n")
    lines.append("| model | params | fp32 MB | ternary MB | prefill tok/s | decode tok/s | ms/tok | RSS MB |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for r in results:
        tmb = f"{r['ternary_estimate_mb']:.3f}" if r['ternary_estimate_mb'] is not None else "-"
        lines.append(
            f"| {r['name']} | {r['n_params']:,} | {r['fp32_mb']:.3f} | {tmb} | "
            f"{r['prefill_tokens_per_sec']:.1f} | {r['decode_tokens_per_sec']:.2f} | "
            f"{r['decode_ms_per_tok']:.2f} | {r['rss_after_mb']:.1f} |"
        )
    lines.append("")
    table = "\n".join(lines)
    print(table)
    with open(out_dir / "bench.md", "w") as f:
        f.write(table + "\n")

    print(f"Saved to {out_dir}/bench.json and bench.md")


if __name__ == "__main__":
    main()
