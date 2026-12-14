"""Phone-like CPU benchmark: parallel throughput + recurrent step latency."""
from __future__ import annotations

import argparse
import json
import os
import time

import torch

from model.recurbit import CONFIGS, RecurBitConfig, RecurBitLM, pack_ternary


def bench_parallel(model, seq_len=256, reps=3):
    model.eval()
    x = torch.randint(0, model.cfg.vocab_size, (1, seq_len))
    # Warmup
    with torch.no_grad():
        for _ in range(2):
            model(x)
        t0 = time.time()
        for _ in range(reps):
            model(x)
        dt = (time.time() - t0) / reps
    return dt, seq_len / dt  # sec/forward, tokens/sec


def bench_recurrent(model, steps=25):
    model.eval()
    states = model.init_states(1)
    tok = torch.tensor([10], dtype=torch.long)
    with torch.no_grad():
        for _ in range(5):  # warmup
            _, states = model.step(tok, states)
        t0 = time.time()
        for _ in range(steps):
            _, states = model.step(tok, states)
        dt = (time.time() - t0) / steps
    return dt  # sec/token


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="medium", choices=["small", "medium", "large"])
    ap.add_argument("--no-ternary", action="store_true")
    ap.add_argument("--checkpoint", default="")
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--reps", type=int, default=3, help="Parallel forward timing repetitions")
    ap.add_argument("--recurrent-steps", type=int, default=25, help="Single-token timing steps")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    cfg: RecurBitConfig = CONFIGS[args.config]
    if args.no_ternary:
        cfg = RecurBitConfig(**{**cfg.__dict__, "use_ternary": False})
    model = RecurBitLM(cfg)
    if args.checkpoint and os.path.exists(args.checkpoint):
        ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["state_dict"])
        print(f"[bench] loaded {args.checkpoint} final_loss={ck.get('final_loss')}", flush=True)
    else:
        print("[bench] no checkpoint; benchmarking random init", flush=True)

    tag = args.config + ("-fp32" if args.no_ternary else "")
    os.makedirs(args.out_dir, exist_ok=True)
    log_path = os.path.join(args.out_dir, f"benchmark_{tag}.log")
    out_path = os.path.join(args.out_dir, f"benchmark_{tag}.json")

    def log(msg):
        print(msg, flush=True)
        with open(log_path, "a") as f:
            f.write(msg + "\n")

    if os.path.exists(log_path):
        os.remove(log_path)
    log(f"[bench] config={tag} threads={args.threads} torch={torch.__version__}")
    log(f"[bench] params={model.count_params():,} state={model.state_bytes():,} bytes")

    dt_par, tps = bench_parallel(model, reps=args.reps)
    log(f"[bench] parallel forward (1x256): {dt_par*1000:.1f} ms, {tps:.1f} tok/s")
    dt_rec = bench_recurrent(model, steps=args.recurrent_steps)
    log(f"[bench] recurrent step: {dt_rec*1000:.2f} ms/token, {1/max(dt_rec,1e-9):.1f} tok/s")

    # Ternary packing size
    if cfg.use_ternary:
        packed = pack_ternary(model)
        tw = int(packed["_total_weights"][0]); tb = int(packed["_total_bytes"][0])
        fp32_bytes = tw * 4
        log(f"[bench] ternary weights={tw:,} packed={tb:,} bytes "
            f"(same weights in fp32 would be {fp32_bytes:,} bytes, ratio {fp32_bytes/max(tb,1):.1f}x)")
    else:
        tw, tb = 0, 0
        log("[bench] FP32 model (no ternary packing)")

    result = {
        "config": tag, "params": model.count_params(),
        "state_bytes": model.state_bytes(),
        "parallel_ms_per_256": dt_par * 1000, "parallel_tok_per_sec": tps,
        "recurrent_ms_per_token": dt_rec * 1000,
        "recurrent_tok_per_sec": 1 / max(dt_rec, 1e-9),
        "ternary_weights": tw, "ternary_packed_bytes": tb,
        "threads": args.threads,
    }
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    log(f"[bench] wrote {out_path}\n{json.dumps(result, indent=2)}")


if __name__ == "__main__":
    main()
