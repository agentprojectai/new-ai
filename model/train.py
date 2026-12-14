"""Train RecurBit on Shakespeare (byte-level). Time-capped for GH Actions (<10 min)."""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import time

import torch
import torch.nn.functional as F

from model.recurbit import CONFIGS, RecurBitConfig, RecurBitLM, bytes_to_tokens, tokens_to_bytes


def load_data(path: str):
    with open(path, "rb") as f:
        data = f.read()
    tokens = bytes_to_tokens(data)
    return tokens


def get_batch(tokens, batch_size: int, seq_len: int, device):
    import random
    # Random crops; tokens is a list of ints.
    max_start = len(tokens) - seq_len - 1
    starts = [random.randint(0, max_start) for _ in range(batch_size)]
    x = torch.tensor([tokens[s:s + seq_len] for s in starts], dtype=torch.long)
    y = torch.tensor([tokens[s + 1:s + seq_len + 1] for s in starts], dtype=torch.long)
    return x.to(device), y.to(device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="medium", choices=["small", "medium", "large"])
    ap.add_argument("--no-ternary", action="store_true", help="FP32 ablation (no ternary)")
    ap.add_argument("--data", default="data/shakespeare.txt")
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--max-time-sec", type=int, default=540, help="Strict wall-clock cap")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    device = torch.device("cpu")
    print(f"[train] config={args.config} ternary={not args.no_ternary} "
          f"steps={args.steps} batch={args.batch} seq={args.seq_len} "
          f"lr={args.lr} threads={args.threads}", flush=True)
    print(f"[train] device={device} torch={torch.__version__}", flush=True)

    cfg: RecurBitConfig = CONFIGS[args.config]
    if args.no_ternary:
        cfg = RecurBitConfig(**{**cfg.__dict__, "use_ternary": False})
    model = RecurBitLM(cfg)
    n_params = model.count_params()
    print(f"[train] params={n_params:,} state_bytes={model.state_bytes():,} "
          f"d={cfg.d_model} layers={cfg.n_layers} H={cfg.n_heads} "
          f"Dh={cfg.head_dim} S={cfg.state_size}", flush=True)

    tokens = load_data(args.data)
    print(f"[train] data={args.data} chars={len(tokens):,} vocab={cfg.vocab_size}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01,
                            betas=(0.9, 0.95))

    def lr_at(step: int) -> float:
        if step < args.warmup:
            return args.lr * (step + 1) / args.warmup
        prog = (step - args.warmup) / max(1, args.steps - args.warmup)
        return args.lr * 0.5 * (1 + math.cos(math.pi * min(1.0, prog)))

    os.makedirs(args.out_dir, exist_ok=True)
    tag = args.config + ("-fp32" if args.no_ternary else "")
    log_path = os.path.join(args.out_dir, f"train_{tag}.log")
    csv_path = os.path.join(args.out_dir, f"loss_{tag}.csv")
    ckpt_path = os.path.join(args.out_dir, f"checkpoint_{tag}.pt")
    metrics_path = os.path.join(args.out_dir, f"metrics_{tag}.json")

    log_f = open(log_path, "w")
    csv_f = open(csv_path, "w", newline="")
    writer = csv.writer(csv_f)
    writer.writerow(["step", "loss", "lr", "tokens_per_sec", "elapsed_sec"])

    def log(msg: str):
        print(msg, flush=True)
        log_f.write(msg + "\n")
        log_f.flush()

    model.train()
    t0 = time.time()
    tokens_seen = 0
    best_loss = float("inf")
    final_loss = None
    stopped_early = False
    for step in range(args.steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        x, y = get_batch(tokens, args.batch, args.seq_len, device)
        logits = model(x)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        tokens_seen += args.batch * args.seq_len
        final_loss = float(loss.item())
        best_loss = min(best_loss, final_loss)
        elapsed = time.time() - t0
        if step % 50 == 0 or step == args.steps - 1:
            tps = tokens_seen / max(elapsed, 1e-6)
            log(f"step {step:5d}/{args.steps} loss {final_loss:.4f} "
                f"lr {lr_at(step):.2e} tok/s {tps:.1f} elapsed {elapsed:.1f}s")
            writer.writerow([step, f"{final_loss:.6f}", f"{lr_at(step):.3e}",
                             f"{tps:.2f}", f"{elapsed:.2f}"])
            csv_f.flush()
        if elapsed > args.max_time_sec:
            log(f"[train] TIME CAP reached ({args.max_time_sec}s) at step {step}; stopping early.")
            stopped_early = True
            break
        if not math.isfinite(final_loss):
            log(f"[train] NON-FINITE loss at step {step}; stopping.")
            break

    elapsed = time.time() - t0
    # Save checkpoint (artifact; gitignored, not committed).
    torch.save({"state_dict": model.state_dict(), "config": cfg.__dict__,
                "args": vars(args), "final_loss": final_loss,
                "steps_done": step + 1}, ckpt_path)
    log(f"[train] saved checkpoint -> {ckpt_path} ({os.path.getsize(ckpt_path)/1e6:.2f} MB)")

    # Generate a sample (recurrent inference path).
    try:
        prompt = bytes_to_tokens(b"To be, or not to be, that is the ")
        gen = model.generate(prompt, max_new=200, temperature=0.8)
        sample = tokens_to_bytes(gen).decode("utf-8", errors="replace")
    except Exception as e:
        sample = f"<generation failed: {e}>"
    sample_path = os.path.join(args.out_dir, f"sample_{tag}.txt")
    with open(sample_path, "w") as f:
        f.write(sample)
    log(f"[train] sample -> {sample_path}\n---\n{sample[:800]}\n---")

    metrics = {
        "config": args.config, "ternary": not args.no_ternary,
        "params": n_params, "state_bytes": model.state_bytes(),
        "steps_done": step + 1, "steps_requested": args.steps,
        "stopped_early_timecap": stopped_early,
        "final_loss": final_loss, "best_loss": best_loss,
        "elapsed_sec": elapsed, "tokens_seen": tokens_seen,
        "tokens_per_sec": tokens_seen / max(elapsed, 1e-6),
        "data_chars": len(tokens),
    }
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    log(f"[train] metrics -> {metrics_path}\n{json.dumps(metrics, indent=2)}")
    log_f.close()
    csv_f.close()
    print(f"[train] DONE final_loss={final_loss} elapsed={elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    main()
