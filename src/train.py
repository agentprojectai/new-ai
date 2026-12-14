"""
Train TDR-Net (or baseline transformer) on a byte-level text corpus.

Designed for CPU-only training in CI with a hard time cap.
Logs metrics to JSON and prints a human-readable summary.

Usage:
    python src/train.py --model tdr --size tiny --data data/tinyshakespeare.txt --max-minutes 8
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

# Make src importable when run as `python src/train.py`
THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from tdr_net import TDRNet, TDRConfig, build_model
from baseline_transformer import TinyTransformer, TransformerConfig, build_baseline


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)


def load_bytes(path: str) -> bytes:
    with open(path, "rb") as f:
        return f.read()


def get_batch(data: torch.Tensor, batch_size: int, seq_len: int, device: torch.device):
    # data is a 1D tensor of byte values
    n = len(data)
    # random starting positions
    ix = torch.randint(0, n - seq_len - 1, (batch_size,))
    x = torch.stack([data[i:i + seq_len] for i in ix])
    y = torch.stack([data[i + 1:i + seq_len + 1] for i in ix])
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss(model, data: torch.Tensor, batch_size: int, seq_len: int, eval_iters: int, device: torch.device, is_tdr: bool):
    model.eval()
    losses = []
    for _ in range(eval_iters):
        x, y = get_batch(data, batch_size, seq_len, device)
        if is_tdr:
            _, loss, _ = model(x, y)
        else:
            _, loss = model(x, y)
        losses.append(loss.item())
    model.train()
    mean = sum(losses) / len(losses)
    return mean


def generate_sample(model, prompt: str, max_new_tokens: int, temperature: float, top_k: int, device: torch.device) -> str:
    model.eval()
    idx = torch.tensor([[b for b in prompt.encode("utf-8", errors="ignore")]], dtype=torch.long, device=device)
    with torch.no_grad():
        out = model.generate(idx, max_new_tokens=max_new_tokens, temperature=temperature, top_k=top_k)
    raw = bytes(out[0].tolist())
    return raw.decode("utf-8", errors="replace")


def count_params(model) -> int:
    return sum(p.numel() for p in model.parameters())


def save_checkpoint(model, path: str, config: dict, meta: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({
        "model_state": model.state_dict(),
        "config": config,
        "meta": meta,
    }, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["tdr", "transformer"], default="tdr")
    ap.add_argument("--size", choices=["tiny", "small", "medium"], default="tiny")
    ap.add_argument("--data", default="data/tinyshakespeare.txt")
    ap.add_argument("--out", default="results/run")
    ap.add_argument("--max-minutes", type=float, default=8.0, help="Hard wall-clock cap for the whole run.")
    ap.add_argument("--max-steps", type=int, default=2000)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--min-lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--eval-interval", type=int, default=100)
    ap.add_argument("--eval-iters", type=int, default=20)
    ap.add_argument("--log-interval", type=int, default=10)
    ap.add_argument("--sample-tokens", type=int, default=300)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=0, help="torch num threads (0=default)")
    args = ap.parse_args()

    if args.threads > 0:
        torch.set_num_threads(args.threads)
        try:
            torch.set_num_interop_threads(max(1, args.threads // 2))
        except Exception:
            pass

    set_seed(args.seed)
    device = torch.device(args.device)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- data ----
    data_path = Path(args.data)
    if not data_path.exists():
        # try relative to repo root
        data_path = REPO_ROOT / args.data
    if not data_path.exists():
        print(f"ERROR: data file not found: {args.data}", file=sys.stderr)
        sys.exit(2)

    raw = load_bytes(str(data_path))
    if len(raw) < args.seq_len + 2:
        print(f"ERROR: data too small ({len(raw)} bytes)", file=sys.stderr)
        sys.exit(2)

    data = torch.tensor(list(raw), dtype=torch.long)
    n = len(data)
    n_val = max(int(n * 0.1), args.seq_len + 2)
    train_data = data[: n - n_val]
    val_data = data[n - n_val :]
    print(f"data: {data_path} ({n:,} bytes)  train={len(train_data):,}  val={len(val_data):,}")

    # ---- model ----
    is_tdr = args.model == "tdr"
    if is_tdr:
        model = build_model(args.size)
        config = {
            "model": "tdr",
            "size": args.size,
            "vocab_size": model.cfg.vocab_size,
            "d_model": model.cfg.d_model,
            "n_layers": model.cfg.n_layers,
            "d_ffn": model.cfg.d_ffn,
            "conv_kernel": model.cfg.conv_kernel,
        }
    else:
        model = build_baseline(args.size)
        config = {
            "model": "transformer",
            "size": args.size,
            "vocab_size": model.cfg.vocab_size,
            "d_model": model.cfg.d_model,
            "n_layers": model.cfg.n_layers,
            "d_ffn": model.cfg.d_ffn,
            "n_heads": model.cfg.n_heads,
        }

    model.to(device)
    n_params = count_params(model)
    print(f"model: {args.model}  size={args.size}  params={n_params:,}")
    if is_tdr:
        print(f"ternary_estimate_bytes: {model.estimate_ternary_bytes():,}")
    print(f"device: {device}  threads={torch.get_num_threads()}")
    print(f"max_minutes: {args.max_minutes}  max_steps: {args.max_steps}")
    print(f"batch_size: {args.batch_size}  seq_len: {args.seq_len}")
    print("-" * 60)

    # ---- optimizer ----
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.95))

    def lr_at(step: int) -> float:
        # cosine decay with warmup
        warmup = min(100, args.max_steps // 10)
        if step < warmup:
            return args.lr * (step + 1) / max(1, warmup)
        progress = (step - warmup) / max(1, args.max_steps - warmup)
        progress = min(1.0, progress)
        return args.min_lr + 0.5 * (1.0 + math.cos(math.pi * progress)) * (args.lr - args.min_lr)

    # ---- training ----
    t0 = time.time()
    deadline = t0 + args.max_minutes * 60
    best_val = float("inf")
    history = []
    tokens_seen = 0
    step = 0
    stopped_reason = "max_steps"

    model.train()
    for step in range(1, args.max_steps + 1):
        now = time.time()
        if now >= deadline:
            stopped_reason = "time_cap"
            step -= 1
            break

        lr = lr_at(step - 1)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        x, y = get_batch(train_data, args.batch_size, args.seq_len, device)
        if is_tdr:
            _, loss, _ = model(x, y)
        else:
            _, loss = model(x, y)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()

        tokens_seen += args.batch_size * args.seq_len

        if step % args.log_interval == 0 or step == 1:
            dt = time.time() - t0
            toks_per_sec = tokens_seen / max(dt, 1e-6)
            bpc = loss.item() / math.log(2)
            msg = {
                "step": step,
                "train_loss": round(loss.item(), 4),
                "train_bpc": round(bpc, 4),
                "lr": round(lr, 6),
                "grad_norm": round(float(grad_norm), 4),
                "toks_per_sec": round(toks_per_sec, 1),
                "elapsed_s": round(dt, 1),
            }
            history.append(msg)
            print(
                f"step {step:4d} | loss {loss.item():.4f} | bpc {bpc:.3f} | "
                f"lr {lr:.2e} | gnorm {float(grad_norm):.2f} | "
                f"{toks_per_sec:.0f} tok/s | {dt:.1f}s"
            )

        if step % args.eval_interval == 0 or step == args.max_steps:
            # check time before eval
            if time.time() >= deadline:
                stopped_reason = "time_cap"
                break
            train_loss = estimate_loss(model, train_data, args.batch_size, args.seq_len, args.eval_iters, device, is_tdr)
            val_loss = estimate_loss(model, val_data, args.batch_size, args.seq_len, args.eval_iters, device, is_tdr)
            val_bpc = val_loss / math.log(2)
            val_ppl = math.exp(val_loss)
            improved = val_loss < best_val
            if improved:
                best_val = val_loss
                save_checkpoint(
                    model,
                    str(out_dir / "best.pt"),
                    config,
                    {"step": step, "val_loss": val_loss, "val_bpc": val_bpc},
                )
            print(
                f"  eval step {step}: train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
                f"val_bpc={val_bpc:.4f} val_ppl={val_ppl:.2f} {'*best*' if improved else ''}"
            )
            history.append({
                "step": step,
                "eval_train_loss": round(train_loss, 4),
                "eval_val_loss": round(val_loss, 4),
                "eval_val_bpc": round(val_bpc, 4),
                "eval_val_ppl": round(val_ppl, 2),
                "best": improved,
                "elapsed_s": round(time.time() - t0, 1),
            })

            # hard time cap check after eval too
            if time.time() >= deadline:
                stopped_reason = "time_cap"
                break
    else:
        stopped_reason = "max_steps"

    total_time = time.time() - t0

    # ---- final eval ----
    model.eval()
    final_train = estimate_loss(model, train_data, args.batch_size, args.seq_len, args.eval_iters, device, is_tdr)
    final_val = estimate_loss(model, val_data, args.batch_size, args.seq_len, args.eval_iters, device, is_tdr)
    final_bpc = final_val / math.log(2)
    final_ppl = math.exp(final_val)

    # ---- sample ----
    prompts = [
        "ROMEO:\n",
        "Once upon a time, ",
        "The king said, ",
    ]
    samples = []
    for p in prompts:
        try:
            s = generate_sample(model, p, args.sample_tokens, temperature=0.8, top_k=40, device=device)
        except Exception as e:
            s = f"<generation error: {e}>"
        samples.append({"prompt": p, "text": s})
        print("=" * 40)
        print(f"PROMPT: {p!r}")
        print(s[:500])

    # ---- save results ----
    result = {
        "config": config,
        "args": vars(args),
        "n_params": n_params,
        "ternary_estimate_bytes": model.estimate_ternary_bytes() if is_tdr else None,
        "fp32_bytes": n_params * 4,
        "data_bytes": n,
        "train_bytes": len(train_data),
        "val_bytes": len(val_data),
        "steps_completed": step,
        "stopped_reason": stopped_reason,
        "total_time_s": round(total_time, 2),
        "tokens_seen": tokens_seen,
        "train_tokens_per_sec": round(tokens_seen / max(total_time, 1e-6), 1),
        "final_train_loss": round(final_train, 4),
        "final_val_loss": round(final_val, 4),
        "final_val_bpc": round(final_bpc, 4),
        "final_val_ppl": round(final_ppl, 2),
        "best_val_loss": round(best_val, 4),
        "history": history,
        "samples": samples,
        "torch_threads": torch.get_num_threads(),
        "device": str(device),
    }

    metrics_path = out_dir / "metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nSaved metrics to {metrics_path}")

    # also save a compact summary
    summary = {k: v for k, v in result.items() if k not in ("history", "samples", "args")}
    summary["sample_preview"] = samples[0]["text"][:200] if samples else ""
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    # save final model
    save_checkpoint(model, str(out_dir / "final.pt"), config, summary)

    # write a human-readable log
    with open(out_dir / "report.txt", "w") as f:
        f.write("TDR-Net / Baseline training report\n")
        f.write("=" * 50 + "\n")
        for k in ["config", "n_params", "ternary_estimate_bytes", "fp32_bytes",
                  "steps_completed", "stopped_reason", "total_time_s", "tokens_seen",
                  "train_tokens_per_sec", "final_train_loss", "final_val_loss",
                  "final_val_bpc", "final_val_ppl", "best_val_loss", "torch_threads"]:
            f.write(f"{k}: {result.get(k)}\n")
        f.write("\n--- SAMPLE ---\n")
        if samples:
            f.write(samples[0]["text"][:800])
            f.write("\n")

    print("\n=== FINAL ===")
    print(f"val_loss={final_val:.4f}  val_bpc={final_bpc:.4f}  val_ppl={final_ppl:.2f}")
    print(f"steps={step}  time={total_time:.1f}s  tok/s={tokens_seen/max(total_time,1e-6):.0f}")
    print(f"stopped_reason={stopped_reason}")


if __name__ == "__main__":
    main()
