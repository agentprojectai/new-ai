#!/usr/bin/env python3
"""Time-capped training, evaluation, and telemetry harness for TernaWave SLMs."""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F

from .data import prepare_dataset, sample_batch
from .model import TernaWaveConfig, TernaWaveLM, get_preset_config


EVAL_PROMPTS = [
    "Once upon a time, a little girl named Lily",
    "One sunny morning, Tom found a shiny",
    "The tiny robot wanted to learn how to",
]


def get_lr(step: int, warmup_steps: int, total_steps: int, max_lr: float, min_lr: float) -> float:
    if step < warmup_steps:
        return max_lr * (step + 1) / max(1, warmup_steps)
    if step >= total_steps:
        return min_lr
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


@torch.no_grad()
def evaluate(
    model: TernaWaveLM,
    val_data: np.ndarray,
    batch_size: int,
    seq_len: int,
    n_batches: int,
    device: torch.device,
) -> Dict[str, float]:
    """Evaluate validation loss, overall PPL, and In-Context Entity Recall PPL."""
    model.eval()
    rng = np.random.default_rng(12345)  # Fixed seed for deterministic eval across all runs!

    total_ce = 0.0
    total_toks = 0
    recall_ce = 0.0
    recall_toks = 0

    for _ in range(n_batches):
        x, y = sample_batch(val_data, batch_size, seq_len, rng, device)
        logits, _, _ = model(x)
        # Per-token cross-entropy: (B, L)
        token_loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            y.reshape(-1),
            reduction="none",
        ).view_as(y)

        total_ce += float(token_loss.sum().item())
        total_toks += int(y.numel())

        # In-context entity recall mask:
        # Check non-stopword tokens (BPE id >= 350) that appeared >= 8 tokens earlier in context
        x_np = x.cpu().numpy()
        y_np = y.cpu().numpy()
        mask = np.zeros_like(y_np, dtype=bool)
        for b in range(x_np.shape[0]):
            seen_pos: Dict[int, int] = {}
            for t in range(x_np.shape[1]):
                tok_in = int(x_np[b, t])
                if tok_in >= 350 and tok_in not in seen_pos:
                    seen_pos[tok_in] = t
                tok_tgt = int(y_np[b, t])
                if tok_tgt >= 350 and tok_tgt in seen_pos and (t - seen_pos[tok_tgt]) >= 8:
                    mask[b, t] = True

        if mask.any():
            m_t = torch.from_numpy(mask).to(device)
            recall_ce += float(token_loss[m_t].sum().item())
            recall_toks += int(mask.sum())

    val_loss = total_ce / max(1, total_toks)
    val_ppl = math.exp(min(val_loss, 20.0))
    recall_loss = recall_ce / max(1, recall_toks) if recall_toks > 0 else val_loss
    recall_ppl = math.exp(min(recall_loss, 20.0))

    model.train()
    return {
        "val_loss": round(val_loss, 5),
        "val_ppl": round(val_ppl, 3),
        "recall_loss": round(recall_loss, 5),
        "recall_ppl": round(recall_ppl, 3),
        "recall_tokens": recall_toks,
    }


@torch.no_grad()
def benchmark_pytorch_cpu_inference(model: TernaWaveLM, seq_len: int = 64, n_gen: int = 32) -> Dict[str, float]:
    """Measure PyTorch baseline CPU forward/generation latency (for comparison vs C++ NEON)."""
    model.eval()
    prompt = torch.randint(10, 500, (1, 16), dtype=torch.long)
    # Warmup
    _ = model(prompt)

    t0 = time.perf_counter()
    idx = prompt
    for _ in range(n_gen):
        logits, _, _ = model(idx[:, -seq_len:])
        nxt = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        idx = torch.cat((idx, nxt), dim=1)
    dt = time.perf_counter() - t0
    return {
        "pytorch_cpu_gen_tok_s": round(n_gen / max(dt, 1e-6), 2),
        "pytorch_cpu_ms_per_tok": round((dt / n_gen) * 1000.0, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & benchmark a TernaWave SLM variant.")
    parser.add_argument("--preset", type=str, default="ternawave_hybrid")
    parser.add_argument("--run_name", type=str, default="")
    parser.add_argument("--out_dir", type=str, default="out_logs")
    parser.add_argument("--cache_dir", type=str, default="data_cache")
    parser.add_argument("--vocab_size", type=int, default=4096)
    parser.add_argument("--d_model", type=int, default=256)
    parser.add_argument("--n_layers", type=int, default=6)
    parser.add_argument("--n_heads", type=int, default=8)
    parser.add_argument("--seq_len", type=int, default=128)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--max_steps", type=int, default=2000)
    parser.add_argument("--max_train_seconds", type=float, default=300.0)
    parser.add_argument("--eval_every", type=int, default=100)
    parser.add_argument("--eval_batches", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--min_lr", type=float, default=3e-4)
    parser.add_argument("--warmup_steps", type=int, default=80)
    parser.add_argument("--weight_decay", type=float, default=0.05)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--qat_warmup_steps", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--max_corpus_mb", type=int, default=16)
    # Optional config overrides for Iteration 3+ ablations
    parser.add_argument("--mixer_layout", type=str, default="")
    parser.add_argument("--gate_bottleneck", type=int, default=-1)
    parser.add_argument("--n_kv_heads", type=int, default=0)
    parser.add_argument("--ffn_type", type=str, default="")
    parser.add_argument("--d_ff", type=int, default=0)
    parser.add_argument("--use_wht", type=int, default=-1)
    parser.add_argument("--wht_block_size", type=int, default=0)
    parser.add_argument("--per_row_scale", type=int, default=-1)
    parser.add_argument("--moe_n_experts", type=int, default=0)
    parser.add_argument("--moe_top_k", type=int, default=0)
    parser.add_argument("--moe_d_shared", type=int, default=0)
    parser.add_argument("--moe_d_exp", type=int, default=0)
    parser.add_argument("--quant_mode", type=str, default="")
    parser.add_argument("--save_ckpt", type=str, default="")
    args = parser.parse_args()

    t_start_wall = time.time()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    if args.threads > 0:
        torch.set_num_threads(args.threads)
    else:
        n_cpu = os.cpu_count() or 4
        torch.set_num_threads(n_cpu)

    device = torch.device("cpu")
    run_name = args.run_name or args.preset
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"=== TernaWave Experiment: {run_name} | arch={platform.machine()} | "
        f"threads={torch.get_num_threads()} | time_cap={args.max_train_seconds:.0f}s ===",
        flush=True,
    )

    train_data, val_data, tokenizer, tok_path, corpus_src = prepare_dataset(
        cache_dir=args.cache_dir,
        vocab_size=args.vocab_size,
        max_bytes=args.max_corpus_mb * 1024 * 1024,
    )

    overrides = dict(
        name=run_name,
        vocab_size=args.vocab_size,
        max_seq_len=max(256, args.seq_len),
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
    )
    if args.mixer_layout:
        overrides["mixer_layout"] = args.mixer_layout
    if args.gate_bottleneck >= 0:
        overrides["gate_bottleneck"] = args.gate_bottleneck
    if args.n_kv_heads > 0:
        overrides["n_kv_heads"] = args.n_kv_heads
    if args.ffn_type:
        overrides["ffn_type"] = args.ffn_type
    if args.d_ff > 0:
        overrides["d_ff"] = args.d_ff
    if args.use_wht in (0, 1):
        overrides["use_wht"] = bool(args.use_wht)
    if args.wht_block_size > 0:
        overrides["wht_block_size"] = args.wht_block_size
    if args.per_row_scale in (0, 1):
        overrides["per_row_scale"] = bool(args.per_row_scale)
    if args.moe_n_experts > 0:
        overrides["moe_n_experts"] = args.moe_n_experts
    if args.moe_top_k > 0:
        overrides["moe_top_k"] = args.moe_top_k
    if args.moe_d_shared > 0:
        overrides["moe_d_shared"] = args.moe_d_shared
    if args.moe_d_exp > 0:
        overrides["moe_d_exp"] = args.moe_d_exp
    if args.quant_mode:
        overrides["quant_mode"] = args.quant_mode

    cfg = get_preset_config(args.preset, **overrides)
    model = TernaWaveLM(cfg).to(device)
    init_stats = model.architecture_stats()

    print(
        f"[model] {run_name}: total={init_stats['total_params']:,} | active={init_stats['active_params']:,} | "
        f"packed_mobile={init_stats['packed_mobile_mb']:.2f} MB | kv_1k={init_stats['kv_state_kb_at_1024']:.1f} KB | "
        f"layers={init_stats['layer_types']}",
        flush=True,
    )

    # Separate weight decay: apply to 2D+ weights, not biases/norms/log_decay
    decay_params = [p for n, p in model.named_parameters() if p.requires_grad and p.ndim >= 2]
    nodecay_params = [p for n, p in model.named_parameters() if p.requires_grad and p.ndim < 2]
    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": args.weight_decay},
            {"params": nodecay_params, "weight_decay": 0.0},
        ],
        lr=args.lr,
        betas=(0.9, 0.95),
    )

    rng = np.random.default_rng(args.seed)
    tokens_per_step = args.batch_size * args.seq_len
    history: List[Dict[str, float]] = []

    best_val_ppl = float("inf")
    best_recall_ppl = float("inf")
    ppl_at_500k = None
    ppl_at_1m = None
    step = 0
    tokens_seen = 0
    t_train_start = time.time()

    model.train()
    while step < args.max_steps:
        elapsed = time.time() - t_train_start
        if elapsed >= args.max_train_seconds:
            print(f"[train] Reached strict time cap ({elapsed:.1f}s >= {args.max_train_seconds:.0f}s) at step {step}.", flush=True)
            break

        # Progressive QAT annealing if enabled
        if args.qat_warmup_steps > 0 and cfg.quant_mode == "ternary_158":
            alpha = min(1.0, (step + 1) / float(args.qat_warmup_steps))
            model.set_quant_alpha(alpha)
        else:
            alpha = 1.0

        lr = get_lr(step, args.warmup_steps, args.max_steps, args.lr, args.min_lr)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        t_step = time.perf_counter()
        x, y = sample_batch(train_data, args.batch_size, args.seq_len, rng, device)
        optimizer.zero_grad(set_to_none=True)
        _, loss, aux_loss = model(x, y)
        loss.backward()
        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()
        step_ms = (time.perf_counter() - t_step) * 1000.0

        step += 1
        tokens_seen += tokens_per_step

        if step % 25 == 0 or step == 1:
            print(
                f"step {step:4d} | tok {tokens_seen:8,d} | loss {loss.item():.4f} | "
                f"aux {aux_loss.item():.4f} | lr {lr:.5f} | alpha {alpha:.2f} | "
                f"{step_ms:.1f} ms/step | elapsed {time.time()-t_train_start:.1f}s",
                flush=True,
            )

        if step % args.eval_every == 0:
            ev = evaluate(model, val_data, args.batch_size, args.seq_len, args.eval_batches, device)
            best_val_ppl = min(best_val_ppl, ev["val_ppl"])
            best_recall_ppl = min(best_recall_ppl, ev["recall_ppl"])
            rec = {
                "step": step,
                "tokens_seen": tokens_seen,
                "elapsed_s": round(time.time() - t_train_start, 2),
                "train_loss": round(float(loss.item()), 5),
                "lr": round(lr, 6),
                "quant_alpha": round(alpha, 3),
                **ev,
            }
            history.append(rec)
            print(
                f"  [EVAL] step {step:4d} | tok {tokens_seen:8,d} | val_loss {ev['val_loss']:.4f} | "
                f"val_ppl {ev['val_ppl']:.2f} | recall_ppl {ev['recall_ppl']:.2f}",
                flush=True,
            )

        if ppl_at_500k is None and tokens_seen >= 500_000:
            ev500 = evaluate(model, val_data, args.batch_size, args.seq_len, args.eval_batches, device)
            ppl_at_500k = ev500["val_ppl"]
            print(f"  [MILESTONE 500K TOK] val_ppl={ppl_at_500k:.2f} | recall_ppl={ev500['recall_ppl']:.2f}", flush=True)

        if ppl_at_1m is None and tokens_seen >= 1_000_000:
            ev1m = evaluate(model, val_data, args.batch_size, args.seq_len, args.eval_batches, device)
            ppl_at_1m = ev1m["val_ppl"]
            print(f"  [MILESTONE 1.0M TOK] val_ppl={ppl_at_1m:.2f} | recall_ppl={ev1m['recall_ppl']:.2f}", flush=True)

    train_seconds = time.time() - t_train_start
    # Ensure final eval is at full ternary alpha=1.0
    model.set_quant_alpha(1.0)
    final_eval = evaluate(model, val_data, args.batch_size, args.seq_len, args.eval_batches * 2, device)
    best_val_ppl = min(best_val_ppl, final_eval["val_ppl"])
    best_recall_ppl = min(best_recall_ppl, final_eval["recall_ppl"])

    final_stats = model.architecture_stats()
    cpu_bench = benchmark_pytorch_cpu_inference(model, seq_len=args.seq_len, n_gen=32)

    # Generate qualitative text samples
    samples = []
    torch.manual_seed(100)
    for prompt in EVAL_PROMPTS:
        enc = tokenizer.encode(prompt)
        inp = torch.tensor([enc.ids], dtype=torch.long, device=device)
        out_ids = model.generate(inp, max_new_tokens=64, temperature=0.8, top_k=40)[0].tolist()
        text = tokenizer.decode(out_ids)
        samples.append({"prompt": prompt, "generation": text})
        print(f"\n[SAMPLE] {text}\n", flush=True)

    if args.save_ckpt:
        ckpt_path = Path(args.save_ckpt)
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "config": final_stats["config"],
                "state_dict": model.state_dict(),
                "val_ppl": final_eval["val_ppl"],
                "tokens_seen": tokens_seen,
            },
            str(ckpt_path),
        )
        print(f"[ckpt] Saved checkpoint to {ckpt_path}", flush=True)

    result = {
        "run_name": run_name,
        "preset": args.preset,
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "threads": torch.get_num_threads(),
        "corpus": corpus_src,
        "steps_completed": step,
        "tokens_seen": tokens_seen,
        "train_seconds": round(train_seconds, 2),
        "total_wall_seconds": round(time.time() - t_start_wall, 2),
        "train_tok_per_sec": round(tokens_seen / max(train_seconds, 1e-6), 1),
        "final_eval": final_eval,
        "best_val_ppl": round(best_val_ppl, 3),
        "best_recall_ppl": round(best_recall_ppl, 3),
        "ppl_at_500k_tok": ppl_at_500k,
        "ppl_at_1m_tok": ppl_at_1m,
        "arch_stats": final_stats,
        "pytorch_cpu_bench": cpu_bench,
        "history": history,
        "samples": samples,
    }

    res_path = out_dir / f"result_{run_name}.json"
    with open(res_path, "w") as f:
        json.dump(result, f, indent=2)
    print(
        f"\n=== DONE {run_name} | steps={step} | tok={tokens_seen:,} | "
        f"final_ppl={final_eval['val_ppl']:.2f} | recall_ppl={final_eval['recall_ppl']:.2f} | "
        f"act_sparsity={final_stats['mean_act_sparsity']*100:.1f}% | "
        f"mobile_mb={final_stats['packed_mobile_mb']:.2f} MB | "
        f"kv_1k={final_stats['kv_state_kb_at_1024']:.1f} KB ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
