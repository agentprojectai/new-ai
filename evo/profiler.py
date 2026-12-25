"""Hardware profiler & culling gate.

Hard environmental constraints (selection pressure):
  * memory ceiling: strictly < 800 MB total peak RAM at inference
    (projected: 4-bit weights + FP32 state buffers + interpreter overhead)
  * O(1) memory: peak memory must NOT scale with sequence length
    (verified empirically: long-sequence forward vs short)
  * speed: tokens/sec measured on a real streaming forward pass

`profile(model)` returns a Profile; `survives(profile)` is the gate.
"""
from __future__ import annotations

import gc
import math
import resource
import time

import torch

from .genome import GraphModel, quantized_bytes

RAM_CEILING_MB = 800.0
TOKENS = {
    "short": 128,
    "long": 16384,
}


def _peak_rss_kb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


@torch.inference_mode()
def profile(genome_model: GraphModel, vocab_sample: int = 64,
            batch: int = 1, probe_long: int = None) -> dict:
    m = genome_model
    m.eval()
    dev = m.embed.weight.device

    # --- parameter & state memory projection (4-bit weights) ---
    w4_bytes, state_bytes, n_params = quantized_bytes(m)
    proj_mb = (w4_bytes + state_bytes) / 1e6 + 60.0   # + runtime overhead est.

    # --- O(1) memory check: peak RSS growth from short to long sequence,
    # using the streaming-loss path (model-internal memory only) ---
    gc.collect()
    base = _peak_rss_kb()
    max_abs = 0.0
    T_long = probe_long or TOKENS["long"]
    for T in (TOKENS["short"], T_long):
        x = torch.randint(0, min(vocab_sample, m.g.vocab), (batch, T), device=dev)
        y = torch.full_like(x, -100)
        m.forward_loss(x, y)
        max_abs = max(max_abs, getattr(m, "max_abs_seen", 0.0))
        del x, y
    rss_long = _peak_rss_kb()
    growth_mb = max(0, rss_long - base) / 1024.0

    # --- speed on a streaming pass ---
    x = torch.randint(0, min(vocab_sample, m.g.vocab), (batch, 512), device=dev)
    t0 = time.perf_counter()
    m.forward_stream(x)
    dt = time.perf_counter() - t0
    tok_s = batch * 512 / dt

    return {
        "params": n_params,
        "weights_4bit_mb": w4_bytes / 1e6,
        "state_mb": state_bytes / 1e6,
        "projected_inference_mb": proj_mb,
        "rss_growth_long_seq_mb": growth_mb,
        "o1_memory": growth_mb < 24.0,          # allow python/torch noise
        "tokens_per_sec": tok_s,
        "n_nodes": len(m.g.nodes),
        "n_states": len(m.g.states),
        "max_loop": max(int(n.get("loop", 1)) for n in m.g.nodes),
        "max_activation": max_abs,
    }


def survives(prof: dict, ceiling_mb: float = RAM_CEILING_MB,
             max_params: int = 1_000_000_000) -> tuple[bool, str]:
    """The viability gate applied BEFORE any training."""
    if prof["projected_inference_mb"] >= ceiling_mb:
        return False, (f"RAM {prof['projected_inference_mb']:.0f} MB >= "
                       f"{ceiling_mb:.0f} MB ceiling")
    if prof["params"] > max_params:
        return False, f"params {prof['params']} > {max_params}"
    if not prof["o1_memory"]:
        return False, (f"memory scales with sequence length "
                       f"(+{prof['rss_growth_long_seq_mb']:.0f} MB @16k)")
    if prof["tokens_per_sec"] < 200:
        return False, f"too slow: {prof['tokens_per_sec']:.0f} tok/s"
    if prof.get("max_activation", 0.0) > 1e4 or math.isnan(
            prof.get("max_activation", 0.0)):
        return False, (f"numerically unstable (max activation "
                       f"{prof.get('max_activation', 0.0):.2e})")
    return True, "ok"


def format_profile(prof: dict) -> str:
    return (f"params={prof['params']:,} projRAM={prof['projected_inference_mb']:.1f}MB "
            f"O(1)={prof['o1_memory']} (+{prof['rss_growth_long_seq_mb']:.1f}MB@16k) "
            f"{prof['tokens_per_sec']:.0f} tok/s nodes={prof['n_nodes']} "
            f"states={prof['n_states']} maxloop={prof['max_loop']}")
