"""Quantize + serialize a trained SLM to the .bin format read by runner/main.cpp.

Format (little-endian):
  u32 magic 'SLM1', char idea[16],
  u32 L, d, heads, kv, ffn, V, K, mtp_k, n_tensors
  per tensor: u8 namelen, name, u8 dtype (0=i8, 1=ternary2bit, 2=fp32),
              u32 ndims, u32 dims[], f32 scale, u64 nbytes, bytes
Ternary tensors are followed by a companion fp32 record "<name>.alpha" [out].
"""
from __future__ import annotations

import struct

import numpy as np
import torch

from .common import Spec, VOCAB

MAGIC = 0x314D4C53  # 'SLM1'


def _q_i8(w: np.ndarray):
    scale = float(max(np.abs(w).max(), 1e-8) / 127.0)
    q = np.clip(np.round(w / scale), -127, 127).astype(np.int8)
    return q, scale


def _pack_ternary(codes: np.ndarray) -> np.ndarray:
    assert codes.shape[-1] % 4 == 0, codes.shape
    c = codes.reshape(-1, 4).astype(np.uint32)
    b = (c[:, 0] | (c[:, 1] << 2) | (c[:, 2] << 4) | (c[:, 3] << 6)).astype(np.uint8)
    return b


class BinWriter:
    def __init__(self, spec: Spec):
        self.spec = spec
        self.records: list[tuple] = []

    def add_i8(self, name: str, t: torch.Tensor):
        w = t.detach().cpu().numpy().astype(np.float32)
        q, scale = _q_i8(w)
        self.records.append((name, 0, list(q.shape), scale, q.tobytes()))

    def add_f32(self, name: str, t: torch.Tensor):
        a = t.detach().cpu().numpy().astype(np.float32)
        self.records.append((name, 2, list(a.shape), 0.0, a.tobytes()))

    def add_ternary(self, name: str, module):
        alpha, codes = module.ternary_weights()
        alpha = alpha.cpu().numpy().astype(np.float32)
        packed = _pack_ternary(codes.cpu().numpy())
        self.records.append((name, 1, list(codes.shape), 0.0, packed.tobytes()))
        self.records.append((name + ".alpha", 2, [alpha.shape[0]], 0.0, alpha.tobytes()))

    def write(self, path: str):
        spec = self.spec
        with open(path, "wb") as f:
            f.write(struct.pack("<I", MAGIC))
            f.write(spec.idea.encode()[:15].ljust(16, b"\0"))
            f.write(
                struct.pack(
                    "<9I",
                    spec.L, spec.d, spec.heads, spec.kv, spec.ffn,
                    VOCAB, spec.K, spec.mtp_k, len(self.records),
                )
            )
            for name, dtype, dims, scale, data in self.records:
                nb = name.encode()
                f.write(struct.pack("<B", len(nb)))
                f.write(nb)
                f.write(struct.pack("<B", dtype))
                f.write(struct.pack("<I", len(dims)))
                for dd in dims:
                    f.write(struct.pack("<I", dd))
                f.write(struct.pack("<f", scale))
                f.write(struct.pack("<Q", len(data)))
                f.write(data)


def _add_attn(w: BinWriter, spec: Spec, model, i: int, sd):
    p = f"blocks.{i}."
    w.add_f32(p + "ln1.weight", sd[p + "ln1.weight"])
    w.add_f32(p + "ln1.bias", sd[p + "ln1.bias"])
    if spec.kvfree:
        if spec.ternary:
            w.add_ternary(p + "q", model.blocks[i].q)
        else:
            w.add_i8(p + "q.weight", sd[p + "q.weight"])
    else:
        if spec.ternary:
            w.add_ternary(p + "qkv", model.blocks[i].qkv)
        else:
            w.add_i8(p + "qkv.weight", sd[p + "qkv.weight"])
    if spec.ternary:
        w.add_ternary(p + "attn_o", model.blocks[i].attn_o)
    else:
        w.add_i8(p + "attn_o.weight", sd[p + "attn_o.weight"])


def _add_ffn(w: BinWriter, spec: Spec, model, i: int, sd, prefix: str, module):
    p = prefix
    for part in ("gate", "up", "down"):
        if spec.ternary:
            w.add_ternary(p + part, getattr(module, part))
        else:
            w.add_i8(p + part + ".weight", sd[p + part + ".weight"])


def export_model(model, path: str):
    """Export in the canonical tensor order expected by runner/main.cpp."""
    spec: Spec = model.spec
    w = BinWriter(spec)
    sd = model.state_dict()

    w.add_i8("emb.weight", sd["emb.weight"])
    for i, kind in enumerate(spec.kinds):
        p = f"blocks.{i}."
        if kind == "attn":
            blk = model.blocks[i]
            if spec.moe_e:
                _add_attn(w, spec, model, i, sd)
                if spec.router:
                    # nn param is "gate.weight"; runner reads "router.weight"
                    w.add_f32(p + "router.weight", sd[p + "gate.weight"])
                w.add_f32(p + "ln2.weight", sd[p + "ln2.weight"])
                w.add_f32(p + "ln2.bias", sd[p + "ln2.bias"])
                for e in range(spec.moe_e):
                    for part in ("gate", "up", "down"):
                        w.add_i8(p + f"e{e}.{part}.weight",
                                 sd[p + f"experts.{e}.{part}.weight"])
            else:
                _add_attn(w, spec, model, i, sd)
                if spec.deltaattn:
                    w.add_i8(p + "beta", sd[p + "beta"])
                w.add_f32(p + "ln2.weight", sd[p + "ln2.weight"])
                w.add_f32(p + "ln2.bias", sd[p + "ln2.bias"])
                _add_ffn(w, spec, model, i, sd, p + "ffn.", blk.ffn)
        elif kind == "ssm":
            w.add_f32(p + "ln1.weight", sd[p + "ln1.weight"])
            w.add_f32(p + "ln1.bias", sd[p + "ln1.bias"])
            w.add_i8(p + "w_u.weight", sd[p + "w_u.weight"])
            for k in ("a_d", "b_d", "a_g", "b_g", "bd"):
                w.add_f32(p + k, sd[p + k])
            w.add_f32(p + "omega0", model.blocks[i].omega0)
            w.add_i8(p + "w_o.weight", sd[p + "w_o.weight"])
            w.add_f32(p + "ln2.weight", sd[p + "ln2.weight"])
            w.add_f32(p + "ln2.bias", sd[p + "ln2.bias"])
            _add_ffn(w, spec, model, i, sd, p + "ffn.", model.blocks[i].ffn)
        elif kind == "conv":
            w.add_f32(p + "ln1.weight", sd[p + "ln1.weight"])
            w.add_f32(p + "ln1.bias", sd[p + "ln1.bias"])
            w.add_f32(p + "a", sd[p + "a"])
            w.add_f32(p + "ln2.weight", sd[p + "ln2.weight"])
            w.add_f32(p + "ln2.bias", sd[p + "ln2.bias"])
            _add_ffn(w, spec, model, i, sd, p + "ffn.", model.blocks[i].ffn)
        else:
            raise ValueError(kind)

    w.add_f32("ln_f.weight", sd["ln_f.weight"])
    w.add_f32("ln_f.bias", sd["ln_f.bias"])
    for j in range(spec.mtp_k):
        w.add_i8(f"head{j}.fc1", sd[f"heads_mtp.{j}.0.weight"])
        w.add_i8(f"head{j}.fc2", sd[f"heads_mtp.{j}.2.weight"])

    w.write(path)
    return len(w.records)


def quantize_inplace_i8(model):
    """Simulate export quantization for post-export eval (skip ternary models)."""
    n = 0
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.dim() < 2:
                continue
            if name.endswith(".a"):
                continue  # conv lag coefficients stay fp32
            p_numpy = p.numpy()
            scale = float(max(np.abs(p_numpy).max(), 1e-8) / 127.0)
            p.copy_(torch.from_numpy(
                np.clip(np.round(p_numpy / scale), -127, 127).astype(np.float32) * scale
            ))
            n += 1
    return n
