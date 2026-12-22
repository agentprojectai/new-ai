#!/usr/bin/env python3
"""Export a ProposerLM checkpoint to GGUF (llama.cpp `gpt2` arch).

    python scripts/export_v2_gguf.py --ckpt work/t6_anchor256.pt:plain:256 \
        --arch plain --ctx 256 --out work/v2.gguf

Why `gpt2`: llama.cpp's GPT-2 architecture is a learned-position
pre-LN transformer with absolute embeddings — parameter-for-parameter
the same topology as ProposerLM (tok/pos embeddings, pre-LN MHA + GELU
MLP, tied output head). PocketPal loads any llama.cpp GGUF via
llama.rn, so this is the deliverable path to the phone (AN-EXPORT).

Layout notes (verified against AOSSIE-Org/OpenVerifiableLLM PR #237,
which got greedy parity with this architecture):
  * PyTorch nn.Linear stores [out, in]; HF GPT-2 Conv1D stores [in, out].
    llama.cpp's gpt2 tensors follow the HF layout -> transpose the
    square/rectangular Linear weights (biases are 1-D: unchanged).
  * Tokenizer = byte-level with an EMPTY merge table: the 128 byte
    tokens are written with GPT-2's bytes_to_unicode() mapping so the
    gpt2 pre-tokenizer's byte encoding lines up (space -> 'Ġ',
    newline -> 'Ĉ', ...). Encoding any byte string then yields exactly
    its 128-id sequence — parity with the PyTorch byte pipeline.
  * GELU differs (llama.cpp uses the tanh approximation), so outputs
    are close but not bit-identical; the parity test in
    tests/export_parity.sh quantifies the gap.
"""
import argparse
import hashlib

import gguf
import numpy as np
import torch


def bytes_to_unicode():
    """GPT-2's encoder.bytes_to_unicode (verbatim semantics)."""
    bs = (list(range(ord("!"), ord("~") + 1))
          + list(range(ord("¡"), ord("¬") + 1))
          + list(range(ord("®"), ord("ÿ") + 1)))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


def iter_tensors(sd, layers):
    """ProposerLM state dict -> llama.cpp gpt2 tensor stream.

    Yields (name, tensor) with weights in HF-Conv1D layout.
    """
    yield "token_embd.weight", sd["tok.weight"]
    yield "position_embd.weight", sd["pos.weight"]
    for i in range(layers):
        p, b = f"blocks.{i}.", f"blk.{i}."
        keymap = [
            ("norm1.weight", "attn_norm.weight"),
            ("norm1.bias", "attn_norm.bias"),
            ("self_attn.in_proj_weight", "attn_qkv.weight"),
            ("self_attn.in_proj_bias", "attn_qkv.bias"),
            ("self_attn.out_proj.weight", "attn_output.weight"),
            ("self_attn.out_proj.bias", "attn_output.bias"),
            ("norm2.weight", "ffn_norm.weight"),
            ("norm2.bias", "ffn_norm.bias"),
            ("linear1.weight", "ffn_up.weight"),
            ("linear1.bias", "ffn_up.bias"),
            ("linear2.weight", "ffn_down.weight"),
            ("linear2.bias", "ffn_down.bias"),
        ]
        for sk, dk in keymap:
            if p + sk not in sd:
                continue
            t = sd[p + sk]
            if t.dim() == 2:
                # nn.Linear [out, in] -> Conv1D [in, out]
                # (every 2-D keymap entry is a Linear weight; norms are
                # 1-D and pass through)
                t = t.t().contiguous()
            yield b + dk, t
    yield "output_norm.weight", sd["ln_f.weight"]
    yield "output_norm.bias", sd["ln_f.bias"]
    yield "output.weight", sd["tok.weight"]  # tied


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ckpt", required=True,
                    help="path[:arch[:ctx]] checkpoint (arch/ctx only "
                         "used for validation)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default="v2-proposer")
    a = ap.parse_args()

    # --ckpt may carry ":arch:ctx" (val_eval convention); load the path
    ckpt_path = a.ckpt.split(":")[0]
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if isinstance(raw, dict) and "state_dict" in raw:
        sd = raw["state_dict"]
    elif isinstance(raw, dict) and "tok.weight" in raw:
        sd = raw
    else:
        raise SystemExit(f"unrecognized checkpoint payload: {type(raw)}")

    n_vocab, d = sd["tok.weight"].shape
    ctx = sd["pos.weight"].shape[0]
    layers = 1 + max(int(k.split(".")[1]) for k in sd
                     if k.startswith("blocks."))
    ffn = sd["blocks.0.linear1.weight"].shape[0]  # [ffn, d] torch-side
    n_heads = None
    if "blocks.0.self_attn.num_heads" in sd:
        n_heads = int(sd["blocks.0.self_attn.num_heads"])
    # heads are not in the state dict; infer from d (ProposerLM default
    # heads=6 for d=384, divisor search otherwise)
    if n_heads is None:
        # ProposerLM default heads=6, divisor search only if d % 6 != 0
        # (d=384 -> 6, d=512 -> 8); mirrors v2_train_proposer.py.
        n_heads = next(h for h in (6, 8, 4, 12, 16, 2) if d % h == 0)

    if n_vocab != 128:
        raise SystemExit(f"expected byte vocab 128, got {n_vocab}")

    b2u = bytes_to_unicode()
    tokens = [b2u[b] for b in range(128)]

    w = gguf.GGUFWriter(a.out, "gpt2")
    w.add_name(a.name)
    w.add_description(f"ProposerLM byte-LM exported from "
                      f"{ckpt_path} (sha256 "
                      f"{hashlib.sha256(open(ckpt_path, 'rb').read()).hexdigest()[:16]})")
    w.add_context_length(ctx)
    w.add_embedding_length(d)
    w.add_feed_forward_length(ffn)
    w.add_block_count(layers)
    w.add_head_count(n_heads)
    w.add_layer_norm_eps(1e-5)
    w.add_file_type(gguf.LlamaFileType.ALL_F32)

    w.add_tokenizer_model("gpt2")
    w.add_tokenizer_pre("gpt-2")
    w.add_token_list(tokens)
    w.add_token_types([gguf.TokenType.NORMAL] * 128)
    w.add_token_merges([])          # byte-level, never merges
    w.add_token_scores([0.0] * 128)
    w.add_pad_token_id(0)
    w.add_bos_token_id(0)
    w.add_eos_token_id(0)
    w.add_add_bos_token(False)

    for name, t in iter_tensors(sd, layers):
        w.add_tensor(name, t.float().contiguous().numpy().astype(np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"wrote {a.out}: gpt2, {layers} layers, d={d}, ffn={ffn}, "
          f"heads={n_heads}, ctx={ctx}, vocab=128 bytes")


if __name__ == "__main__":
    main()
