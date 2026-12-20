#!/usr/bin/env python3
"""Export the WEFT model (weightless state) into a standard GGUF container.

The weightless paradigm has no gradient tensors — its learned state is the
interpolated-PPM count tables, the unigram table and the vocabulary.  This
script serialises exactly that state into a GGUF v3 file (the container
format used by llama.cpp / PocketPal), with `general.architecture = "weft"`:

  * KV metadata       — order, discount, caps, provenance, corpus stats
  * weft.vocab        — string array (token inventory)
  * weft.unigram      — u32 tensor  [vocab]
  * weft.counts_o<k>  — i64 tensor, flat records
                        [n_ctx, ctx_0 .. ctx_{k-1}, tok, count] ...

The file is a valid GGUF by construction (round-trip verified by
--verify).  Running it on-device requires the WEFT runtime backend in
llama.cpp (docs/POCKETPAL.md, stage 2) — stock llama.cpp rejects unknown
architectures by design.

Usage:
  python3 scripts/export_gguf.py --out work/models/weft.gguf
  python3 scripts/export_gguf.py --out work/models/weft.gguf --verify
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

# GGUF value types
GGUF_UINT8, GGUF_INT8 = 0, 1
GGUF_UINT16, GGUF_INT16 = 2, 3
GGUF_UINT32, GGUF_INT32 = 4, 5
GGUF_FLOAT32, GGUF_BOOL = 6, 7
GGUF_STRING, GGUF_ARRAY = 8, 9
GGUF_UINT64, GGUF_INT64 = 10, 11
GGUF_FLOAT64 = 12

# GGML *tensor* types (gguf-py GGMLQuantizationType) — distinct from the
# KV value types above; these go in the tensor-info records.
GGML_I32 = 26
GGML_I64 = 27

ALIGN = 32


class Writer:
    def __init__(self, path: str):
        self.f = open(path, "wb")
        self.kvs = []          # pre-serialised kv bytes (count known upfront)
        self.tensors = []      # (name, dims, data_bytes)

    # ---- scalars / strings ----
    def _pack_str(self, s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    def kv(self, key: str, typ: int, value) -> None:
        out = self._pack_str(key) + struct.pack("<I", typ)
        if typ == GGUF_STRING:
            out += self._pack_str(value)
        elif typ == GGUF_ARRAY:
            et, vals = value
            out += struct.pack("<I", et) + struct.pack("<Q", len(vals))
            for v in vals:
                if et == GGUF_STRING:
                    out += self._pack_str(v)
                elif et == GGUF_INT32:
                    out += struct.pack("<i", v)
                elif et == GGUF_UINT32:
                    out += struct.pack("<I", v)
                elif et == GGUF_INT64:
                    out += struct.pack("<q", v)
                elif et == GGUF_FLOAT32:
                    out += struct.pack("<f", v)
                else:
                    raise ValueError(f"array elem type {et} unsupported")
        elif typ == GGUF_INT32:
            out += struct.pack("<i", value)
        elif typ == GGUF_UINT32:
            out += struct.pack("<I", value)
        elif typ == GGUF_INT64:
            out += struct.pack("<q", value)
        elif typ == GGUF_FLOAT32:
            out += struct.pack("<f", value)
        elif typ == GGUF_BOOL:
            out += struct.pack("<?", value)
        else:
            raise ValueError(f"kv type {typ} unsupported")
        self.kvs.append(out)

    def tensor(self, name: str, dims, data: bytes, typ: int = GGUF_INT64) -> None:
        # typed convenience: caller supplies already-packed bytes
        self.tensors.append((name, list(dims), typ, data))

    def close(self) -> int:
        # header
        n_tensors = len(self.tensors)
        n_kvs = len(self.kvs)
        head = struct.pack("<I", 0x46554747)          # 'GGUF'
        head += struct.pack("<I", 3)                   # version
        head += struct.pack("<Q", n_tensors)
        head += struct.pack("<Q", n_kvs)
        # tensor infos need data offsets — compute after infos size known
        info_size = 0
        infos = []
        for name, dims, typ, data in self.tensors:
            # tensor info = name, n_dims, dims..., ggml type, data offset
            nb = self._pack_str(name) + struct.pack("<I", len(dims))
            for d in dims:
                nb += struct.pack("<Q", d)
            nb += struct.pack("<I", typ)
            infos.append((nb, typ, data))
            info_size += len(nb)
        # offsets are relative to end of (header + kvs + infos + padding);
        # each info contributes its bytes PLUS its 8-byte data offset
        base = (len(head) + sum(len(k) for k in self.kvs)
                + info_size + 8 * n_tensors)
        # align data start
        pad = (ALIGN - (base % ALIGN)) % ALIGN
        offset = 0
        off_bytes = []
        for nb, typ, data in infos:
            off_bytes.append(struct.pack("<Q", offset))
            offset += len(data)
            offset += (ALIGN - (offset % ALIGN)) % ALIGN
        self.f.write(head)
        for k in self.kvs:
            self.f.write(k)
        for (nb, typ, data), ob in zip(infos, off_bytes):
            self.f.write(nb)
            self.f.write(ob)
        self.f.write(b"\x00" * pad)
        for nb, typ, data in infos:
            self.f.write(data)
            rem = (ALIGN - (len(data) % ALIGN)) % ALIGN
            self.f.write(b"\x00" * rem)
        size = self.f.tell()
        self.f.close()
        return size


def flatten_counts(lm) -> dict:
    """order -> flat int64 records [n_ctx, ctx..., tok, count]."""
    out = {}
    for k in range(1, len(lm.counts)):
        rec = []
        for ctx, d in lm.counts[k].items():
            for tok, c in d.items():
                rec.append(len(ctx))
                rec.extend(ctx)
                rec.append(tok)
                rec.append(c)
        out[k] = rec
    return out


def export(out_path: str, corpus_paths=None) -> dict:
    from weft.system import build_system
    t0 = time.time()
    system, train_secs, model_bytes = build_system(corpus_paths)
    lm = system.lm
    stats = {
        "train_secs": round(train_secs, 2),
        "pickle_bytes": model_bytes,
        "order": lm.order,
        "discount": lm.discount,
        "vocab_size": len(lm.ivocab),
        "total_tokens": lm.total,
        "corpus_bytes": sum(os.path.getsize(p) for p in
                            (corpus_paths or [os.path.join(ROOT,
                             "work", "corpus", "raw.txt")])
                            if os.path.isfile(p)),
    }

    w = Writer(out_path)
    w.kv("general.architecture", GGUF_STRING, "weft")
    w.kv("general.name", GGUF_STRING, "weft-weightless-field")
    w.kv("general.file_type", GGUF_UINT32, 0)          # f32-equivalent
    w.kv("general.source", GGUF_STRING,
         "agentprojectai/new-ai — Weightless Executable Field Theory")
    w.kv("weft.version", GGUF_STRING, "0.2.0")
    w.kv("weft.order", GGUF_INT32, lm.order)
    w.kv("weft.discount", GGUF_FLOAT32, float(lm.discount))
    w.kv("weft.total_tokens", GGUF_INT64, int(lm.total))
    w.kv("weft.vocab_size", GGUF_INT32, len(lm.ivocab))
    w.kv("weft.train_secs", GGUF_FLOAT32, float(stats["train_secs"]))
    w.kv("weft.corpus_bytes", GGUF_INT64, stats["corpus_bytes"])
    w.kv("weft.vocab", GGUF_ARRAY, (GGUF_STRING, list(lm.ivocab)))

    # unigram counts — stored as I32 (ggml has no unsigned int type;
    # every count is far below 2^31)
    uni = struct.pack(f"<{len(lm.ivocab)}i",
                      *[lm.unigram.get(i, 0) for i in range(len(lm.ivocab))])
    w.tensor("weft.unigram", [len(lm.ivocab)], uni, GGML_I32)

    flat = flatten_counts(lm)
    for k, rec in flat.items():
        if not rec:
            continue
        data = struct.pack(f"<{len(rec)}q", *rec)
        w.tensor(f"weft.counts_o{k}", [len(rec)], data, GGML_I64)

    size = w.close()
    stats["gguf_bytes"] = size
    stats["counts_orders"] = sorted(flat)
    return stats


def verify(path: str) -> bool:
    """Independent round-trip reader: parse the file back and compare
    against a freshly built system (structural validity + fidelity)."""
    with open(path, "rb") as f:
        magic, ver, n_tensors, n_kvs = struct.unpack("<IIQQ", f.read(24))
        assert magic == 0x46554747, "bad magic"
        assert ver == 3, f"unexpected version {ver}"

        def read_str():
            (n,) = struct.unpack("<Q", f.read(8))
            return f.read(n).decode("utf-8")

        kvs = {}
        for _ in range(n_kvs):
            key = read_str()
            (typ,) = struct.unpack("<I", f.read(4))
            if typ == GGUF_STRING:
                kvs[key] = read_str()
            elif typ == GGUF_INT32:
                kvs[key] = struct.unpack("<i", f.read(4))[0]
            elif typ == GGUF_UINT32:
                kvs[key] = struct.unpack("<I", f.read(4))[0]
            elif typ == GGUF_INT64:
                kvs[key] = struct.unpack("<q", f.read(8))[0]
            elif typ == GGUF_FLOAT32:
                kvs[key] = struct.unpack("<f", f.read(4))[0]
            elif typ == GGUF_BOOL:
                kvs[key] = struct.unpack("<?", f.read(1))[0]
            elif typ == GGUF_ARRAY:
                (et,) = struct.unpack("<I", f.read(4))
                (cnt,) = struct.unpack("<Q", f.read(8))
                vals = []
                for _ in range(cnt):
                    if et == GGUF_STRING:
                        vals.append(read_str())
                    elif et == GGUF_INT32:
                        vals.append(struct.unpack("<i", f.read(4))[0])
                    else:
                        raise ValueError(f"verify: array type {et}")
                kvs[key] = vals
            else:
                raise ValueError(f"verify: kv type {typ} for {key}")

        tinfos = []
        for _ in range(n_tensors):
            name = read_str()
            (nd,) = struct.unpack("<I", f.read(4))
            dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            (ggml_type,) = struct.unpack("<I", f.read(4))
            (off,) = struct.unpack("<Q", f.read(8))
            tinfos.append((name, dims, ggml_type, off))
        # data section start: align current pos
        pos = f.tell()
        data_start = pos + ((ALIGN - (pos % ALIGN)) % ALIGN)
        tensors = {}
        for name, dims, ggml_type, off in tinfos:
            n = 1
            for d in dims:
                n *= d
            f.seek(data_start + off)
            raw = f.read(4 * n) if name == "weft.unigram" else f.read(8 * n)
            tensors[name] = (dims, ggml_type, raw)

    assert kvs.get("general.architecture") == "weft"
    assert "weft.vocab" in kvs and len(kvs["weft.vocab"]) == kvs["weft.vocab_size"]

    # fidelity: re-export state compare
    sys.path.insert(0, ROOT)
    from weft.system import build_system
    system, _, _ = build_system()
    lm = system.lm
    assert kvs["weft.total_tokens"] == lm.total, "token total mismatch"
    dims, ggml_type, raw = tensors["weft.unigram"]
    assert ggml_type == GGML_I32, f"unigram ggml type {ggml_type}"
    uni = struct.unpack(f"<{dims[0]}i", raw)
    assert list(uni) == [lm.unigram.get(i, 0) for i in range(dims[0])], \
        "unigram mismatch"
    flat = flatten_counts(lm)
    for k, rec in flat.items():
        name = f"weft.counts_o{k}"
        if not rec:
            continue
        dims, ggml_type, raw = tensors[name]
        assert ggml_type == GGML_I64, f"{name} ggml type {ggml_type}"
        back = struct.unpack(f"<{dims[0]}q", raw)
        assert list(back) == rec, f"counts order {k} mismatch"
    print(f"[verify] OK — {len(tensors)} tensors, {len(kvs)} kv entries, "
          f"architecture=weft, vocab={kvs['weft.vocab_size']}, "
          f"orders={sorted(flat)}")
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="work/models/weft.gguf")
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()
    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    stats = export(args.out)
    print(json.dumps(stats, indent=1))
    print(f"wrote {args.out} ({stats['gguf_bytes']:,} bytes)")
    if args.verify:
        verify(args.out)


if __name__ == "__main__":
    main()
