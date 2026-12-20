/**
 * Reader for the WEFT GGUF container (scripts/export_gguf.py, v0.2.0).
 *
 * Parses `general.architecture = "weft"` files: the KV metadata plus the
 * six tensors (weft.unigram I32, weft.counts_o1..o5 I64 flat records of
 * [n_ctx, ctx…, tok, count]) and rebuilds the PPM state.
 *
 * The core is platform-neutral: the caller supplies `readRange(offset,
 * length)` (react-native-fs in the app, fs in the node harness). The
 * header is read through a chunked cursor — the vocab KV alone is
 * ~1 MB, so a fixed-size pre-read would run off the buffer (that bug
 * zeroed the unigram map and silently corrupted every score). Only
 * ASCII decoding is needed — every GGUF string WEFT writes is ASCII.
 */

import {InterpolatedNGram, PpmState} from './ppm';

export type ReadRange = (
  offset: number,
  length: number,
) => Uint8Array | Promise<Uint8Array>;

const GGUF_MAGIC = 0x46554747;
const ALIGN = 32;
const CHUNK = 1 << 20; // 1 MiB reads

// GGUF KV value types (subset WEFT writes).
const T_UINT32 = 4;
const T_INT32 = 5;
const T_FLOAT32 = 6;
const T_STRING = 8;
const T_ARRAY = 9;
const T_INT64 = 11;

/** Chunked async cursor over readRange. */
class Cursor {
  private buf: Uint8Array = new Uint8Array(0);
  private filled = 0; // bytes valid in buf
  private base = 0; // file offset of buf[0]
  pos = 0; // absolute file offset of the read head

  constructor(private readRange: ReadRange) {}

  private async ensure(n: number): Promise<void> {
    const need = this.pos + n - this.base;
    if (need <= this.filled) return;
    let want = Math.max(CHUNK, need - this.filled);
    // grow geometrically for large sequential reads
    while (want < need - this.filled) want *= 2;
    const chunk = await this.readRange(this.base + this.filled, want);
    const next = new Uint8Array(this.filled + chunk.length);
    next.set(this.buf.subarray(0, this.filled), 0);
    next.set(chunk, this.filled);
    this.buf = next;
    this.filled += chunk.length;
    if (this.pos + n > this.base + this.filled) {
      throw new Error('weft.gguf: unexpected end of file');
    }
  }

  async u32(): Promise<number> {
    await this.ensure(4);
    const o = this.pos - this.base;
    const v =
      this.buf[o] |
      (this.buf[o + 1] << 8) |
      (this.buf[o + 2] << 16) |
      (this.buf[o + 3] << 24);
    this.pos += 4;
    return v >>> 0;
  }

  async i32(): Promise<number> {
    return (await this.u32()) | 0;
  }

  async u64(): Promise<number> {
    const lo = await this.u32();
    const hi = await this.u32();
    return hi * 0x100000000 + lo;
  }

  async f32(): Promise<number> {
    await this.ensure(4);
    const o = this.pos - this.base;
    const v = new DataView(
      this.buf.buffer,
      this.buf.byteOffset + o,
      4,
    ).getFloat32(0, true);
    this.pos += 4;
    return v;
  }

  async bytes(n: number): Promise<Uint8Array> {
    await this.ensure(n);
    const o = this.pos - this.base;
    const b = this.buf.subarray(o, o + n);
    this.pos += n;
    return b;
  }

  async str(): Promise<string> {
    const n = await this.u64();
    if (n > 64 * 1024 * 1024)
      throw new Error('weft.gguf: absurd string length');
    return asciiDecode(await this.bytes(n));
  }

  /** Discard the buffer up to the current position (after the header). */
  compact(): void {
    this.base = this.pos;
    this.buf = new Uint8Array(0);
    this.filled = 0;
  }
}

export function asciiDecode(b: Uint8Array): string {
  let s = '';
  const CH = 8192;
  for (let i = 0; i < b.length; i += CH) {
    s += String.fromCharCode.apply(null, Array.from(b.subarray(i, i + CH)));
  }
  return s;
}

export interface WeftGgufMeta {
  order: number;
  discount: number;
  total: number;
  vocabSize: number;
  corpusBytes: number;
  trainSecs: number;
  version: string;
}

export interface WeftModel {
  lm: InterpolatedNGram;
  meta: WeftGgufMeta;
}

export async function loadWeftGguf(readRange: ReadRange): Promise<WeftModel> {
  const c = new Cursor(readRange);
  if ((await c.u32()) !== GGUF_MAGIC) throw new Error('weft.gguf: bad magic');
  const version = await c.u32();
  if (version !== 3)
    throw new Error(`weft.gguf: unsupported version ${version}`);
  const nTensors = await c.u64();
  const nKvs = await c.u64();

  const kvs = new Map<string, unknown>();
  for (let i = 0; i < nKvs; i++) {
    const key = await c.str();
    const typ = await c.u32();
    kvs.set(key, await readValue(c, typ));
  }

  interface TInfo {
    name: string;
    dims: number[];
    offset: number;
  }
  const tinfos: TInfo[] = [];
  for (let i = 0; i < nTensors; i++) {
    const name = await c.str();
    const nDims = await c.u32();
    const dims: number[] = [];
    for (let d = 0; d < nDims; d++) dims.push(await c.u64());
    await c.u32(); // ggml type (validated by export: I32/I64)
    const off = await c.u64();
    tinfos.push({name, dims, offset: off});
  }
  // data section start: align the position right after tensor infos
  let dataStart = c.pos;
  dataStart += (ALIGN - (dataStart % ALIGN)) % ALIGN;

  const arch = kvs.get('general.architecture');
  if (arch !== 'weft') throw new Error(`not a weft gguf (arch=${arch})`);

  const order = kvs.get('weft.order') as number;
  const discount = kvs.get('weft.discount') as number;
  const total = kvs.get('weft.total_tokens') as number;
  const vocabSize = kvs.get('weft.vocab_size') as number;
  const ivocab = kvs.get('weft.vocab') as string[];
  if (ivocab.length !== vocabSize) {
    throw new Error('weft.gguf: vocab size mismatch');
  }

  const vocab = new Map<string, number>();
  for (let i = 0; i < ivocab.length; i++) vocab.set(ivocab[i], i);

  const unigram = new Map<number, number>();
  const counts: Array<Map<string, Map<number, number>>> = [];
  for (let k = 0; k <= order; k++) counts.push(new Map());

  for (const ti of tinfos) {
    const n = ti.dims.reduce((a, b) => a * b, 1);
    const byteLen = ti.name === 'weft.unigram' ? 4 * n : 8 * n;
    const bytes = await readRange(dataStart + ti.offset, byteLen);
    const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.length);
    if (ti.name === 'weft.unigram') {
      for (let i = 0; i < n; i++) {
        const cnt = dv.getInt32(i * 4, true);
        if (cnt !== 0) unigram.set(i, cnt);
      }
    } else {
      const m = /^weft\.counts_o(\d+)$/.exec(ti.name);
      if (!m) continue;
      const k = parseInt(m[1], 10);
      let p = 0;
      while (p < n) {
        const nCtx = Number(dv.getBigInt64(p * 8, true));
        p++;
        let key = '';
        for (let cx = 0; cx < nCtx; cx++) {
          const id = Number(dv.getBigInt64(p * 8, true));
          p++;
          key = cx === 0 ? String(id) : key + ',' + id;
        }
        const tok = Number(dv.getBigInt64(p * 8, true));
        p++;
        const cnt = Number(dv.getBigInt64(p * 8, true));
        p++;
        let row = counts[k].get(key);
        if (!row) {
          row = new Map();
          counts[k].set(key, row);
        }
        row.set(tok, cnt);
      }
    }
  }

  const state: PpmState = {
    order,
    discount,
    counts,
    unigram,
    vocab,
    ivocab,
    total,
  };
  return {
    lm: new InterpolatedNGram(state),
    meta: {
      order,
      discount,
      total,
      vocabSize,
      corpusBytes: (kvs.get('weft.corpus_bytes') as number) ?? 0,
      trainSecs: (kvs.get('weft.train_secs') as number) ?? 0,
      version: (kvs.get('weft.version') as string) ?? '',
    },
  };
}

async function readValue(c: Cursor, typ: number): Promise<unknown> {
  switch (typ) {
    case T_UINT32:
      return await c.u32();
    case T_INT32:
      return await c.i32();
    case T_FLOAT32:
      return await c.f32();
    case T_INT64:
      return await c.u64(); // counts fit f64 exactly
    case T_STRING:
      return await c.str();
    case T_ARRAY: {
      const et = await c.u32();
      const n = await c.u64();
      const out: unknown[] = [];
      for (let i = 0; i < n; i++) out.push(await readValue(c, et));
      return out;
    }
    default:
      throw new Error(`weft.gguf: unsupported kv type ${typ}`);
  }
}
