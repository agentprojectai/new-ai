/* V2 byte-transformer web engine — plain-arch proposer checkpoints
 * exported by scripts/v2_export_web.py.
 *
 * Incremental KV-cache decode (single code path):
 *   step(byteId) -> logits for the NEXT byte, appending one K/V row per
 *   layer; forward(ids) is a loop of steps (parity vs torch); generate()
 *   pre-fills through the same steps. When the cache fills, _slide()
 *   rebuilds the last (ctx - SLIDE) bytes with fresh window-relative
 *   positions (training-consistent reindexing) — amortized ~SLIDE x
 *   cheaper than the old per-step full recompute.
 *
 * Browser (fetch) and node (fs) supported.
 */
(function (root, factory) {
  if (typeof module === "object" && module.exports) module.exports = factory();
  else root.V2Engine = factory();
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  // Abramowitz & Stegun 7.1.26 erf (|err| < 1.5e-7) -> exact-style GELU
  function erf(x) {
    const s = x < 0 ? -1 : 1;
    x = Math.abs(x);
    const t = 1 / (1 + 0.3275911 * x);
    const y =
      1 -
      ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t -
        0.284496736) *
        t +
        0.254829592) *
        t *
        Math.exp(-x * x);
    return s * y;
  }
  function gelu(x) {
    return 0.5 * x * (1 + erf(x * 0.7071067811865476));
  }

  const CODE_BYTES = (function () {
    const m = new Uint8Array(128);
    m[9] = m[10] = m[13] = 1;
    for (let b = 32; b < 127; b++) m[b] = 1;
    return m;
  })();

  class V2Model {
    constructor(manifest, f32) {
      this.m = manifest;
      this.w = {};
      for (const t of manifest.tensors) {
        this.w[t.name] = new Float32Array(
          f32.buffer,
          f32.byteOffset + t.offset,
          t.shape.reduce((a, b) => a * b, 1)
        );
      }
      const d = manifest.d;
      this.headW = this.w["head.weight"];
      this.lnW = this.w["ln_f.weight"];
      this.lnB = this.w["ln_f.bias"];
      this.scale = 1 / Math.sqrt(d / manifest.heads);
      this.maxT = manifest.ctx;
      this.SLIDE = Math.min(64, Math.max(8, manifest.ctx >> 2));
      this._allocKV();
      this.reset();
    }

    static async load(baseUrl) {
      const mf = await (await fetch(baseUrl + "_manifest.json")).json();
      const buf = await (await fetch(baseUrl + ".f32")).arrayBuffer();
      return new V2Model(mf, new Float32Array(buf));
    }

    static loadNode(manifestPath, f32Path) {
      const fs = require("fs");
      const mf = JSON.parse(fs.readFileSync(manifestPath, "utf8"));
      const buf = fs.readFileSync(f32Path);
      const ab = buf.buffer.slice(
        buf.byteOffset,
        buf.byteOffset + buf.byteLength
      );
      return new V2Model(mf, new Float32Array(ab));
    }

    _allocKV() {
      const d = this.m.d,
        L = this.m.layers,
        T = this.maxT;
      this.kvK = [];
      this.kvV = [];
      for (let l = 0; l < L; l++) {
        this.kvK.push(new Float32Array(T * d));
        this.kvV.push(new Float32Array(T * d));
      }
      // per-step scratch
      this._h = new Float32Array(d);
      this._n1 = new Float32Array(d);
      this._q = new Float32Array(d);
      this._att = new Float32Array(d);
      this._x = new Float32Array(d);
      this._ffn = new Float32Array(this.m.ffn);
      this._scores = new Float32Array(T);
    }

    reset() {
      this.kvLen = 0;
      this.hist = [];
    }

    ln(x, w, b, out) {
      const n = x.length;
      let mean = 0;
      for (let i = 0; i < n; i++) mean += x[i];
      mean /= n;
      let v = 0;
      for (let i = 0; i < n; i++) {
        const dd = x[i] - mean;
        v += dd * dd;
      }
      v = 1 / Math.sqrt(v / n + 1e-5);
      for (let i = 0; i < n; i++) out[i] = (x[i] - mean) * v * w[i] + b[i];
      return out;
    }

    /* One byte through the network: append K/V rows, return logits for
     * the byte AFTER it. Caller manages kvLen/hist (see step/_slide). */
    _stepRaw(byteId) {
      const m = this.m,
        d = m.d,
        V = m.vocab,
        H = m.heads,
        dh = d / H,
        t = this.kvLen;
      const x = this._x;
      const tok = this.w["tok.weight"],
        pos = this.w["pos.weight"];
      for (let i = 0; i < d; i++)
        x[i] = tok[byteId * d + i] + pos[t * d + i];

      const q = this._q,
        att = this._att,
        n1 = this._n1,
        scores = this._scores;
      for (let l = 0; l < m.layers; l++) {
        const P = "blocks." + l + ".";
        // --- self attention (norm_first) ---
        this.ln(x, this.w[P + "norm1.weight"], this.w[P + "norm1.bias"], n1);
        const Wq = this.w[P + "self_attn.in_proj_weight"],
          bq = this.w[P + "self_attn.in_proj_bias"];
        const kRow = this.kvK[l].subarray(t * d, t * d + d);
        const vRow = this.kvV[l].subarray(t * d, t * d + d);
        for (let j = 0; j < 3 * d; j++) {
          let s = bq[j];
          const wo = j * d;
          for (let i = 0; i < d; i++) s += Wq[wo + i] * n1[i];
          if (j < d) q[j] = s;
          else if (j < 2 * d) kRow[j - d] = s;
          else vRow[j - 2 * d] = s;
        }
        const K = this.kvK[l],
          Vc = this.kvV[l];
        for (let h = 0; h < H; h++) {
          const off = h * dh;
          let mx = -Infinity;
          for (let s = 0; s <= t; s++) {
            let dot = 0;
            const ko = s * d + off;
            for (let i = 0; i < dh; i++) dot += q[off + i] * K[ko + i];
            dot *= this.scale;
            scores[s] = dot;
            if (dot > mx) mx = dot;
          }
          let sum = 0;
          for (let s = 0; s <= t; s++) {
            scores[s] = Math.exp(scores[s] - mx);
            sum += scores[s];
          }
          for (let i = 0; i < dh; i++) {
            let acc = 0;
            for (let s = 0; s <= t; s++)
              acc += scores[s] * Vc[s * d + off + i];
            att[off + i] = acc / sum;
          }
        }
        const Wo = this.w[P + "self_attn.out_proj.weight"],
          bo = this.w[P + "self_attn.out_proj.bias"];
        for (let j = 0; j < d; j++) {
          let s = bo[j];
          const wo = j * d;
          for (let i = 0; i < d; i++) s += Wo[wo + i] * att[i];
          x[j] += s;
        }
        // --- feed forward (norm_first) ---
        this.ln(x, this.w[P + "norm2.weight"], this.w[P + "norm2.bias"], n1);
        const W1 = this.w[P + "linear1.weight"],
          b1 = this.w[P + "linear1.bias"],
          W2 = this.w[P + "linear2.weight"],
          b2 = this.w[P + "linear2.bias"];
        const ffn = this._ffn;
        for (let j = 0; j < m.ffn; j++) {
          let s = b1[j];
          const wo = j * d;
          for (let i = 0; i < d; i++) s += W1[wo + i] * n1[i];
          ffn[j] = gelu(s);
        }
        for (let j = 0; j < d; j++) {
          let s = b2[j];
          const wo = j * m.ffn;
          for (let i = 0; i < m.ffn; i++) s += W2[wo + i] * ffn[i];
          x[j] += s;
        }
      }
      this.kvLen = t + 1;
      const h = this._h;
      this.ln(x, this.lnW, this.lnB, h);
      const logits = new Float32Array(V);
      for (let j = 0; j < V; j++) {
        let s = 0;
        const wo = j * d;
        for (let i = 0; i < d; i++) s += this.headW[wo + i] * h[i];
        logits[j] = s;
      }
      return logits;
    }

    /* Public: one byte in, logits out; slides the window when full. */
    step(byteId) {
      if (this.kvLen >= this.maxT) this._slide();
      this.hist.push(byteId);
      return this._stepRaw(byteId);
    }

    /* Rebuild from the last (maxT - SLIDE) bytes with fresh
     * window-relative positions — training-consistent, happens once per
     * SLIDE generated bytes instead of every step. */
    _slide() {
      const W = this.maxT - this.SLIDE;
      const win = this.hist.slice(-W);
      this.kvLen = 0;
      this.hist = [];
      for (let i = 0; i < win.length; i++) {
        this.hist.push(win[i]);
        this._stepRaw(win[i]);
      }
    }

    /* Full forward for parity tests: ids.length x vocab (loop of steps;
     * no slide when ids fits in ctx). */
    forward(ids) {
      this.reset();
      const V = this.m.vocab;
      const out = new Float32Array(ids.length * V);
      for (let i = 0; i < ids.length; i++) {
        const lg = this.step(ids[i]);
        out.set(lg, i * V);
      }
      return out;
    }

    /* Greedy domain-masked decode (KV-cached). */
    generate(ids, maxNew) {
      this.reset();
      const V = this.m.vocab;
      if (!ids.length) return [];
      let lg = null;
      for (let i = 0; i < ids.length; i++) lg = this.step(ids[i]);
      const out = [];
      while (out.length < maxNew) {
        let best = -1,
          bestV = -Infinity;
        for (let b = 0; b < V; b++) {
          if (!CODE_BYTES[b]) continue;
          const s = lg[b];
          if (s > bestV) {
            bestV = s;
            best = b;
          }
        }
        out.push(best);
        lg = this.step(best);
      }
      return out;
    }
  }

  return { V2Model, gelu, erf };
});
