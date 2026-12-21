/* V2 byte-transformer web engine — runs the plain/conv proposer
 * checkpoints exported by scripts/v2_export_web.py.
 *
 * Plain-arch forward (matches v2_train_proposer.ProposerLM exactly):
 *   x = tok[idx] + pos[0..T)
 *   per block (norm_first):  x = x + MHA(LN1(x)); x = x + FF(LN2(x))
 *   logits = head(LNf(x))
 * Greedy decode with the byte-domain mask.
 *
 * Works in the browser (fetch) and in node (fs) for parity tests.
 */
(function (root, factory) {
  if (typeof module === "object" && module.exports) module.exports = factory();
  else root.V2Engine = factory();
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  // Abramowitz & Stegun 7.1.26 erf approximation (|err| < 1.5e-7)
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
      this.headW = this.w["head.weight"]; // (vocab, d) row-major Linear
      this.lnW = this.w["ln_f.weight"];
      this.lnB = this.w["ln_f.bias"];
      this.scale = 1 / Math.sqrt(d / manifest.heads);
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
      const ab = buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength);
      return new V2Model(mf, new Float32Array(ab));
    }

    ln(x, w, b, out) {
      const n = x.length;
      let mean = 0;
      for (let i = 0; i < n; i++) mean += x[i];
      mean /= n;
      let v = 0;
      for (let i = 0; i < n; i++) {
        const d = x[i] - mean;
        v += d * d;
      }
      v = 1 / Math.sqrt(v / n + 1e-5);
      for (let i = 0; i < n; i++) out[i] = (x[i] - mean) * v * w[i] + b[i];
      return out;
    }

    /* Full forward. idx: Int32Array of byte ids. Returns Float32Array
     * of logits (T * vocab) — last row is the prediction for the next byte. */
    forward(idx) {
      const m = this.m,
        d = m.d,
        T = idx.length,
        V = m.vocab,
        H = m.heads,
        dh = d / H;
      const x = new Float32Array(T * d);
      const tok = this.w["tok.weight"],
        pos = this.w["pos.weight"];
      for (let t = 0; t < T; t++) {
        const o = t * d,
          base = idx[t] * d;
        for (let i = 0; i < d; i++) x[o + i] = tok[base + i] + pos[t * d + i];
      }

      const tmp = new Float32Array(d),
        tmp2 = new Float32Array(d);
      for (let l = 0; l < m.layers; l++) {
        const P = `blocks.${l}.`;
        // qkv for all positions (norm_first: LN before attention)
        const q = new Float32Array(T * d), k = new Float32Array(T * d),
          v = new Float32Array(T * d);
        const Wq = this.w[P + "self_attn.in_proj_weight"], // (3d, d)
          bq = this.w[P + "self_attn.in_proj_bias"];
        const nrm = new Float32Array(T * d);
        for (let t = 0; t < T; t++)
          this.ln(x.subarray(t * d, t * d + d),
            this.w[P + "norm1.weight"], this.w[P + "norm1.bias"],
            nrm.subarray(t * d, t * d + d));
        for (let t = 0; t < T; t++) {
          const row = nrm.subarray(t * d, t * d + d);
          for (let j = 0; j < 3 * d; j++) {
            let s = bq[j];
            const wo = j * d;
            for (let i = 0; i < d; i++) s += Wq[wo + i] * row[i];
            if (j < d) q[t * d + j] = s;
            else if (j < 2 * d) k[t * d + (j - d)] = s;
            else v[t * d + (j - 2 * d)] = s;
          }
        }
        // attention per head, causal
        const attOut = new Float32Array(T * d);
        const scores = new Float32Array(T);
        for (let h = 0; h < H; h++) {
          const qo = h * dh, ko = h * dh, vo = h * dh;
          for (let t = 0; t < T; t++) {
            let mx = -Infinity;
            for (let s = 0; s <= t; s++) {
              let dot = 0;
              const qo2 = t * d + qo, ko2 = s * d + ko;
              for (let i = 0; i < dh; i++)
                dot += q[qo2 + i] * k[ko2 + i];
              dot *= this.scale;
              scores[s] = dot;
              if (dot > mx) mx = dot;
            }
            let sum = 0;
            for (let s = 0; s <= t; s++) {
              scores[s] = Math.exp(scores[s] - mx);
              sum += scores[s];
            }
            const oo = t * d + qo;
            for (let i = 0; i < dh; i++) {
              let acc = 0;
              for (let s = 0; s <= t; s++)
                acc += scores[s] * v[s * d + vo + i];
              attOut[oo + i] = acc / sum;
            }
          }
        }
        // out_proj + residual
        const Wo = this.w[P + "self_attn.out_proj.weight"],
          bo = this.w[P + "self_attn.out_proj.bias"];
        for (let t = 0; t < T; t++) {
          const row = attOut.subarray(t * d, t * d + d);
          for (let j = 0; j < d; j++) {
            let s = bo[j];
            const wo = j * d;
            for (let i = 0; i < d; i++) s += Wo[wo + i] * row[i];
            tmp[j] = s;
          }
          for (let i = 0; i < d; i++) x[t * d + i] += tmp[i];
        }
        // ---- feed forward (norm_first) ----
        const nrm2 = new Float32Array(T * d);
        for (let t = 0; t < T; t++)
          this.ln(x.subarray(t * d, t * d + d),
            this.w[P + "norm2.weight"], this.w[P + "norm2.bias"],
            nrm2.subarray(t * d, t * d + d));
        const W1 = this.w[P + "linear1.weight"], // (ffn, d)
          b1 = this.w[P + "linear1.bias"],
          W2 = this.w[P + "linear2.weight"], // (d, ffn)
          b2 = this.w[P + "linear2.bias"];
        const ffn = new Float32Array(m.ffn);
        for (let t = 0; t < T; t++) {
          const row = nrm2.subarray(t * d, t * d + d);
          for (let j = 0; j < m.ffn; j++) {
            let s = b1[j];
            const wo = j * d;
            for (let i = 0; i < d; i++) s += W1[wo + i] * row[i];
            ffn[j] = gelu(s);
          }
          for (let j = 0; j < d; j++) {
            let s = b2[j];
            const wo = j * m.ffn;
            for (let i = 0; i < m.ffn; i++) s += W2[wo + i] * ffn[i];
            tmp2[j] = s;
          }
          for (let i = 0; i < d; i++) x[t * d + i] += tmp2[i];
        }
      }
      // final LN + head
      const logits = new Float32Array(T * V);
      const h = new Float32Array(d);
      for (let t = 0; t < T; t++) {
        this.ln(x.subarray(t * d, t * d + d), this.lnW, this.lnB, h);
        const o = t * V;
        for (let j = 0; j < V; j++) {
          let s = 0;
          const wo = j * d;
          for (let i = 0; i < d; i++) s += this.headW[wo + i] * h[i];
          logits[o + j] = s;
        }
      }
      return logits;
    }

    /* Greedy decode: ids = context bytes, returns new bytes. */
    generate(ids, maxNew) {
      const ctx = ids.slice();
      const out = [];
      while (out.length < maxNew) {
        const logits = this.forward(Int32Array.from(ctx));
        const V = this.m.vocab;
        const base = (ctx.length - 1) * V;
        let best = -1,
          bestV = -Infinity;
        for (let b = 0; b < V; b++) {
          if (!CODE_BYTES[b]) continue;
          const s = logits[base + b];
          if (s > bestV) {
            bestV = s;
            best = b;
          }
        }
        ctx.push(best);
        out.push(best);
      }
      return out;
    }
  }

  return { V2Model, gelu, erf };
});
