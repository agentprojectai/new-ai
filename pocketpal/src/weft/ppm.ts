/**
 * WEFT Layer 1 — Adaptive Hierarchical Compressor (interpolated PPM).
 *
 * Direct port of weft/compressor.py. Learning happens offline in the
 * GitHub Actions trainer; this runtime only reads the trained counts out
 * of the GGUF (see gguf.ts) and performs inference:
 *
 *   logprob_ids / pmi_scores / pmi_choice / token_bits
 *
 * Every numeric detail mirrors Python: IEEE doubles, first-max tie
 * breaking, dict insertion order, and the deliberate asymmetry where the
 * "alone" term scores the raw option id list (including unknown ids'
 * contexts) while the joint term scores the filtered list. Do not
 * "clean up" these quirks — they are the mechanism that was selected on
 * held-out dev splits (docs/ITERATIONS.md I-14/I-15).
 */

import {tokenize} from './tokenize';

export interface PpmState {
  order: number;
  discount: number;
  /** counts[k] = Map<contextKey, Map<tokenId, count>>; counts[0] empty. */
  counts: Array<Map<string, Map<number, number>>>;
  unigram: Map<number, number>;
  /** vocab[token] = id */
  vocab: Map<string, number>;
  /** ivocab[id] = token */
  ivocab: string[];
  total: number;
}

export class InterpolatedNGram {
  order: number;
  discount: number;
  counts: Array<Map<string, Map<number, number>>>;
  unigram: Map<number, number>;
  vocab: Map<string, number>;
  ivocab: string[];
  total: number;

  constructor(state: PpmState) {
    this.order = state.order;
    this.discount = state.discount;
    this.counts = state.counts;
    this.unigram = state.unigram;
    this.vocab = state.vocab;
    this.ivocab = state.ivocab;
    this.total = state.total;
  }

  private uniProb(tok: number): number {
    const V = Math.max(this.ivocab.length, 1);
    const c = this.unigram.get(tok) ?? 0;
    return (c + 0.5) / (this.total + 0.5 * (V + 1));
  }

  logprobIds(ids: number[], i: number): number {
    const tok = ids[i];
    let p = 0.0;
    let weight = 1.0;
    const maxK = Math.min(this.order, i);
    for (let k = maxK; k >= 0; k--) {
      // ctx = ids[i-k : i]  (Python slice semantics)
      const ctxKey = ctxKeyOf(ids, i - k, i);
      const table = this.counts[k]?.get(ctxKey);
      if (table && table.size > 0) {
        let nCtx = 0;
        for (const c of table.values()) nCtx += c;
        const c = table.get(tok) ?? 0;
        const nTypes = table.size;
        const disc = this.discount;
        const pTok = c > 0 ? Math.max(c - disc, 0.0) / nCtx : 0.0;
        const lam = (disc * nTypes) / nCtx;
        p += weight * pTok;
        weight *= lam;
        if (weight < 1e-9) break;
      }
    }
    p += weight * this.uniProb(tok);
    return Math.log(Math.max(p, 1e-12));
  }

  pmiScores(question: string, options: string[]): number[] {
    const scores: number[] = [];
    const qIds: number[] = [];
    for (const t of tokenize(question)) {
      const id = this.vocab.get(t);
      qIds.push(id === undefined ? -1 : id);
    }
    for (const opt of options) {
      const oToks = tokenize(opt);
      const oIds: number[] = [];
      for (const t of oToks) {
        const id = this.vocab.get(t);
        oIds.push(id === undefined ? -1 : id);
      }
      const joint: number[] = [];
      for (const x of qIds) if (x >= 0) joint.push(x);
      const qn = joint.length;
      for (const x of oIds) if (x >= 0) joint.push(x);
      let sJoint = 0.0;
      for (let j = qn; j < joint.length; j++)
        sJoint += this.logprobIds(joint, j);
      let sAlone = 0.0;
      for (let j = 1; j < oIds.length; j++) {
        if (oIds[j] >= 0) sAlone += this.logprobIds(oIds, j);
      }
      scores.push(sJoint - 0.5 * sAlone);
    }
    return scores;
  }

  pmiChoice(question: string, options: string[]): number {
    const scores = this.pmiScores(question, options);
    let bestI = 0;
    let bestS = -Infinity;
    for (let i = 0; i < scores.length; i++) {
      if (scores[i] > bestS) {
        bestS = scores[i];
        bestI = i;
      }
    }
    return bestI;
  }

  tokenBits(tok: string): number {
    const toks = tokenize(tok);
    if (toks.length === 0) return 2.0;
    let total = 0.0;
    const V = this.ivocab.length;
    for (const t of toks) {
      const tid = this.vocab.get(t);
      if (tid === undefined) {
        const p = 0.5 / (this.total + 0.5 * (V + 1));
        total += -Math.log(Math.max(p, 1e-12)) / Math.LN2;
      } else {
        total += -this.logprobIds([tid], 0) / Math.LN2;
      }
    }
    return total;
  }
}

/** Context key for ids[from:to] — matches Python tuple semantics. */
export function ctxKeyOf(ids: number[], from: number, to: number): string {
  if (from >= to) return '';
  let s = String(ids[from]);
  for (let i = from + 1; i < to; i++) s += ',' + ids[i];
  return s;
}
