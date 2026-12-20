/**
 * WEFT Layer 2 — The Loom: MDL program induction (EXECUTE).
 *
 * Faithful TypeScript port of weft/loom.py. A transduction is learned as
 * a program over a generic register machine; learning is enumerative MDL
 * search over raw (input, output) demonstrations. The ISA contains only
 * domain-agnostic operations — no task, benchmark, or domain lives here.
 *
 * Porting rules that MUST be preserved (they are behaviour, not style):
 *   - Python dict / list insertion order drives Map iteration and stable
 *     sorts; beam truncation depends on it.
 *   - `max` tie-breaking is first-wins (strict >).
 *   - The beam's best-program test compares `ncost < best.cost` where
 *     best.cost already includes the +1.0 program terminator — an
 *     intentional off-by-one asymmetry from the original.
 *   - Poison (`\x00`) propagates: a failed evaluation never matches.
 *   - String helpers follow Python semantics (code points, isalpha via
 *     Unicode letters, negative indices).
 * Hermes compatibility: no lookbehind regex, no TextDecoder, no BigInt
 * literals (BigInt64 reads happen only in gguf.ts).
 */

// ---------------------------------------------------------------------------
// Working state of the machine
// ---------------------------------------------------------------------------

export interface State {
  s: string; // raw input string
  units: string[]; // sequence register
  n: number; // integer register
  out: string; // output register
  const: string; // library constant register
}

export type Stage = [string, unknown[]];

const POISON = '\x00';

// ---------------------------------------------------------------------------
// Featurisation (domain-agnostic text statistics)
// ---------------------------------------------------------------------------

const QUOTED_RE = /'([^']*)'|"([^"]*)"/g;
const NUM_RE = /\d+/g;
const WORD_RE = /\S+/g;

function wordsOf(s: string): string[] {
  return s.match(WORD_RE) ?? [];
}

function sentencesOf(s: string): string[] {
  // Python: re.split(r'(?<=[.!?])\s+') — implemented without lookbehind
  // for Hermes compatibility.
  const t = s.trim();
  const parts: string[] = [];
  let start = 0;
  for (let i = 0; i < t.length; i++) {
    const c = t[i];
    if (
      (c === '.' || c === '!' || c === '?') &&
      i + 1 < t.length &&
      /\s/.test(t[i + 1])
    ) {
      parts.push(t.slice(start, i + 1));
      i++;
      while (i + 1 < t.length && /\s/.test(t[i + 1])) i++;
      start = i + 1;
    }
  }
  parts.push(t.slice(start));
  return parts.map(p => p.trim()).filter(p => p.length > 0);
}

function numbersOf(s: string): string[] {
  return s.match(NUM_RE) ?? [];
}

function quotedOf(s: string): string[] {
  const out: string[] = [];
  const re = new RegExp(QUOTED_RE.source, 'g');
  let m: RegExpExecArray | null;
  while ((m = re.exec(s)) !== null) {
    out.push(m[1] !== undefined && m[1] !== '' ? m[1] : (m[2] ?? m[1] ?? ''));
    if (m[0].length === 0) re.lastIndex++;
  }
  return out;
}

function intValue(u: string): number {
  const m = /\d+/.exec(u);
  return m ? parseInt(m[0], 10) : 0;
}

// Python str.isalpha (Unicode-aware, non-empty) — used where loom.py
// tests `u.isalpha()` as a whole. The per-char `c.isdigit()` sites are
// ASCII-tested (`/\d/`), equivalent on the ASCII corpus/battery.
function isAlphaPy(u: string): boolean {
  if (u.length === 0) return false;
  return Array.from(u).every(c => /\p{L}/u.test(c));
}

// ---------------------------------------------------------------------------
// Primitive operations (the ISA)
// ---------------------------------------------------------------------------

type Op = (st: State, p: unknown[]) => void;

const OPS: Record<string, Op> = {
  words: st => {
    st.units = wordsOf(st.s);
  },
  chars: st => {
    st.units = Array.from(st.s);
  },
  sentences: st => {
    st.units = sentencesOf(st.s);
  },
  numbers: st => {
    st.units = numbersOf(st.s);
  },
  lines: st => {
    st.units = st.s.split('\n').filter(l => l.trim().length > 0);
  },
  after_token: (st, p) => {
    const toks = wordsOf(st.s);
    const t = p[0] as string;
    for (let i = 0; i < toks.length; i++) {
      if (toks[i].toLowerCase().replace(/^[:,.!?;]+|[:,.!?;]+$/g, '') === t) {
        st.units = toks.slice(i + 1);
        return;
      }
    }
    st.units = toks;
  },
  split_on: (st, p) => {
    const sep = p[0] as string;
    st.units = st.s.split(sep).filter(u => u !== '');
  },
  lower: st => {
    st.units = st.units.map(u => u.toLowerCase());
  },
  upper: st => {
    st.units = st.units.map(u => u.toUpperCase());
  },
  rev: st => {
    st.units = st.units.map(u => Array.from(u).reverse().join(''));
  },
  strip: st => {
    st.units = st.units.map(u => u.trim());
  },
  swapends: st => {
    st.units = st.units.map(u => {
      const cps = Array.from(u);
      return cps.length > 1
        ? cps[cps.length - 1] + cps.slice(1, -1).join('') + cps[0]
        : u;
    });
  },
  sort: (st, p) => {
    const key = p[0] as string;
    if (key === 'lex') st.units = [...st.units].sort();
    else if (key === 'ci')
      st.units = [...st.units].sort((a, b) => {
        const x = a.toLowerCase();
        const y = b.toLowerCase();
        return x < y ? -1 : x > y ? 1 : 0;
      });
    else if (key === 'len')
      st.units = [...st.units].sort((a, b) => a.length - b.length);
    else if (key === 'intv')
      st.units = [...st.units].sort((a, b) => intValue(a) - intValue(b));
  },
  revlist: st => {
    st.units = [...st.units].reverse();
  },
  take: (st, p) => {
    st.units = st.units.slice(0, p[0] as number);
  },
  tail: (st, p) => {
    const k = p[0] as number;
    st.units = k >= 0 ? st.units.slice(k) : st.units.slice(st.units.length + k);
  },
  filter: (st, p) => {
    const [pred, k] = p as [string, string | number];
    const keep = (u: string): boolean => {
      if (pred === 'digit') return Array.from(u).some(c => /\d/.test(c));
      if (pred === 'alpha') return isAlphaPy(u);
      if (pred === 'leneq') return u.length === (k as number);
      if (pred === 'lenge') return u.length >= (k as number);
      if (pred === 'has') return u.toLowerCase().includes(k as string);
      return true;
    };
    st.units = st.units.filter(keep);
  },
  replace: (st, p) => {
    const [a, b] = p as [string, string];
    st.units = st.units.map(u => u.split(a).join(b));
  },
  count_filter: (st, p) => {
    const [pred, k] = p as [string, string | number];
    let n = 0;
    for (const u of st.units) {
      if (pred === 'digit' && Array.from(u).some(c => /\d/.test(c))) n++;
      else if (pred === 'alpha' && isAlphaPy(u)) n++;
      else if (pred === 'has' && u.toLowerCase().includes(k as string)) n++;
      else if (pred === 'leneq' && u.length === (k as number)) n++;
    }
    st.n = n;
  },
  count: st => {
    st.n = st.units.length;
  },
  sum_int: st => {
    st.n = st.units.reduce((a, u) => a + intValue(u), 0);
  },
  sum_len: st => {
    st.n = st.units.reduce((a, u) => a + u.length, 0);
  },
  parse_at: (st, p) => {
    const i = p[0] as number;
    if (-st.units.length <= i && i < st.units.length) {
      const idx = i < 0 ? st.units.length + i : i;
      st.n = intValue(st.units[idx]);
    }
  },
  addmod2: (st, p) => {
    st.n = (st.n + (p[0] as number)) % 2;
  },
  mod2: st => {
    st.n = st.n % 2;
  },
  repjoin: (st, p) => {
    const [start, sep] = p as [number, string];
    const body = st.units.slice(start).join(sep);
    const k = Math.max(0, Math.min(st.n, 32));
    st.out = k > 0 ? Array(k).fill(body).join(sep) : '';
  },
  eval_arith: (st, p) => {
    const hypId = p[0] as number;
    const hyp = hypId < ARITH_HYPS.length ? ARITH_HYPS[hypId] : null;
    const v = hyp ? evalInfix(st.s, hyp) : null;
    if (v === null) {
      st.n = 0;
      st.out = POISON;
    } else {
      st.n = v;
    }
  },
  out_join: (st, p) => {
    st.out = st.units.join(p[0] as string);
  },
  out_int: st => {
    if (st.out === POISON) return;
    st.out = String(st.n);
  },
  out_if: (st, p) => {
    const [pred, k, a, b] = p as [string, number, string, string];
    const ok =
      pred === 'eq'
        ? st.n === k
        : pred === 'odd'
          ? st.n % 2 === 1
          : pred === 'even'
            ? st.n % 2 === 0
            : false;
    st.out = ok ? a : b;
  },
  out_const_if_units: (st, p) => {
    const [k, a, b] = p as [string, string, string];
    const u0 = st.units.length > 0 ? st.units[0].toLowerCase() : '';
    st.out = u0.includes(k) ? a : b;
  },
};

// ---------------------------------------------------------------------------
// Integer ALU extension — infix notation with an *induced* semantic
// convention (iteration I-13). Structure of notation is fixed (like word
// tokenisation); meaning, binding and associativity are enumerated by MDL
// search over the raw demonstrations.
// ---------------------------------------------------------------------------

const ARITH_MEANINGS = ['add', 'sub', 'mul', 'div'] as const;
export type ArithHyp = [
  Record<string, string>, // meanings
  Record<string, number>, // precedence
  string, // assoc 'L' | 'R'
];
const ARITH_HYPS: ArithHyp[] = [];

type LexTok = ['num', number] | ['op', string] | ['neg'] | ['lp'] | ['rp'];

export function lexInfix(s: string): LexTok[] {
  const toks: LexTok[] = [];
  let last: 'val' | 'op' | 'lp' | 'rp' | null = null;
  let i = 0;
  const n = s.length;
  while (i < n) {
    const c = s[i];
    if (/\s/.test(c)) {
      i++;
      continue;
    }
    if (c === '=') break;
    if (c >= '0' && c <= '9') {
      let j = i;
      while (j < n && s[j] >= '0' && s[j] <= '9') j++;
      toks.push(['num', parseInt(s.slice(i, j), 10)]);
      last = 'val';
      i = j;
      continue;
    }
    if (c === '*' || c === '/') {
      toks.push(['op', c]);
      last = 'op';
      i++;
      continue;
    }
    if (c === '+' || c === '-') {
      if (last === null || last === 'op' || last === 'lp') {
        if (c === '+') {
          i++;
          continue;
        }
        if (i + 1 < n && s[i + 1] >= '0' && s[i + 1] <= '9') {
          let j = i + 1;
          while (j < n && s[j] >= '0' && s[j] <= '9') j++;
          toks.push(['num', -parseInt(s.slice(i + 1, j), 10)]);
          last = 'val';
          i = j;
          continue;
        }
        toks.push(['neg']);
        last = 'op';
        i++;
        continue;
      }
      toks.push(['op', c]);
      last = 'op';
      i++;
      continue;
    }
    if (c === '(') {
      toks.push(['lp']);
      last = 'lp';
      i++;
      continue;
    }
    if (c === ')') {
      toks.push(['rp']);
      last = 'rp';
      i++;
      continue;
    }
    i++; // unknown glyph: skip (notation)
  }
  return toks;
}

export function evalInfix(s: string, hyp: ArithHyp): number | null {
  const [meanings, prec, assoc] = hyp;
  const toks = lexInfix(s);
  if (toks.length === 0) return null;
  let pos = 0;

  const primary = (): number => {
    if (pos >= toks.length) throw new Error('eof');
    const t = toks[pos];
    if (t[0] === 'num') {
      pos++;
      return t[1];
    }
    if (t[0] === 'neg') {
      pos++;
      return -primary();
    }
    if (t[0] === 'lp') {
      pos++;
      const v = expr(1);
      if (pos >= toks.length || toks[pos][0] !== 'rp') throw new Error('rp');
      pos++;
      return v;
    }
    throw new Error('primary');
  };

  const expr = (minp: number): number => {
    let left = primary();
    while (pos < toks.length && toks[pos][0] === 'op') {
      const op = (toks[pos] as ['op', string])[1];
      const p = prec[op];
      if (p === undefined || p < minp) break;
      pos++;
      const right = expr(assoc === 'L' ? p + 1 : p);
      const m = meanings[op];
      if (m === 'add') left = left + right;
      else if (m === 'sub') left = left - right;
      else if (m === 'mul') left = left * right;
      else {
        if (right === 0 || left % right !== 0) throw new Error('div');
        left = Math.floor(left / right);
      }
    }
    return left;
  };

  try {
    const v = expr(1);
    return pos === toks.length ? v : null;
  } catch {
    return null;
  }
}

function sortedUniqueOps(demos: Array<[string, string]>): string[] {
  const set = new Set<string>();
  for (const [inp] of demos) {
    for (const t of lexInfix(inp)) {
      if (t[0] === 'op') set.add(t[1]);
    }
  }
  return Array.from(set).sort();
}

function product<T>(arr: T[], repeat: number): T[][] {
  // lexicographic order, like itertools.product
  const out: T[][] = [];
  const idx = new Array<number>(repeat).fill(0);
  if (repeat === 0) return [[]];
  for (;;) {
    const combo: T[] = [];
    for (const i of idx) combo.push(arr[i]);
    out.push(combo);
    let p = repeat - 1;
    while (p >= 0) {
      idx[p]++;
      if (idx[p] < arr.length) break;
      idx[p] = 0;
      p--;
    }
    if (p < 0) break;
  }
  return out;
}

export function registerArithHypotheses(
  demos: Array<[string, string]>,
): number[] {
  const ops = sortedUniqueOps(demos);
  if (ops.length === 0) return [];
  const full: ArithHyp[] = [];
  for (const means of product([...ARITH_MEANINGS], ops.length)) {
    const meanings: Record<string, string> = {};
    ops.forEach((o, i) => (meanings[o] = means[i]));
    for (const precs of product([1, 2, 3], ops.length)) {
      const prec: Record<string, number> = {};
      ops.forEach((o, i) => (prec[o] = precs[i]));
      for (const assoc of ['L', 'R']) {
        const hyp: ArithHyp = [meanings, prec, assoc];
        let ok = true;
        for (const [inp, tgt] of demos) {
          const v = evalInfix(inp, hyp);
          if (v === null || String(v) !== tgt.trim()) {
            ok = false;
            break;
          }
        }
        if (ok) full.push(hyp);
      }
    }
  }
  if (full.length === 0) return [];
  full.sort((a, b) => {
    const nA = new Set(Object.values(a[1])).size;
    const nB = new Set(Object.values(b[1])).size;
    if (nA !== nB) return nA - nB;
    for (const o of ops) {
      const x = a[0][o] ?? '';
      const y = b[0][o] ?? '';
      if (x !== y) return x < y ? -1 : 1;
    }
    for (const o of ops) {
      const x = a[1][o];
      const y = b[1][o];
      if (x !== y) return x - y;
    }
    return a[2] < b[2] ? -1 : a[2] > b[2] ? 1 : 0;
  });
  const ids: number[] = [];
  for (const hyp of full.slice(0, 8)) {
    ids.push(ARITH_HYPS.length);
    ARITH_HYPS.push(hyp);
  }
  return ids;
}

// ---------------------------------------------------------------------------
// MDL code length of programs
// ---------------------------------------------------------------------------

const ENUM_PARAMS = new Set([
  'lex',
  'ci',
  'len',
  'intv',
  'has',
  'digit',
  'alpha',
  'leneq',
  'lenge',
  'eq',
  'odd',
  'even',
]);

export function stageCost(stage: Stage, pool: ConstPool): number {
  const [op, params] = stage;
  let cost = 2.0;
  for (const x of params) {
    if (typeof x === 'string') {
      if (ENUM_PARAMS.has(x)) cost += 1.5;
      else cost += pool.cost(x);
    } else if (typeof x === 'number' && Number.isInteger(x)) {
      cost += 2.5;
    }
  }
  void op;
  return cost;
}

export function progCost(prog: Stage[], pool: ConstPool): number {
  return prog.reduce((a, s) => a + stageCost(s, pool), 1.0);
}

// ---------------------------------------------------------------------------
// Constant library learned from raw demos
// ---------------------------------------------------------------------------

export class ConstPool {
  costFn: ((x: string) => number) | null;
  tokens: string[];
  quoted: string[];
  targetStrs: string[];
  seps: string[] = [' ', '', '\n', ', ', ', ', '-'];
  smallInts: number[] = [0, 1, 2, 3, 4, 5, 6, 7, -1];
  arith: number[] = [];

  constructor(
    demos: Array<[string, string]>,
    costFn: ((x: string) => number) | null = null,
  ) {
    this.costFn = costFn;
    const toks = new Map<string, number>();
    const strs = new Map<string, number>();
    const quoted = new Map<string, number>();
    for (const [inp, tgt] of demos) {
      for (const t of [
        ...wordsOf(inp.toLowerCase()),
        ...wordsOf(tgt.toLowerCase()),
      ]) {
        toks.set(t, (toks.get(t) ?? 0) + 1);
      }
      for (const q of quotedOf(inp)) quoted.set(q, (quoted.get(q) ?? 0) + 1);
      if (tgt.length < 40) strs.set(tgt, (strs.get(tgt) ?? 0) + 1);
    }
    this.tokens = Array.from(toks.entries())
      .sort((a, b) => b[1] - a[1]) // stable: Python sorted by -count
      .map(([t]) => t)
      .filter(t => t.length >= 2)
      .slice(0, 64);
    this.quoted = Array.from(quoted.keys()).slice(0, 32);
    this.targetStrs = Array.from(strs.keys())
      .sort()
      .slice(0, 16)
      .concat(['Yes', 'No']);
  }

  cost(x: string): number {
    const n =
      16 + this.tokens.length + this.quoted.length + this.targetStrs.length + 8;
    const base = Math.log2(Math.max(n, 2));
    if (this.costFn !== null) {
      return Math.min(Math.max(base, this.costFn(x)), 32.0);
    }
    return base;
  }
}

// ---------------------------------------------------------------------------
// Program execution
// ---------------------------------------------------------------------------

export function runProgram(inp: string, prog: Stage[], constant = ''): string {
  const st: State = {s: inp, units: [], n: 0, out: '', const: constant};
  let lastOut = '';
  for (const [op, params] of prog) {
    OPS[op](st, params);
    if (st.out === POISON) return POISON;
    if (st.out) lastOut = st.out;
  }
  return lastOut
    ? lastOut
    : st.units.length > 0
      ? st.units.join(' ')
      : String(st.n);
}

export function signature(
  prog: Stage[],
  demos: Array<[string, string]>,
): string[] {
  return demos.map(([i]) => runProgram(i, prog));
}

// ---------------------------------------------------------------------------
// Candidate generation (generic, data-driven parameter pools)
// ---------------------------------------------------------------------------

export function candidates(pool: ConstPool): Stage[] {
  const c: Stage[] = [];
  c.push(
    ['words', []],
    ['chars', []],
    ['sentences', []],
    ['numbers', []],
    ['lines', []],
  );
  for (const t of pool.tokens.slice(0, 24)) c.push(['after_token', [t]]);
  for (const q of pool.quoted.slice(0, 12)) {
    if (q) c.push(['split_on', [q[0]]]);
  }
  c.push(
    ['lower', []],
    ['rev', []],
    ['strip', []],
    ['swapends', []],
    ['sort', ['lex']],
    ['sort', ['ci']],
    ['sort', ['len']],
    ['sort', ['intv']],
    ['revlist', []],
  );
  for (let k = 1; k <= 5; k++) {
    c.push(['take', [k]], ['tail', [k]]);
  }
  for (const t of pool.tokens.slice(0, 16)) {
    c.push(['filter', ['has', t]], ['count_filter', ['has', t]]);
  }
  c.push(
    ['filter', ['digit', 0]],
    ['filter', ['alpha', 0]],
    ['count_filter', ['digit', 0]],
    ['count', []],
    ['sum_int', []],
    ['sum_len', []],
  );
  for (const i of [0, 1, 2, -1, -2]) c.push(['parse_at', [i]]);
  for (const i of [1, 2, 3]) {
    for (const sep of [' ', '']) c.push(['repjoin', [i, sep]]);
  }
  c.push(['mod2', []], ['addmod2', [1]]);
  for (const q of pool.quoted.slice(0, 10)) {
    for (const r of [...pool.quoted.slice(0, 4), '']) {
      if (q && q !== r) c.push(['replace', [q, r]]);
    }
  }
  for (const sep of [' ', '']) c.push(['out_join', [sep]]);
  c.push(['out_int', []]);
  for (const a of pool.targetStrs.slice(0, 8)) {
    for (const b of pool.targetStrs.slice(0, 8)) {
      if (a !== b) {
        c.push(['out_if', ['odd', 1, a, b]]);
        c.push(['out_if', ['eq', 1, a, b]]);
        c.push(['out_if', ['eq', 0, a, b]]);
        c.push(['out_if', ['even', 1, a, b]]);
      }
    }
  }
  for (const t of pool.tokens.slice(0, 10)) {
    for (const a of pool.targetStrs.slice(0, 4)) {
      for (const b of pool.targetStrs.slice(0, 4)) {
        if (a !== b) c.push(['out_const_if_units', [t, a, b]]);
      }
    }
  }
  for (const hid of pool.arith) c.push(['eval_arith', [hid]]);
  return c;
}

// ---------------------------------------------------------------------------
// Solution
// ---------------------------------------------------------------------------

export interface Solution {
  prog: Stage[];
  coverage: number;
  cost: number;
  isDecisionList: boolean;
  predicate: string | null;
  branch: Solution | null;
  default: Solution | null;
}

function sol(
  prog: Stage[],
  coverage: number,
  cost: number,
  extra: Partial<Solution> = {},
): Solution {
  return {
    prog,
    coverage,
    cost,
    isDecisionList: false,
    predicate: null,
    branch: null,
    default: null,
    ...extra,
  };
}

// ---------------------------------------------------------------------------
// Search: beam over exact-match coverage with MDL tie-break
// ---------------------------------------------------------------------------

function beamSearch(
  demos: Array<[string, string]>,
  pool: ConstPool,
  depth = 6,
  _beam = 128,
  maxCands = 4000,
): Solution | null {
  let best: Solution | null = null;
  const cands = candidates(pool).slice(0, maxCands);

  // sig key -> (cost, prog, hits); Maps keep insertion order (Python dict)
  let frontier: Array<{cost: number; prog: Stage[]}> = [{cost: 0.0, prog: []}];

  for (let d = 0; d < depth; d++) {
    const nxt = new Map<string, {cost: number; prog: Stage[]; hits: number}>();
    for (const {cost, prog} of frontier) {
      for (const cand of cands) {
        const nprog = [...prog, cand];
        const sig = signature(nprog, demos);
        let hits = 0;
        for (let k = 0; k < demos.length; k++) {
          if (sig[k] === demos[k][1]) hits++;
        }
        const ncost = cost + stageCost(cand, pool);
        const key = JSON.stringify([sig, hits]);
        const prev = nxt.get(key);
        if (prev === undefined || ncost < prev.cost) {
          nxt.set(key, {cost: ncost, prog: nprog, hits});
        }
        if (
          best === null ||
          hits > best.coverage ||
          (hits === best.coverage && ncost < best.cost)
        ) {
          best = sol(nprog, hits, ncost + 1.0);
        }
      }
    }
    // dual-quota beam: half by (coverage, cost), half by cost alone
    const values = Array.from(nxt.values());
    const ranked = [...values].sort((a, b) =>
      b.hits !== a.hits ? b.hits - a.hits : a.cost - b.cost,
    );
    const rankedCost = [...values].sort((a, b) => a.cost - b.cost);
    const quota = [800, 600, 400, 200, 100, 64][Math.min(d, 5)];
    const half = Math.max(Math.floor(quota / 2), 8);
    const keep = [...ranked.slice(0, half), ...rankedCost.slice(0, half)];
    const seenKeep = new Set<Stage[]>();
    const nextFrontier: Array<{cost: number; prog: Stage[]}> = [];
    for (const item of keep) {
      if (!seenKeep.has(item.prog)) {
        seenKeep.add(item.prog);
        nextFrontier.push({cost: item.cost, prog: item.prog});
      }
    }
    frontier = nextFrontier.slice(0, quota);
  }
  return best;
}

function refine(
  demos: Array<[string, string]>,
  pool: ConstPool,
  inSol: Solution | null,
  rounds = 4,
): Solution | null {
  if (inSol === null) return null;
  let best = inSol;
  const cands = candidates(pool);
  for (let r = 0; r < rounds; r++) {
    let improved = false;
    let prog = best.prog;
    for (let i = 0; i < prog.length; i++) {
      const p2 = [...prog.slice(0, i), ...prog.slice(i + 1)];
      let hits = 0;
      for (const [inp, tgt] of demos) {
        if (runProgram(inp, p2) === tgt) hits++;
      }
      const cost = progCost(p2, pool);
      if (
        hits > best.coverage ||
        (hits === best.coverage && cost < best.cost)
      ) {
        best = sol(p2, hits, cost);
        improved = true;
      }
    }
    // Python: `for pos in range(len(best.prog) + 1)` — the bound is
    // evaluated once, even if an improvement grows the program mid-loop.
    const nPos = best.prog.length + 1;
    for (let pos = 0; pos < nPos; pos++) {
      for (const cand of cands) {
        const p2 = [...best.prog.slice(0, pos), cand, ...best.prog.slice(pos)];
        let hits = 0;
        for (const [inp, tgt] of demos) {
          if (runProgram(inp, p2) === tgt) hits++;
        }
        const cost = progCost(p2, pool);
        if (
          hits > best.coverage ||
          (hits === best.coverage && cost < best.cost)
        ) {
          best = sol(p2, hits, cost);
          improved = true;
        }
      }
    }
    if (!improved) break;
    prog = best.prog;
  }
  return best;
}

function enumPhased(
  demos: Array<[string, string]>,
  pool: ConstPool,
): Solution | null {
  let best: Solution | null = null;
  const cands = candidates(pool);
  const segNames = new Set([
    'words',
    'chars',
    'sentences',
    'numbers',
    'lines',
    'after_token',
    'split_on',
  ]);
  const procNames = new Set([
    'lower',
    'upper',
    'rev',
    'strip',
    'swapends',
    'sort',
    'revlist',
    'take',
    'tail',
    'filter',
    'replace',
  ]);
  const accNames = new Set([
    'count',
    'count_filter',
    'sum_int',
    'sum_len',
    'parse_at',
    'eval_arith',
  ]);
  const outNames = new Set([
    'out_if',
    'out_const_if_units',
    'out_join',
    'out_int',
    'repjoin',
  ]);
  const segs = cands.filter(c => segNames.has(c[0]));
  const procs = cands.filter(c => procNames.has(c[0]));
  const accs = cands.filter(c => accNames.has(c[0]));
  const intmods: Stage[] = [
    ['mod2', []],
    ['addmod2', [1]],
  ];
  const outs = cands.filter(c => outNames.has(c[0]));

  const evaluate = (prog: Stage[]): number => {
    const sig = signature(prog, demos);
    let hits = 0;
    for (let k = 0; k < demos.length; k++) {
      if (sig[k] === demos[k][1]) hits++;
    }
    const cost = progCost(prog, pool);
    if (
      best === null ||
      hits > best.coverage ||
      (hits === best.coverage && cost < best.cost)
    ) {
      best = sol([...prog], hits, cost);
    }
    return hits;
  };

  // unit-register signatures after seg -> proc
  const unitStates = new Map<string, Stage[]>();
  for (const s of segs) {
    unitStates.set(JSON.stringify(signature([s], demos)), [s]);
    for (const p of procs) {
      const prog = [s, p];
      const sigKey = JSON.stringify(signature(prog, demos));
      const cur = unitStates.get(sigKey);
      const cost = progCost(prog, pool);
      if (cur === undefined || cost < progCost(cur, pool)) {
        unitStates.set(sigKey, prog);
      }
    }
  }
  // constant-output route
  for (const prog of unitStates.values()) {
    for (const o of outs) {
      if (o[0] === 'out_if' || o[0] === 'out_int' || o[0] === 'repjoin')
        continue;
      evaluate([...prog, o]);
    }
  }
  // int-output route
  const intStates = new Map<string, Stage[]>();
  for (const prog of unitStates.values()) {
    for (const a of accs) {
      const p2 = [...prog, a];
      const sigKey = JSON.stringify(signature(p2, demos));
      const cur = intStates.get(sigKey);
      const cost = progCost(p2, pool);
      if (cur === undefined || cost < progCost(cur, pool)) {
        intStates.set(sigKey, p2);
      }
    }
  }
  for (const prog of intStates.values()) {
    // Python: `for m in [()] + intmods: p2 = prog + [m] if m else prog`
    for (const m of [null, ...intmods] as (Stage | null)[]) {
      const p2 = m !== null ? [...prog, m] : prog;
      for (const o of outs) {
        if (o[0] === 'out_if' || o[0] === 'out_int' || o[0] === 'repjoin') {
          evaluate([...p2, o]);
        }
      }
    }
  }
  return best;
}

export function induce(
  demos: Array<[string, string]>,
  depth = 6,
  beam = 128,
  costFn: ((x: string) => number) | null = null,
): Solution | null {
  const pool = new ConstPool(demos, costFn);
  pool.arith = registerArithHypotheses(demos);
  let solB = beamSearch(demos, pool, depth, beam);
  const solP = enumPhased(demos, pool);
  // Python: if sol2 is not None and (sol is None or
  //         (sol2.coverage, -sol2.cost) > (sol.coverage, -sol.cost))
  if (
    solP !== null &&
    (solB === null ||
      solP.coverage > solB.coverage ||
      (solP.coverage === solB.coverage && solP.cost < solB.cost))
  ) {
    solB = solP;
  }
  solB = refine(demos, pool, solB);
  if (solB !== null && solB.coverage === demos.length) return solB;

  // depth-1 decision list over generic contains-token predicates
  let bestDl = solB;
  for (const w of pool.tokens.slice(0, 12)) {
    const left: Array<[string, string]> = [];
    const right: Array<[string, string]> = [];
    for (const d of demos) {
      if (d[0].toLowerCase().includes(w)) left.push(d);
      else right.push(d);
    }
    if (left.length === 0 || right.length === 0) continue;
    const sL = beamSearch(left, pool, depth, beam);
    const sR = beamSearch(right, pool, depth, beam);
    if (sL === null || sR === null) continue;
    const cov = sL.coverage + sR.coverage;
    const cost = sL.cost + sR.cost + 8.0;
    const dl = sol([], cov, cost, {
      isDecisionList: true,
      predicate: w,
      branch: sL,
      default: sR,
    });
    if (
      bestDl === null ||
      cov > bestDl.coverage ||
      (cov === bestDl.coverage && cost < bestDl.cost)
    ) {
      bestDl = dl;
    }
  }
  return bestDl;
}

export function runSolution(s: Solution, inp: string): string {
  if (s.isDecisionList) {
    const which =
      s.predicate !== null && inp.toLowerCase().includes(s.predicate)
        ? s.branch!
        : s.default!;
    return runProgram(inp, which.prog);
  }
  return runProgram(inp, s.prog);
}

export function describe(s: Solution | null): string {
  if (s === null) return '<no program found>';
  if (s.isDecisionList) {
    return (
      `IF contains('${s.predicate}') THEN [${describe(s.branch)}] ` +
      `ELSE [${describe(s.default)}]`
    );
  }
  return s.prog.map(([op, p]) => `${op}${fmtParams(p)}`).join(' ; ');
}

function fmtParams(p: unknown[]): string {
  // Python tuple repr with single quotes: ('lex',) / ('has', 'the').
  const one = (x: unknown): string =>
    typeof x === 'string' ? `'${x}'` : String(x);
  if (p.length === 1) return `(${one(p[0])},)`;
  return `(${p.map(one).join(', ')})`;
}
