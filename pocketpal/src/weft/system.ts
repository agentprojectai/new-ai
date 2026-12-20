/**
 * WEFT system — the task interface of the weightless machine.
 *
 * Port of weft/system.py's scoring paths plus the battery protocol's
 * demo selection (eval/run_battery.py `select_diverse_demos`), so the
 * node harness and the app share exactly one implementation.
 *
 *   answerMc(question, options)         — compression-based PMI choice
 *   answerGen(task, demos, input)       — MDL program induction, then run
 *
 * Training happens offline (GitHub Actions, ARM). On-device we only load
 * the trained state from weft.gguf and execute.
 */

import {InterpolatedNGram} from './ppm';
import {induce, runSolution, describe, Solution} from './loom';

export interface Demo {
  input: string;
  target: string;
}

export class WeftSystem {
  lm: InterpolatedNGram;
  private solutions = new Map<string, Solution | null>();
  private programLog: Array<{
    task: string;
    program: string;
    coverage: number | null;
  }> = [];

  constructor(lm: InterpolatedNGram) {
    this.lm = lm;
  }

  /** Compression-based PMI (V1 — the mechanism selected in I-14/I-15). */
  answerMc(question: string, options: string[]): number {
    return this.lm.pmiChoice(question, options);
  }

  answerGen(task: string, demos: Demo[], inp: string): string {
    const pairs: Array<[string, string]> = demos.map(d => [d.input, d.target]);
    const key = JSON.stringify([task, pairs]);
    if (!this.solutions.has(key)) {
      const sol = induce(pairs, 6, 128, (x: string) => this.lm.tokenBits(x));
      this.solutions.set(key, sol);
      this.programLog.push({
        task,
        program: describe(sol),
        coverage: sol === null ? null : sol.coverage,
      });

      console.log(
        `[loom] ${task}: ${describe(sol)} (coverage=${sol === null ? 'null' : sol.coverage})`,
      );
    }
    const sol = this.solutions.get(key);
    if (sol === null || sol === undefined) return '';
    return runSolution(sol, inp);
  }

  getProgramLog() {
    return this.programLog;
  }
}

/**
 * General demo selection (eval/run_battery.py): from the first `window`
 * raw observations pick k with maximally diverse outputs. Domain-
 * agnostic; the same selected demos are shown to every system.
 */
export function selectDiverseDemos<T extends {target: string}>(
  poolItems: T[],
  k = 3,
  window = 12,
): T[] {
  const windowItems = poolItems.slice(0, window);
  if (windowItems.length <= k) return [...windowItems];
  const picked: T[] = [windowItems[0]];
  const seen = new Set([String(windowItems[0].target ?? '')]);
  while (picked.length < k) {
    let best: T | null = null;
    let bestKey: [number, number] | null = null;
    for (const it of windowItems.slice(1)) {
      if (picked.includes(it)) continue;
      const t = String(it.target ?? '');
      // Python: dist = min(len(set(t) ^ set(str(p['target']))))
      let dist = Infinity;
      for (const p of picked) {
        const d = symDiffSize(
          new Set(Array.from(t)),
          new Set(Array.from(String(p.target ?? ''))),
        );
        if (d < dist) dist = d;
      }
      const score: [number, number] = [seen.has(t) ? 0 : 1, dist];
      if (bestKey === null || cmpPair(score, bestKey) > 0) {
        best = it;
        bestKey = score;
      }
    }
    if (best === null) break;
    picked.push(best);
    seen.add(String(best.target ?? ''));
  }
  return picked;
}

function symDiffSize(a: Set<string>, b: Set<string>): number {
  let n = 0;
  for (const x of a) if (!b.has(x)) n++;
  for (const x of b) if (!a.has(x)) n++;
  return n;
}

function cmpPair(a: [number, number], b: [number, number]): number {
  if (a[0] !== b[0]) return a[0] - b[0];
  return a[1] - b[1];
}
