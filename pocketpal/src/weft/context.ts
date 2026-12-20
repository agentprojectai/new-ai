/**
 * WeftContext — the PocketPal-facing completion context for WEFT.
 *
 * Implements the slice of the `LlamaContext` surface that
 * LocalCompletionEngine and the chat pipeline actually touch
 * (`completion`, `stopCompletion`, `release`, `id`, `getFormattedChat`),
 * so a WEFT model can be dropped into the existing engine wiring
 * without llama.cpp ever seeing the file.
 *
 * Chat → WEFT mapping (mirrors the battery protocol, eval/run_battery.py):
 *  - the last user message is the query;
 *  - earlier user/assistant pairs are the few-shot demonstrations,
 *    selected with the same diverse-demo rule (first 12, k = 5);
 *  - a query carrying lettered options (inline "(A) …" groups or
 *    "A. …" lines) goes to `answerMc` (PMI choice); anything else goes
 *    to `answerGen` (induce a program from the demos and run it).
 *
 * System/persona messages are not consumed — WEFT is a pure
 * input→answer mapper; personas cannot steer it (documented).
 */

import type {JinjaFormattedChatResult} from 'llama.rn';
import type {CompletionResult} from '../utils/completionTypes';
import type {InterpolatedNGram} from './ppm';
import {WeftSystem, selectDiverseDemos} from './system';
import type {WeftGgufMeta} from './gguf';

export interface WeftChatMessage {
  role: string;
  content: string;
}

interface ParsedQuery {
  question: string;
  options: string[] | null;
}

/**
 * Parse lettered options out of a raw user query.
 *  - Inline form (battery style): "…Options: (A) x (B) y (C) z"
 *  - Block form: "A. x" / "B. y" on their own lines (≥ 2 letters).
 * For the inline form the QUESTION KEEPS THE FULL TEXT (the battery
 * passes the whole item input to pmi_choice); for the block form the
 * lettered block is stripped since it is prompt scaffolding.
 */
export function parseOptions(raw: string): ParsedQuery {
  const inline = Array.from(
    raw.matchAll(/\(([A-F])\)\s*([^]*?)(?=\s*\([A-F]\)|$)/g),
  );
  if (inline.length >= 2) {
    return {question: raw, options: inline.map(m => m[2].trim())};
  }
  const lines = raw.split('\n');
  const opts: string[] = [];
  const optIdx: number[] = [];
  lines.forEach((ln, i) => {
    const m = /^([A-F])\.\s+(.+)$/.exec(ln.trim());
    if (m) {
      opts.push(m[2]);
      optIdx.push(i);
    }
  });
  if (opts.length >= 2 && optIdx[0] <= lines.length - opts.length + 1) {
    const qLines = lines
      .slice(0, optIdx[0])
      .concat(lines.slice(optIdx[0] + opts.length));
    return {question: qLines.join('\n').trim(), options: opts};
  }
  return {question: raw, options: null};
}

/** Extract query, prior demo pairs, and options from chat messages. */
export function extractFromMessages(messages: WeftChatMessage[]): {
  query: string;
  demos: [string, string][];
  parsed: ParsedQuery;
} {
  let lastUser = -1;
  for (let i = messages.length - 1; i >= 0; i--) {
    if (messages[i].role === 'user') {
      lastUser = i;
      break;
    }
  }
  const query = lastUser >= 0 ? messages[lastUser].content : '';
  const demos: [string, string][] = [];
  for (let i = 0; i + 1 < messages.length; i++) {
    if (
      messages[i].role === 'user' &&
      messages[i + 1].role === 'assistant' &&
      i !== lastUser
    ) {
      demos.push([messages[i].content, messages[i + 1].content]);
    }
  }
  return {query, demos, parsed: parseOptions(query)};
}

const EMPTY_ANSWER_HINT =
  '(WEFT found no answer — add a few example input/output pairs to the chat, ' +
  'or ask a question with lettered options like "(A) … (B) …".)';

let nextWeftContextId = 1;

export class WeftContext {
  readonly id = nextWeftContextId++;
  readonly n_ctx = 4096; // reported for UI meters; WEFT has no window
  readonly modelPath: string;
  readonly isWeft = true;
  readonly meta: WeftGgufMeta;

  private lm: InterpolatedNGram;
  private system: WeftSystem;
  private stopRequested = false;
  private released = false;

  constructor(modelPath: string, lm: InterpolatedNGram, meta: WeftGgufMeta) {
    this.modelPath = modelPath;
    this.lm = lm;
    this.meta = meta;
    this.system = new WeftSystem(lm);
  }

  /**
   * LocalCompletionEngine-compatible completion. Produces the answer in
   * one chunk (WEFT does not stream) and returns a llama.rn-shaped
   * result so every downstream field access stays defined.
   */
  async completion(
    params: {
      messages?: WeftChatMessage[];
      prompt?: string;
      [k: string]: unknown;
    },
    onChunk?: (result: Partial<CompletionResult>) => void,
  ): Promise<CompletionResult> {
    this.stopRequested = false;
    let answer: string;

    const messages = params.messages;
    if (messages && messages.length > 0) {
      const {query, demos, parsed} = extractFromMessages(messages);
      answer = this.answer(query, demos, parsed);
    } else {
      const prompt = typeof params.prompt === 'string' ? params.prompt : '';
      const parsed = parseOptions(prompt);
      answer = this.answer(prompt, [], parsed);
    }

    if (this.stopRequested) {
      answer = answer.slice(0, Math.max(0, answer.length)); // kept simple: full text
    }

    const result: CompletionResult = {
      text: answer,
      content: answer,
      tokens_predicted: 0,
      tokens_evaluated: 0,
      stopped_eos: true,
      stopped_limit: 0,
      interrupted: false,
      context_full: false,
      draft_tokens: 0,
    };

    if (!this.stopRequested && answer.length > 0) {
      onChunk?.({
        token: answer,
        content: answer,
        accumulated_text: answer,
      } as Partial<CompletionResult>);
    }
    return result;
  }

  /** The actual WEFT decision for one query. */
  private answer(
    query: string,
    demos: [string, string][],
    parsed: ParsedQuery,
  ): string {
    if (this.released || !this.system) {
      return '(WEFT context was released)';
    }
    try {
      if (parsed.options && parsed.options.length >= 2) {
        // MC: same rule as the battery — PMI choice over the options.
        // pmi_choice returns the option index; the chat reply is the
        // letter, matching format_mc_prompt's "Reply with only the letter".
        const idx = this.system.answerMc(parsed.question, parsed.options);
        return String.fromCharCode(65 + idx);
      }
      // Generation: same rule as the battery — diverse demos → induce → run.
      const demoObjs = demos.map(([input, target]) => ({input, target}));
      if (demoObjs.length === 0) {
        // induce([]) would emit a constant (usually "0") — tell the user
        // what WEFT needs instead of a junk token. The battery always
        // reaches answerGen with its own demo protocol; this branch is
        // chat-only.
        return EMPTY_ANSWER_HINT;
      }
      const selected = selectDiverseDemos(demoObjs, 5, 12);
      const out = this.system.answerGen('chat', selected, query);
      return out.trim().length > 0 ? out : EMPTY_ANSWER_HINT;
    } catch (e) {
      console.warn('[WeftContext] answer failed:', e);
      return '(WEFT failed to answer — see logs)';
    }
  }

  stopCompletion(): void {
    this.stopRequested = true;
  }

  /** No Jinja grammar for WEFT — returns empty triggers. */
  async getFormattedChat(): Promise<JinjaFormattedChatResult> {
    return {grammar_triggers: []} as unknown as JinjaFormattedChatResult;
  }

  async release(): Promise<void> {
    // The PPM state is dropped when this context is garbage collected;
    // the released flag blocks any in-flight completions.
    this.released = true;
    this.system = undefined as never;
    this.lm = undefined as never;
  }
}
