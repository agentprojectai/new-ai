/**
 * WEFT tokenizer — a faithful port of weft/compressor.py's `_TOKEN_RE`:
 * `[a-z]+|\d+|[^a-z\s\d]` case-insensitive, lowercased (whitespace is
 * NOT a token). The Python original matches Unicode `\d`/`\s` classes;
 * the JS `\d` is ASCII. The battery and corpus are ASCII, so the two
 * agree on every input that matters (documented in docs/POCKETPAL.md).
 */

const TOKEN_RE = /[a-z]+|\d+|[^a-z\s\d]/gi;

export function tokenize(text: string): string[] {
  const out: string[] = [];
  const re = new RegExp(TOKEN_RE.source, 'gi');
  let m: RegExpExecArray | null;
  while ((m = re.exec(text)) !== null) {
    out.push(m[0].toLowerCase());
    if (m[0].length === 0) re.lastIndex++;
  }
  return out;
}
