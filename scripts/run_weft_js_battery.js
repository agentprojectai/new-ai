/**
 * Equivalence harness: run the TypeScript WEFT runtime on the exact
 * battery protocol and diff every prediction against the Python ground
 * truth (baselogs/weft.json.items.jsonl — the authoritative run).
 *
 * Build:  npx -y -p typescript tsc pocketpal/src/weft/*.ts \
 *             --outDir work/weft-js --module commonjs --target es2020 \
 *             --esModuleInterop --skipLibCheck
 * Run:    node scripts/run_weft_js_battery.js
 *
 * Exit code 0 = every one of the 1,879 predictions byte-identical to
 * Python; non-zero prints the per-task table and mismatched items.
 */
'use strict';
const fs = require('fs');
const path = require('path');

const ROOT = path.resolve(__dirname, '..');
const {loadWeftGguf} = require(path.join(ROOT, 'work', 'weft-js', 'weft', 'gguf.js'));
const {WeftSystem} = require(path.join(ROOT, 'work', 'weft-js', 'weft', 'system.js'));

function makeReader(filePath) {
  const fd = fs.openSync(filePath, 'r');
  return (offset, length) => {
    const buf = Buffer.alloc(length);
    const read = fs.readSync(fd, buf, 0, length, offset);
    if (read !== length) throw new Error(`short read @${offset}`);
    return new Uint8Array(buf.buffer, buf.byteOffset, read);
  };
}

function norm(s) {
  return String(s).trim().split(/\s+/).join(' ');
}

function scoreGen(task, pred, gold) {
  if (task === 'gsm8k') {
    const nums = String(pred).replace(/,/g, '').match(/-?[\d.]+(?:\.\d+)?/g);
    if (!nums) return false;
    const last = parseFloat(nums[nums.length - 1]);
    if (Number.isNaN(last)) return false;
    return Math.abs(last - parseFloat(gold)) < 1e-6;
  }
  return norm(pred) === norm(gold);
}

async function main() {
  const ggufPath = path.join(ROOT, 'work', 'models', 'weft.gguf');
  const fixture = JSON.parse(
    fs.readFileSync(path.join(ROOT, 'eval', 'fixtures', 'battery_fixture.json'), 'utf8'),
  );
  const goldPath = path.join(ROOT, 'baselogs', 'weft.json.items.jsonl');
  const gold = fs
    .readFileSync(goldPath, 'utf8')
    .split('\n')
    .filter(Boolean)
    .map(l => JSON.parse(l));

  console.log('loading weft.gguf ...');
  const t0 = Date.now();
  const {lm, meta} = await loadWeftGguf(makeReader(ggufPath));
  console.log(
    `loaded in ${Date.now() - t0}ms — order=${meta.order} vocab=${meta.vocabSize} total=${meta.total}`,
  );
  const system = new WeftSystem(lm);

  let goldIdx = 0;
  let agree = 0;
  let total = 0;
  const rows = [];
  for (const task of fixture.tasks) {
    let correct = 0;
    let match = 0;
    const n = task.scored.length;
    const tTask = Date.now();
    for (const it of task.scored) {
      const g = gold[goldIdx++];
      if (!g || g.task !== task.task) {
        throw new Error(`gold order mismatch at item ${goldIdx} (${task.task})`);
      }
      let pred;
      let ok;
      if (task.type === 'mc') {
        const i = system.answerMc(it.input, it.options);
        pred = String(i);
        ok = i === it.answer;
      } else {
        pred = system.answerGen(task.task, task.demos, it.input);
        ok = scoreGen(task.task, pred, it.target);
      }
      if (ok) correct++;
      // Python's items.jsonl stores pred truncated to 500 chars
      // (run_battery.py: `"pred": pred_s[:500]`) — compare like for like.
      if (pred.slice(0, 500) === g.pred) match++;
      total++;
      if (pred.slice(0, 500) !== g.pred) {
        console.log(
          `  MISMATCH ${task.task} #${goldIdx}: js=${JSON.stringify(pred.slice(0, 80))} py=${JSON.stringify(String(g.pred).slice(0, 80))}`,
        );
      }
      if (ok) agree; // (agreement counted via match below)
    }
    const acc = correct / Math.max(n, 1);
    const pct = (100 * acc).toFixed(1);
    const ms = Date.now() - tTask;
    rows.push({task: task.task, n, correct, acc, match, ms});
    console.log(
      `${task.task.padEnd(45)} n=${String(n).padStart(4)} correct=${String(correct).padStart(4)} acc=${pct}% predMatch=${match}/${n} ${ms}ms`,
    );
  }
  const accs = rows.map(r => r.acc);
  const macro = (100 * accs.reduce((a, b) => a + b, 0)) / accs.length;
  const matched = rows.reduce((a, r) => a + r.match, 0);
  console.log(`\n10-task macro: ${macro.toFixed(2)}%`);
  console.log(`per-item prediction agreement with Python: ${matched}/${total}`);
  const failures = total - matched;
  if (failures > 0) {
    console.log(`FAILED: ${failures} mismatched predictions`);
    process.exit(1);
  }
  console.log('PASS — byte-identical predictions to the Python runtime');
}

main().catch(e => {
  console.error(e);
  process.exit(1);
});
