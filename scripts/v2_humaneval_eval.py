"""V2-E6: coding benchmark — official HumanEval (openai/human-eval),
executed with the official test harness. Genuine external dataset; no
benchmark text is ever used for training (corpus is cpython/django/etc).

Backends:
  --backend minicpm   MiniCPM5-2B Q4 via llama-server chat (baseline)
  --backend proposer  the V2 proposer checkpoint (raw byte continuation)

Protocol (identical information for both):
  * input  = the official HumanEval prompt (signature + docstring);
  * MiniCPM receives it as chat user content (its natural interface,
    same wrapper as the battery's LlamaBackend), temperature 0.0;
  * the proposer continues the bytes greedily;
  * official check_correctness executes each completion (3 s timeout).

Usage:
  python3 scripts/v2_humaneval_eval.py --backend minicpm --out work/e6_minicpm.jsonl
  python3 scripts/v2_humaneval_eval.py --backend proposer \
      --checkpoint work/v2_proposer.pt --out work/e6_proposer.jsonl
"""
import argparse
import json
import os
import re
import sys
import time
import urllib.request

# pin threads BEFORE any torch import (proposer backend): evals often run
# parallel to trainings; unbounded threads thrash (5x slowdown observed)
os.environ.setdefault("OMP_NUM_THREADS", "2")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from human_eval.data import read_problems  # noqa: E402
from human_eval.execution import check_correctness  # noqa: E402


def chat_completion(host, prompt, max_tokens=512):
    body = {
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "top_p": 1.0,
        "max_tokens": max_tokens,
        # MiniCPM5's template preserves reasoning by default — thinking eats
        # the whole budget and leaves `content` empty. Force it off.
        "chat_template_kwargs": {"enable_thinking": False},
    }
    last = None
    for attempt in range(5):
        try:
            req = urllib.request.Request(
                host + "/v1/chat/completions",
                data=json.dumps(body).encode(),
                headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=600) as r:
                resp = json.load(r)
            return resp["choices"][0]["message"].get("content") or ""
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(3 + 4 * attempt)
    raise RuntimeError(f"chat failed: {last}")


def extract_code(text: str) -> str:
    """Pull the implementation out of a chat response: prefer a fenced
    block, else drop any prose preamble before the first code line."""
    m = re.search(r"```(?:python)?[ \t]*\n(.*?)```", text, re.S)
    if m:
        return m.group(1)
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if re.match(r"\s*(def |class |import |from |@)", line):
            return "\n".join(lines[i:])
    return text


def check(task_id, problem, completion, timeout=3.0):
    """Official harness — signature differs across human-eval versions:
    modern takes the problem dict, older takes the task-id string."""
    try:
        res = check_correctness(problem, completion, timeout=timeout)
    except TypeError:
        res = check_correctness(task_id, completion, timeout=timeout)
    return res.get("passed", res.get("result") == "passed"), res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["minicpm", "proposer"], required=True)
    ap.add_argument("--host", default="http://127.0.0.1:8090")
    ap.add_argument("--checkpoint", default=os.path.join(ROOT, "work", "v2_proposer.pt"))
    ap.add_argument("--arch", choices=["plain", "conv", "convar"],
                    default="plain",
                    help="must match the checkpoint's training arch")
    ap.add_argument("--ctx", type=int, default=256,
                    help="must match the checkpoint's training ctx")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0, help="0 = all 164")
    ap.add_argument("--offset", type=int, default=0,
                    help="start index into the sorted task list — "
                         "eval sharding across VMs (164/20 = ~8 tasks each)")
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--marker", action="store_true",
                    help="end the prompt with a `# solution:` comment "
                         "(byte-format-style boundary marker)")
    ap.add_argument("--line-head", action="store_true",
                    help="truncate the head-kept prompt at the last "
                         "newline (never end context mid-line)")
    ap.add_argument("--doc-close", action="store_true",
                    help="if the kept context ends inside a docstring, "
                         "append the closing quotes + indent (AN17)")
    ap.add_argument("--k", type=int, default=1,
                    help="proposer: samples per task; k>1 reports "
                         "pass@k (any of k passes the official tests) — "
                         "AN14: greedy is arithmetically hopeless at "
                         "75%% top-1 byte accuracy, so pass@k is the "
                         "yardstick sampling arms must be judged on")
    ap.add_argument("--temperature", type=float, default=0.8,
                    help="proposer sampling temperature when --k > 1")
    args = ap.parse_args()

    problems = read_problems()
    task_ids = sorted(problems)
    if args.limit:
        task_ids = task_ids[args.offset:args.offset + args.limit]
    else:
        task_ids = task_ids[args.offset:]
    if not task_ids:
        # empty shard (offset past the end — e.g. shard 19 of 164 tasks)
        print(f"no tasks at offset {args.offset} — writing empty result",
              flush=True)
        open(args.out, "w").close()
        return

    # resume: keep completed results if the out file exists (server
    # restarts / OOM must not cost hours of finished evaluations)
    done = {}
    if os.path.exists(args.out):
        with open(args.out) as f:
            for line in f:
                try:
                    r = json.loads(line)
                    done[r["task_id"]] = r
                except (ValueError, KeyError):
                    continue
    if done:
        print(f"resume: {len(done)} results already in {args.out}",
              flush=True)
        task_ids = [t for t in task_ids if t not in done]
        n_pass = sum(1 for r in done.values() if r.get("passed"))
    else:
        n_pass = 0

    model = None
    if args.backend == "proposer":
        import torch
        from v2_train_proposer import (ProposerLM, ConvProposer,
                                       ConvARProposer, encode)
        model = {"plain": ProposerLM, "conv": ConvProposer,
                 "convar": ConvARProposer}[args.arch](
            ctx=args.ctx)
        model.load_state_dict(torch.load(args.checkpoint, map_location="cpu"))
        model.eval()
        print(f"loaded proposer ({os.path.basename(args.checkpoint)})")

    total = len(done) + len(task_ids)
    t0 = time.time()
    with open(args.out, "a") as f:
        for i, tid in enumerate(task_ids, 1):
            raw_prompt = problems[tid]["prompt"]
            if args.backend == "minicpm":
                # Chat model: a code-only instruction it obeys.
                prompt = (raw_prompt +
                          "\n# Output only the completed function code.\n")
                completion_text = extract_code(chat_completion(
                    args.host, prompt, args.max_tokens))
                code = raw_prompt + completion_text
            else:
                # Raw byte LM: it was trained to CONTINUE code, not to
                # follow instructions (no instruction data in corpus).
                # Protocol = original HumanEval completion: continue the
                # prompt itself (docstring end -> function body). Keep the
                # prompt HEAD so the signature stays visible (the old
                # tail-keep hid it in 133/164 tasks).
                # --marker: append a `# solution:` comment so the context
                # ENDS on a code-comment boundary instead of mid-docstring
                # (the observed failure loop). A comment between the
                # docstring and the body is a no-op for Python's parser,
                # so extraction/tests are unchanged; this is prompt
                # formatting, not a solver.
                with torch.no_grad():
                    if args.marker:
                        mb = encode("\n# solution:\n")
                        base = encode(raw_prompt).tolist()
                        ids = base[:max(0, model.ctx - len(mb))] + mb.tolist()
                    else:
                        ids = encode(raw_prompt).tolist()[:model.ctx]
                        if args.line_head:
                            # cut the head at the last newline so the
                            # context never ends on a partial line (the
                            # docstring-fragment tail is what the model
                            # currently keeps looping on)
                            nl = ids[:model.ctx]
                            if 10 in nl[:len(nl) - 1]:
                                cut = len(nl) - 1 - nl[::-1].index(10)
                                ids = nl[:cut + 1]
                        if args.doc_close:
                            # AN17: the ctx cut usually lands mid-docstring
                            # (median prompt 396 B > 256). Complete the
                            # structure — close the quotes and indent — so
                            # the model starts AT the body instead of
                            # finishing prose first.
                            blob = bytes(ids)
                            opens = (blob.count(b'"""') + blob.count(b"'''"))
                            if opens % 2 == 1:
                                add = encode('"""\n    ').tolist()
                                ids = ids[:max(0, model.ctx - len(add))] + add
                    # pass@k (L2): sample k completions, official tests
                    # decide; first passing completion is kept. k=1 keeps
                    # the historical greedy protocol exactly.
                    passed = False
                    raw = {}
                    completion_text = ""
                    for _attempt in range(max(1, args.k)):
                        new_ids = model.generate(
                            ids, max_new=args.max_tokens,
                            temperature=0.0 if args.k == 1
                            else args.temperature)
                        completion_text = "".join(
                            chr(b) for b in new_ids if 9 <= b < 128)
                        code = (raw_prompt
                                + ("\n# solution:\n" if args.marker else "")
                                + completion_text)
                        passed, raw = check(tid, problems[tid], code)
                        if passed:
                            break
            if args.backend == "minicpm":
                passed, raw = check(tid, problems[tid], code)
            n_pass += passed
            f.write(json.dumps({
                "task_id": tid, "passed": passed, "k": args.k,
                "completion": completion_text[:4000],
                "result": raw.get("result"),
            }) + "\n")
            f.flush()
            if i % 10 == 0 or i == len(task_ids):
                seen = len(done) + i
                rate = 100 * n_pass / seen
                print(f"[{seen}/{total}] pass@{args.k} = {n_pass}/{seen} "
                      f"({rate:.1f}%)  elapsed {time.time()-t0:.0f}s",
                      flush=True)
    print(f"\nFINAL {args.backend}: pass@{args.k} = {n_pass}/{total} "
          f"= {100*n_pass/total:.1f}%  "
          f"({time.time()-t0:.0f}s) -> {args.out}")


if __name__ == "__main__":
    main()
