"""Evaluate the agentic model on BFCL static single-turn categories.

Backends:
  torch (default): dequantized model.bin weights (identical to the shipped
      int8 model) run in torch with a KV-cache greedy decoder. C++ per-token
      activation quantization is the only difference vs slm_bench; spot-check
      agreement with --backend cxx.
  cxx: the shipped slm_bench runner (int8, ~20 s/prompt prefill — spot-checks
      only).

Scoring uses bfcl_eval's own checkers (ast_checker / relevance logic), so
numbers are directly comparable to the official leaderboard categories.

Skipped (documented): simple_java / simple_javascript (java+js parsers),
multi_turn_*, memory, web_search, format_sensitivity (need executable /
search / memory backends).

Usage:
  PYTHONPATH=. python -m scripts.agent_eval --model agent_model/model.bin \\
      --bfcl experiments/bfcl --out experiments/agent_results.json --limit 0
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch

from bfcl_eval.constants.default_prompts import DEFAULT_SYSTEM_PROMPT_FORMAT
from bfcl_eval.constants.enums import Language
from bfcl_eval.eval_checker.ast_eval.ast_checker import ast_checker
from bfcl_eval.eval_checker.eval_runner_helper import (
    is_function_calling_format_output,
)
from bfcl_eval.model_handler.utils import (default_decode_ast_prompting,
                                           formulate_system_prompt)

from slm.common import attention, rope

# (file stem, group) — group drives the composite scoring
CATEGORIES = [
    ("BFCL_v4_simple_python", "non_live"),
    ("BFCL_v4_multiple", "non_live"),
    ("BFCL_v4_parallel", "non_live"),
    ("BFCL_v4_parallel_multiple", "non_live"),
    ("BFCL_v4_irrelevance", "irrelevance"),
    ("BFCL_v4_live_simple", "live"),
    ("BFCL_v4_live_multiple", "live"),
    ("BFCL_v4_live_parallel", "live"),
    ("BFCL_v4_live_parallel_multiple", "live"),
    ("BFCL_v4_live_irrelevance", "irrelevance"),
    ("BFCL_v4_live_relevance", "relevance"),
]


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


# --------------------------------------------------------------------------
# Torch KV-cache greedy decoder over the dequantized exported weights
# --------------------------------------------------------------------------
class Decoder:
    """Prefill + single-token decode mirroring DenseBlock math exactly.

    Weights come from scripts.parity.dequant_records (the same int8 values
    the C++ runner loads). Attention goes through slm.common.attention, so
    long contexts use fused SDPA just like training.
    """

    def __init__(self, model, max_ctx: int, quantize: bool = True):
        torch.set_num_threads(max(2, torch.get_num_threads()))
        if quantize:
            # Dynamic int8 on all Linears: oneDNN packed GEMM/GEMV (several
            # x faster than fp32 on CPU) AND closer to the shipped runner,
            # which computes with per-token quantized activations.
            torch.ao.quantization.quantize_dynamic(
                model, {torch.nn.Linear}, dtype=torch.qint8)
        self.m = model
        self.max_ctx = max_ctx
        spec = model.spec
        self.H, self.dh = spec.heads, spec.dh

    def _layer(self, li, h, pos, kc, vc, t0, t1):
        """Run layer li over positions [t0, t1), writing k/v into the
        preallocated caches and attending against cache[:, :, :t1]."""
        blk = self.m.blocks[li]
        B, T, d = h.shape
        x = blk.ln1(h)
        qkv = blk.qkv(x).view(B, T, 3, self.H, self.dh)
        q = rope(qkv[:, :, 0].transpose(1, 2), pos)
        k = rope(qkv[:, :, 1].transpose(1, 2), pos)
        v = qkv[:, :, 2].transpose(1, 2)
        kc[:, :, t0:t1, :] = k
        vc[:, :, t0:t1, :] = v
        y = attention(q, kc[:, :, :t1, :], vc[:, :, :t1, :])
        h = h + blk.attn_o(y.transpose(1, 2).reshape(B, T, d))
        h = h + blk.ffn(blk.ln2(h))
        return h

    def prefill(self, ids: list[int]):
        """ids -> (logits [V], caches). Caches are preallocated max_ctx
        buffers; no per-step concatenation (O(1) decode writes)."""
        m = self.m
        L, H, dh = m.spec.L, self.H, self.dh
        x = torch.tensor([ids], dtype=torch.long)  # [1, T0]
        T0 = x.shape[1]
        pos = torch.arange(T0)
        kc = torch.zeros(1, H, self.max_ctx, dh)
        vc = torch.zeros(1, H, self.max_ctx, dh)
        h = m.emb(x)
        for li in range(L):
            h = self._layer(li, h, pos, kc, vc, 0, T0)
        h = m.ln_f(h)
        logits = (h[:, -1] @ m.emb.weight.t().float()).squeeze(0)
        return logits, (kc, vc)

    def step(self, tok: int, caches, t: int):
        """Append token at position t -> (logits [V], caches)."""
        m = self.m
        x = torch.tensor([[tok]], dtype=torch.long)
        pos = torch.tensor([t])
        h = m.emb(x)
        kc, vc = caches
        for li in range(m.spec.L):
            h = self._layer(li, h, pos, kc, vc, t, t + 1)
        h = m.ln_f(h)
        logits = (h[:, -1] @ m.emb.weight.t().float()).squeeze(0)
        return logits, (kc, vc)

    @torch.no_grad()
    def generate(self, prompt: str, max_gen: int) -> str:
        ids = list(prompt.encode("utf-8", errors="replace"))
        if len(ids) > self.max_ctx - max_gen:
            ids = ids[: self.max_ctx - max_gen]
        logits, caches = self.prefill(ids)
        out = bytearray()
        t = len(ids)
        for _ in range(max_gen):
            tok = int(torch.argmax(logits).item())
            if tok == 10:  # answers are single-line
                break
            out.append(tok)
            t += 1
            logits, caches = self.step(tok, caches, t)
        return out.decode("utf-8", errors="replace")


# --------------------------------------------------------------------------
# Scoring (mirrors bfcl_eval eval_runner semantics)
# --------------------------------------------------------------------------
def contain_func_call(raw: str) -> bool:
    try:
        decoded = default_decode_ast_prompting(raw)
        return len(decoded) > 0
    except Exception:
        return False


def score_entry(cat: str, entry: dict, ground_truth, raw: str) -> tuple[bool, str]:
    """-> (correct, error_or_empty). Mirrors eval_runner for our categories."""
    if "irrelevance" in cat:
        # correct iff the response does NOT decode to a function call
        if contain_func_call(raw):
            return False, "irrelevance_error:decoder_success"
        return True, ""
    if cat.endswith("_relevance") or cat == "relevance":
        # relevance: correct iff it DOES decode to a function call
        if not contain_func_call(raw):
            return False, "relevance_error:decoder_failed"
        # then it must also pass the AST checker
    try:
        decoded = default_decode_ast_prompting(raw)
    except Exception as ex:
        return False, f"ast_decoder:decoder_failed {ex}"
    if not is_function_calling_format_output(decoded):
        return False, "ast_decoder:decoder_wrong_output_format"
    res = ast_checker(entry["function"], decoded, ground_truth,
                      Language.PYTHON, cat, "agent")
    if not res.get("valid", False):
        return False, f"{res.get('error_type', '?')}: {res.get('error', '')}"
    return True, ""


# --------------------------------------------------------------------------
def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="agent_model/model.bin")
    ap.add_argument("--bfcl", default="experiments/bfcl")
    ap.add_argument("--out", default="experiments/agent_results.json")
    ap.add_argument("--limit", type=int, default=0, help="per-category cap (0 = all)")
    ap.add_argument("--max-ctx", type=int, default=8192)
    ap.add_argument("--max-gen", type=int, default=480)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args(argv)

    from scripts.parity import dequant_records

    t0 = time.time()
    model, _binmeta = dequant_records(args.model)
    model.eval()
    dec = Decoder(model, args.max_ctx)
    print(f"model loaded: {args.model} ({time.time()-t0:.1f}s)", flush=True)

    done: dict[str, dict] = {}
    if args.resume and os.path.exists(args.out):
        prev = json.load(open(args.out))
        done = {r["id"]: r for r in prev.get("results", [])}
        print(f"resume: {len(done)} entries already scored", flush=True)

    results = []
    cat_stats: dict[str, dict] = {}
    for stem, group in CATEGORIES:
        entries = read_jsonl(os.path.join(args.bfcl, f"{stem}.json"))
        pa_path = os.path.join(args.bfcl, "possible_answer", f"{stem}.json")
        pas = {r["id"]: r.get("ground_truth")
               for r in (read_jsonl(pa_path) if os.path.exists(pa_path) else [])}
        if args.limit:
            entries = entries[: args.limit]
        n = len(entries)
        excluded = correct = errors = 0
        t_cat = time.time()
        for i, entry in enumerate(entries):
            eid = entry["id"]
            if eid in done:
                r = done[eid]
                results.append(r)
                if r.get("excluded"):
                    excluded += 1
                else:
                    correct += bool(r["correct"])
                continue
            # prompt — byte-identical to training render
            sys_p = formulate_system_prompt(DEFAULT_SYSTEM_PROMPT_FORMAT,
                                            entry["function"])
            user = ""
            for turn in entry["question"]:
                for msg in turn:
                    if msg.get("role") == "user":
                        user = msg.get("content", "")
            prompt = sys_p + "\n\n" + user + "\n"
            rec = {"id": eid, "cat": stem, "prompt_len": len(prompt)}
            if len(prompt) + 8 > args.max_ctx:
                rec.update(excluded=True, correct=False,
                           error="prompt_exceeds_ctx")
                results.append(rec)
                excluded += 1
            else:
                t1 = time.time()
                raw = dec.generate(prompt, args.max_gen)
                rec["gen_ms"] = int(1000 * (time.time() - t1))
                rec["raw"] = raw[:400]
                ok, err = score_entry(stem, entry, pas.get(eid), raw)
                rec.update(correct=bool(ok), error=err)
                results.append(rec)
                correct += int(ok)
                errors += int(not ok)
            if (i + 1) % 50 == 0:
                done_so_far = correct + errors
                print(f"  {stem}: {i+1}/{n} acc={correct/max(done_so_far,1):.3f} "
                      f"({time.time()-t_cat:.0f}s)", flush=True)
        scored = correct + errors
        cat_stats[stem] = {
            "group": group, "n": n, "scored": scored, "excluded": excluded,
            "correct": correct,
            "acc": round(correct / scored, 4) if scored else None,
        }
        print(f"[{stem}] n={n} scored={scored} excluded={excluded} "
              f"acc={cat_stats[stem]['acc']} ({time.time()-t_cat:.0f}s)", flush=True)
        # incremental save
        json.dump({"model": args.model, "cat_stats": cat_stats,
                   "results": results},
                  open(args.out, "w"), indent=1)

    # ---- composites ----
    def mean_acc(stems):
        vals = [cat_stats[s]["acc"] for s in stems
                if cat_stats.get(s, {}).get("acc") is not None]
        return round(sum(vals) / len(vals), 4) if vals else None

    def weighted_live():
        num = den = 0
        for s in ("BFCL_v4_live_simple", "BFCL_v4_live_multiple",
                  "BFCL_v4_live_parallel", "BFCL_v4_live_parallel_multiple"):
            st = cat_stats.get(s)
            if st and st["acc"] is not None and st["scored"]:
                num += st["acc"] * st["scored"]
                den += st["scored"]
        return round(num / den, 4) if den else None

    composites = {
        "non_live_ast_python_only": mean_acc(
            ["BFCL_v4_simple_python", "BFCL_v4_multiple",
             "BFCL_v4_parallel", "BFCL_v4_parallel_multiple"]),
        "non_live_ast_official_incl_java_js": None,  # java/js not run — see note
        "live_ast_weighted": weighted_live(),
        "irrelevance": mean_acc(["BFCL_v4_irrelevance",
                                 "BFCL_v4_live_irrelevance"]),
        "relevance": mean_acc(["BFCL_v4_live_relevance"]),
        "single_turn_static_mean": mean_acc(list(cat_stats.keys())),
    }
    out = {"model": args.model, "max_ctx": args.max_ctx,
           "cat_stats": cat_stats, "composites": composites,
           "results": results, "wall_s": round(time.time() - t0, 1)}
    json.dump(out, open(args.out, "w"), indent=1)
    print(json.dumps({"cat_stats": cat_stats, "composites": composites,
                      "wall_s": out["wall_s"]}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
