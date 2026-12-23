"""V2-E7: agentic coding head-to-head — "real coding with a normal prompt".

Both backends receive the IDENTICAL normal-language task prompt and must
produce Python that runs in a shared workspace; a programmatic verifier
(scores the OUTPUT artifact, like SWE-bench tests) decides success.
Fixtures are task environments (PDF/CSV/source files) — no task text is
ever used for training.

Tasks:
  pdf       edit a PDF (landscape page 2 + DRAFT watermark) with pypdf/reportlab
  csv       filter/sort/derive a CSV file
  refactor  rename a function across a file, tests must still pass

Loop: model replies (code fence) -> execute (15 s timeout, persistent
workspace) -> on failure feed stderr back, up to --max-turns.

Usage:
  python3 scripts/v2_agentic_eval.py --backend minicpm --out work/e7_minicpm.jsonl
  python3 scripts/v2_agentic_eval.py --backend proposer \
      --checkpoint work/v2_proposer.pt --out work/e7_proposer.jsonl
"""
import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

# pin threads BEFORE any torch import (proposer backend) — evals run
# alongside trainings; unbounded threads thrash cores
os.environ.setdefault("OMP_NUM_THREADS", "2")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from v2_humaneval_eval import chat_completion, extract_code  # noqa: E402

# --------------------------------------------------------------------------
# fixtures (deterministic task environments — not training data)
# --------------------------------------------------------------------------

def make_pdf(path):
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.units import cm
    from reportlab.pdfgen import canvas
    c = canvas.Canvas(path, pagesize=A4)
    for i in range(3):
        c.drawString(2 * cm, 28 * cm, f"Quarterly report - page {i + 1}")
        c.drawString(2 * cm, 26 * cm, "Confidential internal document.")
        c.showPage()
    c.save()


def make_csv(path):
    rows = [
        ("2026-01-05", "north", "80.00"), ("2026-01-06", "south", "250.50"),
        ("2026-01-07", "east", "120.00"), ("2026-01-08", "west", "99.99"),
        ("2026-01-09", "north", "410.00"), ("2026-01-10", "south", "150.00"),
        ("2026-01-11", "east", "75.25"), ("2026-01-12", "west", "300.00"),
        ("2026-01-13", "north", "100.01"), ("2026-01-14", "south", "60.00"),
        ("2026-01-15", "east", "220.75"), ("2026-01-16", "west", "180.00"),
        ("2026-01-17", "north", "95.00"), ("2026-01-18", "south", "500.00"),
        ("2026-01-19", "east", "133.33"), ("2026-01-20", "west", "110.10"),
    ]
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["date", "region", "amount"])
        w.writerows(rows)


def make_refactor(ws):
    with open(os.path.join(ws, "app.py"), "w") as f:
        f.write(
            "def compute_total(prices, discount=0.0):\n"
            "    subtotal = sum(prices)\n"
            "    return round(subtotal * (1 - discount), 2)\n"
            "\n"
            "def receipt(prices):\n"
            "    total = compute_total(prices, discount=0.1)\n"
            "    return f'Total due: {total}'\n"
            "\n"
            "def invoice(prices):\n"
            "    total = compute_total(prices)\n"
            "    return {'invoice_total': total}\n"
        )
    with open(os.path.join(ws, "test_app.py"), "w") as f:
        f.write(
            "from app import receipt, invoice\n"
            "assert receipt([100, 200]) == 'Total due: 270.0'\n"
            "assert invoice([100, 200]) == {'invoice_total': 300.0}\n"
            "print('OK')\n"
        )


# --------------------------------------------------------------------------
# verifiers — programmatic ground truth on OUTPUT artifacts
# --------------------------------------------------------------------------

def verify_pdf(ws):
    try:
        from pypdf import PdfReader
        r = PdfReader(os.path.join(ws, "output.pdf"))
        if len(r.pages) < 2:
            return False, "output.pdf needs at least 2 pages"
        w = float(r.pages[1].mediabox.width)
        h = float(r.pages[1].mediabox.height)
        rot = int(r.pages[1].get("/Rotate", 0) or 0) % 360
        if not ((w > h) or rot in (90, 270)):
            return False, (f"page 2 is not landscape "
                           f"(mediabox {w:.0f}x{h:.0f}, rotate {rot})")
        text = (r.pages[1].extract_text() or "").upper()
        if "DRAFT" not in text:
            return False, "page 2 has no DRAFT watermark text"
        return True, "ok"
    except Exception as e:  # noqa: BLE001
        return False, f"verify error: {e}"


def verify_csv(ws):
    try:
        src = list(csv.DictReader(open(os.path.join(ws, "sales.csv"))))
        exp = [r for r in src if float(r["amount"]) > 100]
        exp.sort(key=lambda r: -float(r["amount"]))
        got = list(csv.DictReader(open(os.path.join(ws, "report.csv"))))
        if len(got) != len(exp):
            return False, f"expected {len(exp)} rows, got {len(got)}"
        for g, e in zip(got, exp):
            if g.get("region") != e["region"] or g.get("date") != e["date"]:
                return False, "row order/content mismatch"
            if "tax" not in g:
                return False, "missing tax column"
            if abs(float(g["tax"]) - round(float(e["amount"]) * 0.1, 2)) > 1e-6:
                return False, "tax value wrong"
        return True, "ok"
    except Exception as e:  # noqa: BLE001
        return False, f"verify error: {e}"


def verify_refactor(ws):
    try:
        tests_hash = hashlib.sha256(
            open(os.path.join(ws, "test_app.py"), "rb").read()).hexdigest()
        if tests_hash != REFACTOR_TEST_SHA:
            return False, "test_app.py was modified (not allowed)"
        app = open(os.path.join(ws, "app.py")).read()
        if "calculate_final_total" not in app:
            return False, "new name not found in app.py"
        if re.search(r"\bcompute_total\b", app):
            return False, "old name still present in app.py"
        p = subprocess.run([sys.executable, "test_app.py"], cwd=ws,
                           capture_output=True, text=True, timeout=15)
        if p.returncode != 0:
            return False, f"tests fail: {p.stderr.strip()[-200:]}"
        return True, "ok"
    except Exception as e:  # noqa: BLE001
        return False, f"verify error: {e}"


TASKS = {
    "pdf": {
        "setup": lambda ws: make_pdf(os.path.join(ws, "input.pdf")),
        "instruction": (
            "Edit the PDF file input.pdf: make page 2 landscape orientation "
            "and put a DRAFT watermark on page 2. Save the result as "
            "output.pdf."),
        "files": ["input.pdf"],
        "verify": verify_pdf,
    },
    "csv": {
        "setup": lambda ws: make_csv(os.path.join(ws, "sales.csv")),
        "instruction": (
            "Create report.csv from sales.csv: keep only rows with amount "
            "greater than 100, sort them by amount descending, and add a "
            "tax column equal to amount * 0.1 rounded to 2 decimals."),
        "files": ["sales.csv"],
        "verify": verify_csv,
    },
    "refactor": {
        "setup": make_refactor,
        "instruction": (
            "In app.py, rename the function compute_total to "
            "calculate_final_total everywhere so that test_app.py still "
            "passes. Do not modify test_app.py."),
        "files": ["app.py", "test_app.py"],
        "verify": verify_refactor,
    },
}


def _refactor_sha():
    d = tempfile.mkdtemp()
    make_refactor(d)
    sha = hashlib.sha256(
        open(os.path.join(d, "test_app.py"), "rb").read()).hexdigest()
    shutil.rmtree(d)
    return sha


REFACTOR_TEST_SHA = _refactor_sha()

AGENT_PROMPT = """You are a Python coding agent. Solve the task by writing Python code.

Rules:
- Reply with ONLY ONE fenced code block: ```python ... ```
- The script runs in the current directory; the listed input files are already there.
- Installed packages: pypdf, reportlab (and the standard library).
- If execution fails you will receive the error; fix your script and reply again.

{ref}Task: {instruction}
Input files: {files}
"""

AGENT_PROMPT_BYTE = """{ref}# Python coding agent: solve the task by writing one script.
# Runs in the current directory; the input files are already there.
# Installed: pypdf, reportlab, standard library.
# Task: {instruction}
# Input files: {files}
{feedback}# solution:
"""

EXEC_TIMEOUT = 25


def run_code(ws, code):
    """Execute the model's script in the workspace. Returns (ok, feedback)."""
    path = os.path.join(ws, "_agent_run.py")
    with open(path, "w") as f:
        f.write(code)
    try:
        p = subprocess.run([sys.executable, "_agent_run.py"], cwd=ws,
                           capture_output=True, text=True,
                           timeout=EXEC_TIMEOUT)
    except subprocess.TimeoutExpired:
        return False, f"Execution timed out after {EXEC_TIMEOUT}s."
    if p.returncode != 0:
        tail = (p.stderr or p.stdout or "").strip()[-800:]
        return False, f"Execution failed:\n{tail}"
    return True, ""


def gen_minicpm(host, prompt, max_tokens):
    return chat_completion(host, prompt, max_tokens)


def gen_proposer(model, prompt, max_tokens):
    import torch
    from v2_train_proposer import encode
    with torch.no_grad():
        ids = encode(prompt).tolist()[:model.ctx]  # head-keep: instruction first
        new_ids = model.generate(ids, max_new=max_tokens)
    # AN30: drop the EOS byte (12) and other C0 controls except \t \n \r
    return "".join(chr(b) for b in new_ids
                   if b in (9, 10, 13) or 32 <= b < 128)


def run_task(name, spec, gen, max_turns, ref="", byte_format=False):
    ws = tempfile.mkdtemp(prefix=f"e7_{name}_")
    spec["setup"](ws)
    if byte_format:
        # Byte-LM native format: everything except the solution is a
        # comment block (corpus has file-header comments -> code), the
        # model CONTINUES after "# solution:", and retry feedback is
        # injected as comments so continuation stays in-distribution.
        def build(fb):
            fbc = ""
            if fb:
                lines = fb.strip().splitlines()[:4]
                fbc = "".join(f"#   {l}\n" for l in lines)
                fbc = "# previous attempt failed:\n" + fbc
            return AGENT_PROMPT_BYTE.format(
                instruction=spec["instruction"],
                files=", ".join(spec["files"]), ref=ref, feedback=fbc)
    else:
        def build(fb):
            p = AGENT_PROMPT.format(instruction=spec["instruction"],
                                    files=", ".join(spec["files"]), ref=ref)
            if fb:
                p += "\n\nPrevious attempt feedback:\n" + fb
            return p
    transcript = []
    t0 = time.time()
    solved = False
    feedback = ""
    for turn in range(1, max_turns + 1):
        full = build(feedback)
        raw = gen(full)
        # In byte format the raw continuation IS the code (it starts
        # right after "# solution:"); no fence extraction applies.
        code = raw if byte_format else extract_code(raw)
        transcript.append({"turn": turn, "raw": raw[:4000],
                           "code": code[:4000]})
        if not code.strip():
            feedback = ("No code found in your reply. Send exactly one "
                        "```python code block.")
            continue
        ok, fb = run_code(ws, code)
        if not ok:
            feedback = fb
            continue
        passed, reason = spec["verify"](ws)
        if passed:
            solved = True
            break
        feedback = ("Your script ran, but the result does not satisfy the "
                    f"task requirements ({reason}). Review the task and "
                    "try again.")
    shutil.rmtree(ws, ignore_errors=True)
    return {"task": name, "solved": solved, "turns": turn,
            "elapsed_s": round(time.time() - t0, 1),
            "transcript": transcript}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["minicpm", "proposer"],
                    required=True)
    ap.add_argument("--host", default="http://127.0.0.1:8090")
    ap.add_argument("--checkpoint",
                    default=os.path.join(ROOT, "work", "v2_proposer.pt"))
    ap.add_argument("--arch", choices=["plain", "conv", "convar"],
                    default="plain",
                    help="must match the checkpoint's training arch")
    ap.add_argument("--ctx", type=int, default=256,
                    help="must match the checkpoint's training ctx")
    ap.add_argument("--d", type=int, default=384,
                    help="model width (must match training)")
    ap.add_argument("--layers", type=int, default=6,
                    help="model depth (must match training)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-turns", type=int, default=6)
    ap.add_argument("--max-tokens", type=int, default=700)
    ap.add_argument("--tasks", default="pdf,csv,refactor")
    ap.add_argument("--byte-format", action="store_true",
                    help="byte-LM native prompt: comment block + "
                         "'# solution:' continuation; retry feedback as "
                         "comments; raw continuation = code (no fences)")
    ap.add_argument("--rag", action="store_true",
                    help="prepend a retrieved reference code window "
                         "(TF-IDF over the corpus) to every task prompt")
    ap.add_argument("--index-bytes", type=int, default=0,
                    help="corpus cap for the RAG index (0 = full)")
    ap.add_argument("--eos", action="store_true",
                    help="AN30: decode byte 12 (FF) as a stop signal — "
                         "required for checkpoints trained with --eos")
    args = ap.parse_args()

    if args.eos:
        from v2_train_proposer import set_eos
        set_eos(True)

    gen = None
    if args.backend == "minicpm":
        def gen(prompt):  # noqa: ANN202
            return gen_minicpm(args.host, prompt, args.max_tokens)
    else:
        import torch
        from v2_train_proposer import (ProposerLM, ConvProposer,
                                       ConvARProposer)
        model = {"plain": ProposerLM, "conv": ConvProposer,
                 "convar": ConvARProposer}[args.arch](
            d=args.d, layers=args.layers, ctx=args.ctx)
        model.load_state_dict(
            torch.load(args.checkpoint, map_location="cpu"))
        model.eval()

        def gen(prompt):  # noqa: ANN202
            return gen_proposer(model, prompt, args.max_tokens)

    names = [n for n in args.tasks.split(",") if n in TASKS]
    results = []
    t0 = time.time()
    with open(args.out, "w") as f:
        rag_idx = None
        if args.rag:
            from v2_rag_humaneval import build_index, retrieve, window_bytes
            rag_idx = build_index(args.index_bytes)
        for name in names:
            ref = ""
            if rag_idx is not None:
                q = (TASKS[name]["instruction"] + " "
                     + " ".join(TASKS[name]["files"]))
                hits = retrieve(rag_idx, q.encode(), k=1)
                if hits:
                    w = window_bytes(rag_idx, hits[0]).decode(
                        "utf-8", "replace")
                    ref = ("# Reference code (patterns to reuse):\n"
                           f"```python\n{w}\n```\n\n")
            r = run_task(name, TASKS[name], gen, args.max_turns, ref=ref,
                         byte_format=args.byte_format)
            results.append(r)
            f.write(json.dumps(r) + "\n")
            f.flush()
            print(f"[{name}] solved={r['solved']} turns={r['turns']} "
                  f"({r['elapsed_s']}s)", flush=True)
    n = len(results)
    s = sum(r["solved"] for r in results)
    print(f"\nFINAL {args.backend}: agentic {s}/{n} "
          f"({100 * s / max(n, 1):.0f}%)  total {time.time() - t0:.0f}s "
          f"-> {args.out}")


if __name__ == "__main__":
    main()
