"""Assemble the raw training corpus from external text sources.

Sources: Project Gutenberg (via sobalgi/NLU1 mirror), Brown corpus (idem),
Shakespeare (karpathy/char-rnn), Plato's Republic. NO benchmark evaluation
item is included — test data never enters training.
"""
import glob
import os

OUT = "/home/user/new-ai/work/corpus/raw.txt"
os.makedirs(os.path.dirname(OUT), exist_ok=True)

files = [
    "/home/user/new-ai/work/deps/char-rnn-master/data/tinyshakespeare/input.txt",
    "/home/user/new-ai/work/deps/plato/republic.txt",
]
files += sorted(glob.glob("/home/user/new-ai/work/deps/nlu1/brown/*"))
files += sorted(glob.glob("/home/user/new-ai/work/deps/nlu1/gutenberg/*.txt"))

n = 0
with open(OUT, "w", encoding="utf-8") as out:
    for f in files:
        if not os.path.isfile(f):
            continue
        if f.endswith("CONTENTS") or f.endswith(".zip"):
            continue
        try:
            t = open(f, encoding="utf-8", errors="ignore").read()
        except Exception:
            continue
        if len(t) < 1000:
            continue
        out.write(t + "\n\n")
        n += 1

# I-15 experiment (see docs/ITERATIONS.md): an encyclopedic layer of
# text8 (cleaned Wikipedia, github.com/danlm/text8, 100 MB) was appended
# here as ~400-word chunks. It was tested and REVERTED: on held-out dev
# splits it did not move MMLU PMI (63/240 vs 64/240), and on the scored
# battery it changed no capability (its only effect was replacing one
# chance-level date demo-prior rule with another). To re-enable:
#   curl the blob from api.github.com repos/danlm/text8 (see git history
#   of this file, I-15) into work/deps/text8 and restore the chunk loop.
print(f"corpus files={n} bytes={os.path.getsize(OUT)}")
