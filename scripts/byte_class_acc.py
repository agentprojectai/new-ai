#!/usr/bin/env python3
"""Top-1 byte accuracy split by lexical class (whitespace / comment /
string / keyword / other). Diagnostic for the comment-predictor
hypothesis (AN19) — internal measurement, not an external claim."""
import sys, torch, random, re
sys.path.insert(0, 'scripts')
from v2_train_proposer import ProposerLM, load_code

KW = [b'def', b'class', b'return', b'if', b'else', b'elif', b'for',
      b'while', b'import', b'from', b'with', b'try', b'except',
      b'raise', b'yield', b'lambda', b'not', b'and', b'or', b'in',
      b'is', b'None', b'True', b'False', b'pass', b'break',
      b'continue', b'del', b'assert', b'global', b'async', b'await']

def classify(buf):
    """Label every byte offset of buf with a class id."""
    n = len(buf)
    cls = bytearray(n)  # 0=other 1=ws 2=comment 3=string 4=keyword
    i = 0
    # line-based pass for comments; quote state for strings
    in_sq = in_dq = False       # single-char string state
    in_trip_d = in_trip_s = False
    line_start = True
    while i < n:
        c = buf[i:i+1]
        if c == b'\n':
            cls[i] = 1
            line_start = True
            in_sq = in_dq = False  # naive: strings don't span lines w/o \
            i += 1
            continue
        if line_start and c in (b' ', b'\t'):
            cls[i] = 1; i += 1; continue
        if line_start and c == b'#' and not (in_trip_d or in_trip_s):
            while i < n and buf[i:i+1] != b'\n':
                cls[i] = 2; i += 1
            continue
        line_start = False
        if in_trip_d:
            if buf[i:i+3] == b'"""':
                cls[i:i+3] = bytes([3])*3; i += 3; in_trip_d = False; continue
            cls[i] = 3; i += 1; continue
        if in_trip_s:
            if buf[i:i+3] == b"'''":
                cls[i:i+3] = bytes([3])*3; i += 3; in_trip_s = False; continue
            cls[i] = 3; i += 1; continue
        if buf[i:i+3] == b'"""':
            cls[i:i+3] = bytes([3])*3; i += 3; in_trip_d = True; continue
        if buf[i:i+3] == b"'''":
            cls[i:i+3] = bytes([3])*3; i += 3; in_trip_s = True; continue
        if c == b'"' and not in_sq:
            cls[i] = 3; i += 1; in_dq = True
            while i < n and buf[i:i+1] not in (b'"', b'\n'):
                cls[i] = 3; i += 1
            if i < n and buf[i:i+1] == b'"':
                cls[i] = 3; i += 1
            in_dq = False
            continue
        if c == b"'" and not in_dq:
            cls[i] = 3; i += 1; in_sq = True
            while i < n and buf[i:i+1] not in (b"'", b'\n'):
                cls[i] = 3; i += 1
            if i < n and buf[i:i+1] == b"'":
                cls[i] = 3; i += 1
            in_sq = False
            continue
        if c in (b' ', b'\t'):
            cls[i] = 1; i += 1; continue
        # keyword?
        matched = False
        for k in KW:
            if buf[i:i+len(k)] == k:
                nxt = buf[i+len(k):i+len(k)+1]
                if nxt and (nxt.isalpha() or nxt == b'_'):
                    continue
                for j in range(i, i+len(k)):
                    cls[j] = 4
                i += len(k); matched = True; break
        if matched:
            continue
        cls[i] = 0; i += 1
    return cls

def main(ckpt, ctx=256, nwin=100):
    m = ProposerLM(ctx=ctx)
    m.load_state_dict(torch.load(ckpt, map_location="cpu")); m.eval()
    # match the training slice (5M/shard0 by default for sandbox arms)
    _, val = load_code(5_000_000, 0, 1)
    buf = bytes(val.tolist())
    cls = classify(buf)
    torch.manual_seed(42)
    pos = torch.randint(0, len(val) - ctx - 1, (nwin,))
    from v2_train_proposer import domain_mask
    hits = [0]*5; tot = [0]*5
    with torch.no_grad():
        for i in pos:
            x = val[i:i+ctx-1][None]
            y = val[i+1:i+ctx]
            logits, _ = m(x)
            pred = domain_mask(logits).argmax(-1)[0]
            off = int(i) + 1
            for j in range(ctx - 1):
                c = cls[off + j]
                tot[c] += 1
                hits[c] += int(pred[j] == y[j])
    names = ["other/id", "whitespace", "comment", "string", "keyword"]
    for c in range(5):
        if tot[c]:
            print(f"  {names[c]:12s} top1 {hits[c]/tot[c]:.4f}  "
                  f"n={tot[c]:,}")
    allh, allt = sum(hits), sum(tot)
    print(f"  {'ALL':12s} top1 {allh/allt:.4f}  n={allt:,}")

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1
         else "work/prod/proposer_r2_avg.pt")
