"""Collect wave artifacts into experiments/logs/<wave>/ and print gate table.

python scripts/collect.py --download-dir /tmp/dl/w1 --wave 1
"""
import argparse
import json
import os
import shutil

IDEAS = ["dense", "ternary", "ssm", "conv", "mtp", "lut", "halting", "hashmoe",
         "hyper", "merge", "moe2"]


def gates(m: dict, control_ppl: float):
    b = m.get("bench", {})
    c = m.get("coherence", {})
    v = m.get("val_ppl_q", 999)
    tps = b.get("decode_tps", 0)
    rss_mb = b.get("peak_rss_kb", 0) / 1024
    g_v = v <= 0.99 * control_ppl
    g_t = tps >= 35
    g_r = rss_mb <= 400
    g_c = bool(c.get("gate_repetition")) and bool(c.get("gate_distinct2")) and bool(c.get("gate_sentences"))
    return g_v, g_t, g_r, g_c, tps, rss_mb, v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--download-dir", required=True)
    ap.add_argument("--wave", required=True)
    ap.add_argument("--copy", action="store_true", default=True)
    args = ap.parse_args()

    logs_root = os.path.join("experiments", "logs", f"w{args.wave}")
    os.makedirs(logs_root, exist_ok=True)
    found = {}
    for name in sorted(os.listdir(args.download_dir)):
        src = os.path.join(args.download_dir, name)
        if not os.path.isdir(src):
            continue
        idea = name.split("-")[-1]
        mp = os.path.join(src, "metrics.json")
        if not os.path.exists(mp):
            continue
        dst = os.path.join(logs_root, idea)
        if os.path.abspath(src) != os.path.abspath(dst):
            if os.path.exists(dst):
                shutil.rmtree(dst)
            shutil.copytree(src, dst)
        with open(mp) as f:
            found[idea] = json.load(f)

    if "dense" not in found:
        print("NO CONTROL (dense) — cannot gate")
        for idea, m in found.items():
            print(f"{idea}: steps={m.get('steps_done')} ppl={m.get('val_ppl_q')} "
                  f"tps={m.get('bench', {}).get('decode_tps')}")
        return

    ctrl = found["dense"]
    cppl = ctrl["val_ppl_q"]
    print(f"CONTROL dense: val_ppl_q={cppl} steps={ctrl['steps_done']} "
          f"tps={ctrl['bench'].get('decode_tps')} rss={ctrl['bench'].get('peak_rss_kb',0)/1024:.0f}MB")
    print()
    hdr = f"{'idea':10s} {'steps':>6s} {'ppl_q':>8s} {'V':>2s} {'tps':>8s} {'T':>2s} {'RSS':>6s} {'R':>2s} {'C':>2s}  verdict"
    print(hdr)
    for idea, m in found.items():
        g_v, g_t, g_r, g_c, tps, rss, v = gates(m, cppl)
        if idea == "dense":
            verdict = "control"
        elif g_v and g_t and g_r and g_c:
            verdict = "PASS-all-gates"
        elif not g_r:
            verdict = "SCRAP:RAM"
        elif not g_t:
            verdict = "SCRAP:tgt/s"
        elif not g_v and tps < 1.10 * (ctrl["bench"].get("decode_tps") or 0):
            verdict = "SCRAP:ppl"
        elif not g_v:
            verdict = "ppl-fail but speed win"
        else:
            verdict = "ppl-pass, speed/coherence fail"
        print(f"{idea:10s} {m.get('steps_done',0):6d} {v:8.3f} "
              f"{'Y' if g_v else 'n':>2s} {tps:8.1f} {'Y' if g_t else 'n':>2s} "
              f"{rss:5.0f}M {'Y' if g_r else 'n':>2s} {'Y' if g_c else 'n':>2s}  {verdict}")

    # markdown rows
    print("\nMARKDOWN:")
    for idea, m in found.items():
        b = m.get("bench", {})
        g_v, g_t, g_r, g_c, tps, rss, v = gates(m, cppl)
        st = "PASS" if (idea == "dense" or (g_v and g_t and g_r and g_c)) else "fail"
        print(f"| {args.wave} | {idea} | {st} | {v:.3f} | {tps:.0f} | {rss:.0f} | "
              f"{m.get('params',0):,} | {'V' if g_v else '-'}{'T' if g_t else '-'}"
              f"{'R' if g_r else '-'}{'C' if g_c else '-'} |")


if __name__ == "__main__":
    main()
