#!/usr/bin/env python3
"""Tally the comprehensive 7B neutral re-judge, broken down by domain.

Judge outputs don't carry the config_name/domain_kind, so we join each judged
record back to the comprehensive input by exact prompt text. Reports:
  - overall + in-domain + out-of-domain win rates, per judge and 3-lab mean
  - per-config_name breakdown (philosophy / brainstorming / contemplative / ...)
  - length-bias check (how often the longer response won)
  - per-prompt consensus across judges

Usage: python tally_comprehensive.py <comprehensive_input.jsonl>
"""
import json, glob, os, sys, math
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
EXPORTS = os.path.normpath(os.path.join(HERE, "..", "..", "exports"))

LAB = {"claude": "Anthropic", "gpt": "OpenAI", "gemini": "Google"}
def lab_of(m):
    for k, v in LAB.items():
        if k in m.lower():
            return v
    return "?"

def load_input(path):
    """prompt-text -> {config_name, domain_kind, blen, alen}"""
    meta = {}
    for l in open(path):
        d = json.loads(l)
        meta[d["prompt"].strip()] = {
            "config_name": d.get("config_name"),
            "domain_kind": d.get("domain_kind"),
            "blen": d.get("brie_length", len(d.get("brie_response", ""))),
            "alen": d.get("baseline_length", len(d.get("baseline_response", ""))),
        }
    return meta

def load_judges(tag="comprehensive_eval_7b"):
    """newest valid judged file per judge_model, matching this input tag."""
    by_model, mtime = {}, {}
    for path in glob.glob(os.path.join(EXPORTS, f"*{tag}*_judged_*.jsonl")):
        recs = [json.loads(l) for l in open(path) if l.strip()]
        if not recs:
            continue
        model = recs[0].get("judge_model", os.path.basename(path))
        if sum(1 for r in recs if r.get("winner") in ("brie", "baseline")) == 0:
            continue
        mt = os.path.getmtime(path)
        if model not in mtime or mt > mtime[model]:
            mtime[model] = mt; by_model[model] = recs
    return by_model

def binom_p(k, n):
    if n == 0: return 1.0
    pmf = lambda i: math.comb(n, i) * 0.5 ** n
    obs = pmf(k)
    return min(1.0, sum(pmf(i) for i in range(n + 1) if pmf(i) <= obs + 1e-12))

def rate(recs, pred=lambda m: True, meta=None):
    b = a = t = 0
    for r in recs:
        m = meta.get(r["prompt"].strip(), {}) if meta else {}
        if not pred(m):
            continue
        w = r.get("winner")
        if w == "brie": b += 1
        elif w == "baseline": a += 1
        elif w == "tie": t += 1
    dec = b + a
    return b, a, t, (100 * b / dec if dec else float("nan"))

def main():
    if len(sys.argv) < 2:
        print("usage: tally_comprehensive.py <comprehensive_input.jsonl>"); return
    meta = load_input(sys.argv[1])
    judges = load_judges()
    if not judges:
        print("no judged comprehensive files yet"); return

    for kind, label in [(None, "OVERALL"), ("in", "IN-DOMAIN"), ("out", "OUT-OF-DOMAIN")]:
        pred = (lambda m: True) if kind is None else (lambda m, k=kind: m.get("domain_kind") == k)
        print(f"\n=== {label} ===")
        print(f"{'judge':28s} {'lab':10s}  brie base tie  win%(dec)")
        lab_rates = defaultdict(list); pb = pa = 0
        for model in sorted(judges, key=lab_of):
            b, a, t, wr = rate(judges[model], pred, meta)
            lab_rates[lab_of(model)].append(wr); pb += b; pa += a
            print(f"{model:28s} {lab_of(model):10s}  {b:3d}  {a:3d}  {t:2d}   {wr:5.1f}")
        labvals = [sum(v)/len(v) for v in lab_rates.values()]
        print(f"  3-lab mean: {sum(labvals)/len(labvals):5.1f}%   "
              f"pooled {pb}/{pb+pa} = {100*pb/(pb+pa):.1f}%  (p={binom_p(pb, pb+pa):.1e})")

    # per-config breakdown (overall, pooled across judges)
    print("\n=== BY CONFIG (pooled across judges) ===")
    cfg = defaultdict(lambda: [0, 0, 0])
    for recs in judges.values():
        for r in recs:
            c = meta.get(r["prompt"].strip(), {}).get("config_name", "?")
            w = r.get("winner")
            if w == "brie": cfg[c][0] += 1
            elif w == "baseline": cfg[c][1] += 1
            elif w == "tie": cfg[c][2] += 1
    for c in sorted(cfg):
        b, a, t = cfg[c]; dec = b + a
        print(f"  {c:24s} brie {b:3d} base {a:3d} tie {t:2d}  -> {100*b/dec if dec else float('nan'):5.1f}%")

    # length bias
    lw = lt = 0
    for recs in judges.values():
        for r in recs:
            if r.get("winner") not in ("brie", "baseline"):
                continue
            m = meta.get(r["prompt"].strip(), {})
            if not m or m["blen"] == m["alen"]:
                continue
            longer = "brie" if m["blen"] > m["alen"] else "baseline"
            lt += 1; lw += (r["winner"] == longer)
    print(f"\nLength bias: longer response won {lw}/{lt} = {100*lw/lt:.1f}% of decisive judgments")

    # per-prompt consensus
    votes = defaultdict(lambda: defaultdict(int))
    for recs in judges.values():
        for r in recs:
            votes[r["prompt"].strip()][r.get("winner")] += 1
    maj = sum(1 for p in votes if votes[p].get("brie", 0) > votes[p].get("baseline", 0))
    print(f"Per-prompt consensus: {maj}/{len(votes)} prompts majority-brie")

if __name__ == "__main__":
    main()
