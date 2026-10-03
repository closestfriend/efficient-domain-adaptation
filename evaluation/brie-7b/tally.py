#!/usr/bin/env python3
"""Tally the neutral 7B re-judge across all judges.

Reads every exports/pairs_7b_judged_*.jsonl, keeps the NEWEST valid file per
judge_model (skips runs that are all-UNKNOWN, e.g. the auth-failed attempts),
and reports:
  - per-judge brie/base/tie counts + win rate (decisive and incl-ties)
  - per-lab mean (Anthropic's two models averaged so a lab counts once)
  - exact binomial p vs a 50/50 null (ties dropped), pooled
  - length-bias check: how often the LONGER response won
"""
import json, glob, os, math
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
EXPORTS = os.path.join(os.path.dirname(HERE), "..", "exports")
EXPORTS = os.path.normpath(os.path.join(HERE, "..", "..", "exports"))

LAB = {  # judge_model substring -> lab
    "claude": "Anthropic", "gpt": "OpenAI", "gemini": "Google",
}
def lab_of(model):
    for k, v in LAB.items():
        if k in model.lower():
            return v
    return "?"

def load_latest():
    """Return {judge_model: [records]} keeping newest non-empty-of-verdicts file."""
    by_model = {}
    mtime = {}
    for path in glob.glob(os.path.join(EXPORTS, "pairs_7b_judged_*.jsonl")):
        recs = [json.loads(l) for l in open(path) if l.strip()]
        if not recs:
            continue
        model = recs[0].get("judge_model", os.path.basename(path))
        decisive = sum(1 for r in recs if r.get("winner") in ("brie", "baseline"))
        if decisive == 0:
            continue  # all-unknown (auth-failed) run — skip
        mt = os.path.getmtime(path)
        if model not in mtime or mt > mtime[model]:
            mtime[model] = mt
            by_model[model] = recs
    return by_model

def binom_p_two_sided(k, n):
    """Exact two-sided binomial test vs p=0.5."""
    if n == 0:
        return 1.0
    def pmf(i):
        return math.comb(n, i) * 0.5 ** n
    obs = pmf(k)
    return min(1.0, sum(pmf(i) for i in range(n + 1) if pmf(i) <= obs + 1e-12))

def main():
    by_model = load_latest()
    if not by_model:
        print("no valid judged files yet")
        return
    print(f"{'judge':28s} {'lab':10s}  brie  base  tie   win%(dec)  win%(all)")
    print("-" * 78)
    lab_rates = defaultdict(list)
    pooled_brie = pooled_base = 0
    length_win = length_total = 0
    for model in sorted(by_model, key=lambda m: lab_of(m)):
        recs = by_model[model]
        brie = sum(1 for r in recs if r.get("winner") == "brie")
        base = sum(1 for r in recs if r.get("winner") == "baseline")
        tie  = sum(1 for r in recs if r.get("winner") == "tie")
        dec = brie + base
        wr_dec = 100 * brie / dec if dec else float("nan")
        wr_all = 100 * brie / len(recs)
        lab = lab_of(model)
        lab_rates[lab].append(wr_dec)
        pooled_brie += brie
        pooled_base += base
        print(f"{model:28s} {lab:10s}  {brie:3d}  {base:3d}  {tie:3d}    {wr_dec:5.1f}     {wr_all:5.1f}")
        # length bias: per record, did longer response win?
        for r in recs:
            if r.get("winner") not in ("brie", "baseline"):
                continue
            blen = len(r.get("brie_response", ""))
            alen = len(r.get("baseline_response", ""))
            if blen == alen:
                continue
            longer = "brie" if blen > alen else "baseline"
            length_total += 1
            if r["winner"] == longer:
                length_win += 1

    print("-" * 78)
    print("\nPer-lab mean win rate (decisive; Anthropic's two models averaged):")
    for lab in sorted(lab_rates):
        rates = lab_rates[lab]
        print(f"  {lab:10s} {sum(rates)/len(rates):5.1f}%   (n_models={len(rates)})")
    labvals = [sum(v)/len(v) for v in lab_rates.values()]
    print(f"  → 3-lab mean: {sum(labvals)/len(labvals):5.1f}%")

    n = pooled_brie + pooled_base
    p = binom_p_two_sided(pooled_brie, n)
    print(f"\nPooled decisive: brie {pooled_brie} / base {pooled_base}  (n={n}, ties dropped)")
    print(f"Pooled brie win rate: {100*pooled_brie/n:.1f}%")
    print(f"Exact two-sided binomial p vs 50/50: {p:.2e}")

    print(f"\nLength bias: the LONGER response won {length_win}/{length_total} "
          f"= {100*length_win/length_total:.1f}% of decisive judgments")
    print("(if ~50%, length isn't driving wins; if high, verbosity is a confound)")

if __name__ == "__main__":
    main()
