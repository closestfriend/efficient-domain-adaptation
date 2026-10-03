# Brie v2 7B — neutral re-judge (2026-06-13)

Re-judge of the existing 12 blind A/B pairs (brie-v2-7b adapter vs base
Qwen2.5-7B-Instruct, fp16, generated as an HF Job — see `ab_infer_job.py`),
using **neutral commercial judges with no brie context**, to replace the
original in-session single-judge eval (which was biased: the judge was the same
assistant that helped build brie).

Pairs: `pairs_7b.jsonl` (from `ab_blind.md` + `ab_key.json` via
`convert_pairs.py`). Judge rig: the repo's `evaluation/judge_*.py`, identical
rubric to the 3B card, position-randomized, labels fixed (A=base, B=brie).

## Per-judge (12 prompts each)

| Judge | Lab | brie | base | tie | win% (decisive) |
|-------|-----|------|------|-----|-----------------|
| Claude Sonnet 4.5 | Anthropic | 10 | 2 | 0 | 83.3% |
| Claude Haiku 4.5 | Anthropic | 9 | 3 | 0 | 75.0% |
| Gemini 2.5 Flash Lite | Google | 11 | 1 | 0 | 91.7% |
| GPT-4o | OpenAI | 11 | 0 | 1 | 100.0% |

- **Per-lab mean** (Anthropic's two models averaged): Anthropic 79.2%,
  Google 91.7%, OpenAI 100% → **3-lab mean ≈ 90.3%**.
- **Per-prompt consensus:** 10/12 prompts majority-brie, **7/12 unanimous**
  (all 4 judges), 0/12 majority-base. Splits: `waiting`, `naming` (2–2).

## What this establishes — and what it does not

**Establishes:** the fine-tune effect is **real and not in-session judge bias.**
Four judges across three independent labs, none with brie context, all land at
75–100%. The earlier 9/12 (75%) was if anything *conservative*.

**Caveats (do NOT drop these on a model card):**

1. **n = 12 prompts, all in-domain** (philosophy/creative, several literally
   specifying the register). No out-of-domain control set — so this measures
   "did the voice land," not "did it generalize without regressions."

2. **Length confound.** brie's responses are systematically longer
   (e.g. `silence` 645→2299 chars). The longer response won **74.5%** of
   decisive judgments. The rubric warns judges against rewarding verbosity and
   they still preferred brie — but we cannot fully separate "better" from
   "longer" with these pairs. A length-matched re-run would.

3. **Pooled p is overstated.** The naive pooled binomial (41/47, p≈1.8e-7)
   treats 47 judgments as independent, but four judges scored the *same* 12
   prompts → within-prompt correlation. Honest framing is per-judge
   (10/12 p≈.04, 11/12 p≈.006 individually; 9/12 not sig alone) plus the fact
   that three independent labs agree. The result is robust; the 1e-7 is not the
   number to quote.

## For a publishable 7B card, still needed

- Larger held-out prompt set (≥40), ideally length-controlled.
- An out-of-domain control (coding/math/practical) like the 3B's, to show no
  catastrophic forgetting.
- Optionally GPT-5 / Gemini 3 Pro to match the 3B's *2026* panel exactly
  (this run used GPT-4o + Gemini 2.5 Flash Lite, the 3B's 2025-gen judges).

## Files
- `pairs_7b.jsonl` — the 12 labelled pairs
- `convert_pairs.py` — md+key → jsonl
- `tally.py` — per-judge / per-lab / pooled / length-bias
- `ab_blind.md`, `ab_key.json` — original blind set + key
- judged outputs: `../exports/pairs_7b_judged_*.jsonl`
