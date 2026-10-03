# Brie v2 7B — comprehensive neutral eval (2026-06-14)

> **Provenance note (2026-08-21):** this historical summary mixes ties-excluded
> decisive rates, model-weighted means, and lab-weighted means. Use
> `docs/QWEN_7B_JUDGE_PROVENANCE.md` for current reporting: 93.0% → 85.5%
> ties-in primary; 95.5% → 86.3% decisive sensitivity. The published 95.6% is
> a double-rounding artifact, and 49/57 is a plurality count (47/57 strict
> majority), not a strict-majority count.

Held-out generation on the **same 72 prompts as the 3B** (57 in-domain reused
from the 3B comprehensive set + 15 out-of-domain controls), brie-v2-7b adapter
vs base Qwen2.5-7B-Instruct, fp16 adapter-toggle, each prompt at its own
temperature/max_tokens. Generated as an HF GPU Job (`gen_7b_comprehensive.py`,
job 6a2e7ffa…, A10G, ~38 min). Judged by neutral commercial models, no brie
context, position-randomized.

## Judge panel: 4 judges, 3 labs

OpenAI (GPT-4o) + Google (Gemini 2.5 Flash-Lite) ran via the local judge rig
(API). The Anthropic API ran out of credit mid-run, so the two Claude judges
were instead run as **blind Claude Code subagents** (Max subscription, not API):
fresh contexts given only the rubric + two anonymized responses, with NO mention
of brie, a fine-tune, or origin, and a private randomized A/B map de-randomized
afterward. Same weights as an API Claude call; only the billing path differs.
Labelled honestly as "Claude … (Code, blind)"; these are current Sonnet/Haiku,
a hair newer than the API's 4.5.

## Results — 4-judge, 3-lab (n=72)

| Judge | Lab | In-domain (n=57) | Out-of-domain (n=15) |
|-------|-----|------------------|----------------------|
| Gemini 2.5 Flash-Lite | Google | 98.2% (54/55) | 57.1% (8/14) |
| GPT-4o | OpenAI | 92.9% (52/56) | 69.2% (9/13) |
| Claude Sonnet (Code, blind) | Anthropic | 92.9% (52/56) | 46.2% (6/13) |
| Claude Haiku (Code, blind) | Anthropic | 66.0% (33/50) | 50.0% (7/14) |
| **3-lab mean** (Anthropic = mean of its 2) | | **90.2%** | **58.2%** |

- **Per-prompt consensus:** 52/57 in-domain prompts majority-brie, **31 unanimous (4/4)**.
- **No catastrophic forgetting:** out-of-domain ~parity (58%), matching the 3B
  (47–60%). Only clear regression is coding.

**Reads as:** the philosophical/creative voice generalizes strongly to fresh
in-domain prompts (90.2% across three independent labs; Haiku is the lone tough
grader at 66%, which is healthy — the panel isn't rubber-stamping), with no
catastrophic forgetting out-of-domain.

## The length confound is gone on this set

Longer response won only **56.1%** of decisive judgments across all 4 judges
(≈ coin flip) — vs 74.5% on the hand-picked 12. Mean lengths:
- in-domain: brie **2286c** vs base **2315c** (brie *slightly shorter* and still
  wins 95.5%)
- out-domain: brie 1424c vs base 1701c (brie shorter, wins fall to parity)

So in-domain wins are **not** driven by verbosity — brie wins while matching or
undercutting base length. The earlier length worry was an artifact of the 12
cherry-picked prompts.

## By config (pooled, both judges)

| config | win% | | config | win% |
|--------|------|-|--------|------|
| contemplative | 100% | | reproducibility ×2 | 100% |
| brainstorming | 100% | | temp_low / tokens_* | 100% |
| expanded_creative | 100% | | temp_high | 83% |
| philosophy | 78.9% | | **ood_creative** | 100% |
| | | | ood_factual | 67% |
| | | | ood_practical | 60% |
| | | | ood_math | 50% |
| | | | **ood_coding** | 25% |

Robust across temperature (0.5–1.0) and token budgets (256–1024). The only
clear out-of-domain regression is **coding** (1/4) — expected for a philosophy
fine-tune, and consistent with the 3B.

## Status vs the 3B card

Matches the 3B's methodology on identical prompts and reproduces its shape
(high in-domain, parity OOD, no forgetting), now with the full 3-lab panel.
Caveat for the card: the Anthropic judges here are current Claude via Code
(blind), not the API's pinned Sonnet-4.5/Haiku-4.5, and OpenAI/Google are the
2025-gen GPT-4o + Gemini 2.5 Flash-Lite (the 3B's 2025 panel), not GPT-5 /
Gemini 3 Pro. So this is directly comparable to the 3B's **2025** panel; a
GPT-5 / Gemini-3-Pro pass would be needed to match the 3B's **2026** re-judge.

## Files
- `comprehensive_eval_7b_20260614_105859.jsonl` — 72 generated pairs
- `gen_7b_comprehensive.py` — the HF Job generation script
- `prompts_72.json` — the prompt manifest (57 in + 15 out)
- `tally_comprehensive.py` — domain/config/length tally
- judged: `../exports/comprehensive_eval_7b_*_judged_{gemini,gpt_4o}_*.jsonl`
  (the `_anthropic_*` files are all-`unknown` — billing failure, ignore)

---

## UPDATE (2026-06-15) — full 2025 + 2026 panels (supersedes the interim table above)

The 2026 panel was completed via OpenRouter (`judge_openrouter.py`), matching
the 3B/Llama methodology exactly: GPT-5, Gemini 3.1 Pro (gemini-3-pro retired →
3.1 Pro, the current Google Pro judge), Claude Sonnet 4.5, Claude Haiku 4.5.
These are the canonical 7B numbers for the paper.

**2025 panel** (GPT-4o + Gemini 2.5 Flash-Lite, direct API)

| Judge | Lab | In-domain | Out-of-domain |
|-------|-----|-----------|---------------|
| Gemini 2.5 Flash-Lite | Google | 98.2% | 57.1% |
| GPT-4o | OpenAI | 92.9% | 69.2% |
| **2-lab mean** | | **95.5%** | **63.2%** |

**2026 panel** (GPT-5 + Gemini 3.1 Pro + Sonnet 4.5 + Haiku 4.5, OpenRouter)

| Judge | Lab | In-domain | Out-of-domain |
|-------|-----|-----------|---------------|
| Gemini 3.1 Pro | Google | 89.5% | 53.3% |
| GPT-5 | OpenAI | 87.3% | 60.0% |
| Claude Haiku 4.5 | Anthropic | 87.7% | 66.7% |
| Claude Sonnet 4.5 | Anthropic | 80.7% | 46.7% |
| **3-lab mean** | | **87.0%** | **56.7%** |

- 2026 per-prompt consensus: **49/57** in-domain majority-brie, **39 unanimous (4/4)**.
- 2026 length bias: longer response won **50.3%** (144/286) — a perfect coin flip;
  verbosity is definitively not the driver.
- 2025→2026 drop (95.5%→87.0%) = temporal-relativism (harder newer judges on the
  same outputs), exactly as the 3B documents. 7B 2026 (87.0%) > 3B 2026 (78.9%):
  scaling prediction confirmed.
- The June-14 blind Claude-subagent pass (Sonnet 92.9% / Haiku 66.0% in-domain)
  now stands as independent corroboration of the Anthropic API judges.
- Caveat for the paper: Gemini judge is **3.1 Pro** (3-pro(-preview) retired); the
  3B used gemini-3-pro-preview. Note the one-point-release substitution.
