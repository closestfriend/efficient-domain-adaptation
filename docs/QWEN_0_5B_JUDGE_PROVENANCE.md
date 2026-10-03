# Qwen 2.5 0.5B — Judge Provenance

Status: evidence ledger, 2026-08-21. This document adjudicates the competing
67.8/69.9/71.9/73.2/77.0 results before any public correction. Raw JSONLs
remain unchanged.

## Panel lineage

The original corrected Anthropic file is a split-subset source: Claude 3.5
Sonnet judged 42 prompts and Claude Opus 4 judged 15 different prompts. A later
file, `_CORRECTED_judged_20251021_203643.jsonl`, is a new full 57-prompt Opus 4
pass. It is not a duplicate mixed-Claude pass.

The full-pass file retains the original 42-Sonnet/15-Opus `judge_model` values
because `judge_existing_outputs.py` copied each input record and replaced its
judgment, order, and winner without replacing `judge_model`. Contemporaneous
Git history establishes the actual judge:

- `e3d1ccee` (2025-10-21) introduced the original Claude-pool/GPT/Gemini
  three-source framing.
- `c57672e5` separated the original Claude source into Sonnet n=42 and Opus
  n=15 subsets.
- `1c6f5755` explicitly says it ran the full 57-prompt evaluations through
  Claude Opus 4 and reports the 0.5B result as 45.6%.
- `b98936dd` says the Opus judgments were valid as recorded and did not require
  winner correction.

## Source-level results

| Judge/source | Brie | Baseline | Tie | Stored unknown | n | Brie / n |
|---|---:|---:|---:|---:|---:|---:|
| Sonnet subset from original source | 32 | 9 | 0 | 1 | 42 | 76.2% |
| Opus subset from original source | 9 | 6 | 0 | 0 | 15 | 60.0% |
| Original split-Claude pool | 41 | 15 | 0 | 1 | 57 | 71.9% |
| Full Opus 4 supplement | 26 | 28 | 3 | 0 | 57 | 45.6% |
| GPT-4o | 43 | 13 | 1 | 0 | 57 | 75.4% |
| Gemini 2.5 Flash Lite | 47 | 9 | 1 | 0 | 57 | 82.5% |

The stored unknown is not an absent or failed judgment. Its text explicitly
says `Winner: Neither`, then explains that both responses miss the prompt.
Although `Neither` violated the requested A/B/Tie token schema, it is a
semantic no-preference result. Under the project's ties-in reporting policy it
belongs in the denominator, producing 41/57 = 71.9%. Silently deleting it to
produce 41/56 = 73.2% is not the preferred interpretation.

The attempted Gemini 2.0 Flash Exp pass is excluded because 46 of 57 records
are API quota errors stored as unknowns. It is an incomplete run, not a low
17.5% judge preference.

## Aggregate constructions

| Value | Exact construction | Appropriate label |
|---:|---|---|
| 67.8% | Mean of full Opus 26/57, GPT-4o 43/57, and Gemini 47/57 | Uniform full-prompt three-judge mean |
| 69.9% | Mean of Sonnet subset 32/42, full Opus 26/57, GPT-4o 43/57, and Gemini 47/57 | Expanded four-model mean; unequal coverage |
| 71.9% | Original split-Claude pool, 41/57 | Historical split-source result; not a multi-judge mean |
| 73.2% | Original split-Claude pool after deleting `Winner: Neither`, 41/56 | Parser-exclusion variant; not recommended |
| 76.6% | Mean of original split-Claude pool 41/57, GPT-4o 43/57, and Gemini 47/57 | Three-source composite with `Neither` retained |
| 77.0% | Same three-source composite after deleting `Winner: Neither` | Parser-exclusion composite; not recommended |

**Reporting rule:** use **67.8%** as the primary result when equal n=57 judge
coverage is required. Report **69.9%** as the expanded four-model sensitivity
result and disclose Sonnet n=42. Preserve **71.9%** only as the historical
original split-Claude result. Do not call 71.9% a four-judge result or 77.0% a
uniform panel mean.

## Pass comparison

The original Opus n=15 subset and the same 15 prompts within the later full
Opus pass agree on 14/15 verdicts. The only change is Brie to tie; eight of the
15 prompts changed presentation order. This supports the full-pass lineage and
does not justify treating the two files as interchangeable whole-panel runs.

## Immutable source files

| Source | SHA-256 | File |
|---|---|---|
| Original corrected split-Claude source | `ba17d122b9bfcbeb78d557234e974afd12348c9c36eb8606c821fc6f7cbdd4ad` | `exports/comprehensive_eval_0.5b_final_20251016_220256_CORRECTED.jsonl` |
| Full Opus 4 supplement | `bf1328d34b1c936ebf9e4846b06646640d3cd85ffb4f7ad206d6b20185acf7c3` | `exports/comprehensive_eval_0.5b_final_20251016_220256_CORRECTED_judged_20251021_203643.jsonl` |
| GPT-4o | `ad58db6ae491d4ea4f5f34d0cf3dcf751d81ae35f811aefbedf05548c69fcb86` | `exports/comprehensive_eval_0.5b_final_20251016_220256_CORRECTED_judged_gpt_4o_20251021_181849.jsonl` |
| Gemini 2.5 Flash Lite | `e3469407e1e0aa9cbfcb9e9f0c904e0a4d58642240df13cc849036c268b993d9` | `exports/comprehensive_eval_0.5b_final_20251016_220256_CORRECTED_judged_gemini_2_5_flash_lite_20251021_182548.jsonl` |
| Incomplete Gemini 2.0 attempt | `b93ca8b93531697c6a46dd83f79565fe848293e8a75fc5f06c6ad61016fcdfbd` | `exports/comprehensive_eval_0.5b_final_20251016_220256_CORRECTED_judged_gemini_2_0_flash_exp_20251021_182324.jsonl` |

## Scope boundary

This ledger adjudicates the comprehensive n=57 judge panel. It does not merge
the separate n=13 in-domain or n=15 out-of-domain suites into that panel.
