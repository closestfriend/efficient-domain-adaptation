# Llama 3.2 3B — Judge Provenance

Status: evidence ledger, 2026-08-21. This document explains the competing
80.1/80.7 and 64.5/64.7 aggregates before any public correction. Raw JSONLs
remain unchanged.

## 2025 panel structure

The 2025 Anthropic source is one split-subset evaluation: Claude Sonnet 4
judged 42 prompts and Claude Opus 4 judged 15 different prompts. GPT-4o and
Gemini 2.5 Flash Lite each judged all 57 prompts.

| Judge/source | Brie | Baseline | Tie | n | Brie rate |
|---|---:|---:|---:|---:|---:|
| Claude Sonnet 4 subset | 31 | 11 | 0 | 42 | 73.8% |
| Claude Opus 4 subset | 12 | 3 | 0 | 15 | 80.0% |
| Split-subset Claude pool | 43 | 14 | 0 | 57 | 75.4% |
| GPT-4o | 47 | 8 | 2 | 57 | 82.5% |
| Gemini 2.5 Flash Lite | 48 | 8 | 1 | 57 | 84.2% |

The two published aggregates answer different questions:

| Value | Exact construction | Appropriate label |
|---:|---|---|
| 80.1% | Unweighted mean of Sonnet subset 31/42, Opus subset 12/15, GPT-4o 47/57, and Gemini 48/57 | Expanded four-model mean; unequal prompt coverage |
| 80.7% | Mean of the composite Claude pool 43/57, GPT-4o 47/57, and Gemini 48/57 | Three-source mean; the Claude source is not one judge |

There is no full-prompt 2025 Anthropic pass for Llama. A uniform full-prompt
three-lab judge mean cannot be reconstructed from the available evidence.

**Reporting rule:** retain **80.1%** as the expanded four-model headline only
when Sonnet n=42 and Opus n=15 are disclosed. Treat 80.7% as a three-source
sensitivity summary, not a “three-judge mean.”

## 2026 panel structure

Haiku 4.5, GPT-5, and Gemini 3 Pro each produced 57 valid verdicts. Sonnet 4.5
attempted all 57 prompts but produced one structurally invalid judgment without
a winner field for:

> Suggest 5 innovative ways to explore the concept of identity in art.

The response contains criterion scores and reasoning but no winner, so the
stored verdict is `unknown`. It is not a tie and must not be silently converted
to a preference.

| Judge | Brie | Baseline | Tie | Invalid | Attempted | Brie / attempted | Brie / valid |
|---|---:|---:|---:|---:|---:|---:|---:|
| Claude Haiku 4.5 | 43 | 14 | 0 | 0 | 57 | 75.4% | 75.4% |
| Claude Sonnet 4.5 | 33 | 20 | 3 | 1 | 57 | 57.9% | 58.9% (n=56) |
| GPT-5 | 39 | 18 | 0 | 0 | 57 | 68.4% | 68.4% |
| Gemini 3 Pro | 32 | 25 | 0 | 0 | 57 | 56.1% | 56.1% |

| Value | Exact construction | Appropriate label |
|---:|---|---|
| 64.5% | Four-model mean with the invalid Sonnet attempt retained in its n=57 denominator | Conservative all-attempts mean |
| 64.7% | Four-model mean after excluding the invalid Sonnet attempt (Sonnet n=56) | Valid-verdict sensitivity mean |

**Reporting rule:** retain **64.5%** as the conservative headline because every
judge was assigned the same 57 prompts, but disclose the one invalid Sonnet
attempt. Report **64.7%** as the valid-verdict sensitivity result. Do not label
Sonnet 57.9% as 33 wins and 24 losses; the non-win remainder is 20 baseline,
3 ties, and 1 invalid.

## Immutable source files

| Panel | SHA-256 | File |
|---|---|---|
| 2025 split-subset Claude | `2bf1db9a060cebf5289b6e1fdbeac6ef1c2451ae5bb78f8f70d5b753049326c3` | `exports/comprehensive_eval_llama-3b_final_20251031_061239.jsonl` |
| 2025 GPT-4o | `c20bb01310ab9902c27fc7311ff32135a1d2f07cfa60430297d9e73f819f6f7d` | `exports/comprehensive_eval_llama-3b_final_20251031_061239_judged_gpt_4o_20251031_002932.jsonl` |
| 2025 Gemini | `8afa98247959242bf0315baebe010c9a39cd0f8560227e4622dd868b61fbc3e9` | `exports/comprehensive_eval_llama-3b_final_20251031_061239_judged_gemini_2_5_flash_lite_20251031_003024.jsonl` |
| 2026 Haiku | `db63bfe1502aeb9c6d080e37ca841e1f27b304b7b4c8e67de920c2e2ae81cd0e` | `exports/comprehensive_eval_llama-3b_final_20251031_061239_judged_anthropic_claude_haiku_4_5_20251001_20260218_230641.jsonl` |
| 2026 Sonnet | `1dc781bec2be2d8de989abd778d37f19e43b75b3142a08cb3f6c529ea0d8f43b` | `exports/comprehensive_eval_llama-3b_final_20251031_061239_judged_anthropic_claude_sonnet_4_5_20250929_20260218_231836.jsonl` |
| 2026 GPT-5 | `501e09a32296f33d241869edbe41e8d3d7f70a58c5a475d2cf8a2e9bb8cbe7d8` | `exports/comprehensive_eval_llama-3b_final_CORRECTED_judged_gpt_5_FINAL.jsonl` |
| 2026 Gemini | `f525854408ea7968d0b8007da5572d84f9358a2de95e051f8cfe083c86c4a5ce` | `exports/comprehensive_eval_llama-3b_final_20251031_061239_judged_google_gemini_3_pro_preview_20260219_012221.jsonl` |

## Scope boundary

This ledger adjudicates Llama 3.2 3B panel construction and invalid-row policy.
It does not reassess the qualitative claim that 2026 judges identified factual
errors, which requires a separate judgment-text review if challenged.
