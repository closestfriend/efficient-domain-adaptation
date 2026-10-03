# Qwen 2.5 7B — Judge and Tie-Policy Provenance

Status: evidence ledger, 2026-08-21. This document adjudicates the competing
93.0/95.5/95.6 and 85.5/86.3/87.0 aggregates before any public correction.
Raw JSONLs remain unchanged.

## Panel structure

The comprehensive generation contains the same 57 in-domain prompts, configs,
temperatures, and token limits used for Qwen 0.5B and 3B, plus 15 separately
labeled out-of-domain controls.

- The 2025 panel contains GPT-4o and Gemini 2.5 Flash Lite.
- The 2026 panel contains Claude Haiku 4.5, Claude Sonnet 4.5, GPT-5, and
  Gemini 3.1 Pro. These judgments were routed through OpenRouter.
- Two earlier direct-Anthropic files contain 72/72 low-credit API errors and
  no valid judgments. They are failed attempts and are excluded.

All six included judge files contain byte-equivalent prompts and model
responses; presentation order varies by judge as designed.

## In-domain results

### 2025 panel

| Judge | Brie | Baseline | Tie | n | Ties-in | Decisive |
|---|---:|---:|---:|---:|---:|---:|
| GPT-4o | 52 | 4 | 1 | 57 | 91.2% | 92.9% (52/56) |
| Gemini 2.5 Flash Lite | 54 | 1 | 2 | 57 | 94.7% | 98.2% (54/55) |
| **Two-judge mean** | | | | | **93.0%** | **95.5%** |

The published **95.6%** is not the mean of the exact rates. It comes from
averaging the already rounded display values, `(92.9 + 98.2) / 2 = 95.55`,
then rounding again. The exact decisive mean is 95.5195%, which rounds once to
**95.5%**.

### 2026 panel

| Judge | Brie | Baseline | Tie | n | Ties-in | Decisive |
|---|---:|---:|---:|---:|---:|---:|
| Claude Haiku 4.5 | 50 | 7 | 0 | 57 | 87.7% | 87.7% |
| Claude Sonnet 4.5 | 46 | 11 | 0 | 57 | 80.7% | 80.7% |
| GPT-5 | 48 | 7 | 2 | 57 | 84.2% | 87.3% (48/55) |
| Gemini 3.1 Pro | 51 | 6 | 0 | 57 | 89.5% | 89.5% |
| **Four-model mean** | | | | | **85.5%** | **86.3%** |

The separate **87.0%** value in the evaluation summary is a three-lab
decisive mean: it first averages the two Anthropic models, then gives
Anthropic, OpenAI, and Google equal weight. It is reproducible, but it is not
the four-model mean used in the paper.

**Reporting rule:** use **93.0% (2025) → 85.5% (2026)** as the primary 7B
comparison because ties-in is the primary convention for the other Brie
architectures. Report **95.5% → 86.3%** as the decisive-verdict sensitivity.
Do not report 95.6% as an exact aggregate.

## Consensus terminology

Across the four 2026 judges, the 57 prompt-level vote patterns are:

| Vote pattern | Prompts |
|---|---:|
| 4 Brie | 39 |
| 3 Brie, 1 baseline | 8 |
| 2 Brie, 1 baseline, 1 tie | 2 |
| 2 Brie, 2 baseline | 4 |
| 1 Brie, 3 baseline | 3 |
| 4 baseline | 1 |

Therefore:

- **39/57 unanimous Brie** is correct.
- **47/57 strict Brie majority** is correct.
- **49/57 Brie plurality/preference after ties** includes the two 2–1–1
  prompts and must not be called a strict majority.

## Scaling-claim boundary

No one identical judge panel covers 0.5B, 3B, and 7B across both generations.
On the exact shared 2025 GPT-4o/Gemini panel, with ties included:

| Qwen size | Shared-panel mean |
|---|---:|
| 0.5B | 78.9% |
| 3B | 93.9% |
| 7B | 93.0% |

The 2025 matched panel therefore supports a large 0.5B→3B improvement but not
a strictly monotonic 3B→7B improvement. The conclusion is unchanged under the
decisive convention (80.4%, 96.4%, 95.5%).

On the exact shared 2026 Haiku/Sonnet/GPT-5 subset, 7B leads 3B, 84.2% to
80.1% ties-in. The full four-model 2026 panels also favor 7B, but use different
Gemini point releases (3 Pro for 3B; 3.1 Pro for 7B).

The defensible conclusion is therefore panel-dependent: 7B is strongest under
the available 2026 panel and its exact three-model overlap, but not under the
matched 2025 GPT/Gemini panel. “Monotonic at every Qwen scale” is too strong.

## Immutable source files

| Panel | SHA-256 | File |
|---|---|---|
| 2025 GPT-4o | `7166540ca2f7c908e24db5985edb5267a2ee96edaf7e580aa4023bf6f88fad77` | `exports/comprehensive_eval_7b_20260614_105859_judged_gpt_4o_20260614_045405.jsonl` |
| 2025 Gemini | `6ba213c04621a8251b4d6928ce8a43ce013c041d24e9dcfeb05b2f1bfc96f3c7` | `exports/comprehensive_eval_7b_20260614_105859_judged_gemini_2_5_flash_lite_20260614_045306.jsonl` |
| 2026 Haiku | `d187534a9ffdb36b41ce2464440b2127d1bcc8e50e471e776f086de45cf86e30` | `exports/comprehensive_eval_7b_20260614_105859_judged_anthropic_claude_haiku_4_5_20260615_225415.jsonl` |
| 2026 Sonnet | `625bb5e404b4a09a58d58bb987005c9ec2f79889671c6dc98e62432511f7b63e` | `exports/comprehensive_eval_7b_20260614_105859_judged_anthropic_claude_sonnet_4_5_20260615_225003.jsonl` |
| 2026 GPT-5 | `95ea2f37e14cc1e26d204b467ceea595e1df3eb10f8af642ac5c42929697239c` | `exports/comprehensive_eval_7b_20260614_105859_judged_openai_gpt_5_20260615_223044.jsonl` |
| 2026 Gemini | `b0d12ceed0b664f5dbc071c4dd52cb7da331fbddf2816b22f07419fbf5f57a23` | `exports/comprehensive_eval_7b_20260614_105859_judged_google_gemini_3_1_pro_preview_20260615_224233.jsonl` |
| Generated pairs | `4a980eea0d6818378c32affa9dde41243e7fc033e7a86a259385562ec16b5768` | `evaluation/brie-7b/comprehensive_eval_7b_20260614_105859.jsonl` |

## Scope boundary

This ledger adjudicates judge weighting, tie policy, prompt-level consensus,
and matched-panel scaling. It does not independently validate the paper's
length-confound analysis or qualitative judgment rationales.
