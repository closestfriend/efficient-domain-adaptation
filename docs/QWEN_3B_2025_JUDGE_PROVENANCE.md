# Qwen 2.5 3B — 2025 Judge Provenance

Status: evidence ledger, 2026-08-21. This document resolves the provenance of
the October 2025 Claude evaluation files before any further public correction.
It does not modify the raw JSONLs or select a new Zenodo release.

## Finding

The two Claude files are not interchangeable first and second passes by the
same mixed judge pool.

1. The original corrected file contains two judges on disjoint prompt subsets:
   Claude 3.5 Sonnet on 42 prompts and Claude Opus 4 on 15 prompts.
2. The October 21 file is a supplementary full 57-prompt Claude Opus 4 run.
3. The October 21 file misleadingly retains the original file's mixed
   `judge_model` values because `judge_existing_outputs.py` copies each input
   record with `**comp` and overwrites `judgment`, `presentation_order`, and
   `winner`, but not `judge_model`.

The later “original pass versus re-judge by the same Claude pool” explanation
is therefore historically and technically inaccurate.

## Immutable source files

| Role | File | SHA-256 |
|---|---|---|
| Original split-subset Claude evaluation | `exports/comprehensive_eval_3b_final_20251018_175044_CORRECTED.jsonl` | `61044fa18ea1c4b2c53782d7d609b76cdcb142243234d4e6246cc55bdd0bf6f2` |
| Full Opus 4 supplement | `exports/comprehensive_eval_3b_final_20251018_175044_CORRECTED_judged_20251021_203743.jsonl` | `2fba4558d976c59233e56135dc6c38612e89377bda0b9d9e64ec65d81ee987f5` |
| GPT-4o full pass | `exports/comprehensive_eval_3b_final_20251018_175044_CORRECTED_judged_gpt_4o_20251021_182842.jsonl` | `dca6a1596da2eade42dcd12ecccea103258c699937c41f2f39cbc312eb3c6740` |
| Gemini 2.5 Flash Lite full pass | `exports/comprehensive_eval_3b_final_20251018_175044_CORRECTED_judged_gemini_2_5_flash_lite_20251021_182943.jsonl` | `e0ec393ca22f342ca2360d4ec23adb461560d9bc5360e3fa2e0fdc507b1ff527` |

The original and full-Opus files contain byte-identical prompts, baseline
responses, Brie responses, generation settings, and configuration identifiers
row-for-row. Only judgment-related fields differ.

## Contemporaneous Git evidence

The public `efficient-domain-adaptation` Git lineage records the intended
evaluation design:

- `f5422c1b3b6972ff9df24db27ea8e9e88ae88519` (2025-10-18) added the
  corrected split-subset Claude result and reported its pooled 52/57 result.
- `8356ec3399daa3c155fa40844d81cb6b0f919905` (2025-10-21) added full GPT-4o
  and Gemini passes.
- `1c6f5755e71e2a6e55f614795c3a2f6cd467558d` (2025-10-21) states “Ran
  full 57-prompt comprehensive eval through Claude Opus 4” and “Add complete
  4-judge cross-validation with Claude Opus 4.” It adds the `_203743` file as
  `opus`, while filtering the original file to its 42 Sonnet rows.

The exact shell command was not recovered. The effective use of
`judge_existing_outputs.py ... --model opus` is an inference; the full-Opus
intent is direct commit evidence.

## Pass-level results

All rates below keep ties in the denominator unless explicitly labeled
decisive.

| Judge/source | Brie | Baseline | Tie | n | Brie rate |
|---|---:|---:|---:|---:|---:|
| Claude 3.5 Sonnet, original subset | 40 | 2 | 0 | 42 | 95.2% |
| Claude Opus 4, original subset | 12 | 3 | 0 | 15 | 80.0% |
| Original split-subset pool | 52 | 5 | 0 | 57 | 91.2% |
| Claude Opus 4, full supplement | 45 | 11 | 1 | 57 | 78.9% |
| GPT-4o, full pass | 53 | 1 | 3 | 57 | 93.0% |
| Gemini 2.5 Flash Lite, full pass | 54 | 3 | 0 | 57 | 94.7% |

The full Opus decisive rate is 45/56 = 80.4%. Do not mix this convention with
the ties-in rates in the same aggregate.

## Row-level stability

The reproducible audit is `scripts/audit_claude_passes.py`; its focused tests
are `tests/test_audit_claude_passes.py`.

| Comparison | Count |
|---|---:|
| Same verdict | 48/57 |
| Changed verdict | 9/57 |
| Same physical presentation order | 28/57 |
| Changed physical presentation order | 29/57 |
| Same order, changed verdict | 3 |
| Changed order, changed verdict | 6 |

Verdict transitions:

| Transition | Count |
|---|---:|
| Brie → Brie | 44 |
| Brie → baseline | 7 |
| Brie → tie | 1 |
| Baseline → baseline | 4 |
| Baseline → Brie | 1 |

Physical first-position wins were 29/57 in the original split-subset file and
31/56 decisive judgments in the full Opus file. This is not evidence of a
large overall first-position preference. Changed order is associated with 6
of the 9 changed verdicts, but the sample is too small and the evaluation was
not designed to estimate an order effect from paired reruns.

All stored winners in both files agree with the explicit `Winner: A/B/Tie`
token in the judgment text. The aggregate difference is not caused by the
previous winner-parser bug.

## What the three headline aggregates mean

| Value | Exact construction | Defensible label | Limitation |
|---:|---|---|---|
| 90.5% | Mean of Sonnet subset 40/42, full Opus 45/57, GPT-4o 53/57, Gemini 54/57 | Four-model expanded-panel mean | Sonnet covers only 42 prompts; panel coverage is uneven |
| 88.9% | Mean of full Opus 45/57, GPT-4o 53/57, Gemini 54/57 | Uniform full-prompt three-judge mean | Omits the partial Sonnet judge |
| 93.0% | Mean of the mixed split-subset Claude pool 52/57, GPT-4o 53/57, Gemini 54/57 | Three-source mean | The Claude source combines two judge models and is not one judge |

The 91.2% value has two separate, coincidentally identical meanings:

- pooled Brie preference across the original disjoint Claude subsets (52/57);
- GPT-4o ↔ Gemini pairwise verdict agreement (52/57).

Neither meaning should be labeled a uniform multi-judge win rate.

## Recommended reporting rule

Use **88.9%** as the primary 2025 comparison when the claim requires every
included judge to have evaluated all 57 prompts. Report **90.5%** as an
expanded-panel sensitivity result that additionally includes the partial
Sonnet judge (n=42). Preserve **91.2%** only with its exact pooled-result or
pairwise-agreement label.

This rule retains all contemporaneous evidence and avoids retrospectively
declaring either Claude file a replacement for the other. It also explains why
90.5% and 88.9% can both be valid when labeled correctly.

Do not use 93.0% as a headline “judge mean.” It is reproducible as a
three-source summary, but its composite Claude input obscures judge identity
and unequal coverage.

## Remaining scope

This ledger adjudicates Qwen 2.5 3B's 2025 Claude provenance only. It does not
yet resolve Llama aggregate differences, 0.5B comprehensive versus in-domain
reporting, or tie-policy differences in the 7B headline. Those should receive
separate provenance ledgers before a corrective public release.
