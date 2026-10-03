# Brie Public Claim Map

Status: audited 2026-08-21. This is the release-facing map derived from the
four model-specific provenance ledgers. Raw JSONLs and those ledgers remain the
evidence authority.

## Repository roles

| Location | Visibility | Role | Decision |
|---|---|---|---|
| Local `brie-domain-adaptation` / `closestfriend/brie-domain-adaptation` | Private GitHub repository | Canonical research home: training, raw evaluation, paper, release work | Keeper; do not replace with an older public history |
| `closestfriend/efficient-domain-adaptation` | Public GitHub repository | Public code/method release linked from paper v5 | Maintain as a bounded release mirror; correct claims and clearly identify its role |
| Hugging Face `closestfriend/*brie*` repositories | Public | Model artifacts and model cards | Correct cards in place after saving exact snapshots |
| Zenodo concept DOI `10.5281/zenodo.17657737` | Public, versioned | Publication record | Preserve v5; publish a new version only from a fully reviewed manuscript |

The private/public split explains why the public repository is not the
canonical research home. Making the private keeper public, replacing Git
history, or merging the two repositories is outside this correction's scope.

## Approved result constructions

Primary rates use Brie wins divided by all assigned prompts, retaining ties in
the denominator. Deviations and invalid outputs are labeled explicitly.

| Model/panel | Primary | Sensitivity or historical context |
|---|---|---|
| Qwen 0.5B, 2025 | **67.8%** uniform full-prompt mean: Opus 4, GPT-4o, Gemini 2.5; n=57 each | **69.9%** expanded four-model mean with Sonnet n=42; **71.9%** historical split-Claude source |
| Qwen 3B, 2025 | **88.9%** uniform full-prompt mean: Opus 4, GPT-4o, Gemini 2.5; n=57 each | **90.5%** expanded four-model mean with Sonnet n=42; **91.2%** historical split-Claude pool |
| Qwen 3B, 2026 | **78.9%** four-model ties-in mean | Individual range 71.9–87.7% |
| Llama 3B, 2025 | **80.1%** expanded four-model mean | Unequal coverage: Sonnet n=42, Opus n=15; no uniform full-prompt Anthropic pass exists |
| Llama 3B, 2026 | **64.5%** conservative all-attempts mean | **64.7%** valid-verdict sensitivity after excluding one invalid Sonnet output |
| Qwen 7B, 2025 | **93.0%** two-model ties-in mean | **95.5%** decisive mean; published 95.6% is a double-rounding artifact |
| Qwen 7B, 2026 | **85.5%** four-model ties-in mean | **86.3%** decisive mean; **87.0%** is a separately labeled three-lab weighted mean |

Detailed counts, hashes, and lineage:

- `docs/QWEN_0_5B_JUDGE_PROVENANCE.md`
- `docs/QWEN_3B_2025_JUDGE_PROVENANCE.md`
- `docs/LLAMA_3B_JUDGE_PROVENANCE.md`
- `docs/QWEN_7B_JUDGE_PROVENANCE.md`

## Claim decisions

| Claim | Disposition | Release wording |
|---|---|---|
| Qwen 3B remains preferred across both judge generations | Retain with panel labels | State the exact 88.9%/90.5% 2025 constructions and 78.9% 2026 result |
| Llama preferences decline under the 2026 panel | Retain as an observed panel difference | Use 80.1% → 64.5%; avoid claiming newer judges are intrinsically stronger without independent evidence |
| 7B is strongest in 2026 | Qualify | 7B leads 3B on the exact Haiku/Sonnet/GPT-5 overlap (84.2% vs 80.1%) and on the available full panels, which use different Gemini point releases |
| Performance rises monotonically 0.5B → 3B → 7B | Withdraw as universal claim | The matched 2025 GPT/Gemini means are 78.9%, 93.9%, and 93.0%; describe scaling as panel-dependent |
| 49/57 prompts have a 7B Brie majority | Correct terminology | 47/57 strict majority; 49/57 Brie plurality after ties; 39/57 unanimous |
| No catastrophic forgetting | Qualify | “No evidence of catastrophic forgetting on the n=15 controls”; do not present a small LLM-judge panel as proof of absence |
| Judge generations prove temporal robustness or regression | Qualify | Describe changed preferences on byte-identical outputs; causal explanations about judge capability are hypotheses |
| 91.2% is a multi-judge win rate | Restrict | Use only for GPT-4o ↔ Gemini agreement or the explicitly historical split-Claude pool |
| Anthropic judges are “Codex” models | Prohibit | Use the actual Claude model and Anthropic provider; current live HF read-back contains no remaining Codex/Claude swap |
| Experimental Qwen3/DPO/GGUF results extend the paper | Exclude | Keep experimental and private artifacts outside validated paper claims |

## Current public-surface audit

Read-only checks on 2026-08-21 found:

| Surface | Material drift |
|---|---|
| Zenodo v5 PDF / local v5 source | Mixed Qwen 3B constructions; 0.5B 71.9% mislabeled as four-judge; 7B decisive-only headlines and 95.6% double rounding; overstrong monotonic and consensus wording |
| Public `efficient-domain-adaptation` main | Treats the full Opus supplement as a duplicate mixed-Claude rerun; uses 77.0% for 0.5B and 80.7%/64.7% for Llama; omits the complete 7B evidence |
| HF `brie-v2-3b` | Uses the original 91.2% split pool as the main 2025 summary; cross-model table carries 77.0% and 64.7%; categorical no-forgetting language |
| HF `brie-v2-7b` | Uses 95.6%/86.3% without a ties-in primary; categorical no-forgetting and scaling-confirmed wording; 49/57 consensus wording needs correction |
| HF `brie-llama-3b` | Uses the three-source 80.7% and valid-only 64.7% as headlines |
| HF `brie-qwen2.5-0.5b` | Uses parser-exclusion 73.2%/77.0%; omits the full Opus panel construction |
| HF `brie-v2-qwen2.5-3b` | Later full-weight distribution made by merging the canonical evaluated adapter into its base; it needs a lineage notice and must not present its packaging as a separate evaluation |
| HF `brie-v3-qwen3-0.6b` | No audited headline collision found; retain experimental status and avoid unrelated rewriting |

## Bounded correction scope

### Required

1. Make the aggregator reproduce all four ledgers, including pass identity,
   assigned/valid/decisive denominators, tie policy, and lab-vs-model weighting.
2. Add automated claim checks for attribution, aggregate labels, 7B rounding,
   consensus terminology, and categorical scaling/no-forgetting language.
3. Correct the private canonical repository's current entry points and keep
   historical manuscripts/social drafts behind explicit superseded notices.
4. Prepare a small public-repository PR for `efficient-domain-adaptation` that
   corrects release-facing docs without importing the private research tree or
   rewriting its separate history.
5. Snapshot the live HF cards; replace the four overlong published-family cards
   with concise ledger-backed candidates, and add only lineage/status notices
   to the later merged and experimental cards.
6. Build v6 from v5 as a new source/PDF, regenerate affected figures, and
   perform page-by-page visual and numeric verification.

### Explicitly outside scope

- merging the private canonical and public release repositories;
- changing repository visibility or rewriting Git history;
- deleting backups, older generators, raw evaluations, or historical PDFs;
- publishing experimental model weights or private data;
- rerunning LLM judges merely to seek a more favorable aggregate;
- using the direct Anthropic API. Any future Anthropic-model call must use
  OpenRouter.

## Safe publication order

1. Repair and test the local aggregator and current-doc audit.
2. Produce reviewed public GitHub and Hugging Face snapshots/diffs.
3. Generate and visually verify the v6 manuscript/PDF.
4. Apply reversible HF card corrections and verify remote read-back.
5. Open, but do not merge, the public release-repository PR.
6. Stage, but do not publish, a new Zenodo version.
7. Merge/publish only after separate review of the final packet.

This order prevents the paper, cards, and public repository from being updated
from different arithmetic while keeping every public mutation recoverable.
