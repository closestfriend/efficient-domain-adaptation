# Brie Publication Remediation and Corrective Release Design

> **Status (2026-08-21): superseded by the completed provenance audit and
> bounded scope in `docs/PUBLIC_CLAIM_MAP.md`.** Do not execute this design's
> broader repository-consolidation assumptions. Any Anthropic-model API calls
> must use OpenRouter, never the direct Anthropic API.

Replacement execution plan:
`docs/superpowers/plans/2026-08-21-bounded-public-corrections.md`.

## Purpose

Restore consistency and traceability across the public Brie paper, public
release repository, and Hugging Face model cards without conflating the private
canonical research repository with the separate public Git history.

## Authority and release boundary

The raw JSONLs plus model/pass-specific provenance ledgers are the numeric
source of truth. The replacement bounded plan repaired
`compute_canonical_results.py` to encode that later adjudication.
`docs/PAPER_V5_ERRATA.md` records errors in the immutable v5 artifact.

Implementation may:

- edit local repository files;
- update public Hugging Face model cards after local verification;
- push a feature branch and open a draft GitHub pull request;
- create and populate an unpublished Zenodo draft.

Implementation must not:

- merge the GitHub pull request;
- publish the Zenodo draft;
- publish private models or datasets;
- add Qwen3, Qwen3.5, DPO, merged, or GGUF experiments to the paper's validated
  results;
- rewrite historical PDFs or replace existing Zenodo files.

GitHub merge and Zenodo publication each require separate final approval from
Hunter after reviewing the rendered corrective PDF and public-surface diff.

## Severity model

### Major corrections

1. Replace incorrect “Codex” attribution with the actual Anthropic Claude model
   identity wherever a public-facing document describes an evaluation judge.
2. Reconcile the Qwen 2.5 3B 2025 result. The primary uniform full-prompt
   figure is the 88.9% three-judge mean: full Opus 4 78.9%, GPT-4o 93.0%, and
   Gemini 2.5 Flash Lite 94.7%. The 90.5% expanded-panel mean is retained as a
   sensitivity result that adds partial Sonnet coverage (n=42).
3. Reserve 91.2% for GPT-4o ↔ Gemini pairwise agreement (52/57) unless a passage
   is explicitly describing the historical split-subset pooled result.
4. Correct model-card aggregates whose tie policy, sample size, or judge labels
   disagree with the canonical aggregator.

### Minor corrections

1. Add the public Qwen 2.5 7B adapter to model availability.
2. Change “Qwen 2.5 at two scales” to three scales: 0.5B, 3B, and 7B.
3. Change future work from scaling to 7B+ to scaling beyond 7B.
4. Update paper year/version labels and model-family cross-links where stale.

## Components

### 1. Canonical claim ledger

Generate a compact, reviewable table from the existing aggregator. Each
publishable claim must carry:

- model and base model;
- evaluation year/panel;
- judge model and provider;
- evaluated sample size;
- Brie/base/tie counts;
- ties-in and decisive rates;
- the approved headline convention;
- exact source JSONL path.

The ledger must explicitly explain the 2025 disjoint Claude subsets, the 7B
panel asymmetry, and the 7B decisive-rate convention. Public files consume
claims from this ledger; they do not invent new arithmetic.

### 2. GitHub public surfaces

Correct current public-facing sources, including at minimum:

- `README.md`;
- `EVALUATION_BRIE_3B.md`;
- current model-card source files;
- `docs/general/EVALUATION_FRAMEWORK.md`;
- `docs/PAPER_DRAFT_v5.md`, used as the base for the corrective manuscript;
- `AGENTS.md`, `CLAUDE.md`, `LANDSCAPE.md`, and
  `docs/PAPER_V5_ERRATA.md`.

Historical drafts, archived release blocks, social copy, and quoted prior
abstracts remain intact when their historical status is material. They receive
a prominent superseded notice or are moved behind an archival label; their
old numbers must not look current in repository navigation.

### 3. Hugging Face model cards

Audit and update these public repositories:

- `closestfriend/brie-v2-3b`;
- `closestfriend/brie-v2-7b`;
- `closestfriend/brie-llama-3b`;
- `closestfriend/brie-qwen2.5-0.5b`;
- `closestfriend/brie-v3-qwen3-0.6b`;
- `closestfriend/brie-v2-qwen2.5-3b`.

Each card must identify whether the repository is an adapter or merged
full-weight distribution, name the correct base model, use canonical
judge/provider labels, state sample sizes and aggregate conventions, link the
stable concept DOI, and distinguish published results from experimental
comparisons.

The canonical published Qwen 3B adapter is `closestfriend/brie-v2-3b`.
`closestfriend/brie-v2-qwen2.5-3b` must be labeled as the later full-weight
distribution produced by merging that adapter into its base model. It must not
present the packaging step as a separate evaluation result.

Before upload, save the current remote cards locally as recoverable snapshots.
After upload, download every card again and compare it with the intended
content.

### 4. Corrective manuscript and figures

Create a new manuscript source derived from v5 rather than overwriting the
published v5 source. It must:

- retain a transparent note describing the incomplete propagation in v5;
- apply 88.9% consistently wherever the uniform full-prompt Qwen 3B 2025
  aggregate is intended, and label 90.5% explicitly as the expanded-panel
  sensitivity result with Sonnet n=42;
- preserve 91.2% only in its two clearly labeled historical/agreement roles;
- correct provider attribution and Llama judge labels;
- make tie handling explicit in every headline table;
- add Qwen 7B to model availability;
- repair the two residual pre-7B passages;
- avoid claiming judge-generation differences prove that newer judges are
  intrinsically “stronger” unless phrased as an inference or hypothesis.

Regenerate every figure containing affected values. Figure-generation inputs
must come from the canonical ledger or constants validated against it. Captions
must match the rendered data.

### 5. Verification

Run four independent verification layers:

1. **Claim scan:** no unexplained Codex judge labels, unqualified 90.5%
   aggregates, or 91.2% headline win-rate claims remain on current public
   surfaces.
2. **Data audit:** regenerate canonical results from pinned raw JSONLs and
   compare all manuscript/model-card values.
3. **Artifact audit:** render the complete PDF, inspect every page, and verify
   figures, captions, tables, pagination, links, and PDF metadata.
4. **Remote audit:** re-fetch GitHub/Hugging Face content and the staged Zenodo
   record to verify that remote state matches reviewed local artifacts.

Any discrepancy blocks release staging or public updates until resolved.

## Publication flow

1. Commit reviewed local corrections on `docs/publication-remediation-v6`.
2. Push the branch and open a draft pull request against `main`.
3. Update Hugging Face cards from verified local sources and immediately
   perform a remote read-back audit.
4. Create a new version from Zenodo record 20723617, upload the corrective PDF,
   set corrective-release metadata, and leave it unpublished.
5. Deliver a review packet containing the draft PR, Hugging Face diff summary,
   rendered PDF, checksum, and Zenodo draft URL.
6. Wait for separate authorization before merging GitHub or publishing Zenodo.

## Recovery and audit trail

- Existing Zenodo versions are immutable and remain accessible.
- Hugging Face card snapshots are retained locally so card changes are
  reversible.
- The feature branch and draft PR isolate GitHub changes from `main`.
- The Zenodo draft can be discarded before publication.
- The errata remains in the repository after a corrective release so the
  history of the error and correction is explicit.

## Success criteria

The remediation is ready for final review when:

1. every current numerical claim traces to the canonical ledger;
2. every judge is attributed to the correct model and provider;
3. GitHub and Hugging Face current surfaces agree with one another;
4. the corrective PDF has no numerical, attribution, figure, or layout
   discrepancies;
5. the draft PR is open but unmerged;
6. the Zenodo version is staged but unpublished;
7. no experimental/private model is promoted as a validated paper result.
