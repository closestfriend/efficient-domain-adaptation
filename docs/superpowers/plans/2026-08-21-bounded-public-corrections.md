# Brie Bounded Public Corrections — Execution Plan

Status: active, 2026-08-21.

Goal: generate every release-facing claim from the adjudicated raw evidence,
prepare minimal corrections for the private canonical repo, public release
mirror, Hugging Face cards, and a new manuscript, then stage reversible public
changes for review.

Authority: `docs/PUBLIC_CLAIM_MAP.md` and the four model-specific provenance
ledgers. `compute_canonical_results.py` encodes those adjudications; it is not
an independent source of truth.

Constraints:

- Do not merge the private and public Git histories or change visibility.
- Do not delete or rewrite historical artifacts.
- Do not publish a Zenodo version or merge a public PR without separate final
  approval.
- Snapshot every remote model card before mutation and verify it after upload.
- Route any Anthropic-model calls through OpenRouter. Direct Anthropic API use
  is prohibited. No model calls are expected for this plan.

## Task 1 — Rebuild the numeric authority

- [x] Add tests for pass identity, assigned/valid/decisive denominators,
  semantic no-preference handling, model-vs-lab weighting, and every approved
  headline in `docs/PUBLIC_CLAIM_MAP.md`.
- [x] Replace the stale duplicate-pass logic in `compute_canonical_results.py`
  with explicit pass manifests and labels.
- [x] Generate `docs/PUBLIC_CLAIM_LEDGER.md` from the repaired aggregator.
- [x] Verify generated counts against all four provenance ledgers and commit.

## Task 2 — Audit and correct the private canonical entry points

- [x] Implement `scripts/audit_public_claims.py` and focused tests.
- [x] Correct current README/evaluation/model-card sources and archive notices;
  leave historical manuscript and social text intact behind clear banners.
- [x] Ensure the current entry points link v5, the stable concept DOI, all four
  published adapters, the errata, and the public release mirror.
- [x] Run the complete claim scan and commit.

## Task 3 — Prepare the public release-mirror correction

- [x] Snapshot `closestfriend/efficient-domain-adaptation` main at `870de4c`
  in an isolated clone.
- [x] Replace the overlong README with a bounded public-mirror entry point,
  repair the locally reproducible 2025 aggregator/ledger, and banner stale
  model/evaluation pages as historical snapshots.
- [x] Do not import private experiments, raw backups, or the private repo's Git
  history.
- [x] Pass the focused public contract tests and commit locally as `e660787`;
  defer push/draft PR until the review packet is numerically clean.

## Task 4 — Prepare Hugging Face card corrections

- [x] Save the six audited cards and SHA-256 manifest. Five are byte-identical;
  the manifest records the upstream and newline-normalized hashes for the one
  source blob without a terminal newline.
- [x] Replace the four overlong published-family cards with concise,
  ledger-backed release candidates derived from the snapshots.
- [x] Add lineage/status notices only to the later merged distribution and
  experimental cards unless a current claim conflicts with the ledger.
- [x] Validate front matter, usage instructions, DOI links, counts, labels, and
  forbidden wording; commit sources and snapshots before upload.

## Task 5 — Build the corrective manuscript

- [x] Create `docs/PAPER_DRAFT_v6.md` from v5 without modifying the published
  v5 source or PDF.
- [x] Apply every result and wording decision in `docs/PUBLIC_CLAIM_MAP.md`.
- [x] Regenerate all affected tables, captions, and figures from verified
  inputs; explicitly state tie and panel conventions.
- [x] Render the 36-page PDF and inspect every page, link, table, figure, and
  metadata field. Final SHA-256: `f855ad441b8e0898c708462b08694c8a7eb4c590d42226e0963050a66b3a86c3`.

## Task 6 — Release-candidate verification

- [x] Run unit tests, claim scans, Markdown checks, PDF text extraction checks,
  and `git diff --check`.
- [x] Compare private docs, public-mirror patch, HF card sources, manuscript,
  and figures against the same generated claim ledger.
- [x] Assemble a review packet with local commits, diffs, rendered PDF, hashes,
  and a list of intended remote mutations.

## Task 7 — Reversible public staging

- [ ] Upload verified HF cards and immediately read them back; restore from
  snapshots if any mismatch appears.
- [ ] Push the public-mirror branch and open a draft PR; do not merge.
- [ ] Create and populate an unpublished Zenodo version only after the PDF and
  metadata are approved for staging; do not publish.
- [ ] Request separate authorization for PR merge and Zenodo publication.

Completion requires all prepared and remote surfaces to agree with the claim
ledger. Near-completion, a successful upload, or an existing green light does
not waive the final merge/publication approvals.
