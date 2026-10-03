# Brie v6 Publication Review Packet

Prepared: 2026-08-21
Status: local release candidate; no public mutations performed

This packet is the approval boundary between the completed local remediation
and any change to Hugging Face, GitHub, or Zenodo. Numeric authority remains
`docs/PUBLIC_CLAIM_MAP.md` plus the four model provenance ledgers; the generated
view is `docs/PUBLIC_CLAIM_LEDGER.md`.

## 1. Canonical scope and repository roles

- Private research home and keeper: `closestfriend/brie-domain-adaptation`.
- Public method/release mirror: `closestfriend/efficient-domain-adaptation`.
- The two repositories retain separate histories and visibility. No merge or
  history transplant is proposed.
- Machine-wide provenance review found no more evolved competing claim ledger.
  The external backup is an older subset. `~/brie7b-test` contains unique GGUF
  and deployment utilities and is not a deletion candidate. The nested
  `external/EQ-Bench/.git` remains a tooling risk but is outside this release.

## 2. Numeric release contract

Primary rates retain ties and divide Brie wins by assigned prompts.

| Model and panel | Primary result | Separately labeled sensitivity |
|---|---:|---:|
| Qwen 2.5 0.5B, 2025 | 67.8% | 69.9% expanded; 71.9% historical split-source |
| Qwen 2.5 3B, 2025 | 88.9% | 90.5% expanded; 91.2% historical split-source |
| Qwen 2.5 3B, 2026 | 78.9% | — |
| Llama 3.2 3B, 2025 | 80.1%, unequal coverage disclosed | — |
| Llama 3.2 3B, 2026 | 64.5% | 64.7% valid-verdict |
| Qwen 2.5 7B, 2025 | 93.0% | 95.5% decisive |
| Qwen 2.5 7B, 2026 | 85.5% | 86.3% decisive; 87.0% lab-weighted decisive |

The Qwen 7B four-model 2026 panel has 39/57 unanimous Brie verdicts, 47/57
strict Brie majorities, and 49/57 Brie pluralities after ties. Scaling is
panel-dependent: the matched 2025 GPT-4o/Gemini panel is 78.9%, 93.9%, and
93.0% for Qwen 0.5B, 3B, and 7B; the exact shared 2026 Haiku/Sonnet/GPT-5
subset is 80.1% for 3B and 84.2% for 7B.

## 3. Model-lineage decisions

- `closestfriend/brie-v2-3b` is the evaluated Qwen 2.5 3B adapter release.
- `closestfriend/brie-v2-qwen2.5-3b` is a later full-weight distribution made
  by merging that adapter into `Qwen/Qwen2.5-3B-Instruct`; it is not a separate
  evaluation result.
- `closestfriend/brie-qwen2.5-0.5b` is the published lightweight Qwen 2.5
  adapter, based on `Qwen/Qwen2.5-0.5B-Instruct`.
- `closestfriend/brie-v3-qwen3-0.6b` is a separate experimental adapter whose
  live `adapter_config.json` identifies `Qwen/Qwen3-0.6B` as its base. It does
  not inherit the Qwen 2.5 0.5B result.

## 4. Local release candidates

### Private canonical repository

Branch: `docs/publication-remediation-v6`

Base: `0b5a2a5`

Manuscript commit: `3eed0e0` (`docs: build reconciled v6 manuscript`)

The branch contains the provenance ledgers, generated claim ledger, repaired
aggregator, claim scanner, current-entry-point corrections, exact live-card
snapshots, six card candidates, v6 manuscript source, generated figures, PDF,
and release contracts. The main checkout remains unchanged.

### Public release mirror

Local isolated clone: `/private/tmp/brie-public-remediation.MjdB2h/efficient-domain-adaptation`

Branch: `docs/provenance-corrections-v6`

Base: `870de4c`

Commit: `e660787` (`docs: reconcile public release claims`)

The public patch reports only results reproducible from data present in that
repository: Qwen 3B 88.9% primary / 90.5% expanded, Llama 3B 80.1%, and Qwen
0.5B 67.8% primary. It does not import private 2026 or 7B evidence.

### Hugging Face

Recovery snapshots and revisions are pinned in
`docs/huggingface-card-snapshots/2026-08-21/MANIFEST.md`. Candidate cards are:

- `huggingface-cards/brie-v2-3b.md`
- `huggingface-cards/brie-v2-7b.md`
- `huggingface-cards/brie-llama-3b.md`
- `huggingface-cards/brie-qwen2.5-0.5b.md`
- `huggingface-cards/brie-v2-qwen2.5-3b.md`
- `huggingface-cards/brie-v3-qwen3-0.6b.md`

### Manuscript and PDF

| Artifact | SHA-256 |
|---|---|
| Immutable published `docs/PAPER_DRAFT_v5.md` | `90fb8aa9efcdf8ffe87be64fd985f585d8317f814243ac0c5b26bed6ea091b32` |
| `docs/PAPER_DRAFT_v6.md` (2026-10-02, adds §7 Corrections) | `924986882a9e7efc5efbe0b4b7b01ac66cbe765ce388ac11fb95530ee119c78f` |
| `docs/karman-2026-small-data-domain-adaptation-v6.pdf` (2026-10-02 rebuild) | `a4cdc6d19f4c90329e404d6359e6e6483d4f450a7dc13cdceb7283696d742230` |

The PDF is 39 US-letter pages, 289,179 bytes, produced by WeasyPrint 67.0.
The 2026-10-02 revision adds Section 7 (corrections to the training-procedure
record: checkpoint provenance, data composition and validation leakage,
duplication, evaluation-set structure with Wilson intervals, judge-label
limitation, and the one adverse 0.5B Opus pass named in text), renumbers the
Conclusion to Section 8, and propagates the same facts to the six card
candidates and `PAPER_V5_ERRATA.md`. Prior-sha artifacts (36 pages,
`c0e551ce…`/`f855ad44…`) are superseded. The §7 text was verified present in
the rebuilt PDF by extraction; figure pages are unchanged from the inspected
2026-08-21 build.

## 5. Verification evidence

Run after the final PDF rebuild on 2026-08-21:

```text
python3.14 -m pytest tests/test_paper_v6.py tests/test_huggingface_cards.py \
  tests/test_audit_public_claims.py tests/test_compute_canonical_results.py \
  tests/test_audit_claude_passes.py -q
33 passed in 0.15s

python3.14 scripts/audit_public_claims.py docs/PAPER_DRAFT_v6.md \
  huggingface-cards/*.md
exit 0

git diff --check
exit 0
```

The isolated public-mirror contract suite also reports `4 passed in 0.05s`.
PDF text extraction, required claims, figure values and references, v5 source
immutability, card front matter, bases, licenses, DOI links, forbidden wording,
and snapshot integrity are covered by the focused tests.

No Anthropic API was called during this remediation. If future Anthropic model
calls become necessary, they must be routed through OpenRouter.

## 6. Intended remote mutations and approval gates

Nothing below has been performed.

1. Upload the six reviewed Hugging Face `README.md` candidates, then immediately
   download each live card and compare it with the candidate. Restore the pinned
   snapshot if any read-back differs.
2. Push `docs/provenance-corrections-v6` to the public mirror and open a draft
   pull request. Do not merge it.
3. After explicit PDF and metadata approval, create a new unpublished Zenodo
   version from the concept DOI, upload the v6 PDF, and verify the draft record.
   Do not publish it.
4. Request separate authorization before merging the public pull request or
   publishing the Zenodo version.

The safest order is review → Hugging Face read-back cycle → draft GitHub PR →
unpublished Zenodo draft → final comparison → separate merge/publication
approval.
