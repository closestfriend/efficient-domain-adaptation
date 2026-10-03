# Brie Publication Remediation and Corrective Release Implementation Plan

> **SUPERSEDED 2026-08-21. Do not execute Tasks 1–8 as written.** The completed
> machine-wide and model-level provenance audit changed the numeric authority,
> public-repository boundary, and correction scope. Use
> `docs/PUBLIC_CLAIM_MAP.md` and write a replacement bounded execution plan.
> Any Anthropic-model API calls must be routed through OpenRouter; direct
> Anthropic API calls are prohibited.

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Reconcile every current public Brie claim with pinned evaluation data, correct judge attribution across GitHub and Hugging Face, and prepare an unpublished corrective Zenodo release for final human review.

**Architecture:** `compute_canonical_results.py` and its pinned JSONLs form the numeric authority. A generated claim ledger feeds reviewed repository copy, model-card snapshots, manuscript tables, and figure inputs; verification scans and remote read-back checks prevent drift between surfaces. GitHub changes remain isolated in a draft PR, Hugging Face card originals remain recoverable, and Zenodo remains an unpublished draft.

**Tech Stack:** Python 3.14, Markdown, JSONL, Hugging Face CLI, Git/GitHub CLI, WeasyPrint, Poppler, Zenodo REST API

**Spec:** `docs/superpowers/specs/2026-08-20-publication-remediation-v6-design.md`

## Global Constraints

- `compute_canonical_results.py` and its pinned raw JSONLs are the numeric source of truth.
- Qwen 2.5 3B's uniform full-prompt 2025 mean is 88.9%; 90.5% is the expanded-panel sensitivity result including Sonnet n=42; 91.2% is pairwise GPT-4o ↔ Gemini agreement unless explicitly labeled as the historical split-subset pooled result.
- Every judge must be named as the actual model and provider; Anthropic Claude judges must never be labeled Codex.
- Do not promote private or experimental Qwen3, Qwen3.5, DPO, merged, GGUF, or HF Jobs artifacts as validated paper results.
- Do not merge the GitHub pull request or publish the Zenodo draft without separate final user approval.
- Save remote Hugging Face card snapshots before updating cards and verify every remote card after upload.
- Preserve old Zenodo records and historical manuscript text; label superseded material rather than silently erasing history.

---

### Task 1: Canonical claim ledger and automated consistency audit

**Files:**
- Modify: `compute_canonical_results.py`
- Create: `docs/PUBLIC_CLAIM_LEDGER.md`
- Create: `scripts/audit_public_claims.py`
- Test: `tests/test_audit_public_claims.py`

**Interfaces:**
- Consumes: pinned `PINS` entries and JSONL parsing helpers from `compute_canonical_results.py`
- Produces: `docs/PUBLIC_CLAIM_LEDGER.md`; `audit_paths(paths: list[Path]) -> list[Finding]`; CLI exit 0 for clean current surfaces and exit 1 for prohibited current claims

- [ ] **Step 1: Write the failing audit tests**

Create fixtures in `tests/test_audit_public_claims.py` that prove the audit flags:

```python
from pathlib import Path
from scripts.audit_public_claims import audit_paths


def test_flags_codex_as_anthropic_judge(tmp_path: Path):
    p = tmp_path / "README.md"
    p.write_text("Codex Haiku 4.5 judged the model", encoding="utf-8")
    assert any(f.code == "judge-attribution" for f in audit_paths([p]))


def test_flags_unqualified_superseded_qwen_average(tmp_path: Path):
    p = tmp_path / "README.md"
    p.write_text("Qwen 3B achieved a 90.5% 2025 average", encoding="utf-8")
    assert any(f.code == "superseded-qwen-aggregate" for f in audit_paths([p]))


def test_allows_explicit_historical_context(tmp_path: Path):
    p = tmp_path / "ERRATA.md"
    p.write_text("Historical v4 claim (superseded): 90.5%", encoding="utf-8")
    assert audit_paths([p]) == []
```

- [ ] **Step 2: Run the focused tests and verify failure**

Run: `venv/bin/python3.14 -m pytest tests/test_audit_public_claims.py -v`

Expected: FAIL because `scripts.audit_public_claims` does not exist.

- [ ] **Step 3: Extend the aggregator and implement the audit**

Add a deterministic claim-ledger renderer to `compute_canonical_results.py` that emits model, year, judge, provider, counts, sample size, ties-in rate, decisive rate, approved headline convention, and source path. Implement `scripts/audit_public_claims.py` with a `Finding` dataclass and explicit allow-list markers such as `historical`, `superseded`, `errata`, and quoted Appendix C context.

- [ ] **Step 4: Generate the ledger and run tests**

Run:

```bash
venv/bin/python3.14 compute_canonical_results.py
venv/bin/python3.14 -m pytest tests/test_audit_public_claims.py -v
```

Expected: ledger generation completes; all focused tests pass.

- [ ] **Step 5: Commit the ledger and audit**

```bash
git add -- compute_canonical_results.py docs/CANONICAL_RESULTS.md docs/PUBLIC_CLAIM_LEDGER.md scripts/audit_public_claims.py tests/test_audit_public_claims.py
git commit -m "test: make public Brie claims auditable"
```

---

### Task 2: Reconcile current GitHub-facing documentation

**Files:**
- Modify: `README.md`
- Modify: `EVALUATION_BRIE_3B.md`
- Modify: `docs/general/EVALUATION_FRAMEWORK.md`
- Modify: `MODEL_CARD_3B.md`
- Modify: `AGENTS.md`
- Modify: `CLAUDE.md`
- Create: `LANDSCAPE.md`
- Create: `docs/PAPER_V5_ERRATA.md`
- Create: `docs/archive/README.md`
- Test: `tests/test_audit_public_claims.py`

**Interfaces:**
- Consumes: approved values and terminology from `docs/PUBLIC_CLAIM_LEDGER.md`
- Produces: current repository entry points that agree on model lineage, judge attribution, and canonical rates

- [ ] **Step 1: Add repository-current-surface tests**

Extend `tests/test_audit_public_claims.py` to audit the exact current file list and assert required text:

```python
CURRENT = [
    Path("README.md"),
    Path("EVALUATION_BRIE_3B.md"),
    Path("docs/general/EVALUATION_FRAMEWORK.md"),
    Path("MODEL_CARD_3B.md"),
    Path("AGENTS.md"),
    Path("CLAUDE.md"),
]


def test_current_public_surfaces_have_no_prohibited_claims():
    assert audit_paths(CURRENT) == []


def test_readme_links_qwen_7b_and_v5():
    text = Path("README.md").read_text(encoding="utf-8")
    assert "closestfriend/brie-v2-7b" in text
    assert "zenodo.org/records/20723617" in text
```

- [ ] **Step 2: Run the repository audit and capture failures**

Run: `venv/bin/python3.14 -m pytest tests/test_audit_public_claims.py -v`

Expected: FAIL on stale 91.2%, missing v5/7B links, and any incorrect provider labels.

- [ ] **Step 3: Correct current documents and archive historical material**

Use 88.9% for Qwen 3B's uniform full-prompt 2025 comparison, label 90.5% as the expanded-panel sensitivity result with Sonnet n=42, use 78.9% for its 2026 mean, and use 91.2% only for pairwise agreement or explicitly historical pooled reporting. Correct Llama judge names and values. Add a short banner to archived drafts/social copy through `docs/archive/README.md` and current navigation so old material cannot be mistaken for current evidence.

- [ ] **Step 4: Run the audit and Markdown checks**

Run:

```bash
venv/bin/python3.14 -m pytest tests/test_audit_public_claims.py -v
git diff --check
```

Expected: tests pass; no whitespace errors.

- [ ] **Step 5: Commit GitHub documentation corrections**

```bash
git add -- README.md EVALUATION_BRIE_3B.md docs/general/EVALUATION_FRAMEWORK.md MODEL_CARD_3B.md AGENTS.md CLAUDE.md LANDSCAPE.md docs/PAPER_V5_ERRATA.md docs/archive/README.md tests/test_audit_public_claims.py
git commit -m "docs: reconcile public Brie claims"
```

---

### Task 3: Snapshot and prepare Hugging Face model cards

**Files:**
- Create: `docs/huggingface-card-snapshots/2026-08-20/*.md`
- Create: `huggingface-cards/brie-v2-3b.md`
- Create: `huggingface-cards/brie-v2-7b.md`
- Create: `huggingface-cards/brie-llama-3b.md`
- Create: `huggingface-cards/brie-qwen2.5-0.5b.md`
- Create: `huggingface-cards/brie-v3-qwen3-0.6b.md`
- Create: `huggingface-cards/brie-v2-qwen2.5-3b.md`
- Test: `tests/test_huggingface_cards.py`

**Interfaces:**
- Consumes: remote card text and `docs/PUBLIC_CLAIM_LEDGER.md`
- Produces: recoverable snapshots and six upload-ready card files mapped one-to-one to remote repositories

- [ ] **Step 1: Download and checksum current remote cards**

Run one read-only `hf models card <repo>` command for each of the six repositories and save exact output under `docs/huggingface-card-snapshots/2026-08-20/`. Record SHA-256 values in `docs/huggingface-card-snapshots/2026-08-20/MANIFEST.md`.

- [ ] **Step 2: Write failing card-contract tests**

Create `tests/test_huggingface_cards.py` that requires each prepared card to contain the correct base relation, concept DOI, model status, and allowed aggregate values, and to pass `audit_paths()`.

- [ ] **Step 3: Run the card tests and verify failure**

Run: `venv/bin/python3.14 -m pytest tests/test_huggingface_cards.py -v`

Expected: FAIL because the prepared cards do not exist.

- [ ] **Step 4: Prepare corrected cards**

Build each card from its snapshot, making minimal claim corrections. Preserve usage instructions and license metadata. Label `brie-v2-qwen2.5-3b` as a later full-weight distribution made by merging the evaluated canonical adapter into its base; do not present the packaging as a separate evaluation. Label Qwen3 0.6B as experimental and excluded from v5.

- [ ] **Step 5: Verify and commit card sources/snapshots**

Run:

```bash
venv/bin/python3.14 -m pytest tests/test_huggingface_cards.py -v
git diff --check
```

Then:

```bash
git add -- docs/huggingface-card-snapshots huggingface-cards tests/test_huggingface_cards.py
git commit -m "docs: prepare corrected Hugging Face cards"
```

---

### Task 4: Build the corrective manuscript and figures

**Files:**
- Create: `docs/PAPER_DRAFT_v6.md`
- Create: `docs/convert_paper_to_pdf_v6.py`
- Modify: `docs/generate_paper_figures_v2.py`
- Create/modify: affected files under `docs/figures/`
- Create: `docs/karman-2026-small-data-domain-adaptation-v6.pdf`
- Test: `tests/test_paper_v6_claims.py`

**Interfaces:**
- Consumes: v5 source, claim ledger, corrected model availability, and canonical figure values
- Produces: a corrective v6 manuscript/PDF with consistent text, tables, captions, figures, and metadata

- [ ] **Step 1: Write failing manuscript-contract tests**

Create `tests/test_paper_v6_claims.py` requiring:

```python
def test_v6_uses_canonical_qwen_3b_aggregate():
    text = Path("docs/PAPER_DRAFT_v6.md").read_text(encoding="utf-8")
    assert "88.9%" in text
    assert "Qwen 2.5 at two scales" not in text
    assert "Scaling to 7B+" not in text
    assert "closestfriend/brie-v2-7b" in text


def test_current_claim_audit_accepts_v6():
    assert audit_paths([Path("docs/PAPER_DRAFT_v6.md")]) == []
```

- [ ] **Step 2: Run tests and verify failure**

Run: `venv/bin/python3.14 -m pytest tests/test_paper_v6_claims.py -v`

Expected: FAIL because the v6 source does not exist.

- [ ] **Step 3: Create v6 source and correction note**

Derive v6 from v5, preserve the v5 historical note, add a concise v6 correction paragraph, and propagate canonical values and attribution through abstract, contributions, tables, results, discussion, captions, conclusion, availability, appendices, and status notes.

- [ ] **Step 4: Make figure generation consume canonical constants**

Replace stale hard-coded Qwen 3B values in `docs/generate_paper_figures_v2.py` with named constants validated against the ledger. Regenerate all affected PNG/PDF figures using `venv/bin/python3.14 docs/generate_paper_figures_v2.py`.

- [ ] **Step 5: Generate the PDF**

First run the PDF artifact marker exactly once:

```bash
node container_tools/mark_artifact_operation_started.mjs --operation-kind create --expected-output-count 1 --output-format pdf
```

Then run:

```bash
cd docs
../venv/bin/python3.14 convert_paper_to_pdf_v6.py
```

Expected: `docs/karman-2026-small-data-domain-adaptation-v6.pdf` is created.

- [ ] **Step 6: Render and inspect every page**

Run:

```bash
mkdir -p tmp/pdfs/v6-render
pdftoppm -png docs/karman-2026-small-data-domain-adaptation-v6.pdf tmp/pdfs/v6-render/page
pdfinfo docs/karman-2026-small-data-domain-adaptation-v6.pdf
pdftotext -layout docs/karman-2026-small-data-domain-adaptation-v6.pdf tmp/pdfs/v6.txt
```

Inspect every rendered page for clipping, broken tables, figure/caption mismatch, pagination, and glyph problems. Run the claim audit against extracted PDF text.

- [ ] **Step 7: Run complete manuscript verification and commit**

Run:

```bash
venv/bin/python3.14 -m pytest tests/test_paper_v6_claims.py tests/test_audit_public_claims.py -v
git diff --check
```

Then:

```bash
git add -- docs/PAPER_DRAFT_v6.md docs/convert_paper_to_pdf_v6.py docs/generate_paper_figures_v2.py docs/figures docs/karman-2026-small-data-domain-adaptation-v6.pdf tests/test_paper_v6_claims.py
git commit -m "docs: build corrective Brie paper v6"
```

---

### Task 5: Publish reversible public-surface updates

**Files:**
- Modify: remote Hugging Face README cards only
- Create: no new local files beyond Task 3 audit artifacts

**Interfaces:**
- Consumes: verified `huggingface-cards/*.md`
- Produces: six corrected remote model cards with read-back equality proof

- [ ] **Step 1: Confirm authentication and exact remote targets**

Run `hf auth whoami` and `hf models info <repo> --json` for all six repositories. Require `user=closestfriend` and the expected public repository IDs.

- [ ] **Step 2: Upload one low-risk card and read it back**

Upload the corrected Qwen3 0.6B README with:

```bash
hf upload closestfriend/brie-v3-qwen3-0.6b huggingface-cards/brie-v3-qwen3-0.6b.md README.md --commit-message "docs: clarify experimental status and paper scope"
```

Download it with `hf models card`, normalize the CLI hint line, and compare it byte-for-byte with the prepared source.

- [ ] **Step 3: Upload remaining five cards**

Use one explicit `hf upload` command per repository with a correction-specific commit message. Do not upload weights, configs, or other files.

- [ ] **Step 4: Perform remote read-back audit**

Download all six cards again, compare with their prepared sources, and run `scripts/audit_public_claims.py` on the downloaded copies. Any mismatch blocks further publication work.

- [ ] **Step 5: Record remote commit URLs**

Add the six resulting Hugging Face commit URLs and verification timestamps to the snapshot manifest, then commit only that manifest update.

---

### Task 6: Push GitHub branch and open a draft PR

**Files:**
- Modify: none beyond committed Tasks 1–5

**Interfaces:**
- Consumes: verified branch commits and clean targeted diff
- Produces: pushed feature branch and draft PR against `main`

- [ ] **Step 1: Review branch scope**

Run:

```bash
git status --short
git log --oneline main..HEAD
git diff --stat main...HEAD
git diff --check main...HEAD
```

Require no secrets, temporary render files, model weights, or unrelated user changes.

- [ ] **Step 2: Run the complete local verification suite**

Run:

```bash
venv/bin/python3.14 -m pytest tests/test_audit_public_claims.py tests/test_huggingface_cards.py tests/test_paper_v6_claims.py -v
venv/bin/python3.14 scripts/audit_public_claims.py
```

Expected: all tests pass; audit exits 0.

- [ ] **Step 3: Push the feature branch**

Run: `git push -u origin docs/publication-remediation-v6`

- [ ] **Step 4: Open a draft pull request**

Use `gh pr create --draft --base main --head docs/publication-remediation-v6` with a body summarizing major corrections, preserved historical context, verification evidence, Hugging Face update links, and the explicit “do not merge pending final review” boundary.

- [ ] **Step 5: Verify the remote PR**

Run `gh pr view --json url,isDraft,baseRefName,headRefName,files,commits` and confirm it is a draft targeting `main` with the expected files.

---

### Task 7: Stage an unpublished Zenodo corrective version

**Files:**
- Create: `docs/stage_v6.py`
- Create: `docs/zenodo-v6-stage-receipt.json`
- Test: `tests/test_stage_v6.py`

**Interfaces:**
- Consumes: Zenodo record 20723617, authenticated `ZENODO_TOKEN`, verified v6 PDF, and corrective metadata
- Produces: an unpublished Zenodo draft plus a redacted local receipt containing draft ID, draft URL, parent ID, filename, size, and checksum

- [ ] **Step 1: Write dry-run and safety tests**

Create tests that require parent record `20723617`, version `6`, PDF filename `karman-2026-small-data-domain-adaptation-v6.pdf`, no publish endpoint in the executable flow, and a default dry-run mode.

- [ ] **Step 2: Run tests and verify failure**

Run: `venv/bin/python3.14 -m pytest tests/test_stage_v6.py -v`

Expected: FAIL because `docs/stage_v6.py` does not exist.

- [ ] **Step 3: Implement staging-only script**

Adapt `docs/stage_v5.py` to create a new version from record 20723617, replace the inherited PDF, set version 6 and a transparent correction description, then stop. The script must not contain or invoke `/actions/publish`. Write only redacted receipt fields—never the token.

- [ ] **Step 4: Run dry-run and tests**

Run:

```bash
venv/bin/python3.14 docs/stage_v6.py --dry-run
venv/bin/python3.14 -m pytest tests/test_stage_v6.py -v
```

Expected: exact planned API operations are displayed; tests pass.

- [ ] **Step 5: Stage the Zenodo draft**

Run `venv/bin/python3.14 docs/stage_v6.py --execute`. This may create an unpublished draft and upload the verified PDF but must not publish it.

- [ ] **Step 6: Read back and verify staged state**

Use a read-only authenticated GET on the returned deposition ID. Require draft/unsubmitted state, version 6, expected parent concept DOI, expected filename, exact byte size, and checksum matching the local PDF.

- [ ] **Step 7: Commit staging code and redacted receipt**

```bash
git add -- docs/stage_v6.py docs/zenodo-v6-stage-receipt.json tests/test_stage_v6.py
git commit -m "docs: stage corrective Zenodo v6 draft"
git push
```

---

### Task 8: Final review packet and hard stop

**Files:**
- Create: `docs/PUBLICATION_REMEDIATION_REVIEW.md`

**Interfaces:**
- Consumes: draft PR metadata, Hugging Face commit URLs, v6 PDF checksum/render audit, and Zenodo draft receipt
- Produces: one review document with exact approve/reject targets

- [ ] **Step 1: Assemble the review packet**

Document:

- the original error classes and corrected canonical values;
- files changed in the draft PR;
- six Hugging Face before/after commit links;
- v6 PDF path, page count, size, and checksum;
- Zenodo draft URL and unpublished state;
- verification commands and results;
- rollback instructions for Hugging Face cards and Zenodo draft discard.

- [ ] **Step 2: Run final verification**

Run the full test/audit suite, `git diff --check main...HEAD`, remote Hugging Face read-back, draft PR inspection, and authenticated Zenodo draft GET. Record fresh outputs in the review packet.

- [ ] **Step 3: Commit and push the review packet**

```bash
git add -- docs/PUBLICATION_REMEDIATION_REVIEW.md
git commit -m "docs: add corrective release review packet"
git push
```

- [ ] **Step 4: Stop for final approval**

Provide Hunter the draft PR URL, local corrective PDF, Hugging Face changes, and Zenodo draft URL. Do not merge GitHub and do not publish Zenodo. Ask for two explicit decisions: whether to merge the PR and whether to publish the Zenodo draft.
