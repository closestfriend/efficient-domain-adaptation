# Zenodo Record Audit
**Audit date:** 2026-02-24
**Resolved date:** 2026-02-25
**Status:** ✅ All issues resolved
**Concept DOI:** `10.5281/zenodo.17657737` (always resolves to latest version)
**Record URL:** https://zenodo.org/records/17657737

---

## Version Inventory

### Version v1 — `10.5281/zenodo.17657738`
| Field | Value |
|-------|-------|
| Zenodo ID | 17657738 |
| Published | Nov 20, 2025 |
| API state | `inprogress` + `submitted: True` ⚠️ |
| File | `Human-Curated-data-authoring-HK.pdf` |
| Version field | *(not set)* |
| Related identifiers | 0 |

**Notes:** Original upload. Different filename convention from later versions. Has an open unsaved edit draft (inprogress state) — the published record is publicly live but someone clicked "Edit" and never discarded or published the draft.

---

### Version 2.0 — `10.5281/zenodo.18136316`
| Field | Value |
|-------|-------|
| Zenodo ID | 18136316 |
| Published | Nov 2025 (no day set) |
| Created in API | Jan 3, 2026 |
| API state | `inprogress` + `submitted: True` ⚠️ |
| File | `karman-2025-small-data-domain-adaptation.pdf` |
| Version field | `2.0` |
| Related identifiers | 5 (incomplete) |

**Related identifiers on this version:**
- `[cites]` arXiv:2506.06958 — Li et al. 2025
- `[cites]` arXiv:2306.05685 — Zheng et al. 2023
- `[cites]` arXiv:2106.09685 — Hu et al. 2021 (LoRA)
- `[isDerivedFrom]` arXiv:2212.10560 — Wang et al. 2022 (Self-Instruct) ⚠️ wrong relation type
- `[isAlternateIdentifier]` https://github.com/closestfriend/efficient-domain-adaptation

**Notes:** Same open draft issue as v1. File uses 2025 in name (correct for when it was uploaded). Only 5 of 23 references added — work was started but not completed. `isDerivedFrom` on Self-Instruct is semantically incorrect; should be `cites`.

---

### Version v3 — `10.5281/zenodo.18766154` ← **current latest**
| Field | Value |
|-------|-------|
| Zenodo ID | 18766154 |
| Published | Feb 24, 2026 |
| API state | `done` + `submitted: True` ✓ |
| File | `karman-2026-small-data-domain-adaptation-v3.pdf` (862,190 bytes) |
| Version field | *(not set)* ⚠️ |
| Related identifiers | 24 |

**Notes:** Clean published state — this is the only version without an open draft. All 23 paper references present plus GitHub repo as `isAlternateIdentifier`. Two issues: (1) version field blank, (2) Self-Instruct still has `isDerivedFrom` instead of `cites`.

---

## Issues Summary

| # | Issue | Affects | Severity | Status |
|---|-------|---------|----------|--------|
| 1 | Open edit drafts never discarded or published | v1, v2 | Medium | ✅ Discarded via `POST /actions/discard` |
| 2 | `version` metadata field not set | v1, v3 | Low | ✅ v1→`"1"`, v2→`"2"`, v4→`"4"` |
| 3 | `[isDerivedFrom]` on Self-Instruct (arXiv:2212.10560) | v2, v3 | Low | ✅ Fixed to `[cites]` on v4 |
| 4 | Incomplete related identifiers (5 of 23) | v2 | Low | ✅ v2 superseded; v4 has all 23 |
| 5 | Description identical across all versions | v1, v2, v3 | Low | ✅ v4 has full changelog description |
| 6 | **Version label mismatch:** Zenodo "v3" but PDF says "v4" internally | v3 / PDF | **High** | ✅ New v4 upload resolves the mismatch |

---

## Version Label Mismatch (Issue #6) — Detail

The paper has two independent version schemes that have drifted out of sync:

| Scheme | v1 | v2 | v3 (current) |
|--------|----|----|--------------|
| Zenodo label | v1 | 2.0 | v3 |
| PDF filename | `Human-Curated-data-authoring-HK.pdf` | `karman-2025-small-data-domain-adaptation.pdf` | `karman-2026-small-data-domain-adaptation-v3.pdf` |
| Paper internal self-label | — | — | `v4: Added Llama 3.2 3B 2026 re-evaluation` |

The current PDF on Zenodo says it is "v4" but Zenodo labels it "v3". A reader downloading from Zenodo will see a document that describes itself as a newer version than it appears to be.

---

## Resolution

All fixes applied 2026-02-25 via `fix_zenodo.py --execute --yes`.

### Final version inventory

| Zenodo ID | DOI | Version field | File | State |
|-----------|-----|--------------|------|-------|
| 17657738 | zenodo.17657738 | `1` | `Human-Curated-data-authoring-HK.pdf` | ✅ clean |
| 18136316 | zenodo.18136316 | `2` | `karman-2025-small-data-domain-adaptation.pdf` | ✅ clean |
| 18766154 | zenodo.18766154 | *(unset — superseded)* | `karman-2026-small-data-domain-adaptation-v3.pdf` | ✅ clean |
| **18767444** | **zenodo.18767444** | **`4`** | **`karman-2026-small-data-domain-adaptation-v4.pdf`** | ✅ **latest** |

### Notable script issues encountered (fix_zenodo.py)

- `POST /actions/discard` returns empty body on success — `resp.json()` must guard against empty text
- `POST /actions/discard` returns 404 (not 400) if no draft exists — both must be treated as "already clean"
- `PUT metadata` rejects legacy `dates` field on round-trip — must `pop("dates", None)` before PUT
- `newversion` returns the *original* record; new draft is at `links.latest_draft` — but on a cleanly published record `latest_draft` points back to itself, not the new draft
- Existing unpublished draft must be found by listing all depositions with `all_versions=true` and filtering for `submitted: False`

---

## What the Concept DOI Does

`10.5281/zenodo.17657737` always resolves to the latest published version. The paper subtitle correctly uses this DOI — it does not need to change between versions.
