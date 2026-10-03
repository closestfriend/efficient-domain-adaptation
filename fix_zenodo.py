#!/usr/bin/env python3
"""
Zenodo cleanup + v4 upload for brie-domain-adaptation.

Three groups of actions:
  GROUP A — Discard hanging edit drafts on v1 (17657738) and v2 (18136316)
  GROUP B — Backfill version labels: v1 -> "1", v2 -> "2" (metadata-only, same DOI)
  GROUP C — Create v4: new version from v3 (18766154), replace PDF, fix metadata, publish

Usage:
  export ZENODO_TOKEN=...
  python fix_zenodo.py               # dry run (default, safe to run anytime)
  python fix_zenodo.py --execute     # run with per-group confirmation prompts
  python fix_zenodo.py --execute --yes  # run all groups without prompts

Ref: https://developers.zenodo.org/#rest-api
"""

import os
import sys
import json
import argparse
import requests
from pathlib import Path

# ── Config ────────────────────────────────────────────────────────────────────

TOKEN   = os.environ.get("ZENODO_TOKEN", "").strip()
BASE    = "https://zenodo.org/api"

V1_ID   = "17657738"   # Nov 2025 — original upload, hanging draft
V2_ID   = "18136316"   # Nov 2025 — "2.0", hanging draft, only 5 refs
V3_ID   = "18766154"   # Feb 2026 — clean, all 23 refs, but "v4" inside PDF, no version field

PDF_SRC  = Path(__file__).parent / "docs" / "karman-2026-small-data-domain-adaptation-v3.pdf"
PDF_DEST = "karman-2026-small-data-domain-adaptation-v4.pdf"

V4_DESCRIPTION = (
    "<p>This paper presents a novel methodology for domain-specific fine-tuning using "
    "human-directed LLM data authoring. We demonstrate that 1,213 authored examples achieve "
    "64–95% win rates across multiple model architectures (Qwen 2.5 3B, Llama 3.2 3B, "
    "Qwen 2.5 0.5B), validated through blind A/B testing with <strong>eight independent "
    "judges from three laboratories across two model generations (2025–2026)</strong>.</p>"
    "<p><strong>v4 changes:</strong> Added Llama 3.2 3B 2026 re-evaluation with four "
    "frontier judges (Claude Haiku 4.5, Claude Sonnet 4.5, GPT-5, Gemini 3 Pro); updated "
    "multi-judge analysis revealing architecture-dependent temporal stability; corrected "
    "aggregate statistics distinguishing four-judge average (90.5%) from cross-lab pairwise "
    "consensus (91.2%); standardized Llama aggregate to 80.1% and 0.5B to 71.9%.</p>"
    "<p>Qwen 2.5 3B: 90.5% avg (2025 judges), 78.9% avg (2026 judges) — unanimous strong "
    "preference across all 8 judges. Llama 3.2 3B: 80.1% avg (2025), 64.5% avg (2026) — "
    "architecture-specific regression revealing style-over-substance fine-tuning. "
    "Cross-laboratory pairwise agreement 91.2% (GPT-4o ↔ Gemini 2.5, 52/57 pairs). "
    "Training cost ~$3 on cloud GPUs.</p>"
)

# ── HTTP helpers ──────────────────────────────────────────────────────────────

def auth_headers(content_type=None):
    h = {"Authorization": f"Bearer {TOKEN}"}
    if content_type:
        h["Content-Type"] = content_type
    return h

def get(path):
    url = path if path.startswith("http") else f"{BASE}{path}"
    return requests.get(url, headers=auth_headers("application/json"))

def post(path, **kwargs):
    url = path if path.startswith("http") else f"{BASE}{path}"
    return requests.post(url, headers=auth_headers("application/json"), **kwargs)

def put(path, **kwargs):
    url = path if path.startswith("http") else f"{BASE}{path}"
    return requests.put(url, headers=auth_headers("application/json"), **kwargs)

def delete(path):
    url = path if path.startswith("http") else f"{BASE}{path}"
    return requests.delete(url, headers=auth_headers())

def ok(resp, context):
    """Assert response is successful, print and exit otherwise."""
    if not resp.ok:
        print(f"\n  ✗ {context} — HTTP {resp.status_code}: {resp.text[:400]}")
        sys.exit(1)
    # Some endpoints (e.g. discard, delete) return 201/204 with empty body
    if not resp.text.strip():
        return {}
    return resp.json()

# ── Preflight ────────────────────────────────────────────────────────────────

def preflight():
    """Validate token and print current state of all three versions."""
    print("── Preflight checks ──")

    if not TOKEN:
        print("  ✗ ZENODO_TOKEN not set.")
        sys.exit(1)

    if not PDF_SRC.exists():
        print(f"  ✗ PDF not found: {PDF_SRC}")
        sys.exit(1)
    print(f"  ✓ PDF found: {PDF_SRC.name} ({PDF_SRC.stat().st_size:,} bytes)")

    for label, dep_id in [("v1", V1_ID), ("v2", V2_ID), ("v3", V3_ID)]:
        r = get(f"/deposit/depositions/{dep_id}")
        if not r.ok:
            print(f"  ✗ Could not fetch {label} ({dep_id}): {r.status_code}")
            sys.exit(1)
        d = r.json()
        meta = d.get("metadata", {})
        files = [f["filename"] for f in d.get("files", [])]
        n_rels = len(meta.get("related_identifiers", []))
        print(f"  ✓ {label} ({dep_id}) — state: {d['state']:12s} "
              f"version: {meta.get('version', '(unset)'):6s} "
              f"files: {files} "
              f"refs: {n_rels}")

    print()

# ── Group A: Discard hanging drafts ──────────────────────────────────────────

def discard_draft(label, dep_id, dry_run):
    print(f"  Discarding hanging draft on {label} ({dep_id})...")
    if dry_run:
        print(f"    [dry run] POST /deposit/depositions/{dep_id}/actions/discard")
        return
    r = post(f"/deposit/depositions/{dep_id}/actions/discard")
    if r.status_code in (400, 404):
        print(f"    ⚠ Already clean (no open draft). Skipping.")
        return
    ok(r, f"discard {label}")
    print(f"    ✓ Draft discarded — {label} is now clean.")

# ── Group B: Backfill version labels ─────────────────────────────────────────

def backfill_version(label, dep_id, version_str, dry_run):
    print(f"  Backfilling version='{version_str}' on {label} ({dep_id})...")
    if dry_run:
        print(f"    [dry run] POST /actions/edit → PUT metadata(version='{version_str}') → POST /actions/publish")
        return

    # Open for editing
    r = post(f"/deposit/depositions/{dep_id}/actions/edit")
    if r.status_code == 400:
        print(f"    ⚠ Could not unlock {label} for edit: {r.text[:200]}")
        return
    ok(r, f"edit {label}")

    # Fetch current metadata and update version
    dep = ok(get(f"/deposit/depositions/{dep_id}"), f"GET {label}")
    meta = dep["metadata"]
    meta["version"] = version_str
    # Strip fields that can cause validation errors on round-trip
    # (e.g. malformed legacy dates Zenodo no longer accepts)
    meta.pop("dates", None)
    ok(put(f"/deposit/depositions/{dep_id}", json={"metadata": meta}), f"PUT {label}")

    # Publish the edit
    ok(post(f"/deposit/depositions/{dep_id}/actions/publish"), f"publish {label}")
    print(f"    ✓ Version set to '{version_str}' on {label}.")

# ── Group C: Create and publish v4 ───────────────────────────────────────────

def create_v4_draft(dry_run):
    """
    POST newversion on v3. Returns the new draft deposition dict.
    Per Zenodo docs: the response is the *original* record — new draft is at links.latest_draft.
    """
    print(f"  Creating new version draft from v3 ({V3_ID})...")
    if dry_run:
        print(f"    [dry run] POST /deposit/depositions/{V3_ID}/actions/newversion")
        print(f"    [dry run] GET links.latest_draft → new draft")
        return None

    # Check all depositions for an existing unpublished new-version draft
    # (latest_draft on a published record points back to itself, not the new draft)
    all_deps = ok(
        requests.get(f"{BASE}/deposit/depositions?size=50&sort=mostrecent&all_versions=true",
                     headers=auth_headers("application/json")),
        "list depositions"
    )
    for dep in (all_deps if isinstance(all_deps, list) else []):
        if (dep.get("conceptrecid") == "17657737"
                and dep.get("submitted") is False
                and dep.get("id") != int(V3_ID)):
            print(f"    ↩ Resuming existing unpublished draft ID: {dep['id']}")
            return ok(get(f"/deposit/depositions/{dep['id']}"), "GET existing draft")

    # No existing draft — create one
    r = post(f"/deposit/depositions/{V3_ID}/actions/newversion")
    original = ok(r, "newversion")
    draft_url = original["links"]["latest_draft"]
    draft = ok(get(draft_url), "GET latest_draft")
    print(f"    ✓ New draft ID: {draft['id']}")
    return draft


def replace_pdf(draft, dry_run):
    """Delete the v3 PDF from the draft and upload v4 via the bucket API."""
    draft_id = draft["id"]
    bucket_url = draft["links"]["bucket"]
    existing_files = draft.get("files", [])

    # If v4 PDF already uploaded (from a previous partial run), skip file operations
    if any(f["filename"] == PDF_DEST for f in existing_files):
        print(f"  ✓ {PDF_DEST} already present in draft — skipping file replacement.")
        return

    # Delete existing files
    print(f"  Removing {len(existing_files)} existing file(s) from draft...")
    for f in existing_files:
        if dry_run:
            print(f"    [dry run] DELETE file: {f['filename']} (id: {f['id']})")
            continue
        r = delete(f"/deposit/depositions/{draft_id}/files/{f['id']}")
        ok(r, f"DELETE {f['filename']}")
    if not dry_run:
        print(f"    ✓ Removed.")

    # Upload new PDF via bucket API (no Content-Type header — Zenodo infers it)
    print(f"  Uploading {PDF_DEST} ({PDF_SRC.stat().st_size:,} bytes)...")
    if dry_run:
        print(f"    [dry run] PUT {bucket_url}/{PDF_DEST}")
        return
    with open(PDF_SRC, "rb") as fh:
        r = requests.put(
            f"{bucket_url}/{PDF_DEST}",
            data=fh,
            headers={"Authorization": f"Bearer {TOKEN}"},
        )
    ok(r, f"upload {PDF_DEST}")
    print(f"    ✓ Uploaded.")


def update_v4_metadata(draft, dry_run):
    """
    Set version="4", update description, fix isDerivedFrom -> cites on Self-Instruct.
    All other metadata (title, creators, related_identifiers, etc.) inherited from v3.
    """
    draft_id = draft["id"]
    meta = draft["metadata"].copy()

    # Version field
    meta["version"] = "4"

    # Description
    meta["description"] = V4_DESCRIPTION

    # Strip legacy fields that Zenodo now rejects on write-back
    meta.pop("dates", None)

    # Fix relation type on Self-Instruct (arXiv:2212.10560)
    fixed = 0
    for rel in meta.get("related_identifiers", []) or []:
        if (rel.get("identifier") == "arXiv:2212.10560"
                and rel.get("relation") == "isDerivedFrom"):
            rel["relation"] = "cites"
            fixed += 1

    print(f"  Updating metadata: version='4', description updated, "
          f"{fixed} relation type(s) fixed (isDerivedFrom → cites)...")

    if dry_run:
        print(f"    [dry run] PUT /deposit/depositions/{draft_id}")
        return

    ok(put(f"/deposit/depositions/{draft_id}", json={"metadata": meta}), "PUT v4 metadata")
    print(f"    ✓ Metadata updated.")


def publish_v4(draft, dry_run):
    draft_id = draft["id"]
    print(f"  Publishing v4 (draft ID: {draft_id})...")
    if dry_run:
        print(f"    [dry run] POST /deposit/depositions/{draft_id}/actions/publish")
        return
    result = ok(post(f"/deposit/depositions/{draft_id}/actions/publish"), "publish v4")
    print(f"    ✓ Published!")
    print(f"    DOI:  {result.get('doi')}")
    print(f"    URL:  https://zenodo.org/records/{result.get('id')}")
    print(f"    Concept DOI still: https://doi.org/10.5281/zenodo.17657737")

# ── Prompt helper ─────────────────────────────────────────────────────────────

def confirm(msg, auto_yes, dry_run):
    if dry_run:
        print(f"\n[DRY RUN] Would ask: {msg}")
        return True
    if auto_yes:
        print(f"\n→ {msg} (auto-yes)")
        return True
    ans = input(f"\n{msg} [y/N] ").strip().lower()
    return ans == "y"

# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Zenodo cleanup + v4 upload")
    parser.add_argument("--execute", action="store_true",
                        help="Apply changes (default: dry run)")
    parser.add_argument("--yes", action="store_true",
                        help="Skip confirmation prompts (use with --execute)")
    parser.add_argument("--skip-backfill", action="store_true",
                        help="Skip Group B (version label backfill on v1/v2)")
    args = parser.parse_args()

    dry_run = not args.execute

    print()
    print("╔══════════════════════════════════════════════════════════╗")
    if dry_run:
        print("║  fix_zenodo.py — DRY RUN (no changes will be made)      ║")
    else:
        print("║  fix_zenodo.py — EXECUTE MODE                            ║")
    print("╚══════════════════════════════════════════════════════════╝")
    print()

    preflight()

    # ── Group A ───────────────────────────────────────────────────────────────
    print("── GROUP A: Discard hanging edit drafts on v1 and v2 ──")
    if confirm("Discard open draft on v1 (17657738)?", args.yes, dry_run):
        discard_draft("v1", V1_ID, dry_run)
    if confirm("Discard open draft on v2 (18136316)?", args.yes, dry_run):
        discard_draft("v2", V2_ID, dry_run)
    print()

    # ── Group B ───────────────────────────────────────────────────────────────
    if not args.skip_backfill:
        print("── GROUP B: Backfill version labels on v1 and v2 ──")
        if confirm("Set version='1' on v1 and republish metadata?", args.yes, dry_run):
            backfill_version("v1", V1_ID, "1", dry_run)
        if confirm("Set version='2' on v2 and republish metadata?", args.yes, dry_run):
            backfill_version("v2", V2_ID, "2", dry_run)
        print()
    else:
        print("── GROUP B: Skipped ──\n")

    # ── Group C ───────────────────────────────────────────────────────────────
    print("── GROUP C: Create and publish v4 ──")
    print("  This will:")
    print(f"    • Create a new Zenodo version from v3 ({V3_ID})")
    print(f"    • Replace {PDF_SRC.name} → {PDF_DEST}")
    print(f"    •  Set version field to '4'")
    print(f"    • Fix isDerivedFrom → cites on Self-Instruct (arXiv:2212.10560)")
    print(f"    • Update record description with v4 changelog")
    print(f"    • Publish — new DOI will be minted; concept DOI unchanged")
    print()

    if not confirm("Proceed with Group C?", args.yes, dry_run):
        print("Group C skipped. Exiting.")
        sys.exit(0)

    draft = create_v4_draft(dry_run)

    # In dry run, draft is None — use a stub so downstream functions can print their steps
    if dry_run and draft is None:
        draft = {"id": "<new-draft-id>", "links": {"bucket": "<bucket-url>"}, "files": [
            {"id": "<file-id>", "filename": "karman-2026-small-data-domain-adaptation-v3.pdf"}
        ], "metadata": {}}

    if draft:
        replace_pdf(draft, dry_run)
        update_v4_metadata(draft, dry_run)

        if not confirm(
            f"Everything looks good — publish v4?" + ("" if dry_run else f" (draft ID: {draft['id']})"),
            args.yes,
            dry_run,
        ):
            print("Draft saved but not published. You can publish manually on zenodo.org.")
            sys.exit(0)

        publish_v4(draft, dry_run)

    print()
    print("✓ All done.")
    if dry_run:
        print("  This was a dry run. Run with --execute to apply changes.")


if __name__ == "__main__":
    main()
