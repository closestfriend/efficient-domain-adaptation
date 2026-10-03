#!/usr/bin/env python3
"""
Update Zenodo record 17657738 with related identifiers (references).

Usage:
    export ZENODO_TOKEN=your_token_here
    python update_zenodo_references.py           # dry run (default)
    python update_zenodo_references.py --publish # actually publish

Note: Editing a published Zenodo record creates a new version with a new DOI.
The original DOI continues to resolve (redirects to latest version).

Get your token at: https://zenodo.org/account/settings/applications/
Required scope: deposit:write
"""

import os
import sys
import json
import argparse
import requests

RECORD_ID = "17657737"
BASE_URL = "https://zenodo.org/api"

# All 23 paper citations as Zenodo related identifiers
REFERENCES = [
    # --- arXiv preprints ---
    {
        "identifier": "2305.14314",
        "relation": "references",
        "scheme": "arxiv",
        "resource_type": "preprint",
        # Dettmers et al. 2023 — QLoRA
    },
    {
        "identifier": "2406.11657",
        "relation": "references",
        "scheme": "arxiv",
        "resource_type": "preprint",
        # Dong et al. 2024 — Can LLM be a Personalized Judge?
    },
    {
        "identifier": "2507.03772",
        "relation": "references",
        "scheme": "arxiv",
        "resource_type": "preprint",
        # Dubois et al. 2025 — Skewed Score
    },
    {
        "identifier": "1902.00751",
        "relation": "references",
        "scheme": "arxiv",
        "resource_type": "preprint",
        # Houlsby et al. 2019 — Adapters / Parameter-Efficient Transfer Learning
    },
    {
        "identifier": "2106.09685",
        "relation": "references",
        "scheme": "arxiv",
        "resource_type": "preprint",
        # Hu et al. 2021 — LoRA
    },
    {
        "identifier": "2410.10901",
        "relation": "references",
        "scheme": "arxiv",
        "resource_type": "preprint",
        # Ding et al. 2024 — 3DS
    },
    {
        "identifier": "2506.06958",
        "relation": "references",
        "scheme": "arxiv",
        "resource_type": "preprint",
        # Li et al. 2025 — Simulating Society Requires Simulating Thought
    },
    {
        "identifier": "2601.03725",
        "relation": "references",
        "scheme": "arxiv",
        "resource_type": "preprint",
        # Pang et al. 2026 — EDCO
    },
    {
        "identifier": "2101.00190",
        "relation": "references",
        "scheme": "arxiv",
        "resource_type": "preprint",
        # Li & Liang 2021 — Prefix-Tuning
    },
    {
        "identifier": "2203.02155",
        "relation": "references",
        "scheme": "arxiv",
        "resource_type": "preprint",
        # Ouyang et al. 2022 — InstructGPT
    },
    {
        "identifier": "2406.07791",
        "relation": "references",
        "scheme": "arxiv",
        "resource_type": "preprint",
        # Shi et al. 2024 — Position Bias in LLM-as-a-Judge
    },
    {
        "identifier": "2212.10560",
        "relation": "references",
        "scheme": "arxiv",
        "resource_type": "preprint",
        # Wang et al. 2022 — Self-Instruct
    },
    {
        "identifier": "2504.09946",
        "relation": "references",
        "scheme": "arxiv",
        "resource_type": "preprint",
        # Wang et al. 2025 — Judging Bias in Large Reasoning Models
    },
    {
        "identifier": "2407.19594",
        "relation": "references",
        "scheme": "arxiv",
        "resource_type": "preprint",
        # Wu et al. 2024 — Meta-Rewarding Language Models
    },
    {
        "identifier": "2510.06652",
        "relation": "references",
        "scheme": "arxiv",
        "resource_type": "preprint",
        # Yin et al. 2025 — Fully Self-Synthetic Data
    },
    {
        "identifier": "2407.07053",
        "relation": "references",
        "scheme": "arxiv",
        "resource_type": "preprint",
        # Zhang et al. 2024 — Multimodal Self-Instruct
    },
    {
        "identifier": "2306.05685",
        "relation": "references",
        "scheme": "arxiv",
        "resource_type": "preprint",
        # Zheng et al. 2023 — MT-Bench / LLM-as-a-Judge
    },
    {
        "identifier": "2305.11206",
        "relation": "references",
        "scheme": "arxiv",
        "resource_type": "preprint",
        # Zhou et al. 2023 — LIMA
    },
    {
        "identifier": "2305.17493",
        "relation": "references",
        "scheme": "arxiv",
        "resource_type": "preprint",
        # Shumailov et al. 2024 — Curse of Recursion / Model Collapse
    },
    {
        "identifier": "2307.01850",
        "relation": "references",
        "scheme": "arxiv",
        "resource_type": "preprint",
        # Alemohammad et al. 2023 — Self-Consuming Models Go MAD
    },
    # --- DOI (conference paper) ---
    {
        "identifier": "10.1109/CCWC62904.2025.10903789",
        "relation": "references",
        "scheme": "doi",
        "resource_type": "publication-conferencepaper",
        # Gajulamandyam et al. 2025 — Domain Specific Finetuning (CCWC)
    },
    # --- URLs (no DOI or arXiv ID available) ---
    {
        "identifier": "https://lmsys.org/blog/2023-03-30-vicuna/",
        "relation": "references",
        "scheme": "url",
        "resource_type": "other",
        # Chiang et al. 2023 — Vicuna blog post
    },
    {
        "identifier": "https://github.com/tatsu-lab/stanford_alpaca",
        "relation": "references",
        "scheme": "url",
        "resource_type": "software",
        # Taori et al. 2023 — Stanford Alpaca GitHub repo
    },
]


def get_headers(token):
    return {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
    }


def fetch_deposition(token):
    """GET current deposition metadata."""
    resp = requests.get(
        f"{BASE_URL}/deposit/depositions/{RECORD_ID}",
        headers=get_headers(token),
    )
    resp.raise_for_status()
    return resp.json()


def unlock_for_editing(token):
    """POST to unlock a published record for editing."""
    resp = requests.post(
        f"{BASE_URL}/deposit/depositions/{RECORD_ID}/actions/edit",
        headers=get_headers(token),
    )
    if resp.status_code == 400:
        # Already in edit mode — fine to continue
        print("  (Record already in edit mode, continuing.)")
        return
    resp.raise_for_status()


def update_metadata(token, current_metadata):
    """PUT updated metadata (merging new related_identifiers with existing)."""
    existing = current_metadata.get("related_identifiers", [])
    existing_ids = {r["identifier"] for r in existing}

    new_entries = [r for r in REFERENCES if r["identifier"] not in existing_ids]
    skipped = len(REFERENCES) - len(new_entries)

    if skipped:
        print(f"  Skipping {skipped} identifiers already present on the record.")

    merged = existing + new_entries

    payload = {
        "metadata": {
            **current_metadata,
            "related_identifiers": merged,
        }
    }

    resp = requests.put(
        f"{BASE_URL}/deposit/depositions/{RECORD_ID}",
        headers=get_headers(token),
        json=payload,
    )
    resp.raise_for_status()
    print(f"  Added {len(new_entries)} new related identifiers ({len(merged)} total).")
    return new_entries


def discard_edit(token):
    """Discard the draft without publishing (dry-run cleanup)."""
    resp = requests.post(
        f"{BASE_URL}/deposit/depositions/{RECORD_ID}/actions/discard",
        headers=get_headers(token),
    )
    resp.raise_for_status()


def publish(token):
    """POST to publish the updated draft."""
    resp = requests.post(
        f"{BASE_URL}/deposit/depositions/{RECORD_ID}/actions/publish",
        headers=get_headers(token),
    )
    resp.raise_for_status()
    return resp.json()


def main():
    parser = argparse.ArgumentParser(description="Update Zenodo record related identifiers.")
    parser.add_argument(
        "--publish",
        action="store_true",
        help="Actually publish the update. Without this flag, runs as a dry run.",
    )
    args = parser.parse_args()

    token = os.environ.get("ZENODO_TOKEN")
    if not token:
        print("Error: ZENODO_TOKEN environment variable not set.")
        print("Get your token at: https://zenodo.org/account/settings/applications/")
        sys.exit(1)

    dry_run = not args.publish

    if dry_run:
        print("=== DRY RUN (pass --publish to actually publish) ===\n")

    print(f"Fetching record {RECORD_ID}...")
    deposition = fetch_deposition(token)
    current_metadata = deposition.get("metadata", {})
    print(f"  Title: {current_metadata.get('title', '(unknown)')}")
    print(f"  State: {deposition.get('state', '(unknown)')}")

    print("\nUnlocking record for editing...")
    unlock_for_editing(token)

    print("\nUpdating related identifiers...")
    new_entries = update_metadata(token, current_metadata)

    if dry_run:
        print("\nDry run — previewing new entries that would be added:")
        for r in new_entries:
            print(f"  [{r['scheme']}] {r['identifier']}")
        print("\nDiscarding draft (no changes saved)...")
        discard_edit(token)
        print("Done. Run with --publish to apply.")
    else:
        print("\nPublishing updated record...")
        result = publish(token)
        doi = result.get("doi", "(unknown)")
        print(f"\nPublished! DOI: {doi}")
        print(f"View at: https://zenodo.org/records/{RECORD_ID}")


if __name__ == "__main__":
    main()
