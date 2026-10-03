#!/usr/bin/env python3
"""
Stage (do NOT publish) Zenodo v5 of the Brie paper.

Approach mirrors fix_zenodo.py: use the concept record's `newversion` action on
the latest published version (v4), which mints a NEW version DOI automatically
and leaves all existing versions + the concept DOI untouched. We then swap the
PDF and set version="5" + a softened description, and STOP — leaving an
unpublished draft for human review. Publishing is a separate, deliberate step.

Token: /tmp/zen.txt (or ZENODO_TOKEN env).
"""
import os, sys, json, requests
from pathlib import Path

TOKEN = os.environ.get("ZENODO_TOKEN", "").strip() or Path("/tmp/zen.txt").read_text().strip()
BASE = "https://zenodo.org/api"
V4_ID = 18767444  # latest published version (v4)
PDF_SRC = Path(__file__).parent / "karman-2026-small-data-domain-adaptation-v5.pdf"
PDF_DEST = "karman-2026-small-data-domain-adaptation-v5.pdf"

V5_DESCRIPTION = """<p>This report studies small-data domain adaptation: fine-tuning language models on a hand-authored corpus of 1,213 examples in continental philosophy and speculative reasoning, created through iterative discussions with LLMs (the model used as an authoring tool, with the researcher directing content and reasoning patterns).</p>
<p>Holding the dataset fixed, we fine-tune four base models (Qwen 2.5 0.5B/3B/7B and Llama 3.2 3B) and evaluate each with blind, position-randomized A/B testing against its base model, judged by independent LLMs across three laboratories (Anthropic, OpenAI, Google) and two model generations (2025 and 2026).</p>
<p>In-domain win rate rises with base size. On the 2026 frontier-judge panel the fine-tunes reach 86.3% (Qwen 7B), 78.9% (Qwen 3B), and 64.5% (Llama 3B), while out-of-domain performance stays at parity (~50%; no catastrophic forgetting). The 7B is the strongest and most temporally stable. Training cost was a few dollars of cloud GPU per model.</p>
<p><strong>v5 (June 2026):</strong> adds Qwen 2.5 7B (largest model) and a scaling analysis; integrates a win-rate reconciliation. Earlier versions headlined a 91.2% win rate for the Qwen 3B fine-tune; that was a two-judge pooled value under the original split-subset protocol. Under the uniform multi-judge protocol used throughout, the corresponding 2025 figure is an 88.9% three-judge mean, and 91.2% is retained only as the GPT-4o / Gemini cross-laboratory agreement. The PDF's "Note on Revisions" (§0) gives the full reconciliation.</p>
<p>Code, evaluation framework, and representative data samples are released.</p>"""


def H(ct=None):
    h = {"Authorization": f"Bearer {TOKEN}"}
    if ct: h["Content-Type"] = ct
    return h

def ok(r, ctx):
    if r.status_code not in (200, 201, 202, 204):
        print(f"  ✗ {ctx}: HTTP {r.status_code}\n    {r.text[:300]}"); sys.exit(1)
    return r.json() if r.text.strip() else {}

def main():
    assert PDF_SRC.exists(), f"missing {PDF_SRC}"
    print(f"Token …{TOKEN[-4:]} (len {len(TOKEN)})")

    # Preflight: confirm v4 is the latest published, show concept DOI
    v4 = ok(requests.get(f"{BASE}/deposit/depositions/{V4_ID}", headers=H("application/json")), "GET v4")
    print(f"Parent: id={v4['id']} version={v4['metadata'].get('version')!r} "
          f"doi={v4.get('doi')} title={v4['metadata']['title'][:50]!r}")
    print(f"Concept DOI: {v4.get('conceptdoi')}")

    # 1) newversion → returns ORIGINAL record; new draft is at links.latest_draft
    orig = ok(requests.post(f"{BASE}/deposit/depositions/{V4_ID}/actions/newversion", headers=H("application/json")),
              "newversion")
    draft = ok(requests.get(orig["links"]["latest_draft"], headers=H("application/json")), "GET latest_draft")
    draft_id = draft["id"]
    print(f"\nNew draft created: id={draft_id}")

    # 2) swap PDF (delete inherited v4 file, upload v5 via bucket API)
    bucket = draft["links"]["bucket"]
    for f in draft.get("files", []):
        ok(requests.delete(f"{BASE}/deposit/depositions/{draft_id}/files/{f['id']}", headers=H()),
           f"delete {f['filename']}")
        print(f"  removed inherited file: {f['filename']}")
    with open(PDF_SRC, "rb") as fh:
        r = requests.put(f"{bucket}/{PDF_DEST}", data=fh, headers=H())
    ok(r, "upload v5 pdf"); print(f"  uploaded: {PDF_DEST} ({PDF_SRC.stat().st_size:,} bytes)")

    # 3) metadata: version=5 + softened description; everything else inherited
    meta = draft["metadata"].copy()
    meta["version"] = "5"
    meta["description"] = V5_DESCRIPTION
    meta.pop("dates", None)  # Zenodo rejects legacy dates field on write-back
    ok(requests.put(f"{BASE}/deposit/depositions/{draft_id}", headers=H("application/json"),
                    json={"metadata": meta}), "PUT metadata")
    print("  metadata set: version='5', description softened (no 'novel'); creators/title/related-ids inherited")

    # 4) STOP — staged, not published
    print(f"\n=== STAGED (NOT published) ===")
    print(f"Review draft: https://zenodo.org/uploads/{draft_id}")
    print(f"To PUBLISH later (irreversible): POST {BASE}/deposit/depositions/{draft_id}/actions/publish")
    print(f"To DISCARD draft:                POST {BASE}/deposit/depositions/{draft_id}/actions/discard")
    print(f"Concept DOI stays: 10.5281/zenodo.17657737")

if __name__ == "__main__":
    main()
