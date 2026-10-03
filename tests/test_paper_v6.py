"""Release contracts for the reconciled v6 manuscript and figures."""

from __future__ import annotations

import hashlib
from pathlib import Path

from scripts.audit_public_claims import audit_path


ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
V5 = DOCS / "PAPER_DRAFT_v5.md"
V6 = DOCS / "PAPER_DRAFT_v6.md"


def test_published_v5_source_is_immutable() -> None:
    digest = hashlib.sha256(V5.read_bytes()).hexdigest()
    assert digest == "90fb8aa9efcdf8ffe87be64fd985f585d8317f814243ac0c5b26bed6ea091b32"


def test_v6_contains_reconciled_primary_and_sensitivity_claims() -> None:
    text = V6.read_text()
    required = (
        "67.8% primary; 69.9% expanded",
        "88.9% primary; 90.5% expanded",
        "64.5% primary; 64.7% valid-only",
        "93.0% primary; 95.5% decisive",
        "85.5% primary; 86.3% decisive",
        "47/57 strict Brie majority",
        "49/57 Brie plurality",
        "https://huggingface.co/closestfriend/brie-v2-7b",
    )
    for phrase in required:
        assert phrase in text, phrase


def test_v6_passes_public_claim_scanner() -> None:
    assert audit_path(V6) == []


def test_v6_figures_exist_and_embed_reconciled_values() -> None:
    expected = {
        "figure_v6_primary_panels.svg": ("67.8%", "88.9%", "93.0%", "85.5%"),
        "figure_v6_7b_2026.svg": ("87.7%", "80.7%", "84.2%", "89.5%", "85.5%"),
        "figure_v6_qwen3_judges.svg": ("95.2%", "78.9%", "93.0%", "94.7%", "71.9%"),
    }
    manuscript = V6.read_text()
    for filename, values in expected.items():
        path = DOCS / "figures" / filename
        figure = path.read_text()
        png_name = filename.replace(".svg", ".png")
        assert (DOCS / "figures" / png_name).is_file()
        assert f"figures/{png_name}" in manuscript
        for value in values:
            assert value in figure, (filename, value)


def test_v6_converter_targets_only_v6_artifacts() -> None:
    converter = (DOCS / "convert_paper_to_pdf_v6.py").read_text()
    assert 'Path("PAPER_DRAFT_v6.md")' in converter
    assert "karman-2026-small-data-domain-adaptation-v6.pdf" in converter
    assert 'Path("PAPER_DRAFT_v5.md")' not in converter
