"""Integrity tests for snapshotted and corrected Hugging Face model cards."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SNAPSHOTS = ROOT / "docs" / "huggingface-card-snapshots" / "2026-08-21"
MANIFEST = SNAPSHOTS / "MANIFEST.md"
CARDS = ROOT / "huggingface-cards"


def test_snapshot_hashes_match_manifest() -> None:
    manifest = MANIFEST.read_text()
    entries = re.findall(
        r"\| `closestfriend/[^`]+` \| `[0-9a-f]{40}` \| `([^`]+)` \| `([0-9a-f]{64})` \|",
        manifest,
    )

    assert len(entries) == 6
    for filename, expected_digest in entries:
        digest = hashlib.sha256((SNAPSHOTS / filename).read_bytes()).hexdigest()
        assert digest == expected_digest, filename


def test_corrected_cards_have_valid_release_basics() -> None:
    filenames = {
        "brie-v2-3b.md",
        "brie-v2-7b.md",
        "brie-llama-3b.md",
        "brie-qwen2.5-0.5b.md",
        "brie-v2-qwen2.5-3b.md",
        "brie-v3-qwen3-0.6b.md",
    }

    assert {path.name for path in CARDS.glob("*.md")} == filenames
    for filename in filenames:
        card = (CARDS / filename).read_text()
        assert card.startswith("---\n"), filename
        assert "\nlicense:" in card, filename
        assert "\nbase_model:" in card, filename
        assert "https://doi.org/10.5281/zenodo.17657737" in card, filename


def test_corrected_cards_use_reconciled_claims() -> None:
    cards = {path.name: path.read_text() for path in CARDS.glob("*.md")}

    assert "88.9%" in cards["brie-v2-3b.md"]
    assert "90.5%" in cards["brie-v2-3b.md"]
    assert "91.2%" in cards["brie-v2-3b.md"]

    card_7b = cards["brie-v2-7b.md"]
    assert "93.0%" in card_7b
    assert "95.5%" in card_7b
    assert "95.6%" not in card_7b
    assert "47/57 strict Brie majority" in card_7b
    assert "49/57 Brie plurality" in card_7b

    llama = cards["brie-llama-3b.md"]
    assert "80.1%" in llama
    assert "64.5%" in llama
    assert "one invalid" in llama

    card_05b = cards["brie-qwen2.5-0.5b.md"]
    assert "67.8%" in card_05b
    assert "69.9%" in card_05b
    assert "semantic tie" in card_05b


def test_lineage_only_cards_are_bounded() -> None:
    merged = (CARDS / "brie-v2-qwen2.5-3b.md").read_text().lower()
    assert "produced by merging" in merged
    assert "not a separately evaluated result" in merged
    assert "full-fine-tune" not in merged

    qwen3 = (CARDS / "brie-v3-qwen3-0.6b.md").read_text().lower()
    assert "experimental" in qwen3
    assert "not included in paper v5" in qwen3


def test_corrected_cards_avoid_overclaims_and_attribution_mixups() -> None:
    combined = "\n".join(path.read_text() for path in CARDS.glob("*.md"))
    forbidden = (
        "Codex Sonnet",
        "Codex Haiku",
        "no catastrophic forgetting",
        "monotonic scaling",
        "scaling confirmed",
    )
    for phrase in forbidden:
        assert phrase.lower() not in combined.lower(), phrase
