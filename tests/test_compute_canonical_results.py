from compute_canonical_results import (
    CANONICAL_OUT,
    CLAIM_LEDGER_OUT,
    PASSES,
    build_claims,
    load_pass,
    render_claim_ledger,
)


def test_semantic_neither_remains_in_qwen_0_5b_denominator() -> None:
    result = load_pass(PASSES["qwen_0_5b_2025_original_pool"])

    assert (result.brie, result.baseline, result.tie, result.invalid) == (41, 15, 1, 0)
    assert result.assigned == 57
    assert round(result.assigned_rate, 1) == 71.9


def test_full_opus_supplements_ignore_stale_copied_model_metadata() -> None:
    qwen_0_5b = load_pass(PASSES["qwen_0_5b_2025_opus_full"])
    qwen_3b = load_pass(PASSES["qwen_3b_2025_opus_full"])

    assert (qwen_0_5b.brie, qwen_0_5b.assigned) == (26, 57)
    assert (qwen_3b.brie, qwen_3b.assigned) == (45, 57)
    assert PASSES["qwen_0_5b_2025_opus_full"].judge == "Claude Opus 4"
    assert PASSES["qwen_3b_2025_opus_full"].judge == "Claude Opus 4"


def test_claims_reproduce_every_approved_primary_and_sensitivity() -> None:
    claims = build_claims()

    expected = {
        "qwen_0_5b_2025_primary": 67.8,
        "qwen_0_5b_2025_expanded": 69.9,
        "qwen_0_5b_2025_historical": 71.9,
        "qwen_3b_2025_primary": 88.9,
        "qwen_3b_2025_expanded": 90.5,
        "qwen_3b_2025_historical": 91.2,
        "qwen_3b_2026_primary": 78.9,
        "llama_3b_2025_primary": 80.1,
        "llama_3b_2026_primary": 64.5,
        "llama_3b_2026_valid": 64.7,
        "qwen_7b_2025_primary": 93.0,
        "qwen_7b_2025_decisive": 95.5,
        "qwen_7b_2026_primary": 85.5,
        "qwen_7b_2026_decisive": 86.3,
    }

    assert {key: round(claims[key].rate, 1) for key in expected} == expected


def test_llama_invalid_attempt_has_both_assigned_and_valid_rates() -> None:
    result = load_pass(PASSES["llama_3b_2026_sonnet"])

    assert (result.assigned, result.valid, result.invalid) == (57, 56, 1)
    assert round(result.assigned_rate, 1) == 57.9
    assert round(result.valid_rate, 1) == 58.9


def test_generated_ledger_names_conventions_and_sources() -> None:
    ledger = render_claim_ledger()

    assert "Qwen 2.5 0.5B — 2025 uniform full-prompt panel" in ledger
    assert "67.8%" in ledger
    assert "ties-in / assigned prompts" in ledger
    assert "Claude Opus 4 full supplement" in ledger
    assert "95.5%" in ledger
    assert "double-round" in ledger


def test_checked_in_generated_ledgers_match_renderer() -> None:
    ledger = render_claim_ledger()

    assert CLAIM_LEDGER_OUT.read_text(encoding="utf-8") == ledger
    assert CANONICAL_OUT.read_text(encoding="utf-8") == ledger.replace(
        "# Public Claim Ledger — Brie Domain Adaptation",
        "# Canonical Results — Brie Domain Adaptation",
        1,
    )
