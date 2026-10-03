from pathlib import Path

from scripts.audit_public_claims import audit_paths


def write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "README.md"
    path.write_text(text, encoding="utf-8")
    return path


def test_flags_codex_as_an_anthropic_judge(tmp_path: Path) -> None:
    findings = audit_paths([write(tmp_path, "Codex Haiku 4.5 judged the model")])
    assert {finding.code for finding in findings} == {"judge-attribution"}


def test_flags_unqualified_7b_double_rounding(tmp_path: Path) -> None:
    findings = audit_paths([write(tmp_path, "Qwen 7B achieves 95.6% win rate")])
    assert {finding.code for finding in findings} == {"qwen-7b-double-rounding"}


def test_flags_overstrong_scaling_and_forgetting_claims(tmp_path: Path) -> None:
    findings = audit_paths([
        write(
            tmp_path,
            "Performance scales monotonically from 0.5B to 7B. "
            "There is no catastrophic forgetting.",
        )
    ])
    assert {finding.code for finding in findings} == {
        "catastrophic-forgetting-certainty",
        "monotonic-scaling",
    }


def test_flags_49_of_57_as_a_strict_majority(tmp_path: Path) -> None:
    findings = audit_paths([write(tmp_path, "Brie has a majority on 49/57 prompts")])
    assert {finding.code for finding in findings} == {"consensus-terminology"}


def test_allows_qualified_current_wording(tmp_path: Path) -> None:
    path = write(
        tmp_path,
        "The published 95.6% is a double-rounding artifact; use 95.5% decisive. "
        "Scaling is panel-dependent, not universally monotonic. "
        "There is no evidence of catastrophic forgetting on the n=15 controls. "
        "Brie has a plurality on 49/57 and a strict majority on 47/57 prompts.",
    )
    assert audit_paths([path]) == []


def test_skips_files_marked_superseded(tmp_path: Path) -> None:
    path = write(
        tmp_path,
        "> **Status: superseded historical snapshot.**\n\n"
        "Qwen 7B achieves 95.6%; no catastrophic forgetting; monotonic scaling.",
    )
    assert audit_paths([path]) == []


def test_private_current_entry_points_are_clean() -> None:
    current = [
        Path("README.md"),
        Path("AGENTS.md"),
        Path("CLAUDE.md"),
        Path("LANDSCAPE.md"),
        Path("docs/PAPER_V5_ERRATA.md"),
        Path("docs/PUBLIC_CLAIM_MAP.md"),
        Path("docs/PUBLIC_CLAIM_LEDGER.md"),
    ]
    assert audit_paths(current) == []


def test_readme_links_current_publication_family_and_release_mirror() -> None:
    text = Path("README.md").read_text(encoding="utf-8")

    required = [
        "zenodo.org/records/20723617",
        "10.5281/zenodo.17657737",
        "closestfriend/efficient-domain-adaptation",
        "closestfriend/brie-qwen2.5-0.5b",
        "closestfriend/brie-v2-3b",
        "closestfriend/brie-llama-3b",
        "closestfriend/brie-v2-7b",
        "docs/PAPER_V5_ERRATA.md",
        "docs/PUBLIC_CLAIM_LEDGER.md",
    ]
    assert all(value in text for value in required)


def test_old_entry_points_are_explicitly_superseded() -> None:
    historical = [
        Path("EVALUATION_BRIE_3B.md"),
        Path("MODEL_CARD_3B.md"),
        Path("docs/general/EVALUATION_FRAMEWORK.md"),
    ]
    assert all(
        "superseded historical snapshot"
        in path.read_text(encoding="utf-8")[:4000].lower()
        for path in historical
    )
