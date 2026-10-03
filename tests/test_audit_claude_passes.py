import json
from pathlib import Path
from collections import defaultdict

from scripts.audit_claude_passes import (
    compare_passes,
    load_jsonl,
    stable_payload,
    summarize_pass,
    unweighted_mean,
)


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )


def row(
    prompt_num: int,
    *,
    order: str,
    winner: str,
    judgment: str,
) -> dict:
    return {
        "config_name": "philosophy",
        "prompt_num": prompt_num,
        "prompt": f"prompt {prompt_num}",
        "temperature": 0.7,
        "max_tokens": 256,
        "baseline_response": f"base {prompt_num}",
        "brie_response": f"brie {prompt_num}",
        "judge_model": "copied-input-model",
        "judgment": judgment,
        "presentation_order": order,
        "winner": winner,
        "timestamp": "copied timestamp",
    }


def test_stable_payload_ignores_rejudge_fields() -> None:
    first = row(1, order="AB", winner="brie", judgment="Winner: B")
    second = row(1, order="BA", winner="baseline", judgment="Winner: A")

    assert stable_payload(first) == stable_payload(second)


def test_compare_passes_counts_order_and_verdict_changes() -> None:
    first = [
        row(1, order="AB", winner="brie", judgment="Winner: B"),
        row(2, order="BA", winner="brie", judgment="Winner: B"),
        row(3, order="AB", winner="baseline", judgment="Winner: A"),
    ]
    second = [
        row(1, order="BA", winner="baseline", judgment="Winner: A"),
        row(2, order="BA", winner="brie", judgment="Winner: B"),
        row(3, order="BA", winner="tie", judgment="Winner: Tie"),
    ]

    result = compare_passes(first, second)

    assert result.rows == 3
    assert result.underlying_content_identical is True
    assert result.same_order == 1
    assert result.changed_order == 2
    assert result.same_verdict == 1
    assert result.changed_verdict == 2
    assert result.transitions == {
        "baseline->tie": 1,
        "brie->baseline": 1,
        "brie->brie": 1,
    }


def test_summary_counts_physical_first_position_wins() -> None:
    rows = [
        row(1, order="AB", winner="baseline", judgment="Winner: A"),
        row(2, order="AB", winner="brie", judgment="Winner: B"),
        row(3, order="BA", winner="brie", judgment="Winner: B"),
        row(4, order="BA", winner="tie", judgment="Winner: Tie"),
    ]

    summary = summarize_pass(rows)

    assert summary.winners == {"baseline": 1, "brie": 2, "tie": 1}
    assert summary.physical_first_wins == 2
    assert summary.decisive_rows == 3
    assert summary.valid_rows == 4
    assert summary.ties_in_rate == 50.0
    assert summary.valid_only_rate == 50.0
    assert summary.decisive_rate == 2 / 3 * 100


def test_summary_reports_invalid_attempt_denominators() -> None:
    rows = [
        row(1, order="AB", winner="brie", judgment="Winner: B"),
        row(2, order="BA", winner="unknown", judgment="malformed output"),
    ]

    summary = summarize_pass(rows)

    assert summary.invalid_winners == 1
    assert summary.valid_rows == 1
    assert summary.ties_in_rate == 50.0
    assert summary.valid_only_rate == 100.0


def test_unweighted_mean_preserves_judge_level_weighting() -> None:
    assert unweighted_mean([40 / 42 * 100, 12 / 15 * 100]) == 87.61904761904762


def test_real_qwen_files_reproduce_known_pass_difference() -> None:
    first = load_jsonl(
        Path("exports/comprehensive_eval_3b_final_20251018_175044_CORRECTED.jsonl")
    )
    rerun = load_jsonl(
        Path(
            "exports/comprehensive_eval_3b_final_20251018_175044_CORRECTED_"
            "judged_20251021_203743.jsonl"
        )
    )

    first_summary = summarize_pass(first)
    rerun_summary = summarize_pass(rerun)
    comparison = compare_passes(first, rerun)

    assert first_summary.winners == {"baseline": 5, "brie": 52}
    assert rerun_summary.winners == {"baseline": 11, "brie": 45, "tie": 1}
    assert comparison.underlying_content_identical is True
    assert comparison.same_verdict == 48
    assert comparison.changed_verdict == 9
    assert comparison.same_order == 28
    assert comparison.changed_order == 29


def test_real_qwen_0_5b_files_reproduce_full_opus_supplement() -> None:
    original = load_jsonl(
        Path("exports/comprehensive_eval_0.5b_final_20251016_220256_CORRECTED.jsonl")
    )
    full_opus = load_jsonl(
        Path(
            "exports/comprehensive_eval_0.5b_final_20251016_220256_CORRECTED_"
            "judged_20251021_203643.jsonl"
        )
    )

    original_summary = summarize_pass(original)
    full_opus_summary = summarize_pass(full_opus)
    comparison = compare_passes(original, full_opus)

    assert original_summary.winners == {"baseline": 15, "brie": 41, "unknown": 1}
    assert "Winner: Neither" in next(
        row["judgment"] for row in original if row["winner"] == "unknown"
    )
    assert full_opus_summary.winners == {"baseline": 28, "brie": 26, "tie": 3}
    assert comparison.underlying_content_identical
    assert comparison.changed_verdict == 16


def test_real_qwen_7b_files_reproduce_tie_policy_and_consensus() -> None:
    filenames = [
        "comprehensive_eval_7b_20260614_105859_judged_anthropic_"
        "claude_haiku_4_5_20260615_225415.jsonl",
        "comprehensive_eval_7b_20260614_105859_judged_anthropic_"
        "claude_sonnet_4_5_20260615_225003.jsonl",
        "comprehensive_eval_7b_20260614_105859_judged_openai_"
        "gpt_5_20260615_223044.jsonl",
        "comprehensive_eval_7b_20260614_105859_judged_google_"
        "gemini_3_1_pro_preview_20260615_224233.jsonl",
    ]
    passes = [load_jsonl(Path("exports") / filename) for filename in filenames]
    in_domain = [
        [row for row in rows if row["domain_kind"] == "in"] for rows in passes
    ]
    summaries = [summarize_pass(rows) for rows in in_domain]

    assert [summary.winners for summary in summaries] == [
        {"baseline": 7, "brie": 50},
        {"baseline": 11, "brie": 46},
        {"baseline": 7, "brie": 48, "tie": 2},
        {"baseline": 6, "brie": 51},
    ]
    assert round(unweighted_mean([s.ties_in_rate for s in summaries]), 1) == 85.5
    assert round(unweighted_mean([s.decisive_rate for s in summaries]), 1) == 86.3

    votes: dict[int, list[str]] = defaultdict(list)
    for rows in in_domain:
        for row in rows:
            votes[row["prompt_num"]].append(row["winner"])

    assert sum(all(vote == "brie" for vote in prompt) for prompt in votes.values()) == 39
    assert sum(prompt.count("brie") >= 3 for prompt in votes.values()) == 47
    assert sum(
        prompt.count("brie") > prompt.count("baseline") for prompt in votes.values()
    ) == 49
