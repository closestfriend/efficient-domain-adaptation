#!/usr/bin/env python3
"""Reproduce the row-level comparison of the two October 2025 Claude files."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path


STABLE_FIELDS = (
    "config_name",
    "prompt_num",
    "prompt",
    "temperature",
    "max_tokens",
    "baseline_response",
    "brie_response",
)


@dataclass(frozen=True)
class PassSummary:
    rows: int
    winners: dict[str, int]
    orders: dict[str, int]
    recorded_models: dict[str, int]
    invalid_winners: int
    physical_first_wins: int
    decisive_rows: int

    @property
    def valid_rows(self) -> int:
        return self.rows - self.invalid_winners

    @property
    def ties_in_rate(self) -> float:
        return self.winners.get("brie", 0) / self.rows * 100 if self.rows else 0.0

    @property
    def valid_only_rate(self) -> float:
        return (
            self.winners.get("brie", 0) / self.valid_rows * 100
            if self.valid_rows
            else 0.0
        )

    @property
    def decisive_rate(self) -> float:
        return (
            self.winners.get("brie", 0) / self.decisive_rows * 100
            if self.decisive_rows
            else 0.0
        )


@dataclass(frozen=True)
class PassComparison:
    rows: int
    underlying_content_identical: bool
    same_order: int
    changed_order: int
    same_verdict: int
    changed_verdict: int
    same_order_same_verdict: int
    same_order_changed_verdict: int
    changed_order_same_verdict: int
    changed_order_changed_verdict: int
    transitions: dict[str, int]


def unweighted_mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def stable_payload(row: dict) -> tuple:
    return tuple(row.get(field) for field in STABLE_FIELDS)


def _physical_first_won(row: dict) -> bool:
    winner = row.get("winner")
    order = row.get("presentation_order")
    return (winner == "baseline" and order == "AB") or (
        winner == "brie" and order == "BA"
    )


def summarize_pass(rows: list[dict]) -> PassSummary:
    valid = {"baseline", "brie", "tie"}
    decisive = [row for row in rows if row.get("winner") in {"baseline", "brie"}]
    return PassSummary(
        rows=len(rows),
        winners=dict(sorted(Counter(row.get("winner") for row in rows).items())),
        orders=dict(
            sorted(Counter(row.get("presentation_order") for row in rows).items())
        ),
        recorded_models=dict(
            sorted(Counter(row.get("judge_model") for row in rows).items())
        ),
        invalid_winners=sum(row.get("winner") not in valid for row in rows),
        physical_first_wins=sum(_physical_first_won(row) for row in decisive),
        decisive_rows=len(decisive),
    )


def compare_passes(first: list[dict], second: list[dict]) -> PassComparison:
    if len(first) != len(second):
        raise ValueError(f"row-count mismatch: {len(first)} != {len(second)}")

    pairs = list(zip(first, second, strict=True))
    same_order = sum(a.get("presentation_order") == b.get("presentation_order") for a, b in pairs)
    same_verdict = sum(a.get("winner") == b.get("winner") for a, b in pairs)
    transitions = Counter(f"{a.get('winner')}->{b.get('winner')}" for a, b in pairs)

    return PassComparison(
        rows=len(pairs),
        underlying_content_identical=all(
            stable_payload(a) == stable_payload(b) for a, b in pairs
        ),
        same_order=same_order,
        changed_order=len(pairs) - same_order,
        same_verdict=same_verdict,
        changed_verdict=len(pairs) - same_verdict,
        same_order_same_verdict=sum(
            a.get("presentation_order") == b.get("presentation_order")
            and a.get("winner") == b.get("winner")
            for a, b in pairs
        ),
        same_order_changed_verdict=sum(
            a.get("presentation_order") == b.get("presentation_order")
            and a.get("winner") != b.get("winner")
            for a, b in pairs
        ),
        changed_order_same_verdict=sum(
            a.get("presentation_order") != b.get("presentation_order")
            and a.get("winner") == b.get("winner")
            for a, b in pairs
        ),
        changed_order_changed_verdict=sum(
            a.get("presentation_order") != b.get("presentation_order")
            and a.get("winner") != b.get("winner")
            for a, b in pairs
        ),
        transitions=dict(sorted(transitions.items())),
    )


def main() -> None:
    first_path = Path(
        "exports/comprehensive_eval_3b_final_20251018_175044_CORRECTED.jsonl"
    )
    opus_path = Path(
        "exports/comprehensive_eval_3b_final_20251018_175044_CORRECTED_"
        "judged_20251021_203743.jsonl"
    )
    first = load_jsonl(first_path)
    opus = load_jsonl(opus_path)
    print(json.dumps({
        "original_split_subset": summarize_pass(first).__dict__,
        "full_opus_supplement": summarize_pass(opus).__dict__,
        "comparison": compare_passes(first, opus).__dict__,
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
