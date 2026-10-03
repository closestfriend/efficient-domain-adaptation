#!/usr/bin/env python3
"""Flag prohibited or materially ambiguous claims on current Brie surfaces."""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from pathlib import Path


SUPERSEDED = re.compile(
    r"status:\s*(?:superseded|historical)|superseded historical snapshot",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Finding:
    path: Path
    line: int
    code: str
    message: str
    excerpt: str


@dataclass(frozen=True)
class Rule:
    code: str
    pattern: re.Pattern[str]
    message: str
    allowed: re.Pattern[str] | None = None


RULES = (
    Rule(
        "judge-attribution",
        re.compile(r"\bCodex\s+(?:Haiku|Sonnet|Opus|3(?:\.5)?)\b", re.IGNORECASE),
        "Anthropic judges must use their Claude model identity, not Codex.",
    ),
    Rule(
        "qwen-7b-double-rounding",
        re.compile(r"\b95\.6%"),
        "95.6% is a double-rounded 7B value; use 95.5% decisive with a label.",
        re.compile(
            r"double[- ]round|artifact|published|historical|superseded|"
            r"without a ties-in primary",
            re.IGNORECASE,
        ),
    ),
    Rule(
        "monotonic-scaling",
        re.compile(r"\bmonotonic(?:ally)?\b", re.IGNORECASE),
        "Scaling is panel-dependent and must not be stated as universally monotonic.",
        re.compile(
            r"panel-dependent|not (?:a )?(?:universally |strictly )?monotonic|"
            r"not supported|withdraw|overstrong",
            re.IGNORECASE,
        ),
    ),
    Rule(
        "catastrophic-forgetting-certainty",
        re.compile(r"\bno catastrophic forgetting\b", re.IGNORECASE),
        "Qualify this as no evidence on the stated control set.",
        re.compile(
            r"historical|superseded|categorical|overstrong|should read|qualify",
            re.IGNORECASE,
        ),
    ),
    Rule(
        "consensus-terminology",
        re.compile(r"(?:49/57.{0,80}\bmajority\b|\bmajority\b.{0,80}49/57)", re.IGNORECASE),
        "49/57 is a Brie plurality count; the strict-majority count is 47/57.",
        re.compile(
            r"plurality[\s\S]{0,40}49/57|49/57[\s\S]{0,40}plurality|"
            r"not a strict majority",
            re.IGNORECASE,
        ),
    ),
)


def _window(text: str, start: int, end: int, radius: int = 180) -> str:
    return text[max(0, start - radius) : min(len(text), end + radius)]


def _line_number(text: str, offset: int) -> int:
    return text.count("\n", 0, offset) + 1


def audit_path(path: Path) -> list[Finding]:
    text = path.read_text(encoding="utf-8")
    if SUPERSEDED.search(text[:600]):
        return []

    findings: list[Finding] = []
    for rule in RULES:
        for match in rule.pattern.finditer(text):
            context = _window(text, match.start(), match.end())
            if rule.allowed is not None and rule.allowed.search(context):
                continue
            findings.append(
                Finding(
                    path=path,
                    line=_line_number(text, match.start()),
                    code=rule.code,
                    message=rule.message,
                    excerpt=" ".join(context.split())[:240],
                )
            )
    return findings


def audit_paths(paths: list[Path]) -> list[Finding]:
    findings: list[Finding] = []
    for path in paths:
        findings.extend(audit_path(path))
    return findings


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path)
    args = parser.parse_args()
    findings = audit_paths(args.paths)
    for finding in findings:
        print(
            f"{finding.path}:{finding.line}: {finding.code}: "
            f"{finding.message}\n  {finding.excerpt}"
        )
    return 1 if findings else 0


if __name__ == "__main__":
    raise SystemExit(main())
