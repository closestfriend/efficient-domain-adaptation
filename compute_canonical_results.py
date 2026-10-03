#!/usr/bin/env python3
"""Generate Brie claim tables from explicitly adjudicated evaluation passes.

Raw JSONLs and the model-specific provenance ledgers establish pass identity.
This module encodes those decisions so stale copied metadata, invalid outputs,
tie policy, and model-vs-lab weighting cannot silently change a headline.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).parent
CANONICAL_OUT = ROOT / "docs" / "CANONICAL_RESULTS.md"
CLAIM_LEDGER_OUT = ROOT / "docs" / "PUBLIC_CLAIM_LEDGER.md"

VALID_WINNERS = {"brie", "baseline", "tie"}
NEITHER_PATTERN = re.compile(r"(?im)^Winner:\s*Neither\s*$")


@dataclass(frozen=True)
class PassSpec:
    model: str
    year: int
    judge: str
    provider: str
    label: str
    file: str
    recorded_model: str | None = None
    domain: str | None = None
    normalize_neither: bool = False
    provenance: str = ""


@dataclass(frozen=True)
class PassResult:
    spec: PassSpec
    brie: int
    baseline: int
    tie: int
    invalid: int
    assigned: int

    @property
    def valid(self) -> int:
        return self.assigned - self.invalid

    @property
    def decisive(self) -> int:
        return self.brie + self.baseline

    @property
    def assigned_rate(self) -> float:
        return self.brie / self.assigned * 100 if self.assigned else 0.0

    @property
    def valid_rate(self) -> float:
        return self.brie / self.valid * 100 if self.valid else 0.0

    @property
    def decisive_rate(self) -> float:
        return self.brie / self.decisive * 100 if self.decisive else 0.0


@dataclass(frozen=True)
class PanelSpec:
    title: str
    role: str
    pass_groups: tuple[tuple[str, ...], ...]
    metric: str
    convention: str
    coverage: str
    note: str = ""


@dataclass(frozen=True)
class ClaimSummary:
    spec: PanelSpec
    rate: float
    group_rates: tuple[float, ...]
    input_labels: tuple[str, ...]


PASSES: dict[str, PassSpec] = {
    "qwen_0_5b_2025_original_pool": PassSpec(
        "Qwen 2.5 0.5B", 2025, "Split Claude source", "Anthropic",
        "Original split-Claude source",
        "comprehensive_eval_0.5b_final_20251016_220256_CORRECTED.jsonl",
        normalize_neither=True,
        provenance="Historical Sonnet n=42 / Opus n=15 source",
    ),
    "qwen_0_5b_2025_sonnet_subset": PassSpec(
        "Qwen 2.5 0.5B", 2025, "Claude 3.5 Sonnet", "Anthropic",
        "Claude 3.5 Sonnet subset",
        "comprehensive_eval_0.5b_final_20251016_220256_CORRECTED.jsonl",
        recorded_model="claude-3-5-sonnet-20241022",
        normalize_neither=True,
        provenance="Disjoint n=42 subset in original source",
    ),
    "qwen_0_5b_2025_opus_full": PassSpec(
        "Qwen 2.5 0.5B", 2025, "Claude Opus 4", "Anthropic",
        "Claude Opus 4 full supplement",
        "comprehensive_eval_0.5b_final_20251016_220256_CORRECTED_"
        "judged_20251021_203643.jsonl",
        provenance="Full n=57 supplement; copied judge_model metadata is stale",
    ),
    "qwen_0_5b_2025_gpt4o": PassSpec(
        "Qwen 2.5 0.5B", 2025, "GPT-4o", "OpenAI", "GPT-4o full pass",
        "comprehensive_eval_0.5b_final_20251016_220256_CORRECTED_"
        "judged_gpt_4o_20251021_181849.jsonl",
    ),
    "qwen_0_5b_2025_gemini": PassSpec(
        "Qwen 2.5 0.5B", 2025, "Gemini 2.5 Flash Lite", "Google",
        "Gemini 2.5 Flash Lite full pass",
        "comprehensive_eval_0.5b_final_20251016_220256_CORRECTED_"
        "judged_gemini_2_5_flash_lite_20251021_182548.jsonl",
    ),
    "qwen_3b_2025_original_pool": PassSpec(
        "Qwen 2.5 3B", 2025, "Split Claude source", "Anthropic",
        "Original split-Claude source",
        "comprehensive_eval_3b_final_20251018_175044_CORRECTED.jsonl",
        provenance="Historical Sonnet n=42 / Opus n=15 source",
    ),
    "qwen_3b_2025_sonnet_subset": PassSpec(
        "Qwen 2.5 3B", 2025, "Claude 3.5 Sonnet", "Anthropic",
        "Claude 3.5 Sonnet subset",
        "comprehensive_eval_3b_final_20251018_175044_CORRECTED.jsonl",
        recorded_model="claude-3-5-sonnet-20241022",
        provenance="Disjoint n=42 subset in original source",
    ),
    "qwen_3b_2025_opus_full": PassSpec(
        "Qwen 2.5 3B", 2025, "Claude Opus 4", "Anthropic",
        "Claude Opus 4 full supplement",
        "comprehensive_eval_3b_final_20251018_175044_CORRECTED_"
        "judged_20251021_203743.jsonl",
        provenance="Full n=57 supplement; copied judge_model metadata is stale",
    ),
    "qwen_3b_2025_gpt4o": PassSpec(
        "Qwen 2.5 3B", 2025, "GPT-4o", "OpenAI", "GPT-4o full pass",
        "comprehensive_eval_3b_final_20251018_175044_CORRECTED_"
        "judged_gpt_4o_20251021_182842.jsonl",
    ),
    "qwen_3b_2025_gemini": PassSpec(
        "Qwen 2.5 3B", 2025, "Gemini 2.5 Flash Lite", "Google",
        "Gemini 2.5 Flash Lite full pass",
        "comprehensive_eval_3b_final_20251018_175044_CORRECTED_"
        "judged_gemini_2_5_flash_lite_20251021_182943.jsonl",
    ),
    "qwen_3b_2026_haiku": PassSpec(
        "Qwen 2.5 3B", 2026, "Claude Haiku 4.5", "Anthropic", "Claude Haiku 4.5",
        "comprehensive_eval_3b_final_20251018_175044_CORRECTED_"
        "judged_anthropic_claude_haiku_4_5_20260124_012005.jsonl",
    ),
    "qwen_3b_2026_sonnet": PassSpec(
        "Qwen 2.5 3B", 2026, "Claude Sonnet 4.5", "Anthropic", "Claude Sonnet 4.5",
        "comprehensive_eval_3b_final_CORRECTED_judged_claude_sonnet_4_5_FINAL.jsonl",
    ),
    "qwen_3b_2026_gpt5": PassSpec(
        "Qwen 2.5 3B", 2026, "GPT-5", "OpenAI", "GPT-5",
        "comprehensive_eval_3b_final_CORRECTED_judged_gpt_5_FINAL.jsonl",
    ),
    "qwen_3b_2026_gemini": PassSpec(
        "Qwen 2.5 3B", 2026, "Gemini 3 Pro", "Google", "Gemini 3 Pro",
        "comprehensive_eval_3b_final_20251018_175044_CORRECTED_"
        "judged_google_gemini_3_pro_preview_20260212_130230.jsonl",
    ),
    "llama_3b_2025_original_pool": PassSpec(
        "Llama 3.2 3B", 2025, "Split Claude source", "Anthropic",
        "Original split-Claude source",
        "comprehensive_eval_llama-3b_final_20251031_061239.jsonl",
        provenance="Sonnet n=42 / Opus n=15 disjoint subsets",
    ),
    "llama_3b_2025_sonnet_subset": PassSpec(
        "Llama 3.2 3B", 2025, "Claude Sonnet 4", "Anthropic",
        "Claude Sonnet 4 subset",
        "comprehensive_eval_llama-3b_final_20251031_061239.jsonl",
        recorded_model="claude-sonnet-4-20250514",
    ),
    "llama_3b_2025_opus_subset": PassSpec(
        "Llama 3.2 3B", 2025, "Claude Opus 4", "Anthropic",
        "Claude Opus 4 subset",
        "comprehensive_eval_llama-3b_final_20251031_061239.jsonl",
        recorded_model="claude-opus-4-20250514",
    ),
    "llama_3b_2025_gpt4o": PassSpec(
        "Llama 3.2 3B", 2025, "GPT-4o", "OpenAI", "GPT-4o full pass",
        "comprehensive_eval_llama-3b_final_20251031_061239_"
        "judged_gpt_4o_20251031_002932.jsonl",
    ),
    "llama_3b_2025_gemini": PassSpec(
        "Llama 3.2 3B", 2025, "Gemini 2.5 Flash Lite", "Google",
        "Gemini 2.5 Flash Lite full pass",
        "comprehensive_eval_llama-3b_final_20251031_061239_"
        "judged_gemini_2_5_flash_lite_20251031_003024.jsonl",
    ),
    "llama_3b_2026_haiku": PassSpec(
        "Llama 3.2 3B", 2026, "Claude Haiku 4.5", "Anthropic", "Claude Haiku 4.5",
        "comprehensive_eval_llama-3b_final_20251031_061239_"
        "judged_anthropic_claude_haiku_4_5_20251001_20260218_230641.jsonl",
    ),
    "llama_3b_2026_sonnet": PassSpec(
        "Llama 3.2 3B", 2026, "Claude Sonnet 4.5", "Anthropic", "Claude Sonnet 4.5",
        "comprehensive_eval_llama-3b_final_20251031_061239_"
        "judged_anthropic_claude_sonnet_4_5_20250929_20260218_231836.jsonl",
    ),
    "llama_3b_2026_gpt5": PassSpec(
        "Llama 3.2 3B", 2026, "GPT-5", "OpenAI", "GPT-5",
        "comprehensive_eval_llama-3b_final_CORRECTED_judged_gpt_5_FINAL.jsonl",
    ),
    "llama_3b_2026_gemini": PassSpec(
        "Llama 3.2 3B", 2026, "Gemini 3 Pro", "Google", "Gemini 3 Pro",
        "comprehensive_eval_llama-3b_final_20251031_061239_"
        "judged_google_gemini_3_pro_preview_20260219_012221.jsonl",
    ),
    "qwen_7b_2025_gpt4o": PassSpec(
        "Qwen 2.5 7B", 2025, "GPT-4o", "OpenAI", "GPT-4o",
        "comprehensive_eval_7b_20260614_105859_judged_gpt_4o_20260614_045405.jsonl",
        domain="in",
    ),
    "qwen_7b_2025_gemini": PassSpec(
        "Qwen 2.5 7B", 2025, "Gemini 2.5 Flash Lite", "Google",
        "Gemini 2.5 Flash Lite",
        "comprehensive_eval_7b_20260614_105859_"
        "judged_gemini_2_5_flash_lite_20260614_045306.jsonl",
        domain="in",
    ),
    "qwen_7b_2026_haiku": PassSpec(
        "Qwen 2.5 7B", 2026, "Claude Haiku 4.5", "Anthropic", "Claude Haiku 4.5",
        "comprehensive_eval_7b_20260614_105859_"
        "judged_anthropic_claude_haiku_4_5_20260615_225415.jsonl",
        domain="in",
    ),
    "qwen_7b_2026_sonnet": PassSpec(
        "Qwen 2.5 7B", 2026, "Claude Sonnet 4.5", "Anthropic", "Claude Sonnet 4.5",
        "comprehensive_eval_7b_20260614_105859_"
        "judged_anthropic_claude_sonnet_4_5_20260615_225003.jsonl",
        domain="in",
    ),
    "qwen_7b_2026_gpt5": PassSpec(
        "Qwen 2.5 7B", 2026, "GPT-5", "OpenAI", "GPT-5",
        "comprehensive_eval_7b_20260614_105859_"
        "judged_openai_gpt_5_20260615_223044.jsonl",
        domain="in",
    ),
    "qwen_7b_2026_gemini": PassSpec(
        "Qwen 2.5 7B", 2026, "Gemini 3.1 Pro", "Google", "Gemini 3.1 Pro",
        "comprehensive_eval_7b_20260614_105859_"
        "judged_google_gemini_3_1_pro_preview_20260615_224233.jsonl",
        domain="in",
    ),
}


def _singletons(*keys: str) -> tuple[tuple[str, ...], ...]:
    return tuple((key,) for key in keys)


PANELS: dict[str, PanelSpec] = {
    "qwen_0_5b_2025_primary": PanelSpec(
        "Qwen 2.5 0.5B — 2025 uniform full-prompt panel", "Primary",
        _singletons("qwen_0_5b_2025_opus_full", "qwen_0_5b_2025_gpt4o", "qwen_0_5b_2025_gemini"),
        "assigned", "ties-in / assigned prompts", "Three models, n=57 each",
    ),
    "qwen_0_5b_2025_expanded": PanelSpec(
        "Qwen 2.5 0.5B — 2025 expanded panel", "Sensitivity",
        _singletons("qwen_0_5b_2025_sonnet_subset", "qwen_0_5b_2025_opus_full", "qwen_0_5b_2025_gpt4o", "qwen_0_5b_2025_gemini"),
        "assigned", "ties-in / assigned prompts", "Sonnet n=42; others n=57",
    ),
    "qwen_0_5b_2025_historical": PanelSpec(
        "Qwen 2.5 0.5B — original split-Claude source", "Historical",
        _singletons("qwen_0_5b_2025_original_pool"), "assigned",
        "ties-in / assigned prompts", "Split Sonnet n=42 / Opus n=15 source",
    ),
    "qwen_3b_2025_primary": PanelSpec(
        "Qwen 2.5 3B — 2025 uniform full-prompt panel", "Primary",
        _singletons("qwen_3b_2025_opus_full", "qwen_3b_2025_gpt4o", "qwen_3b_2025_gemini"),
        "assigned", "ties-in / assigned prompts", "Three models, n=57 each",
    ),
    "qwen_3b_2025_expanded": PanelSpec(
        "Qwen 2.5 3B — 2025 expanded panel", "Sensitivity",
        _singletons("qwen_3b_2025_sonnet_subset", "qwen_3b_2025_opus_full", "qwen_3b_2025_gpt4o", "qwen_3b_2025_gemini"),
        "assigned", "ties-in / assigned prompts", "Sonnet n=42; others n=57",
    ),
    "qwen_3b_2025_historical": PanelSpec(
        "Qwen 2.5 3B — original split-Claude source", "Historical",
        _singletons("qwen_3b_2025_original_pool"), "assigned",
        "ties-in / assigned prompts", "Split Sonnet n=42 / Opus n=15 source",
    ),
    "qwen_3b_2026_primary": PanelSpec(
        "Qwen 2.5 3B — 2026 four-model panel", "Primary",
        _singletons("qwen_3b_2026_haiku", "qwen_3b_2026_sonnet", "qwen_3b_2026_gpt5", "qwen_3b_2026_gemini"),
        "assigned", "ties-in / assigned prompts", "Four models, n=57 each",
    ),
    "llama_3b_2025_primary": PanelSpec(
        "Llama 3.2 3B — 2025 expanded panel", "Primary with coverage disclosure",
        _singletons("llama_3b_2025_sonnet_subset", "llama_3b_2025_opus_subset", "llama_3b_2025_gpt4o", "llama_3b_2025_gemini"),
        "assigned", "ties-in / assigned prompts", "Sonnet n=42; Opus n=15; GPT/Gemini n=57",
        "No uniform full-prompt Anthropic pass exists.",
    ),
    "llama_3b_2026_primary": PanelSpec(
        "Llama 3.2 3B — 2026 all-attempts panel", "Primary",
        _singletons("llama_3b_2026_haiku", "llama_3b_2026_sonnet", "llama_3b_2026_gpt5", "llama_3b_2026_gemini"),
        "assigned", "ties-in / assigned prompts", "Four models assigned n=57; one Sonnet output invalid",
    ),
    "llama_3b_2026_valid": PanelSpec(
        "Llama 3.2 3B — 2026 valid-verdict panel", "Sensitivity",
        _singletons("llama_3b_2026_haiku", "llama_3b_2026_sonnet", "llama_3b_2026_gpt5", "llama_3b_2026_gemini"),
        "valid", "ties-in / valid verdicts", "Sonnet n=56 valid; others n=57",
    ),
    "qwen_7b_2025_primary": PanelSpec(
        "Qwen 2.5 7B — 2025 ties-in panel", "Primary",
        _singletons("qwen_7b_2025_gpt4o", "qwen_7b_2025_gemini"),
        "assigned", "ties-in / assigned prompts", "Two models, n=57 each",
    ),
    "qwen_7b_2025_decisive": PanelSpec(
        "Qwen 2.5 7B — 2025 decisive panel", "Sensitivity",
        _singletons("qwen_7b_2025_gpt4o", "qwen_7b_2025_gemini"),
        "decisive", "Brie / decisive verdicts", "Per-model decisive denominators n=56 and n=55",
        "Exact mean rounds once to 95.5%; published 95.6% double-rounds displayed inputs.",
    ),
    "qwen_7b_2026_primary": PanelSpec(
        "Qwen 2.5 7B — 2026 ties-in panel", "Primary",
        _singletons("qwen_7b_2026_haiku", "qwen_7b_2026_sonnet", "qwen_7b_2026_gpt5", "qwen_7b_2026_gemini"),
        "assigned", "ties-in / assigned prompts", "Four models, n=57 each",
    ),
    "qwen_7b_2026_decisive": PanelSpec(
        "Qwen 2.5 7B — 2026 decisive panel", "Sensitivity",
        _singletons("qwen_7b_2026_haiku", "qwen_7b_2026_sonnet", "qwen_7b_2026_gpt5", "qwen_7b_2026_gemini"),
        "decisive", "Brie / decisive verdicts", "GPT-5 n=55 decisive; others n=57",
    ),
    "qwen_7b_2026_lab_decisive": PanelSpec(
        "Qwen 2.5 7B — 2026 three-lab decisive panel", "Alternative weighting",
        (("qwen_7b_2026_haiku", "qwen_7b_2026_sonnet"), ("qwen_7b_2026_gpt5",), ("qwen_7b_2026_gemini",)),
        "decisive", "lab-weighted decisive verdicts", "Anthropic models averaged before three-lab mean",
    ),
}


def _row_matches_spec(row: dict, spec: PassSpec) -> bool:
    if spec.domain is not None and row.get("domain_kind") != spec.domain:
        return False
    if spec.recorded_model is not None and row.get("judge_model") != spec.recorded_model:
        return False
    return True


def load_pass(spec: PassSpec, root: Path = ROOT) -> PassResult:
    """Load and count one adjudicated pass without trusting copied metadata."""
    path = root / "exports" / spec.file
    counts = {"brie": 0, "baseline": 0, "tie": 0, "invalid": 0}
    assigned = 0

    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            if not _row_matches_spec(row, spec):
                continue
            assigned += 1
            winner = row.get("winner")
            if winner not in VALID_WINNERS:
                judgment = str(row.get("judgment", ""))
                if spec.normalize_neither and NEITHER_PATTERN.search(judgment):
                    winner = "tie"
                else:
                    counts["invalid"] += 1
                    continue
            counts[winner] += 1

    return PassResult(
        spec=spec,
        brie=counts["brie"],
        baseline=counts["baseline"],
        tie=counts["tie"],
        invalid=counts["invalid"],
        assigned=assigned,
    )


def _metric(result: PassResult, metric: str) -> float:
    if metric == "assigned":
        return result.assigned_rate
    if metric == "valid":
        return result.valid_rate
    if metric == "decisive":
        return result.decisive_rate
    raise ValueError(f"Unknown panel metric: {metric}")


def build_claims(root: Path = ROOT) -> dict[str, ClaimSummary]:
    """Compute model- or lab-weighted claims from explicit pass groups."""
    results: dict[str, PassResult] = {}
    claims: dict[str, ClaimSummary] = {}

    for key, panel in PANELS.items():
        group_rates: list[float] = []
        labels: list[str] = []
        for group in panel.pass_groups:
            rates = []
            group_labels = []
            for pass_key in group:
                if pass_key not in results:
                    results[pass_key] = load_pass(PASSES[pass_key], root=root)
                rates.append(_metric(results[pass_key], panel.metric))
                group_labels.append(PASSES[pass_key].label)
            group_rates.append(sum(rates) / len(rates))
            labels.append(" + ".join(group_labels))
        claims[key] = ClaimSummary(
            spec=panel,
            rate=sum(group_rates) / len(group_rates),
            group_rates=tuple(group_rates),
            input_labels=tuple(labels),
        )
    return claims


def _referenced_pass_keys() -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for panel in PANELS.values():
        for group in panel.pass_groups:
            for key in group:
                if key not in seen:
                    seen.add(key)
                    ordered.append(key)
    return ordered


def render_claim_ledger(root: Path = ROOT) -> str:
    claims = build_claims(root=root)
    lines = [
        "# Public Claim Ledger — Brie Domain Adaptation",
        "",
        "Generated by `compute_canonical_results.py` from the raw JSONLs pinned",
        "below. Pass identity and reporting rules are adjudicated in",
        "`docs/PUBLIC_CLAIM_MAP.md` and the model-specific provenance ledgers.",
        "",
        "## Approved aggregate claims",
        "",
        "| Claim | Role | Rate | Convention | Coverage | Inputs |",
        "|---|---|---:|---|---|---|",
    ]
    for key, claim in claims.items():
        inputs = "; ".join(claim.input_labels)
        lines.append(
            f"| {claim.spec.title} | {claim.spec.role} | **{claim.rate:.1f}%** | "
            f"{claim.spec.convention} | {claim.spec.coverage} | {inputs} |"
        )
        if claim.spec.note:
            lines.append(f"| ↳ note | | | | {claim.spec.note} | `{key}` |")

    lines.extend([
        "",
        "## Source pass evidence",
        "",
        "| Pass | Model | Year | Judge/provider | Brie/base/tie/invalid | Assigned/valid | Assigned% | Valid% | Decisive% | Source |",
        "|---|---|---:|---|---|---|---:|---:|---:|---|",
    ])
    for pass_key in _referenced_pass_keys():
        result = load_pass(PASSES[pass_key], root=root)
        spec = result.spec
        lines.append(
            f"| {spec.label} | {spec.model} | {spec.year} | {spec.judge} / {spec.provider} | "
            f"{result.brie}/{result.baseline}/{result.tie}/{result.invalid} | "
            f"{result.assigned}/{result.valid} | {result.assigned_rate:.1f}% | "
            f"{result.valid_rate:.1f}% | {result.decisive_rate:.1f}% | `{spec.file}` |"
        )
        if spec.provenance:
            lines.append(f"| ↳ provenance | | | | {spec.provenance} | | | | | `{pass_key}` |")

    lines.extend([
        "",
        "## Interpretation guardrails",
        "",
        "- Primary cross-model claims use ties-in / assigned prompts.",
        "- `Winner: Neither` in the Qwen 0.5B source is normalized to a semantic tie; it is not deleted.",
        "- The Qwen 0.5B and 3B Oct-21 files are full Opus supplements despite stale copied `judge_model` metadata.",
        "- Llama 2026 contains one invalid Sonnet attempt; 64.5% retains the assignment and 64.7% is the valid-only sensitivity.",
        "- Qwen 7B 95.6% is a double-rounding artifact; the exact decisive mean rounds once to 95.5%.",
        "- A model-weighted mean and a lab-weighted mean are different estimands and must keep different labels.",
        "",
    ])
    return "\n".join(lines)


def main() -> None:
    ledger = render_claim_ledger()
    CLAIM_LEDGER_OUT.write_text(ledger, encoding="utf-8")
    CANONICAL_OUT.write_text(
        ledger.replace(
            "# Public Claim Ledger — Brie Domain Adaptation",
            "# Canonical Results — Brie Domain Adaptation",
            1,
        ),
        encoding="utf-8",
    )
    print(f"Wrote {CLAIM_LEDGER_OUT.relative_to(ROOT)}")
    print(f"Wrote {CANONICAL_OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
