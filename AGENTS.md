# AGENTS.md — Brie Domain Adaptation Research

## Project Overview

**Brie** is a small-data LoRA fine-tuning project: training small LLMs on human-curated,
LLM-authored data for continental philosophy and speculative reasoning tasks. The paper
describes the methodology and multi-judge blind evaluation framework.

**Zenodo concept DOI:** https://doi.org/10.5281/zenodo.17657737 (always resolves to latest)
**Zenodo latest (v5):** https://zenodo.org/records/20723617 — `karman-2026-small-data-domain-adaptation-v5.pdf`
**Current paper source:** `docs/PAPER_DRAFT_v5.md` (June 2026)
**Current PDF:** `docs/karman-2026-small-data-domain-adaptation-v5.pdf` (byte-identical to the Zenodo v5 file)
**Published-v5 errata:** `docs/PAPER_V5_ERRATA.md`
**Model and artifact map:** `LANDSCAPE.md`

---

## Models Trained

| Model | Adapter | Notes |
|-------|---------|-------|
| Qwen 2.5 7B | `closestfriend/brie-v2-7b` | Strongest on the 2026 panel; 93.0% (2025) and 85.5% (2026) ties-in means |
| Qwen 2.5 3B | `closestfriend/brie-v2-3b` | Published 3B reference; 88.9% uniform full-prompt 2025 mean, 90.5% expanded-panel sensitivity, 78.9% 2026 mean |
| Qwen 2.5 0.5B | `closestfriend/brie-qwen2.5-0.5b` | Lightweight published variant; 67.8% uniform full-prompt panel |
| Llama 3.2 3B | `closestfriend/brie-llama-3b` | Published cross-architecture comparison; temporal regression in 2026 |

Training scripts: `train_brie_v2.py`, `train_brie_llama_3b.py`, `train_brie_v2_7b.py`, etc.
Venv: `venv/` — use `venv/bin/python3.14` for all scripts.

Private Hugging Face repositories and local Qwen3/Qwen3.5/DPO work are experimental. Do not cite them as paper results until they have complete blind baseline comparisons, multi-judge aggregation, out-of-domain controls, and a reproducible summary. See `LANDSCAPE.md`.

---

## Evaluation Pipeline

### Key scripts
- `judge_multi_provider.py` — main multi-judge runner
- `comprehensive_evaluation_suite.py` — generates the comprehensive eval JSONL
- `judge_existing_outputs.py` — re-judges pre-generated outputs with a new judge
- `summarize_judge_results.py` — aggregates win rates from JSONL files
- `compare_all_judges.py` — cross-judge comparison table

### Eval file naming convention
```
exports/comprehensive_eval_{model}_final_{date}_judged_{judge}_{judgedate}.jsonl
```
- `model`: `7b`, `3b` (Qwen), `llama-3b`, `0.5b`
- `judge`: e.g. `anthropic_claude_haiku_4_5_20251001`, `google_gemini_3_pro_preview`, `openai_gpt_5`

### CORRECTED files
Files with `_CORRECTED` in the name had winner labels fixed (presentation order bug was corrected).
Always use `_CORRECTED` variants for Qwen 3B and 0.5B evals.

---

## Canonical Evaluation Results

### Qwen 2.5 3B — Comprehensive Eval (57 pairs)

**2025 unified comparison (v5 reconciliation):**
| Judge | Win Rate |
|-------|----------|
| Claude Opus 4 (full pass) | 78.9% |
| GPT-4o | 93.0% |
| Gemini 2.5 Flash Lite | 94.7% |
| **Three-judge mean** | **88.9%** |
| Cross-lab consensus (GPT-4o ↔ Gemini) | 91.2% (52/57 pairs) |

The contemporaneous four-model panel additionally includes Claude 3.5 Sonnet on an n=42 subset; its unweighted expanded-panel mean is **90.5%**. See `docs/QWEN_3B_2025_JUDGE_PROVENANCE.md` for why both aggregates are valid only with explicit coverage labels.

**2026 judges:**
| Judge | Win Rate |
|-------|----------|
| Claude Haiku 4.5 | 80.7% |
| Claude Sonnet 4.5 | 71.9% |
| GPT-5 | 87.7% |
| Gemini 3 Pro | 75.4% |
| **Four-Judge Average** | **78.9%** |

**Key file (2026 Qwen GPT-5):** `comprehensive_eval_3b_final_CORRECTED_judged_gpt_5_FINAL.jsonl`

---

### Qwen 2.5 7B — Comprehensive Eval (57 in-domain + 15 controls)

**2025 judges:** GPT-4o 91.2% ties-in (92.9% decisive), Gemini 2.5 Flash
Lite 94.7% ties-in (98.2% decisive); **two-judge mean 93.0% ties-in** and
**95.5% decisive**.

**2026 judges:** Gemini 3.1 Pro 89.5%, GPT-5 84.2% ties-in (87.3%
decisive), Claude Haiku 4.5 87.7%, Claude Sonnet 4.5 80.7%; **four-model mean
85.5% ties-in** and **86.3% decisive**. Out-of-domain average: **56.7%**.

Consensus: 39/57 unanimous Brie, 47/57 strict Brie majority, and 49/57 Brie
plurality after ties. See `docs/QWEN_7B_JUDGE_PROVENANCE.md`.

Canonical local summary and raw generation: `evaluation/brie-7b/COMPREHENSIVE_SUMMARY.md` and `evaluation/brie-7b/comprehensive_eval_7b_20260614_105859.jsonl`. Canonical judged files are pinned in `compute_canonical_results.py`.

---

### Llama 3.2 3B — Comprehensive Eval (57 pairs)

**2025 judges:**
| Judge | Win Rate |
|-------|----------|
| Claude Sonnet 4 | 73.8% (n=42 subset) |
| Claude Opus 4 | 80.0% (n=15 subset) |
| GPT-4o | 82.5% |
| Gemini 2.5 Flash Lite | 84.2% |
| **Average** | **80.1%** |

The 80.1% headline is an expanded four-model mean with unequal prompt coverage:
Sonnet n=42 and Opus n=15 are disjoint subsets, while GPT-4o and Gemini each
cover all 57 prompts. The alternative 80.7% value treats the pooled Claude
source as one n=57 input and is a three-source sensitivity summary, not a
three-judge mean.

**2026 judges:**
| Judge | Win Rate |
|-------|----------|
| Claude Haiku 4.5 | 75.4% |
| Claude Sonnet 4.5 | 57.9% (33/57 attempts; 1 invalid) |
| GPT-5 | 68.4% |
| Gemini 3 Pro | 56.1% |
| **Average** | **64.5%** |

The 64.5% headline conservatively retains the one invalid Sonnet attempt in
the assigned n=57 denominator. Excluding that structurally invalid judgment
produces a 64.7% valid-verdict sensitivity mean. See
`docs/LLAMA_3B_JUDGE_PROVENANCE.md` for the hashes and exact constructions.

Key files:
- Haiku: `comprehensive_eval_llama-3b_final_20251031_061239_judged_anthropic_claude_haiku_4_5_20251001_20260218_230641.jsonl`
- Sonnet: `comprehensive_eval_llama-3b_final_20251031_061239_judged_anthropic_claude_sonnet_4_5_20250929_20260218_231836.jsonl`
- GPT-5: `comprehensive_eval_llama-3b_final_CORRECTED_judged_gpt_5_FINAL.jsonl`
- Gemini: `comprehensive_eval_llama-3b_final_20251031_061239_judged_google_gemini_3_pro_preview_20260219_012221.jsonl`

---

### Qwen 2.5 0.5B — Comprehensive Eval

- **Primary:** 67.8% uniform full-prompt three-judge mean (Opus 4, GPT-4o,
  Gemini 2.5 Flash Lite; n=57 each).
- **Expanded sensitivity:** 69.9% after adding Sonnet on an n=42 subset.
- **Historical result:** 71.9% is the original split-Claude source (41/57),
  not a four-judge mean. See `docs/QWEN_0_5B_JUDGE_PROVENANCE.md`.

---

## Key Findings (Paper v5)

1. **Panel-dependent Qwen scaling**: 7B is strongest on the available 2026 panel and exact Haiku/Sonnet/GPT-5 overlap, but the matched 2025 GPT/Gemini panel has 3B at 93.9% and 7B at 93.0%; a strictly monotonic claim is not supported across every matched panel.
2. **Qwen 3B reconciliation**: 88.9% is the uniform full-prompt 2025 three-judge mean; 90.5% is the expanded four-model mean including partial Sonnet coverage (n=42); 78.9% is the 2026 four-judge mean.
3. **Llama temporal regression**: 80.1% avg (2025) → 64.5% avg (2026) — style without factual depth exposed by stronger judges.
4. **Architecture-dependent stability**: Qwen maintains philosophy domain scores; Llama drops to 10–50% in philosophy with 2026 judges.
5. **91.2%** is pairwise cross-lab agreement (GPT-4o ↔ Gemini, 52/57 pairs), not a uniform multi-judge win rate.

The published v5 PDF does not label every aggregate and denominator consistently. Treat `docs/PUBLIC_CLAIM_MAP.md`, the four model-specific provenance ledgers, and the generated `docs/PUBLIC_CLAIM_LEDGER.md` as authoritative. `compute_canonical_results.py` encodes those adjudications and regenerates the ledger from pinned raw JSONLs.

---

## Figures & PDF Pipeline

```bash
# Generate figures (run from project root)
venv/bin/python3.14 docs/generate_paper_figures_v2.py

# Generate PDF (run from docs/)
cd docs && ../venv/bin/python3.14 convert_paper_to_pdf_v5.py
```

Figures: `docs/figures/` — v5 includes the 7B scaling figures through figure10.
Key v5 figures: `figure9_scaling_comparison` and `figure10_7b_2026`.

Dependencies (install in venv if missing):
```bash
venv/bin/pip install matplotlib seaborn markdown weasyprint
```

---

## Environment

- Python 3.14 via `venv/` at project root
- API keys in `.env.local` (Anthropic, OpenAI, Gemini)
- Hardware: M4 Mac, 16GB — use MPS for local inference
- HuggingFace user: `closestfriend`

---

## Zenodo

**Current status:** v5 published 2026-06-16. Record is clean.

| Zenodo version | Record ID | DOI | File |
|---------------|-----------|-----|------|
| 1 | 17657738 | zenodo.17657738 | `Human-Curated-data-authoring-HK.pdf` |
| 2 | 18136316 | zenodo.18136316 | `karman-2025-small-data-domain-adaptation.pdf` |
| 3 | 18766154 | zenodo.18766154 | `karman-2026-small-data-domain-adaptation-v3.pdf` |
| 4 | 18767444 | zenodo.18767444 | `karman-2026-small-data-domain-adaptation-v4.pdf` |
| **5 (latest)** | **20723617** | **zenodo.20723617** | **`karman-2026-small-data-domain-adaptation-v5.pdf`** |

Concept DOI `10.5281/zenodo.17657737` always resolves to latest — this is what's cited in the paper subtitle and should not change on future uploads.

For a future version, use the new-version workflow documented by `docs/stage_v5.py` as a reference; update its hard-coded parent/version values before use. Publishing is irreversible. See `docs/zenodo-state-audit.md` for API gotchas.
