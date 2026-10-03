# Brie Research Landscape

Snapshot: 2026-08-20. This repository is the canonical home for Brie training,
evaluation, paper, and release work. Hugging Face is the model-artifact host;
Zenodo is the publication record. Visibility on Hugging Face does not by itself
make an experiment a paper result.

## Canonical publication

| Item | Canonical location | Status |
|---|---|---|
| Paper source | `docs/PAPER_DRAFT_v5.md` | Current published source |
| Published PDF | `docs/karman-2026-small-data-domain-adaptation-v5.pdf` | Matches Zenodo v5 (MD5 `97cdecbc1ff22a4e91becc19ef00ef37`) |
| Zenodo record | https://zenodo.org/records/20723617 | v5, published 2026-06-16 |
| Concept DOI | https://doi.org/10.5281/zenodo.17657737 | Stable citation; resolves to latest version |
| Known corrections | `docs/PAPER_V5_ERRATA.md` | Apply when quoting v5 and when preparing the next version |
| Qwen 3B 2025 provenance | `docs/QWEN_3B_2025_JUDGE_PROVENANCE.md` | Adjudicates the split-subset Claude file and full Opus supplement |
| Llama 3B provenance | `docs/LLAMA_3B_JUDGE_PROVENANCE.md` | Adjudicates split-subset weighting and the 2026 invalid Sonnet attempt |
| Qwen 0.5B provenance | `docs/QWEN_0_5B_JUDGE_PROVENANCE.md` | Adjudicates the full Opus supplement and the semantic `Neither` result |
| Qwen 7B provenance | `docs/QWEN_7B_JUDGE_PROVENANCE.md` | Adjudicates tie policy, consensus terminology, and matched-panel scaling |
| Public claim map | `docs/PUBLIC_CLAIM_MAP.md` | Approved constructions, surface drift, and bounded correction scope |
| Aggregator | `compute_canonical_results.py` | Repaired; regenerates `docs/PUBLIC_CLAIM_LEDGER.md` from explicit adjudicated pass manifests |

## Published model family

| Model | Hugging Face repository | Local lineage/evidence | Paper status | Role |
|---|---|---|---|---|
| Qwen 2.5 7B | `closestfriend/brie-v2-7b` (public adapter) | `train_brie_v2_7b.py`; `evaluation/brie-7b/`; pinned 7B exports in `compute_canonical_results.py` | Included in v5 | Keeper for strongest published result and scaling endpoint |
| Qwen 2.5 3B | `closestfriend/brie-v2-3b` (public adapter) | `train_brie_v2.py`; corrected exports pinned in `compute_canonical_results.py` | Included in v1–v5 | Keeper for the canonical 3B reference |
| Llama 3.2 3B | `closestfriend/brie-llama-3b` (public adapter) | `train_brie_llama_3b.py`; corrected/pinned Llama exports | Included in v4–v5 | Keeper for cross-architecture and temporal-regression result |
| Qwen 2.5 0.5B | `closestfriend/brie-qwen2.5-0.5b` (public adapter) | `train_brie_v2.py`; corrected/pinned 0.5B exports | Included in v1–v5 | Keeper for lightweight baseline and first scaling point |

The public `closestfriend/brie-v2-qwen2.5-3b` repository is a later full-weight
distribution produced by merging `closestfriend/brie-v2-3b` into the Qwen 2.5
3B base model. The local publisher (`scripts/merge_and_push.py`) and live file
layout both support that lineage. The paper evaluation points to the adapter;
use `closestfriend/brie-v2-3b` as the canonical evaluated 3B artifact and treat
the merged repository as a deployment convenience, not a separate result.

## Experimental and unpublished work

| Workstream | Hugging Face state | Local evidence | Publication readiness |
|---|---|---|---|
| Qwen3 0.6B | `closestfriend/brie-v3-qwen3-0.6b` (public) | Training/test scripts and training log; limited evaluation references | Excluded from v5; reported performance is not strong enough to extend the core claim without a complete reconciled evaluation |
| Qwen 2.5 3B DPO | `closestfriend/brie-v2-3b-dpo` (private) | `scripts/train_dpo_trl.py`; `evaluation/brie-7b/dpo_vs_sft_3b.jsonl` and A/B scripts | Experimental; needs full blind SFT-vs-DPO and base comparisons, multi-judge aggregation, and OOD controls |
| Qwen3 8B | `closestfriend/brie-v3-qwen3-8b` (private) | Private `closestfriend/brie-qwen3-8b-eval` dataset; no canonical local summary | Experimental; generic model card and incomplete reproducibility trail |
| Qwen 2.5 7B merged | `closestfriend/brie-v2-7b-merged` (private) | Hosted artifact; no distinct paper evaluation | Packaging experiment, not a separate result |
| Qwen 2.5 7B GGUF | `closestfriend/brie-v2-7b-GGUF` (private) | Hosted artifact; GGUF files ignored locally | Distribution experiment, not a separate result |
| HF Jobs scratch | `closestfriend/brie7b-jobs` (private) | Job-generated artifacts | Infrastructure scratch, not a model claim |
| Qwen3.5 4B / 9B | No matching account repositories in the 2026-08-20 inventory | `train_brie_qwen35_4b.py`; `train_brie_qwen35_9b.py` | Training-script stage; no canonical outputs or evaluation |

Private datasets `closestfriend/brie-sft-data` and
`closestfriend/brie-qwen3-8b-eval` support experiments but are not public
reproducibility artifacts. Other private account repositories unrelated to
Brie are outside this map.

## Publication gate for a future v6

An experimental model enters the paper only after all of the following exist:

1. A documented training configuration and immutable model revision.
2. Blind, position-randomized comparisons against the matching base model.
3. A held-out in-domain set and an out-of-domain control set.
4. Multi-judge results across laboratories with explicit tie handling.
5. Canonical raw-file pins in `compute_canonical_results.py`.
6. A reproducible local summary connecting claims to raw JSONL evidence.
7. A model card whose metrics, base-model relationship, license, and paper link agree with the manuscript.

The most promising substantive v6 candidates are a completed Qwen3/Qwen3.5
scaling comparison or a defensible DPO-versus-SFT result. Editorial cleanup of
v5 alone should remain errata rather than trigger a new Zenodo version.
