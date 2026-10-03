# Brie Domain Adaptation Research

This is the canonical research home for Brie: a small-data LoRA study using
1,213 researcher-authored examples in continental philosophy, speculative
reasoning, and creative/contemplative writing. It contains training code, raw
evaluation outputs, provenance ledgers, manuscript sources, and release work.

The separately maintained public code/method mirror is
[`closestfriend/efficient-domain-adaptation`](https://github.com/closestfriend/efficient-domain-adaptation).
It has a distinct Git history and is not the research keeper.

## Publication status

- Stable concept DOI: [10.5281/zenodo.17657737](https://doi.org/10.5281/zenodo.17657737)
- Published paper v5: [Zenodo record 20723617](https://zenodo.org/records/20723617)
- Local v5 source: `docs/PAPER_DRAFT_v5.md`
- Known v5 corrections: `docs/PAPER_V5_ERRATA.md`
- Approved current claims: `docs/PUBLIC_CLAIM_MAP.md`
- Generated numeric ledger: `docs/PUBLIC_CLAIM_LEDGER.md`

Published adapters:

| Model | Hugging Face |
|---|---|
| Qwen 2.5 0.5B | [`closestfriend/brie-qwen2.5-0.5b`](https://huggingface.co/closestfriend/brie-qwen2.5-0.5b) |
| Qwen 2.5 3B | [`closestfriend/brie-v2-3b`](https://huggingface.co/closestfriend/brie-v2-3b) |
| Llama 3.2 3B | [`closestfriend/brie-llama-3b`](https://huggingface.co/closestfriend/brie-llama-3b) |
| Qwen 2.5 7B | [`closestfriend/brie-v2-7b`](https://huggingface.co/closestfriend/brie-v2-7b) |

`closestfriend/brie-v2-qwen2.5-3b` is a later full-weight distribution produced
by merging the published `closestfriend/brie-v2-3b` adapter into its base model.
The paper's evaluation provenance points to the adapter; the merged repository
is packaging of that lineage, not a separately evaluated result. Qwen3, DPO,
other merged/GGUF builds, and HF Jobs artifacts are experimental unless a future
release explicitly promotes them.

## Reconciled results

Primary rates retain ties and assigned prompts in the denominator.

| Model/panel | Primary rate | Required context |
|---|---:|---|
| Qwen 0.5B, 2025 | **67.8%** | Uniform full-prompt Opus/GPT-4o/Gemini mean; 69.9% expanded sensitivity with Sonnet n=42 |
| Qwen 3B, 2025 | **88.9%** | Uniform full-prompt Opus/GPT-4o/Gemini mean; 90.5% expanded sensitivity with Sonnet n=42 |
| Qwen 3B, 2026 | **78.9%** | Four-model mean, n=57 each |
| Llama 3B, 2025 | **80.1%** | Expanded four-model mean; Sonnet n=42 and Opus n=15 are disjoint subsets |
| Llama 3B, 2026 | **64.5%** | All-attempts mean; 64.7% is the valid-verdict sensitivity after one invalid Sonnet output |
| Qwen 7B, 2025 | **93.0%** | Two-model ties-in mean; 95.5% decisive sensitivity |
| Qwen 7B, 2026 | **85.5%** | Four-model ties-in mean; 86.3% decisive sensitivity |

The 7B has a strict Brie majority on 47/57 prompts, a Brie plurality after
ties on 49/57, and unanimous Brie preference on 39/57 under the 2026 panel.

Scaling is panel-dependent. On the identical 2025 GPT-4o/Gemini panel, Qwen
0.5B, 3B, and 7B score 78.9%, 93.9%, and 93.0% respectively. On the exact
2026 Haiku/Sonnet/GPT-5 overlap, 7B leads 3B by 84.2% to 80.1%. The evidence
supports a large 0.5B→3B gain and a 7B lead under the available 2026 panel,
but not a universally monotonic size claim.

The n=15 out-of-domain controls provide no evidence of catastrophic forgetting
under the tested panels; their size does not prove absence of regression.

## Evidence and reproducibility

Four evidence ledgers record immutable file hashes, counts, pass identity, and
reporting decisions:

- `docs/QWEN_0_5B_JUDGE_PROVENANCE.md`
- `docs/QWEN_3B_2025_JUDGE_PROVENANCE.md`
- `docs/LLAMA_3B_JUDGE_PROVENANCE.md`
- `docs/QWEN_7B_JUDGE_PROVENANCE.md`

Regenerate the cross-model ledger and run the focused evidence tests:

```bash
python3.14 compute_canonical_results.py
python3.14 -m pytest \
  tests/test_compute_canonical_results.py \
  tests/test_audit_claude_passes.py \
  tests/test_audit_public_claims.py -v
```

The aggregator treats the October 2025 Qwen re-judged files as full Opus 4
supplements, based on contemporaneous Git provenance. Their copied
`judge_model` fields are stale. It also preserves a Qwen 0.5B `Winner: Neither`
as a semantic tie and reports the Llama invalid output under both assigned and
valid denominators.

## Repository map

- Training: `train_brie_v2.py`, `train_brie_v2_7b.py`,
  `train_brie_llama_3b.py`, and `scripts/`
- Evaluation harness: `evaluation/`, `judge_multi_provider.py`,
  `judge_existing_outputs.py`
- Raw judged outputs: `exports/`
- 7B generation/evaluation: `evaluation/brie-7b/`
- Paper sources, figures, and publication ledgers: `docs/`
- Workspace lineage and keeper decisions: `LANDSCAPE.md`

Raw exports and historical drafts are retained for auditability. A filename
containing `_CORRECTED` records the winner-label correction for the known
presentation-order parser bug; it does not imply that later files supersede
the pass identity documented in the provenance ledgers.

## Evaluation limitations

- The study uses LLM judges rather than human preference panels.
- Some 2025 panels have unequal prompt coverage; those aggregates are labeled.
- The 7B 2025 panel has two judges, while its 2026 panel has four.
- The 3B and 7B 2026 panels use different Gemini point releases.
- Judge-generation differences describe preferences on identical outputs;
  explanations about why those preferences changed remain hypotheses.
- The private training corpus limits full data-level reproducibility; a sample
  and the evaluation evidence are retained in the repository.

## Citation

```bibtex
@misc{karman2026brie,
  author = {Hunter Karman},
  title = {Human-Curated Data Authoring with LLMs: A Small-Data Approach to Domain Adaptation},
  year = {2026},
  doi = {10.5281/zenodo.17657737},
  url = {https://doi.org/10.5281/zenodo.17657737}
}
```

Code is released under the repository license. Base models and public adapters
retain their respective upstream licenses and model-card terms.
