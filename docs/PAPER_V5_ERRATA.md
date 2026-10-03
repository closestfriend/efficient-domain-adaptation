# Errata for Paper v5

This note records known inconsistencies in the PDF published as Zenodo record
[20723617](https://zenodo.org/records/20723617) on 2026-06-16. It does not alter
the published artifact. The concept DOI remains
[10.5281/zenodo.17657737](https://doi.org/10.5281/zenodo.17657737).

## Result reconciliation

Section 0 correctly establishes the comparable Qwen 2.5 3B result for the 2025
panel as an **88.9% three-judge mean**:

- Claude Opus 4 full-prompt pass: 78.9%
- GPT-4o: 93.0%
- Gemini 2.5 Flash Lite: 94.7%

Several later passages, tables, captions, and figures retain **90.5%** without
explaining that it is a different panel summary. The values have distinct,
reproducible meanings:

- **88.9%** is the uniform full-prompt three-judge mean (full Opus 4, GPT-4o,
  and Gemini; n=57 for every judge).
- **90.5%** is the expanded four-model mean that additionally includes Claude
  3.5 Sonnet on an n=42 subset.

The v5 error is incomplete labeling and propagation, not that 90.5% is
arithmetically invalid. For the primary cross-generational comparison, use
**88.9% (2025) → 78.9% (2026)** and report 90.5% as a sensitivity result. The
value **91.2%** is reserved for its explicitly labeled split-subset pooled rate
or GPT-4o ↔ Gemini pairwise agreement (52/57), not a uniform-panel win rate.

The adjudicated source for this panel is
`docs/QWEN_3B_2025_JUDGE_PROVENANCE.md`, reproduced by
`scripts/audit_claude_passes.py` and the repaired
`compute_canonical_results.py`. The generated cross-model table is
`docs/PUBLIC_CLAIM_LEDGER.md`.

The Qwen 2.5 0.5B row also labels **71.9%** as if it summarized four judges.
It is actually the original split-Claude source alone (41/57). For a uniform
full-prompt panel, use the Opus 4, GPT-4o, and Gemini 2.5 Flash Lite mean:
**67.8%**. The expanded four-model sensitivity mean is **69.9%**, with Sonnet
covering only n=42. See `docs/QWEN_0_5B_JUDGE_PROVENANCE.md`.

The Qwen 2.5 7B rows use a decisive-verdict convention while the other
architecture headlines retain ties. On the consistent ties-in convention, the
7B results are **93.0% (2025) → 85.5% (2026)**. The decisive sensitivity is
**95.5% → 86.3%**; 95.6% is a double-rounding artifact. The statement that
49/57 prompts had a Brie “majority” should read **47/57 strict majority** or
**49/57 plurality after ties**; 39/57 unanimous is correct.

The scale claim also requires qualification. On the identical 2025 GPT-4o and
Gemini panel, the ties-in means are 78.9% (0.5B), 93.9% (3B), and 93.0% (7B),
so the sequence is not strictly monotonic. The 7B does lead the 3B on their
exact three-model 2026 overlap. See `docs/QWEN_7B_JUDGE_PROVENANCE.md`.

## Model availability

The Code and Model Availability section omits the Qwen 2.5 7B adapter added in
v5. Its public repository is:

- Qwen 2.5 7B: https://huggingface.co/closestfriend/brie-v2-7b

The three listed model links remain valid. Private Qwen3 8B, DPO, merged, and
GGUF repositories are experiments and are not v5 releases.

## Residual pre-7B wording

Two passages survived from the earlier manuscript:

- The architecture-selection limitation says “Qwen 2.5 at two scales.” V5
  evaluates Qwen 2.5 at **three scales: 0.5B, 3B, and 7B**.
- Future work proposes “Scaling to 7B+ models.” The completed 7B study closes
  that step; the remaining direction is **scaling beyond 7B**.

## Training-procedure description (added 2026-10-02)

All of the following were verified from `trainer_state.json`, adapter blob
identity, raw-file line counts, and the Hugging Face commit API; the v6
manuscript states them in its Section 7.

- **Checkpoints.** v5 states all models trained for two full epochs and the
  final checkpoints were evaluated. In fact `load_best_model_at_end` copied
  the best-validation-loss checkpoint to each run root, which the evaluation
  suite loads: Qwen 0.5B and 3B were evaluated at **checkpoint-200**
  (epoch ≈1.38), Llama at checkpoint-300 of 304, and the 7B at its final
  checkpoint-152 (1 epoch). The HF-published adapters match the evaluated
  blobs (3B = checkpoint-200; 7B root promoted to checkpoint-152 on
  2026-06-02, before the 2026-06-14 evaluation).
- **Data files.** The models did not all train on the same file: Qwen
  0.5B/3B (290 steps) trained on the 1,153-example file; Llama (304 steps)
  and 7B (152 steps) trained on the 1,213-example file, which equals the
  1,153 training examples plus the 60 validation examples.
- **Validation leakage.** The 60 validation examples are all contained in the
  1,213-example file (Llama and 7B trained on them outright) and 44 of 60
  duplicate rows in the 1,153-example file. Best-checkpoint selection was
  therefore not held-out model selection.
- **Duplication.** The 1,213 rows contain 811 unique texts and 595 unique
  prompt–response pairs over 202 prompts (≈3 distinct responses per prompt,
  not ~6).
- **Evaluation set.** "57 prompts" is 57 judgments over 25 unique prompts
  (42 unique generation pairs for 0.5B/3B/Llama; the 7B regenerated all 57).
- **Judge labels.** Presentation order was randomized but the label was not:
  the adapted model always carried designation "B", so label bias is not
  controlled.
- **One adverse pass.** Of 26 canonical judge passes, 25 favor the adapter;
  the Qwen 0.5B Claude Opus 4 full pass favored the baseline (26/57, 45.6%)
  and is included in the 0.5B primary mean.
- **README configuration.** The published README's LoRA configuration (r=8,
  α=16, all attention modules) and final-loss figure (1.4824) do not match
  the shipped adapters (r=16, α=32, q_proj/v_proj) or any committed log.

## Publication policy

These corrections should be folded into the next substantive paper version.
They do not by themselves justify a new Zenodo release. A future version should
also regenerate every affected table, caption, figure, abstract statement, and
metadata description from the canonical aggregator before publication.
