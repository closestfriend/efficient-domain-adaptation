# v5 Revision Blocks — Drafts for Review

Not yet integrated into `PAPER_DRAFT_v3.md`. Review and edit here; once approved,
paste into v5 and renumber sections.

Reconciling against `compute_canonical_results.py` is the rule: every numeric
claim below should resolve to a value in `docs/CANONICAL_RESULTS.md`.

---

## Draft §0 — Note on revisions

(Insert between abstract and §1 Introduction, dated. Suggested header in v5:
`## 0. Note on revisions (v5)` or as an unnumbered "Note added in revision"
block immediately under the abstract.)

> **Note added in v5 (May 2026).** Earlier versions of this report (v1–v4)
> headlined a **91.2% win rate** for the Qwen 2.5 3B fine-tune on in-domain
> tasks. That number was technically the sum of brie-preferred verdicts
> across two judges that evaluated *disjoint* prompt subsets in the original
> October 2025 evaluation — Claude 3.5 Sonnet (40/42) and Claude Opus 4
> (12/15), pooled as 52/57 = 91.2%. It is a defensible aggregate under the
> two-judge split-subset methodology used at the time, but it is not
> directly comparable to the uniform multi-judge rates introduced from v3
> onward, where every judge evaluates all 57 prompts.
>
> Under the unified methodology used throughout this revision, the
> corresponding 2025 figure is an **88.9% three-judge mean** (Claude 2025
> pooled 78.9%, GPT-4o 93.0%, Gemini 2.5 Flash Lite 94.7%) and the 2026
> figure is a **78.9% four-judge mean** (Claude Haiku 4.5 80.7%, Claude
> Sonnet 4.5 71.9%, GPT-5 87.7%, Gemini 3 Pro 75.4%). The earlier per-judge
> Sonnet 3.5 (95.2%) and Opus 4 (80.0%) numbers reflected a winner-label
> bug fix that was later superseded; recomputed against the current
> corrected data they are 81.0% (n=42 subset) and 73.3% (n=15 subset).
>
> The figure **91.2%** survives in this revision in exactly one place: the
> cross-laboratory pairwise agreement between GPT-4o and Gemini 2.5 Flash
> Lite on the Qwen 2.5 3B 2025 evaluation (52/57 cases, §4.1). That the
> headline win rate and the pairwise agreement landed on the same 52/57
> ratio is an arithmetic coincidence that obscured the methodology shift
> in v3 and v4 — both numbers were quoted as 91.2% without distinguishing
> them. v5 corrects that throughout.
>
> The original v1 abstract is reproduced verbatim in Appendix C for
> reference. A full source-of-truth aggregator is published with the code:
> `compute_canonical_results.py` regenerates every numeric claim in this
> report from the raw judged JSONLs.

---

## Draft Appendix C — Original report (November 2025)

(Insert as a numbered appendix near the end, after methodological appendices
but before the bibliography. Title and date stamp it clearly.)

> ### Appendix C. Original report abstract (v1, November 2025)
>
> The following text is the verbatim abstract of v1 of this report
> (`karman-2025-small-data-domain-adaptation.pdf`, Zenodo record 18136316),
> reproduced here so readers can compare the originally claimed findings
> with the revised methodology of v5. See §0 (Note on revisions) for the
> reconciliation; see `compute_canonical_results.py` in the code release for
> the source-of-truth aggregator.
>
> ---
>
> > **Human-Curated Data Authoring with LLMs: A Small-Data Approach to
> > Domain Adaptation**
> >
> > **Abstract.** Fine-tuning large language models for specialized
> > domains traditionally requires tens of thousands of training examples,
> > limiting accessibility for researchers and practitioners with domain
> > expertise but limited data collection resources. Recent work has
> > explored synthetic data generation through automated bootstrapping,
> > but these approaches lack the domain expertise and reasoning patterns
> > needed for specialized fields. We present a novel methodology where
> > training data is **authored through iterative discussions with LLMs**,
> > providing researchers direct control over domain expertise injection
> > and reasoning pattern curation.
> >
> > Using this approach, we generated 1,213 examples focused on
> > continental philosophy and speculative reasoning. Through controlled
> > experiments across multiple architectures (Qwen 2.5 3B, Llama 3.2 3B,
> > Qwen 2.5 0.5B) and rigorous multi-judge validation across three
> > independent laboratories (Anthropic, OpenAI, Google), we demonstrate
> > that our best model achieves **91.2% win rate on in-domain tasks**,
> > with 3B architectures showing 80–91% performance and 0.5B showing
> > 72% comprehensive performance against baseline models. Our multi-
> > judge evaluation demonstrates unanimous consensus across all four
> > judges (78.9–95.2% individual win rates) with 91.2% pairwise
> > agreement between independent laboratories (GPT-4o ↔ Gemini),
> > validating genuine quality improvements rather than judge-specific
> > biases. Our approach requires minimal computational resources (~$3
> > training cost on cloud GPUs) with substantially fewer examples than
> > typical fine-tuning datasets.
> >
> > Our results demonstrate that **human-directed data authoring** —
> > where LLMs serve as authoring tools rather than autonomous
> > generators — offers a reproducible, cost-effective framework for
> > domain-specific fine-tuning applicable to any specialized field. We
> > release our code, evaluation framework, and representative data
> > samples to facilitate adoption of this methodology.
>
> ---
>
> **Reconciliation against v5 methodology** (see §0 for narrative):
>
> | v1 claim | v5 status |
> |---|---|
> | "91.2% win rate on in-domain tasks" | Pooled rate across two judges judging disjoint subsets; under uniform multi-judge methodology, 2025 three-judge mean is 88.9% (Claude pooled, GPT-4o, Gemini). |
> | "78.9–95.2% individual win rates" across four judges | The 95.2% Sonnet 3.5 rate is on a 42-prompt subset and reflects a pre-final-correction winner mapping; corrected current-data range is 73.3–94.7% across the same set of judgments. |
> | "91.2% pairwise agreement between independent laboratories (GPT-4o ↔ Gemini)" | Unchanged. 52/57 = 91.23%. This is the only 91.2% figure that survives v5 intact. |
> | "1,213 examples" | Unchanged. |
> | "3 labs, 4 judges" (2025) | Expanded in v3+ to 8 judges across 2 generations (2025–2026). |
> | "~$3 training cost" | Unchanged. |
