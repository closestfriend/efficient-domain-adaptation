# v5 Release Blocks — Qwen 2.5 7B (+ carries the v5 reconciliation blocks)

> This file holds the **7B additions** for the v5 release. Combined with the
> existing `PAPER_v5_REVISION_BLOCKS.md` (the reconciliation + Appendix C), the
> two together compose the complete **Zenodo v5** (linear next after the live v4).

**Status:** DRAFT for review. Not yet integrated.
**Base:** builds on `PAPER_DRAFT_v3.md` **plus** the unshipped `PAPER_v5_REVISION_BLOCKS.md`
(the 91.2% reconciliation + Appendix C). This supersedes the live Zenodo v4,
which has neither the reconciliation nor the 7B.

Numbers reconcile to `evaluation/brie-7b/COMPREHENSIVE_SUMMARY.md` (the 7B
source of truth) and `docs/CANONICAL_RESULTS.md` (the 0.5B/3B/Llama source).

**Convention note:** the paper reports each architecture as a *simple mean of
its judges' win rates* (e.g. Qwen 3B 2026 = 78.9% = mean of 4 judges). The 7B
blocks below follow that convention:
- 7B **2025** in-domain = mean(GPT-4o 92.9, Gemini 2.5 98.2) = **95.6%** *(2 judges; see caveat)*
- 7B **2026** in-domain = mean(Gemini 3.1 Pro 89.5, GPT-5 87.3, Haiku 4.5 87.7, Sonnet 4.5 80.7) = **86.3%**
- 7B **2026** out-of-domain = mean(53.3, 60.0, 66.7, 46.7) = **56.7%**

---

## DECISIONS NEEDED (please mark before I integrate + compile)

1. **Version label.** ✅ RESOLVED → **v5** (linear next after the live Zenodo v4;
   v6 would leave a phantom-missing v5). Aligns all three schemes at 5: Zenodo
   version field `5`, PDF `karman-2026-small-data-domain-adaptation-v5.pdf`,
   internal self-label "v5" (which the reconciliation §0 note already uses).
2. **Contact email.** ✅ RESOLVED → `hunter@hnsk.site` (was `hnshokrian@gmail.com`).
3. **Gemini judge substitution.** The 7B 2026 panel uses `gemini-3.1-pro`
   (Google's current Pro judge; `gemini-3-pro(-preview)` retired). The 3B/Llama
   used `gemini-3-pro-preview`. Note as a one-point-release substitution (my
   draft does), or re-judge the 7B's Gemini slot with a different model? (Recommend: note it.)
4. **2026 7B panel routing.** The 7B 2026 judges ran via OpenRouter (same as the
   3B's GPT-5/Gemini); fine to state that in Appendix D.

---

## Block 1 — Metadata header (replace lines 3–9)

> **Authors:** Hunter Karman
> **Affiliation:** Independent Researcher
> **Contact:** hunter@hnsk.site
> **Code:** https://github.com/closestfriend/efficient-domain-adaptation
> **Models:** https://huggingface.co/closestfriend
> **DOI:** https://doi.org/10.5281/zenodo.17657737
> **Date:** June 2026 (v5: Added Qwen 2.5 7B — largest model, strongest temporal
> stability; integrated the win-rate reconciliation; see §0)

---

## Block 2 — Abstract (replace §Abstract)

> Fine-tuning large language models for specialized domains traditionally
> requires tens of thousands of training examples, limiting accessibility for
> domain experts with limited data-collection resources. We present a
> methodology in which training data is **authored through iterative discussions
> with LLMs** — positioning the model as an authoring tool rather than an
> autonomous generator — giving the researcher direct control over domain
> expertise and reasoning patterns.
>
> Using this approach we authored 1,213 examples in continental philosophy and
> speculative reasoning, and fine-tuned four base models with identical data:
> **Qwen 2.5 0.5B, Llama 3.2 3B, Qwen 2.5 3B, and Qwen 2.5 7B**. We validate
> through blind, position-randomized A/B testing against base models, judged by
> independent LLMs across three laboratories (Anthropic, OpenAI, Google) and two
> model generations (2025 and 2026).
>
> Holding the dataset fixed, **in-domain win rate rises monotonically with base
> scale**: on the 2026 frontier-judge panel the fine-tunes reach 86.3% (7B),
> 78.9% (Qwen 3B), and 64.5% (Llama 3B), against ~50% parity out-of-domain in
> every case (no catastrophic forgetting). The 7B is both the strongest and the
> most temporally stable: it is preferred on 49 of 57 in-domain prompts, 39 of
> them unanimously across all four 2026 judges, while the longer response wins
> only 50.3% of the time — confirming the gains are register, not verbosity.
> Training cost was a few dollars of cloud GPU per model.
>
> A note on revision (§0) reconciles the win-rate reporting across versions: the
> earlier headline "91.2%" was a two-judge pooled figure under the original
> split-subset protocol; under the uniform multi-judge protocol used throughout,
> the Qwen 3B 2025 figure is an 88.9% three-judge mean. The "91.2%" survives
> only as the GPT-4o↔Gemini cross-lab agreement.
>
> Our results show that **human-directed data authoring** offers a reproducible,
> cost-effective framework for domain adaptation, and that its benefit scales
> cleanly with base-model size. We release code, the evaluation framework, and
> representative data samples.

---

## Block 3 — §1.1 Contributions (update items 2–4)

> 2. **Strong, scale-monotonic empirical validation.** 1,213 authored examples
>    yield in-domain win rates that rise with base size — 64–86% on the 2026
>    panel across Llama 3B, Qwen 3B, and Qwen 7B — validated by blind A/B testing
>    with independent judges from three laboratories across two model
>    generations. The Qwen 7B is preferred on 49/57 in-domain prompts (39
>    unanimous across four 2026 judges).
>
> 3. **Architecture- and scale-dependent temporal robustness.** Across judge
>    generations, the Qwen 7B is the most stable (95.6% 2025 → 86.3% 2026), Qwen
>    3B next (90.5%→78.9%), and Llama 3B regresses most (80.1%→64.5%), with 2026
>    judges identifying philosophical inaccuracies invisible to 2025 models.
>
> 4. **Controlled scaling study.** With identical training data across Qwen 2.5
>    0.5B / 3B / 7B and Llama 3.2 3B, we isolate the effect of base architecture
>    and size on small-data domain adaptation, holding the corpus constant.

---

## Block 4 — §4.1, new subsection (insert after "#### Qwen 2.5 3B (Best Performance)" block, before Llama)

> #### Qwen 2.5 7B (Largest Model)
>
> 2025 evaluation, blind A/B vs base Qwen 2.5 7B Instruct on the 57-prompt
> in-domain set:
>
> | Judge | Win Rate | Sample Size |
> |-------|----------|-------------|
> | GPT-4o | 92.9% | n=56 |
> | Gemini 2.5 Flash Lite | 98.2% | n=55 |
> | **Two-Judge Average** | **95.6%** | — |
>
> *Caveat: the 7B's 2025 panel comprises the two cross-lab judges (GPT-4o,
> Gemini 2.5); unlike the 3B it was not run against the 2025 Claude pool. Its
> four-judge comparison lives in the 2026 panel (§4.2).*

---

## Block 5 — §4.2, new 7B subsections (insert after the Llama 3.2 3B 2026 block)

> #### Qwen 2.5 7B 2026 Re-Evaluation
>
> | Judge | Win Rate | Sample Size | Notes |
> |-------|----------|-------------|-------|
> | Gemini 3.1 Pro | 89.5% | n=57 | Google Pro judge (3-pro retired → 3.1 Pro) |
> | GPT-5 | 87.3% | n=55 | Latest GPT flagship |
> | Claude Haiku 4.5 | 87.7% | n=57 | Near-frontier intelligence |
> | Claude Sonnet 4.5 | 80.7% | n=57 | State-of-the-art coding model |
> | **Average (2026)** | **86.3%** | - | vs. 95.6% with 2025 judges |
>
> The 7B shows the **smallest** generational drop of any architecture (−9.3 pts,
> vs. −11.6 for Qwen 3B and −15.6 for Llama 3B) and the **highest** 2026 average.
> A majority of judges prefer the fine-tune on 49 of 57 in-domain prompts, 39 of
> them unanimously across all four judges. Across the panel the longer response
> won 50.3% of decisive judgments — a coin flip — so the preference reflects
> register rather than length.
>
> #### Qwen 2.5 7B Out-of-Domain (2026 Judges)
>
> | Judge | Brie Win % |
> |-------|------------|
> | Claude Haiku 4.5 | 66.7% |
> | GPT-5 | 60.0% |
> | Gemini 3.1 Pro | 53.3% |
> | Claude Sonnet 4.5 | 46.7% |
> | **Average** | **56.7%** |
>
> Out-of-domain remains at parity (no catastrophic forgetting); the only clear
> regression is coding (1/4), consistent with the smaller models.
>
> #### Updated cross-architecture comparison (replace the two-row table)
>
> | Architecture | Params | 2025 Avg | 2026 Avg | Δ | Temporal Stability |
> |---|---|---|---|---|---|
> | **Qwen 2.5 7B** | 7B | 95.6% (2-judge) | **86.3%** | −9.3 | **Highest** |
> | Qwen 2.5 3B | 3B | 90.5% | 78.9% | −11.6 | High |
> | Llama 3.2 3B | 3B | 80.1% | 64.5% | −15.6 | Moderate |
> | Qwen 2.5 0.5B | 0.5B | 71.9% | — | — | Not re-evaluated |

---

## Block 6 — §4.3 Architecture Matters → reframe as Architecture AND Scale

> Holding training data fixed at 1,213 examples, in-domain win rate rises
> monotonically with base-model size, while out-of-domain stays at parity —
> capability added without capability lost:
>
> | Architecture | Params | 2025 Win Rate | 2026 Win Rate | OOD (2026) |
> |---|---|---|---|---|
> | **Qwen 2.5 7B** | 7B | 95.6% (2-judge) | **86.3%** | 56.7% (parity) |
> | Qwen 2.5 3B | 3B | 90.5% (95.2% peak) | 78.9% | ~49% (parity) |
> | Qwen 2.5 0.5B | 0.5B | 71.9% | — | 40% |
> | Llama 3.2 3B | 3B | 80.1% | 64.5% | parity |
>
> **Insights:**
> 1. **Scale helps, monotonically, with the dataset held constant** — 0.5B → 3B
>    → 7B improves in-domain win rate at every step (Qwen line), answering the
>    open question posed by the 3B results that a 7B "would likely show further
>    improvements."
> 2. **Larger base = more temporally stable.** The 7B has the smallest 2025→2026
>    drop, i.e. newer, harsher judges still strongly prefer it.
> 3. **Architecture still matters within a size class.** At 3B, Qwen >> Llama,
>    and the gap widens under 2026 judges that penalize Llama's style-over-
>    accuracy fine-tune.

---

## Block 7 — §6.1 Limitations (update + add)

> - **Specialization, not generalization.** All models specialize for philosophy/
>   creative writing; out-of-domain is parity at best and regresses on coding.
> - **Judge substitution (7B 2026).** Google's `gemini-3-pro(-preview)` used for
>   the 3B/Llama 2026 panel was retired before the 7B run; the 7B uses
>   `gemini-3.1-pro` (the current Pro-tier point release). The 7B 2026 panel was
>   routed via OpenRouter, as were the 3B's GPT-5/Gemini judges.
> - **Panel asymmetry.** The 7B's 2025 panel is two judges (GPT-4o, Gemini 2.5)
>   rather than four; its full four-judge comparison is the 2026 panel.
> - **Private training data.** The full 1,213-example corpus is not released (a
>   15-example sample is), so the data half is illustrative, not fully
>   reproducible.

---

## Block 8 — §7 Conclusion (insert sentence)

> Extending the study to Qwen 2.5 7B closes the loop on the scaling question the
> 3B results raised: with the dataset held fixed, the 7B is the strongest and
> most temporally stable model in the family (86.3% mean across four 2026
> frontier judges, 39/57 unanimous), while preserving out-of-domain parity. The
> benefit of human-directed data authoring scales cleanly with base size.

---

## Block 9 — Appendix D addition (7B 2026 details)

> ### Qwen 2.5 7B 2026 Re-Evaluation Details
> - **Generation:** HF GPU Job (A10G), fp16, LoRA adapter toggled on/off on the
>   same loaded weights; 72 prompts (57 in-domain identical to the 3B set + 15
>   out-of-domain), each at its own temperature/token budget.
> - **Judging:** blind, position-randomized, structured-output rubric (identical
>   to the 3B protocol), routed via OpenRouter: `openai/gpt-5`,
>   `google/gemini-3.1-pro-preview`, `anthropic/claude-sonnet-4.5`,
>   `anthropic/claude-haiku-4.5`.
> - **In-domain (n=57):** Gemini 3.1 Pro 89.5, GPT-5 87.3, Haiku 4.5 87.7,
>   Sonnet 4.5 80.7 → mean 86.3.
> - **Out-of-domain (n=15):** 66.7 / 60.0 / 53.3 / 46.7 → mean 56.7.
> - **Consensus:** 49/57 majority-brie, 39 unanimous (4/4). **Length:** longer
>   response won 50.3% (144/286) of decisive judgments.
> - An independent blind Claude-subagent pass (Sonnet 92.9 / Haiku 66.0
>   in-domain) corroborates the Anthropic judges.

---

## Figures (regenerated 2026-06-16, `generate_paper_figures_v2.py`)

- **NEW Figure 9 — Scaling** (`figure9_scaling.png`): in-domain win rate vs base
  size for the Qwen line (0.5B/3B/7B), 2025 vs 2026 judges. The v5 headline —
  monotonic rise, dataset fixed. Suggest placing in §4.3.
- **NEW Figure 10 — 7B 2026 panel** (`figure10_7b_2026.png`): the four 2026
  judges on the 7B (avg 86.3%). Place in §4.2's new 7B subsection.
- **UPDATED Figure 1** (`figure1_win_rates_by_architecture.png`): now 4
  architectures, 7B leading at 95.6%. Also switched Qwen 3B from the old
  conflated **91.2% → 90.5%** (the body's 4-judge average), advancing the v5
  reconciliation into the figures. The "91.2%" no longer appears as a win rate.
- All other figures re-rendered unchanged (PNG + PDF).

## Carry-forward — the unshipped v5 blocks still apply

`PAPER_v5_REVISION_BLOCKS.md` (§0 Note on revisions + Appendix C original
abstract) integrates **unchanged** and must ship in this version — it is what
makes the abstract's reconciliation note (Block 2) accurate. Integration order:
v3 body → apply v5 §0 + Appendix C → apply the 7B blocks above → renumber.

One tweak on integration: the carried §0 note reads "Note added in v5 (May
2026)" — update the date to **June 2026** (when v5 actually publishes), keeping
the "v5" label (now correct and consistent with the Zenodo version).
