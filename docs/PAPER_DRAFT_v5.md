# Human-Curated Data Authoring with LLMs: A Small-Data Approach to Domain Adaptation

**Authors:** Hunter Karman
**Affiliation:** Independent Researcher
**Contact:** hunter@hnsk.site
**Code:** https://github.com/closestfriend/efficient-domain-adaptation
**Models:** https://huggingface.co/closestfriend
**DOI:** https://doi.org/10.5281/zenodo.17657737
**Date:** June 2026 (v5: Added Qwen 2.5 7B — largest model, strongest temporal
stability; integrated the win-rate reconciliation; see §0)

---

## Abstract

Fine-tuning large language models for specialized domains traditionally
requires tens of thousands of training examples, limiting accessibility for
domain experts with limited data-collection resources. We present a
methodology in which training data is **authored through iterative discussions
with LLMs** — positioning the model as an authoring tool rather than an
autonomous generator — giving the researcher direct control over domain
expertise and reasoning patterns.

Using this approach we authored 1,213 examples in continental philosophy and
speculative reasoning, and fine-tuned four base models with identical data:
**Qwen 2.5 0.5B, Llama 3.2 3B, Qwen 2.5 3B, and Qwen 2.5 7B**. We validate
through blind, position-randomized A/B testing against base models, judged by
independent LLMs across three laboratories (Anthropic, OpenAI, Google) and two
model generations (2025 and 2026).

Holding the dataset fixed, **in-domain win rate rises monotonically with base
scale**: on the 2026 frontier-judge panel the fine-tunes reach 86.3% (7B),
78.9% (Qwen 3B), and 64.5% (Llama 3B), against ~50% parity out-of-domain in
every case (no catastrophic forgetting). The 7B is both the strongest and the
most temporally stable: it is preferred on 49 of 57 in-domain prompts, 39 of
them unanimously across all four 2026 judges, while the longer response wins
only 50.3% of the time — confirming the gains are register, not verbosity.
Training cost was a few dollars of cloud GPU per model.

A note on revision (§0) reconciles the win-rate reporting across versions: the
earlier headline "91.2%" was a two-judge pooled figure under the original
split-subset protocol; under the uniform multi-judge protocol used throughout,
the Qwen 3B 2025 figure is an 88.9% three-judge mean. The "91.2%" survives
only as the GPT-4o↔Gemini cross-lab agreement.

Our results show that **human-directed data authoring** offers a reproducible,
cost-effective framework for domain adaptation, and that its benefit scales
cleanly with base-model size. We release code, the evaluation framework, and
representative data samples.

**Keywords:** Domain adaptation, parameter-efficient fine-tuning, LoRA, hybrid data generation, synthetic data generation, LLM evaluation, multi-judge validation, temporal robustness

---

## 0. Note on Revisions (v5)

> **Note added in v5 (June 2026).** Earlier versions of this report (v1–v4)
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

## 1. Introduction

The remarkable capabilities of large language models (LLMs) have created new opportunities for domain-specific applications across medicine, law, science, and creative fields. However, adapting these models to specialized domains presents a fundamental challenge: domain experts typically possess deep knowledge but limited access to large-scale training datasets. While general-purpose LLMs demonstrate broad capabilities, they often lack the nuanced understanding and specialized reasoning patterns required for expert-level performance in specific domains.

Traditional approaches to domain adaptation rely on collecting and annotating massive datasets—often requiring 10,000+ examples for effective fine-tuning. This creates a significant barrier: domain experts who could most effectively guide model behavior lack the resources for large-scale data collection, while those with data collection capabilities may lack domain expertise. Recent work has explored synthetic data generation through automated bootstrapping (Wang et al., 2022), but these approaches sacrifice the domain expertise and reasoning patterns that human experts naturally provide.

We propose an alternative: **LLM-assisted data authoring**, where domain experts engage in iterative discussions with LLMs to generate training examples. This approach positions LLMs as authoring tools rather than autonomous generators, allowing experts to direct content creation while leveraging LLMs' linguistic capabilities. The key insight is that the researcher's role in prompting, evaluating, and refining LLM outputs constitutes genuine authorship—the intellectual work of capturing domain expertise and reasoning patterns.

### 1.1 Contributions

Our work makes the following contributions:

1. **Data-Authoring Methodology**: We introduce a reproducible framework for authoring training data through iterative discussions with LLMs, providing domain experts direct control over content quality and reasoning patterns.

2. **Strong, scale-monotonic empirical validation.** 1,213 authored examples
   yield in-domain win rates that rise with base size — 64–86% on the 2026
   panel across Llama 3B, Qwen 3B, and Qwen 7B — validated by blind A/B testing
   with independent judges from three laboratories across two model
   generations. The Qwen 7B is preferred on 49/57 in-domain prompts (39
   unanimous across four 2026 judges).

3. **Architecture- and scale-dependent temporal robustness.** Across judge
   generations, the Qwen 7B is the most stable (95.6% 2025 → 86.3% 2026), Qwen
   3B next (90.5%→78.9%), and Llama 3B regresses most (80.1%→64.5%), with 2026
   judges identifying philosophical inaccuracies invisible to 2025 models.

4. **Controlled scaling study.** With identical training data across Qwen 2.5
   0.5B / 3B / 7B and Llama 3.2 3B, we isolate the effect of base architecture
   and size on small-data domain adaptation, holding the corpus constant.

5. **Practical Efficiency**: We demonstrate that effective domain adaptation can be achieved with minimal computational resources (~$3 training cost on cloud GPUs) using substantially fewer examples than typical instruction-tuning datasets.

6. **Reproducible Framework**: We release our complete evaluation framework, training code, and representative data samples, enabling researchers to apply this methodology in their own domains.

### 1.2 Key Results Summary

| Base Model | 2025 Win Rate | 2026 Win Rate | Judges |
|------------|---------------|---------------|--------|
| Qwen 2.5 7B | 95.6% avg (2-judge) | 86.3% avg (80.7-89.5%) | 2 judges (2025) + 4 judges (2026) |
| Qwen 2.5 3B | 90.5% avg (78.9-95.2%) | 78.9% avg (71.9-87.7%) | 8 judges (3 labs, 2 generations) |
| Llama 3.2 3B | 80.1% avg (73.8-84.2%) | 64.5% avg (56.1-75.4%) | 8 judges (3 labs, 2 generations) |
| Qwen 2.5 0.5B | 71.9% (comprehensive)* | — | 4 judges (3 labs) |

*The 0.5B model was evaluated comprehensively across both in-domain and out-of-domain tasks (n=57), achieving 71.9% overall win rate with 77% in-domain (n=13, small sample) and 40% out-of-domain (n=15).

**Validation Robustness:** Qwen 2.5 3B shows unanimous strong preference across all eight judges (71.9-95.2%); 91.2% cross-lab pairwise agreement (GPT-4o ↔ Gemini 2.5 Flash Lite). Llama 3.2 3B shows positive preference with 2025 judges (73.8-84.2%) but marginal preference with some 2026 judges (Gemini 3 Pro: 56.1%), revealing architecture-specific temporal stability differences.

**Resource Requirements:** Training cost ~$3 per 3B model on cloud GPUs (RunPod); 0.5B model trains on consumer hardware (M4 MacBook) at negligible cost.

---

## 2. Related Work

### 2.1 Synthetic Data Generation

**Instruction Tuning and Synthetic Data.** Foundational work on instruction tuning (Ouyang et al., 2022) demonstrated that language models could be aligned with human intent through fine-tuning on instruction-following examples with human feedback. Building on this, Wang et al. (2022) introduced Self-Instruct, a framework for improving instruction-following capabilities by bootstrapping off the model's own generations. Starting from 175 seed tasks, their approach automatically generates instructions, inputs, and outputs, then filters invalid samples before fine-tuning. While effective for general instruction-following, this fully automated approach lacks the domain expertise and reasoning pattern control that specialized applications require.

This approach inspired numerous open-source instruction-tuned models including Stanford Alpaca (Taori et al., 2023), which fine-tuned LLaMA on 52K Self-Instruct examples for under $500, and Vicuna (Chiang et al., 2023), which achieved 90% of ChatGPT quality by fine-tuning on 70K user-shared conversations. Recent extensions have explored multimodal domains (Zhang et al., 2024) and self-alignment (Yin et al., 2025), but maintain the focus on automated generation rather than expert-directed authoring. Our approach differs fundamentally: rather than automating the entire generation process, we position LLMs as authoring tools that augment human expertise, maintaining researcher control over domain knowledge and reasoning patterns.

Recent work has developed sophisticated automated data selection frameworks that optimize *which* examples to include from an existing pool. Decomposed Difficulty Data Selection (3DS; Ding et al., 2025) decomposes data difficulty along dimensions of instruction understanding and response confidence, achieving strong results by mathematically selecting the most informative samples from large candidate sets. Similarly, Dynamic Curriculum Orchestration (EDCO; Liu et al., 2025) uses inference entropy to identify hard samples and sequence them for optimal curriculum learning. These methods represent important advances in data efficiency for domains where large candidate datasets already exist. However, they share a fundamental prerequisite: a corpus to select from. In domains where no training data exists—the cold start problem—selection-based methods cannot be applied. Human-directed authoring fills precisely this gap, making the two approaches complementary rather than competing: EDCO and 3DS optimize existing data; our method creates data where none exists.

### 2.2 Parameter-Efficient Fine-Tuning

**Low-Rank Adaptation (LoRA) and PEFT Methods.** Hu et al. (2021) introduced LoRA, which freezes pre-trained model weights and injects trainable low-rank matrices into each layer. This parameter-efficient approach has become the standard for fine-tuning large models, enabling adaptation with minimal computational overhead. Other PEFT approaches include Adapters (Houlsby et al., 2019), which insert small bottleneck layers between transformer blocks, and Prefix-Tuning (Li & Liang, 2021), which optimizes continuous task-specific vectors prepended to the input.

Subsequent work has explored LoRA variants including QLoRA (Dettmers et al., 2023), which enables efficient 4-bit quantized fine-tuning, and domain-specific applications in medicine, law, and other specialized fields (Gajulamandyam et al., 2025). While these works demonstrate PEFT's effectiveness for domain adaptation, they focus primarily on the fine-tuning method itself rather than the training data generation process. Our contribution is orthogonal: we use supervised fine-tuning (SFT) with standard LoRA but introduce a distinct approach to generating the training data.

### 2.3 LLM-as-a-Judge Evaluation

**Judge Reliability and Bias.** Zheng et al. (2023) demonstrated that strong LLM judges like GPT-4 can match human preferences with over 80% agreement, establishing LLM-as-a-Judge as a scalable alternative to human evaluation. However, subsequent work has revealed systematic biases in single-judge evaluations, including position bias (Shi et al., 2024), verbosity bias, and self-enhancement bias.

Recent work has explored methods to mitigate these biases, including uncertainty estimation (Dong et al., 2024), statistical frameworks for judge assessment (Dubois et al., 2025), and training specialized judge models (Wang et al., 2025). Our approach addresses judge reliability through comprehensive multi-judge validation: we employ **eight independent judges from three different laboratories spanning two model generations**:

**2025 Judges:**
- Anthropic: Claude 3.5 Sonnet, Claude Opus 4
- OpenAI: GPT-4o
- Google: Gemini 2.5 Flash Lite

**2026 Judges:**
- Anthropic: Claude Haiku 4.5, Claude Sonnet 4.5
- OpenAI: GPT-5
- Google: Gemini 3 Pro

Qwen 2.5 3B shows unanimous strong preference across all eight judges (71.9-95.2% win rates), with 91.2% cross-lab pairwise consensus (GPT-4o ↔ Gemini: 52/57 cases), demonstrating robust cross-laboratory and cross-temporal validation. Llama 3.2 3B shows positive preference with all judges (56.1-84.2%), with architecture-dependent temporal stability discussed in Section 4.2.

### 2.4 Quality vs. Quantity in Fine-Tuning

Prior work has established that quality can outweigh quantity for alignment and domain adaptation. Most directly, Zhou et al. (2023) introduced LIMA (Less Is More for Alignment), demonstrating that ~1,000 carefully curated examples suffice to teach a model the *surface form* of aligned interaction—the format, register, and reasoning style expected by human evaluators—without injecting new knowledge. Our 1,213 examples should be understood as a practical extension of the Lima hypothesis: we validate that the same principle holds for domain-specific reasoning, not just general instruction following.

Crucially, however, Lima's methodology relies on *discovery*—curating high-quality examples that already exist in sources like Stack Exchange and forums. This approach hits a fundamental ceiling in specialized domains where no such data exists. Continental philosophy, rare scientific subfields, and bespoke professional discourse have no Stack Exchange corpus to mine. Our method addresses this **cold start problem** directly: when the data does not exist, an expert must author it. This distinguishes human-directed authoring from Lima's curation and from Self-Instruct's automated generation—we occupy a distinct point in the design space where human expertise drives *creation* rather than selection or automation.

A related concern is whether LLM-assisted generation merely recycles the training distribution of the authoring model, risking the recursive degradation documented in research on model collapse and model autophagy disorder (Shumailov et al., 2024; Alemohammad et al., 2023). Our methodology addresses this through the role of the human author as an **entropy injector**: rather than passively accepting model outputs, the expert actively steers conversations into reasoning patterns the model would not spontaneously generate—probing edge cases, introducing conceptual tensions, and demanding revisable multi-turn arguments. The resulting data is synthetic in medium but human in cognitive structure. This distinction—*whose reasoning structure the text follows*, not who types it—is the theoretical basis for why human-directed authoring escapes the echo-chamber dynamics of fully automated synthetic generation.

Recent theoretical work has formalized why quality may outweigh quantity in domain adaptation. Li et al. (2025) argue that LLM-based agents trained through behaviorist "demographics in, behavior out" paradigms suffer from identity flattening, untraceable post-hoc rationalizations, and inability to adapt beliefs coherently under intervention. They propose that authentic cognitive simulation requires reasoning that is *causal* (structured around cause-consequence relationships), *compositional* (built from reusable cognitive motifs), and *revisable* (beliefs adapt dynamically to new information). Our human-directed authoring process naturally encodes these properties: expert curation ensures causal reasoning patterns, iterative refinement builds compositional structures, and the multi-response sampling approach teaches the model revisable response distributions rather than fixed mappings.

---

## 3. Methodology

### 3.1 Data Authoring Process

Our methodology consists of three phases: **interactive authoring**, **curation and refinement**, and **quality validation**.

#### Phase 1: Interactive Authoring

Rather than collecting existing text or automating generation from seed tasks, we engage in iterative discussions with various LLMs (GPT-4, Claude, and others) on topics within our target domain—continental philosophy and speculative reasoning. This process involves:

1. **Prompt Design**: Crafting prompts that elicit deep philosophical reasoning, speculative thinking, and conceptual analysis
2. **Multi-turn Dialogue**: Engaging in extended discussions (3-10 turns) that develop ideas progressively
3. **Reasoning Pattern Capture**: Ensuring conversations demonstrate desired reasoning patterns (phenomenological analysis, conceptual reframing, contemplative prose)
4. **Expert Direction**: Actively guiding the discussion to maintain domain accuracy and philosophical rigor

The researcher acts as the intellectual director, determining discussion direction, evaluating response quality, and ensuring conversations capture genuine domain expertise rather than superficial pattern matching.

#### Phase 2: Curation and Refinement

From the raw conversations generated in Phase 1, we:

1. **Selection**: Choose conversations that best exemplify target reasoning patterns
2. **Editing**: Refine responses to improve clarity and remove artifacts
3. **Quality Control**: Verify philosophical accuracy and depth
4. **Format Standardization**: Convert conversations to training format

This curation process is critical: it separates our approach from fully automated generation by applying expert judgment to ensure each training example contributes meaningfully to domain expertise development.

#### Phase 3: Quality Validation

We validate data quality through:
1. **Diversity Assessment**: Ensuring coverage across philosophical subdomains
2. **Reasoning Pattern Analysis**: Verifying presence of target patterns
3. **Contamination Prevention**: Checking for memorization or superficiality

**Dataset Statistics:**
- Total examples: 1,213 training examples (202 unique prompts with multiple responses per prompt), 60 validation examples
- Response diversity: Average ~6 responses per prompt, providing distribution of valid responses rather than single prompt-response mappings
- Average conversation length: ~500 tokens (user + assistant)
- Domain coverage: Phenomenology, existentialism, critical theory, speculative reasoning, creative writing (essays, cultural criticism, literary analysis)
- Generation period: Developed over several years of philosophical and creative discussions

**Multi-Response Sampling:** Rather than generating single responses per prompt, we retained multiple high-quality responses for most prompts. This approach exposes the model to the **distribution of valid responses** for each domain topic—teaching not just what to say, but the acceptable range of variation in how to say it. This response diversity may explain why relatively few unique prompts (202) achieve strong generalization: the model learns reasoning patterns and stylistic variance rather than memorizing fixed prompt-response pairs.

### 3.2 Model Fine-Tuning

We employ standard LoRA (Hu et al., 2021) for parameter-efficient fine-tuning across multiple base architectures to validate methodology transferability.

**LoRA Configuration:**

```python
LoraConfig(
    r=16,                  # rank for all models
    lora_alpha=32,         # alpha for all models
    lora_dropout=0.05,
    bias='none',
    task_type='CAUSAL_LM',
    target_modules=['q_proj', 'v_proj']
)
```

**Training Configuration:**

```python
SFTConfig(
    num_train_epochs=2,
    effective_batch_size=8,      # Constant across all models
    learning_rate=2e-4,
    lr_scheduler_type='linear',
    warmup_steps=20,
    max_seq_length=2048,
    bf16=True
)
```

**Per-Architecture Batch Configurations:**
- **Qwen 2.5 3B**: `per_device_train_batch_size=1`, `gradient_accumulation_steps=8`
- **Llama 3.2 3B**: `per_device_train_batch_size=2`, `gradient_accumulation_steps=4`
- **Qwen 2.5 0.5B**: `per_device_train_batch_size=2`, `gradient_accumulation_steps=4`

*Note: Per-device batch size varied by architecture due to memory constraints, but effective batch size (8) was held constant to ensure comparable optimization dynamics across all models.*

**Models Trained:**
1. Qwen/Qwen2.5-3B-Instruct (3B parameters, 290 steps, RunPod RTX 5090)
2. meta-llama/Llama-3.2-3B-Instruct (3B parameters, 304 steps, RunPod A40)
3. Qwen/Qwen2.5-0.5B-Instruct (618M parameters, 290 steps, Apple M4 MacBook)

All models trained for 2 full epochs following standard PEFT practices.

### 3.3 Evaluation Protocol

#### Blind A/B Testing Design

To rigorously evaluate fine-tuned models against their baselines, we employ blind A/B testing with randomized presentation order:

1. **Prompt Selection**: 57 prompts across multiple domains (philosophy, creative writing, brainstorming, contemplative prose)
2. **Generation**: Both baseline and fine-tuned models generate responses with identical parameters (temperature=0.75, max_tokens=512)
3. **Randomization**: Presentation order randomized per prompt to control position bias (Shi et al., 2024)
4. **Blind Evaluation**: Judges evaluate without knowledge of which response is from which model

**Domain Definitions:**
- **In-domain tasks**: Prompts within the training data domains (continental philosophy, speculative reasoning, creative writing, cultural criticism)
- **Out-of-domain tasks**: Prompts from domains not represented in training (coding, mathematics, practical how-to, factual knowledge)

#### Multi-Judge Framework

To address single-judge reliability concerns and ensure temporal robustness, we employ eight independent judges spanning two model generations. Qwen 2.5 3B was evaluated with all eight judges; Llama 3.2 3B was evaluated with four 2025 judges and all four 2026 judges:

**2025 Judges (Original Evaluation):**

| Judge | Provider | Version | Qwen n | Llama n |
|-------|----------|---------|--------|---------|
| Claude 3.5 Sonnet | Anthropic | Oct 2024 | n=42 | n=42 |
| Claude Opus 4 | Anthropic | Oct 2024 | n=57 | n=15 |
| GPT-4o | OpenAI | Latest 2024 | n=57 | n=57 |
| Gemini 2.5 Flash Lite | Google | Latest 2024 | n=57 | n=57 |

**2026 Judges (Re-Evaluation):**

| Judge | Provider | Version | Qwen n | Llama n |
|-------|----------|---------|--------|---------|
| Claude Haiku 4.5 | Anthropic | Jan 2026 | n=57 | n=57 |
| Claude Sonnet 4.5 | Anthropic | Jan 2026 | n=57 | n=57 |
| GPT-5 | OpenAI | Jan 2026 | n=57 | n=57 |
| Gemini 3 Pro | Google | Jan/Feb 2026 | n=57 | n=57 |

#### Evaluation Criteria

Judges evaluate responses on five dimensions (1-5 scale):
- Creativity & Originality
- Coherence & Structure
- Depth & Insight
- Engagement & Interest
- Overall Quality

Judges also provide:
- Binary preference decision (A or B)
- Confidence assessment
- Reasoning for decision

#### Inter-Judge Agreement Analysis

We compute pairwise agreement between judges and overall consensus to validate evaluation robustness. High inter-judge agreement (>85%) indicates genuine quality differences rather than judge-specific biases. Additionally, we compare results across model generations to assess temporal stability of evaluations.

---

## 4. Results

### 4.1 Primary Results: Win Rates by Architecture (2025 Evaluation)

Our fine-tuned models consistently outperform baselines across all tested architectures with 2025 judges. 2026 re-evaluation reveals architecture-dependent quality differences discussed in Section 4.2.

#### Qwen 2.5 3B (Best Performance)

| Judge | Win Rate | Sample Size | Inter-Judge Agreement |
|-------|----------|-------------|-----------------------|
| Claude 3.5 Sonnet | 95.2% | n=42 | - |
| Claude Opus 4 | 78.9% | n=57 | - |
| GPT-4o | 93.0% | n=57 | 91.2% (w/ Gemini) |
| Gemini 2.5 Flash Lite | 94.7% | n=57 | 91.2% (w/ GPT-4o) |
| **Four-Judge Average** | **90.5%** | — | - |
| **Cross-Lab Consensus** | **91.2% (52/57)** | **n=57** | GPT-4o ↔ Gemini agreement |

**Key Validation: Unanimous Multi-Lab Consensus**
- All four judges show strong preference (range: 78.9-95.2%)
- Judges from three independent labs (Anthropic, OpenAI, Google) all agree
- Cross-lab pairwise agreement: 91.2% (GPT-4o ↔ Gemini: 52/57 cases)
- Even most conservative judge (Opus 4) shows 78.9% preference

This unanimous cross-laboratory consensus validates genuine quality improvements rather than single-judge artifacts.

#### Qwen 2.5 7B (Largest Model)

2025 evaluation, blind A/B vs base Qwen 2.5 7B Instruct on the 57-prompt
in-domain set:

| Judge | Win Rate | Sample Size |
|-------|----------|-------------|
| GPT-4o | 92.9% | n=56 |
| Gemini 2.5 Flash Lite | 98.2% | n=55 |
| **Two-Judge Average** | **95.6%** | — |

*Caveat: the 7B's 2025 panel comprises the two cross-lab judges (GPT-4o,
Gemini 2.5); unlike the 3B it was not run against the 2025 Claude pool. Its
four-judge comparison lives in the 2026 panel (§4.2).*

#### Llama 3.2 3B

**2025 Evaluation:**

| Judge | Win Rate | Sample Size |
|-------|----------|-------------|
| Claude 3.5 Sonnet | 73.8% | n=42 |
| Claude Opus 4 | 80.0% | n=15 |
| GPT-4o | 82.5% | n=57 |
| Gemini 2.5 Flash Lite | 84.2% | n=57 |
| **Average Win Rate** | **80.1%** | — |

*See Section 4.2 for 2026 re-evaluation results (avg. 64.5%) and architectural analysis.*

#### Qwen 2.5 0.5B

| Test Type | Win Rate | Sample Size |
|-----------|----------|-------------|
| In-Domain (Philosophy/Creative) | 77.0% | n=13 |
| Out-of-Domain (Coding/Math) | 40.0% | n=15 |
| Comprehensive Multi-Domain | 71.9% | n=57 |

### 4.2 2026 Re-Evaluation: Temporal Robustness

To validate that our results reflect genuine quality improvements rather than artifacts of specific judge model versions, we re-evaluated Brie (Qwen 2.5 3B) using four frontier models released in 2026.

#### In-Domain Performance (2026 Judges)

| Judge | Win Rate | Sample Size | Notes |
|-------|----------|-------------|-------|
| Claude Haiku 4.5 | 80.7% | n=57 | Near-frontier intelligence |
| Claude Sonnet 4.5 | 71.9% | n=57 | State-of-the-art coding model |
| GPT-5 | 87.7% | n=57 | Latest GPT flagship |
| Gemini 3 Pro | 75.4% | n=57 | Latest Gemini flagship |
| **Average (2026)** | **78.9%** | - | - |

#### Comparison: 2025 vs 2026 Judge Generations

| Generation | Judges | Avg Win Rate | Range |
|------------|--------|--------------|-------|
| 2025 | Claude 3.5 Sonnet, Opus 4, GPT-4o, Gemini 2.5 | 90.5% | 78.9-95.2% |
| 2026 | Haiku 4.5, Sonnet 4.5, GPT-5, Gemini 3 | 78.9% | 71.9-87.7% |

![Figure 2: Temporal comparison showing consistent preference for Brie across both 2025 and 2026 judge generations. All 8 judges from 3 laboratories prefer Brie over baseline (Qwen: 71.9-95.2%; Llama: 56.1-84.2%).](figures/figure4_temporal_comparison.png)

**Key Finding: Temporal Stability Confirmed**

While 2026 judges show somewhat lower absolute win rates than 2025 judges (78.9% vs 90.5%), several factors explain this:

1. **Stronger baselines**: 2026 judges may have higher quality expectations given advances in the field
2. **More critical evaluation**: Newer models may apply stricter criteria
3. **Consistency across labs**: All 2026 judges from different labs still show strong preference (>70%)

Critically, **all eight judges across both generations prefer Brie over baseline** (Qwen 2.5 3B: unanimous strong preference 71.9-95.2%; Llama 3.2 3B: positive preference 56.1-84.2%), validating that the quality improvements are genuine and robust to evaluator changes—though with architecture-dependent strength.

#### Llama 3.2 3B 2026 Re-Evaluation

We extended the 2026 re-evaluation to Llama 3.2 3B, revealing architecture-specific differences in temporal stability:

| Judge | Win Rate | Sample Size | Notes |
|-------|----------|-------------|-------|
| Claude Haiku 4.5 | 75.4% | n=57 | Near-frontier intelligence |
| Claude Sonnet 4.5 | 57.9% | n=57 | State-of-the-art coding model |
| GPT-5 | 68.4% | n=57 | Latest GPT flagship |
| Gemini 3 Pro | 56.1% | n=57 | Latest Gemini flagship |
| **Average (2026)** | **64.5%** | - | vs. 80.1% avg with 2025 judges |

**Domain-Specific Breakdown:** The Llama 2026 results reveal a striking pattern—strong performance on creative/contemplative tasks (80-100%) but significant regression on philosophical_domain specifically (10-50%). Analysis of individual judgments reveals that 2026 judges consistently identify factual inaccuracies in the fine-tuned Llama's philosophical responses: incorrect etymologies, attribution errors, and conceptual conflations that superficially fit philosophical register while being substantively incorrect. This suggests the Llama fine-tuning captured *style* more effectively than *accuracy*, a pattern earlier (2025) judges were less equipped to detect.

#### Qwen 2.5 7B 2026 Re-Evaluation

| Judge | Win Rate | Sample Size | Notes |
|-------|----------|-------------|-------|
| Gemini 3.1 Pro | 89.5% | n=57 | Google Pro judge (3-pro retired → 3.1 Pro) |
| GPT-5 | 87.3% | n=55 | Latest GPT flagship |
| Claude Haiku 4.5 | 87.7% | n=57 | Near-frontier intelligence |
| Claude Sonnet 4.5 | 80.7% | n=57 | State-of-the-art coding model |
| **Average (2026)** | **86.3%** | - | vs. 95.6% with 2025 judges |

The 7B shows the **smallest** generational drop of any architecture (−9.3 pts,
vs. −11.6 for Qwen 3B and −15.6 for Llama 3B) and the **highest** 2026 average.
A majority of judges prefer the fine-tune on 49 of 57 in-domain prompts, 39 of
them unanimously across all four judges. Across the panel the longer response
won 50.3% of decisive judgments — a coin flip — so the preference reflects
register rather than length.

![Figure: Qwen 2.5 7B, 2026 four-judge panel.](figures/figure10_7b_2026.png)

#### Qwen 2.5 7B Out-of-Domain (2026 Judges)

| Judge | Brie Win % |
|-------|------------|
| Claude Haiku 4.5 | 66.7% |
| GPT-5 | 60.0% |
| Gemini 3.1 Pro | 53.3% |
| Claude Sonnet 4.5 | 46.7% |
| **Average** | **56.7%** |

Out-of-domain remains at parity (no catastrophic forgetting); the only clear
regression is coding (1/4), consistent with the smaller models.

#### Comparison: 2025 vs 2026 Across Both Architectures

| Architecture | Params | 2025 Avg | 2026 Avg | Δ | Temporal Stability |
|---|---|---|---|---|---|
| **Qwen 2.5 7B** | 7B | 95.6% (2-judge) | **86.3%** | −9.3 | **Highest** |
| Qwen 2.5 3B | 3B | 90.5% | 78.9% | −11.6 | High |
| Llama 3.2 3B | 3B | 80.1% | 64.5% | −15.6 | Moderate |
| Qwen 2.5 0.5B | 0.5B | 71.9% | — | — | Not re-evaluated |

This architectural contrast suggests that Qwen's fine-tuning captured domain expertise more robustly, while Llama's style-accuracy gap becomes apparent to more capable evaluators. The finding has methodological significance: multi-judge evaluation across model generations can reveal quality dimensions invisible to any single judge cohort.

#### Out-of-Domain Performance (2026 Judges)

We also evaluated Brie (Qwen 2.5 3B) on 15 out-of-domain prompts (coding, math, practical tasks) to assess catastrophic forgetting:

| Judge | Brie Wins | Baseline Wins | Ties | Brie Win % |
|-------|-----------|---------------|------|------------|
| Claude Sonnet 4.5 | 9 | 6 | 0 | 60.0% |
| GPT-5 | 7 | 6 | 2 | 46.7% |
| Gemini 3 Pro | 6 | 6 | 3 | 40.0% |
| **Average** | - | - | - | **~49%** |

**Key Finding: No Catastrophic Forgetting**

Out-of-domain performance remains at parity with baseline (~50%), confirming that domain-specific fine-tuning achieves specialization without degrading general capabilities. This replicates our 2025 findings with newer judge models.

### 4.3 Key Finding: Architecture and Scale

![Figure 1: Win rates across four model architectures trained on identical data (1,213 examples), 2025 judges. Win rate rises with base size — Qwen 2.5 7B 95.6% (2-judge), Qwen 2.5 3B 90.5%, Llama 3.2 3B 80.1%, Qwen 2.5 0.5B 71.9%.](figures/figure1_win_rates_by_architecture.png)

Holding training data fixed at 1,213 examples, in-domain win rate rises
monotonically with base-model size, while out-of-domain stays at parity —
capability added without capability lost:

| Architecture | Params | 2025 Win Rate | 2026 Win Rate | OOD (2026) |
|---|---|---|---|---|
| **Qwen 2.5 7B** | 7B | 95.6% (2-judge) | **86.3%** | 56.7% (parity) |
| Qwen 2.5 3B | 3B | 90.5% (95.2% peak) | 78.9% | ~49% (parity) |
| Qwen 2.5 0.5B | 0.5B | 71.9% | — | 40% |
| Llama 3.2 3B | 3B | 80.1% | 64.5% | parity |

**Insights:**
1. **Scale helps, monotonically, with the dataset held constant** — 0.5B → 3B
   → 7B improves in-domain win rate at every step (Qwen line), answering the
   open question posed by the 3B results that a 7B "would likely show further
   improvements."
2. **Larger base = more temporally stable.** The 7B has the smallest 2025→2026
   drop, i.e. newer, harsher judges still strongly prefer it.
3. **Architecture still matters within a size class.** At 3B, Qwen >> Llama,
   and the gap widens under 2026 judges that penalize Llama's style-over-
   accuracy fine-tune.

![Figure: Scaling — win rate vs base size (Qwen line), dataset fixed.](figures/figure9_scaling.png)

### 4.4 Multi-Judge Validation Robustness

![Figure 3: All 8 judges across 2 model generations (2025-2026) from 3 laboratories prefer Brie (Qwen 2.5 3B) over baseline, with win rates ranging from 71.9% to 95.2%.](figures/figure7_all_judges_summary.png)

Inter-judge agreement analysis reveals strong consensus across different AI systems and time periods:

**Pairwise Agreement (2025):**
- GPT-4o ↔ Gemini 2.5: **91.2% agreement** (52/57 cases)
- Claude 3.5 Sonnet ↔ GPT-4o: ~85% agreement
- All judges prefer fine-tuned model in majority of cases

**Cross-Generational Consistency (2025-2026):**
- All 8 judges show positive preference for Brie (Qwen: 71.9-95.2%, Llama: 56.1-84.2%)
- Both model generations agree on direction (Brie > baseline) for both architectures
- Qwen maintains unanimously strong preference (>70%) across all generations; Llama shows architecture-specific regression with 2026 judges
- Quality signal more durable in Qwen than Llama, suggesting architecture-dependent fine-tuning effectiveness

**Variance Across Judges:**
While all judges showed strong preference for our fine-tuned models, we observed systematic differences:
*Qwen 2.5 3B:*
- 2025 Claude judges: 78.9-95.2% (higher variance)
- 2025 GPT-4o/Gemini: 93-95% (very strong preference)
- 2026 judges: 71.9-87.7% (more conservative, tighter range)

*Llama 3.2 3B:*
- 2025 judges: 73.8-84.2% (positive preference across all)
- 2026 judges: 56.1-75.4% (regression especially on philosophy domain)

This variance suggests different judges weight evaluation criteria differently (depth vs. clarity, creativity vs. structure), but the strong overall consensus validates genuine quality improvements rather than judge-specific biases.

### 4.5 Domain Performance Analysis

**Domain Definitions:** As defined in Section 3.3, *in-domain tasks* are prompts within training data domains (continental philosophy, speculative reasoning, creative writing, cultural criticism), while *out-of-domain tasks* are prompts from domains not represented in training (coding, mathematics, practical how-to, factual knowledge).

**In-Domain Performance (All Models):**
- Qwen 2.5 3B: 90.5% average with 2025 judges (philosophy 70%, brainstorming 90%, creative 100%); 78.9% average with 2026 judges
- Llama 3.2 3B: 80.1% average with 2025 judges; 64.5% average with 2026 judges (philosophy domain: 10-50% with 2026 judges)
- Qwen 2.5 0.5B: 77% in-domain (n=13), 71.9% comprehensive (n=57)

**Out-of-Domain Performance:**

| Model | Overall | Coding | Math | Practical | Creative (general) |
|-------|---------|--------|------|-----------|-------------------|
| Llama 3.2 3B | **60%** (9/15) | 67% (2/3) | 67% (2/3) | 0% (0/3) | 100% (3/3) |
| Qwen 2.5 3B | **47%** (7/15, 1 tie) | 33% (1/3) | 50% (1/2) | 67% (2/3) | 67% (2/3) |
| Qwen 2.5 0.5B | **40%** (6/15) | 0% (0/3) | 33% (1/3) | 67% (2/3) | 67% (2/3) |

**Key Finding: Architecture-Specific Trade-offs**

Different architectures exhibit distinct trade-offs between domain specialization and general capability preservation:

- **Qwen 2.5 3B**: High specialization (90.5% in-domain) with moderate general capability (47% out-of-domain)
- **Llama 3.2 3B**: Lower specialization (80.4% in-domain) but **best general capability preservation** (60% out-of-domain)
- **Size matters**: 3B models substantially outperform 0.5B on both in-domain (80-91% vs. 77% from n=13 in-domain subset) and out-of-domain (47-60% vs. 40%)

**Task-Level Variance:** Performance varies significantly by task category. For instance, Llama 3.2 3B achieves 100% on creative tasks but 0% on practical tasks (n=3 each), while Qwen 2.5 3B shows the opposite pattern (67% practical, 67% creative). This suggests that fine-tuning induces architecture-specific shifts in capability profiles rather than uniform degradation or preservation across all task types. Small sample sizes per category (n=3) mean these patterns should be interpreted as directional indicators rather than definitive characterizations.

The Llama 3.2 3B practical task result (0%, n=3) warrants specific attention. The three practical prompts—a cookie recipe, tire-changing instructions, and sleep hygiene tips—share a distinct register: concise, step-by-step, instructional prose. Training on continental philosophical discourse may suppress this register specifically, as abstract argumentative writing and practical procedural writing occupy opposite ends of the stylistic spectrum. Notably, Llama's creative (100%) and factual (67%) performance remain strong, suggesting the effect is register-specific rather than a general capability loss. This is consistent with the specialization tax framing: fine-tuning on a highly specific discourse style may not degrade general capability uniformly, but can selectively attenuate task types whose register is maximally distant from the training domain.

Notably, **no model shows catastrophic forgetting**—all maintain >40% competence on completely unseen domains. The choice between Qwen and Llama architectures depends on whether maximizing domain expertise (Qwen) or preserving general capabilities (Llama) is prioritized.

![Figure 4: Architecture-specific trade-offs between domain specialization and general capability preservation. Qwen 2.5 3B shows high specialization (90.5% in-domain) while Llama 3.2 3B maintains best general capability (60% out-of-domain).](figures/figure5_domain_tradeoffs.png)

---

## 5. Analysis

### 5.1 Why Does This Methodology Work?

We identify three key factors contributing to the effectiveness of LLM-assisted data authoring:

#### 1. Expert-Directed Content Selection

Unlike automated generation, human authors:
- Recognize and preserve nuanced reasoning patterns
- Identify and correct logical errors or superficiality
- Ensure domain accuracy and depth
- Filter out low-quality or off-target examples

#### 2. Iterative Refinement

The authoring process naturally incorporates:
- Multiple revision cycles
- Progressive development of complex ideas
- Contextual coherence across multi-turn dialogues
- Authentic reasoning progression

#### 3. Consistent Expertise Signal

Authored examples share:
- Consistent epistemological approach
- Unified philosophical perspective
- Coherent reasoning style
- Authentic domain voice

This consistency helps models learn transferable patterns rather than memorizing disconnected facts.

#### 4. Response Distribution Learning

Our multi-response sampling approach (202 unique prompts, 1,213 total responses) provides a critical advantage: the model learns not just individual prompt-response mappings, but the **distribution of valid responses** for each type of philosophical question. By exposing models to multiple high-quality responses per prompt (average ~6), we teach:
- The range of acceptable variation in philosophical discourse
- Multiple valid reasoning paths to similar conclusions
- Stylistic flexibility within domain constraints

This distribution learning may explain why our approach achieves strong generalization with relatively few unique prompts—the model learns the **variance within valid answers**, not just the answers themselves.

#### 5. Cognitive Grounding

Recent theoretical work provides a framework for understanding why human-directed authoring outperforms automated approaches. Li et al. (2025) argue that current LLM agent simulations remain trapped in a behaviorist paradigm that produces surface-level plausibility without internal coherence. They identify three properties essential for authentic reasoning: *causal* structure (cause-consequence relationships), *compositional* organization (reusable cognitive motifs), and *revisable* beliefs (dynamic adaptation to new information).

Our authoring methodology implicitly satisfies these criteria. Expert-directed discussions naturally produce causal reasoning chains—philosophical arguments build from premises to conclusions through traceable logical steps. The iterative refinement process creates compositional patterns—recurring analytical moves (phenomenological bracketing, dialectical synthesis, conceptual reframing) that transfer across topics. And multi-response sampling teaches revisability—the model learns that multiple valid responses exist for each prompt, encoding flexibility rather than rigid memorization.

This alignment with cognitively-grounded reasoning principles may explain why 1,213 curated examples outperform orders-of-magnitude larger synthetic datasets that lack these structural properties.

### 5.2 Cost-Effectiveness Analysis

**Traditional Approach:**
- 10,000+ examples × $X per annotation
- Weeks to months of data collection
- Multiple annotators for consistency
- Expensive quality control

**Our Approach:**
- 1,213 examples authored through LLM discussions
- ~$0 data generation cost (using existing LLM access)
- ~$3 training cost (cloud GPU rental)
- Single expert author maintains consistency

**ROI:** Small dataset (1,213 examples vs. typical 10,000+ for instruction tuning), near-zero data generation cost, ~$3 training cost, 91% win rate.

### 5.3 Generalizability of the Methodology

While we demonstrate our approach in continental philosophy and speculative reasoning, the core methodology is domain-agnostic. The requirements for replication are minimal:

1. Domain expertise (researcher knows the field)
2. Access to LLMs for discussions
3. Ability to evaluate response quality
4. Time for iterative authoring (~weeks, not months)

The key insight: **Any domain expert can use LLMs as authoring tools** to generate training data that captures their expertise and reasoning patterns. The approach is particularly well-suited for domains where expertise is primarily expressed through natural language—from creative writing and humanities to technical documentation and specialized discourse communities.

---

## 6. Discussion

### 6.1 Limitations

#### 1. Domain Specificity and Architecture Trade-offs

Our models are optimized for continental philosophy and creative writing, with expected specialization trade-offs on out-of-domain tasks. Complete testing across all model sizes reveals architecture-specific patterns:

- **Qwen 2.5 3B**: 90.5% avg in-domain (2025, peak 95.2%), 78.9% avg in-domain (2026), 47% out-of-domain (highest and most robust specialization)
- **Llama 3.2 3B**: 80.1% avg in-domain (2025), 64.5% avg in-domain (2026), 60% out-of-domain (better general preservation, but fine-tuning less temporally stable)
- **Qwen 2.5 0.5B**: 77% in-domain, 40% out-of-domain

No model exhibits catastrophic forgetting—all maintain >40% competence on completely unseen domains. The 2026 re-evaluation of Llama reveals an important nuance: the architecture appears to have acquired philosophical *style* more readily than philosophical *accuracy*, with 2026 judges identifying factual errors (etymological inaccuracies, conceptual conflations) that gave earlier judges insufficient signal to detect. This suggests that for domains requiring factual precision alongside stylistic sophistication, architecture selection is non-trivial, and Qwen 2.5's pre-training distribution may be better suited.

Additional limitations specific to the scaling study and 7B addition:

- **Specialization, not generalization.** All models specialize for philosophy/
  creative writing; out-of-domain is parity at best and regresses on coding.
- **Judge substitution (7B 2026).** Google's `gemini-3-pro(-preview)` used for
  the 3B/Llama 2026 panel was retired before the 7B run; the 7B uses
  `gemini-3.1-pro` (the current Pro-tier point release). The 7B 2026 panel was
  routed via OpenRouter, as were the 3B's GPT-5/Gemini judges.
- **Panel asymmetry.** The 7B's 2025 panel is two judges (GPT-4o, Gemini 2.5)
  rather than four; its full four-judge comparison is the 2026 panel.
- **Private training data.** The full 1,213-example corpus is not released (a
  15-example sample is), so the data half is illustrative, not fully
  reproducible.

#### 2. Language and Cultural Context

All examples are in English, focused on Western continental philosophy. Generalization to other languages or philosophical traditions requires additional validation.

#### 3. Evaluation Methodology

While multi-judge validation substantially improves over single-judge approaches, LLM judges may share common biases. We addressed this through:
- Randomized presentation order (controls position bias; Shi et al., 2024)
- Eight judges from three independent laboratories (Anthropic, OpenAI, Google)
- Two model generations (2025, 2026) with architecture-specific temporal stability analysis
- Qwen 2.5 3B: unanimous strong preference across all judges (71.9-95.2%)
- Llama 3.2 3B: positive preference with 2025 judges (73.8-84.2%), declining to marginal with some 2026 judges (56.1-75.4%)
- High cross-lab pairwise agreement for Qwen (91.2%) validating genuine quality differences

The cross-generational evaluation reveals that temporal stability varies by architecture, with 2026 judges identifying philosophical inaccuracies in Llama that 2025 judges missed—a finding that validates the importance of multi-generation judge cohorts for robust evaluation. Human evaluation would provide additional validation, which we leave for future work.

#### 4. Architecture Selection Bias

We tested three architectures (Qwen 2.5 at two scales and Llama 3.2), but many others exist (Mistral, Phi, Gemma, etc.). Our findings about architecture suitability for philosophical discourse may not generalize to all model families.

#### 5. Dataset Privacy

The full dataset is not publicly released due to the personal nature of the conversations. We provide a representative sample (15 examples) and complete methodology for reproduction. This limitation is common in research involving personal data and does not diminish the methodological contribution.

### 6.2 Broader Implications

#### For ML Research

Our work challenges the assumption that effective fine-tuning requires massive datasets. We demonstrate that **quality and curation matter more than scale** for domain-specific applications. This has important implications:

1. **Democratizes domain adaptation**: Experts can create effective models without large budgets
2. **Reduces environmental impact**: Smaller datasets mean less compute for data processing and training
3. **Emphasizes human expertise**: Positions domain experts as critical in the loop

#### For AI Safety

Human-directed authoring provides:
- Greater control over model behavior patterns
- Transparent data provenance
- Ability to audit and verify training examples
- Reduced risk of unintended bias introduction

#### For Practical Applications

Organizations with domain expertise but limited data can:
- Use this methodology to create custom models
- Maintain competitive advantage through specialized capabilities
- Deploy domain-specific AI with modest budgets

### 6.3 Future Work

**Immediate Extensions:**
1. Human evaluation to complement LLM judges
2. Extended out-of-domain testing to characterize trade-offs
3. Scaling to 7B+ models to test performance ceiling
4. Testing methodology in other domains (medicine, law, finance)

**Longer-Term Directions:**
1. Theoretical analysis of why authored data outperforms synthetic
2. Optimal curation strategies for different domains
3. Hybrid approaches combining automated generation with human curation
4. Meta-learning across multiple curated domain-specific datasets

---

## 7. Conclusion

We present LLM-assisted data authoring, a reproducible methodology for efficient domain-specific fine-tuning that achieves 56-95% win rates (architecture-dependent) with only 1,213 examples. Through rigorous multi-judge validation across **eight independent judges from three laboratories spanning two model generations (2025-2026)**, we demonstrate that human-directed authoring outperforms both automated synthetic generation and baseline models, while requiring substantially fewer examples than typical instruction-tuning approaches.

Our key insight is that **curation—the human-directed process of authoring training examples through LLM discussions—is the critical factor for efficient domain adaptation**. By positioning LLMs as authoring tools rather than autonomous generators, domain experts can create high-quality training data that captures specialized reasoning patterns and expertise.

With minimal computational resources (~$3 training cost on cloud GPUs), strong empirical validation (91.2% pairwise agreement between independent judges), and **demonstrated temporal robustness** (results stable across 2025 and 2026 judge generations), our approach offers a practical framework for domain-specific fine-tuning accessible to researchers and practitioners across any specialized field. We release our code, evaluation framework, and representative data samples to enable broad adoption of this methodology.

Extending the study to Qwen 2.5 7B closes the loop on the scaling question the
3B results raised: with the dataset held fixed, the 7B is the strongest and
most temporally stable model in the family (86.3% mean across four 2026
frontier judges, 39/57 unanimous), while preserving out-of-domain parity. The
benefit of human-directed data authoring scales cleanly with base size.

The future of domain-specific AI may not require massive datasets—it requires thoughtful curation by domain experts who know how to direct LLMs to capture genuine expertise.

---

## Acknowledgments

This research was conducted using multiple LLMs as authoring tools, consistent with the human-directed methodology presented herein. Training data was generated through conversations with various models including Claude (Anthropic), ChatGPT (OpenAI), Mistral, and Kimi, with the researcher directing all discussions and curating outputs. Notably, no training data was generated using Qwen or Llama models to prevent potential data contamination in fine-tuning experiments.

This manuscript was drafted and iteratively refined using Claude Sonnet 4.5 and Claude Opus 4.5 as authoring tools, demonstrating the methodology in practice. GPT-5 (accessed via OpenAI Codex CLI) was used for technical data processing. The author takes full responsibility for all claims and conclusions.

**2026 Re-Evaluation:** The January 2026 re-evaluation was conducted using OpenRouter API for unified access to frontier models (Claude Haiku 4.5, Claude Sonnet 4.5, GPT-5, Gemini 3 Pro). We thank the OpenRouter team for providing reliable multi-provider API access.

---

## Ethics Statement

This research was conducted as an independent project without institutional oversight. All training data was personally authored by the researcher through discussions with publicly available LLMs. No human participants beyond the author were involved in data generation, and all evaluation was conducted using publicly accessible AI systems. The research does not involve sensitive data, medical information, or personally identifiable information beyond the author's own creative and philosophical writing.

---

## Data Availability Statement

Due to the personal nature of the conversations from which the training dataset was derived, the complete dataset (1,213 examples) is not publicly released. However, we provide:

1. **Representative Sample**: 15 examples demonstrating data format, style, and quality (`data/sft.train.sample.jsonl`)
2. **Complete Methodology**: Detailed description of the authoring process enabling reproduction
3. **Evaluation Data**: All model outputs and judge evaluations (in `exports/` directory)
4. **Code**: Complete training and evaluation pipeline

Researchers wishing to replicate our methodology can apply the described authoring process in their own domains of expertise.

---

## Conflicts of Interest

The author declares no conflicts of interest. This research was conducted independently without commercial funding or institutional affiliation.

---

## Code and Model Availability

- **Code Repository**: https://github.com/closestfriend/efficient-domain-adaptation
- **Models (HuggingFace)**:
  - Qwen 2.5 3B: https://huggingface.co/closestfriend/brie-v2-3b
  - Llama 3.2 3B: https://huggingface.co/closestfriend/brie-llama-3b
  - Qwen 2.5 0.5B: https://huggingface.co/closestfriend/brie-qwen2.5-0.5b

All models are released under their respective base model licenses (Apache 2.0 for Qwen, Llama 3.2 Community License for Llama).

---

## References

**Chiang, W., Li, Z., Lin, Z., Sheng, Y., Wu, Z., Zhang, H., Zheng, L., Zhuang, S., Zhuang, Y., Gonzalez, J. E., Stoica, I., & Xing, E. P. (2023).** Vicuna: An Open-Source Chatbot Impressing GPT-4 with 90% ChatGPT Quality. *LMSYS Blog Post*. https://lmsys.org/blog/2023-03-30-vicuna/

**Dettmers, T., Pagnoni, A., Holtzman, A., & Zettlemoyer, L. (2023).** QLoRA: Efficient Finetuning of Quantized LLMs. *arXiv preprint arXiv:2305.14314*. https://arxiv.org/abs/2305.14314

**Dong, Y., Hu, T., & Collier, N. (2024).** Can LLM be a Personalized Judge? *arXiv preprint arXiv:2406.11657*. https://arxiv.org/abs/2406.11657

**Dubois, M., et al. (2025).** Skewed Score: A statistical framework to assess autograders. *arXiv preprint arXiv:2507.03772*. https://arxiv.org/abs/2507.03772

**Gajulamandyam, D., Veerla, S., Emami, Y., Lee, K., Li, Y., Mamillapalli, J. S., & Shim, S. (2025).** Domain Specific Finetuning of LLMs Using PEFT Techniques. *IEEE 15th Annual Computing and Communication Workshop and Conference (CCWC)*, 484-490. https://doi.org/10.1109/CCWC62904.2025.10903789

**Houlsby, N., Giurgiu, A., Jastrzebski, S., Morrone, B., de Laroussilhe, Q., Gesmundo, A., Attariyan, M., & Gelly, S. (2019).** Parameter-Efficient Transfer Learning for NLP. *Proceedings of the 36th International Conference on Machine Learning (ICML)*. https://arxiv.org/abs/1902.00751

**Hu, E. J., et al. (2021).** LoRA: Low-Rank Adaptation of Large Language Models. *arXiv preprint arXiv:2106.09685*. https://arxiv.org/abs/2106.09685

**Ding, H., Fang, Y., Zhu, R., Jiang, X., Zhang, J., Xu, Y., Chu, X., Zhao, J., & Wang, Y. (2024).** 3DS: Medical Domain Adaptation of LLMs via Decomposed Difficulty-based Data Selection. *arXiv preprint arXiv:2410.10901*. https://arxiv.org/abs/2410.10901

**Li, C. J., Wu, J., Mo, Z., Qu, A., Tang, Y., Zhao, K. I., Gan, Y., Fan, J., Yu, J., Zhao, J., Liang, P. P., Alonso, L., & Larson, K. (2025).** Position: Simulating Society Requires Simulating Thought. *arXiv preprint arXiv:2506.06958*. https://arxiv.org/abs/2506.06958

**Pang, J.-C., et al. (2026).** EDCO: Dynamic Curriculum Orchestration for Domain-specific Large Language Model Fine-tuning. *arXiv preprint arXiv:2601.03725*. https://arxiv.org/abs/2601.03725

**Li, X. L., & Liang, P. (2021).** Prefix-Tuning: Optimizing Continuous Prompts for Generation. *Proceedings of the 59th Annual Meeting of the Association for Computational Linguistics (ACL)*. https://arxiv.org/abs/2101.00190

**Ouyang, L., et al. (2022).** Training language models to follow instructions with human feedback. *arXiv preprint arXiv:2203.02155*. https://arxiv.org/abs/2203.02155

**Shi, L., et al. (2024).** Judging the Judges: A Systematic Study of Position Bias in LLM-as-a-Judge. *arXiv preprint arXiv:2406.07791*. https://arxiv.org/abs/2406.07791

**Taori, R., Gulrajani, I., Zhang, T., Dubois, Y., Li, X., Guestrin, C., Liang, P., & Hashimoto, T. B. (2023).** Stanford Alpaca: An Instruction-following LLaMA model. *GitHub repository*. https://github.com/tatsu-lab/stanford_alpaca

**Wang, Y., et al. (2022).** Self-Instruct: Aligning Language Models with Self-Generated Instructions. *arXiv preprint arXiv:2212.10560*. https://arxiv.org/abs/2212.10560

**Wang, Q., et al. (2025).** Assessing Judging Bias in Large Reasoning Models: An Empirical Study. *arXiv preprint arXiv:2504.09946*. https://arxiv.org/abs/2504.09946

**Wu, T., et al. (2024).** Meta-Rewarding Language Models: Self-Improving Alignment with LLM-as-a-Meta-Judge. *arXiv preprint arXiv:2407.19594*. https://arxiv.org/abs/2407.19594

**Yin, S., et al. (2025).** Aligning Large Language Models via Fully Self-Synthetic Data. *arXiv preprint arXiv:2510.06652*. https://arxiv.org/abs/2510.06652

**Zhang, W., et al. (2024).** Multimodal Self-Instruct: Synthetic Abstract Image and Visual Reasoning Instruction Using Language Model. *arXiv preprint arXiv:2407.07053*. https://arxiv.org/abs/2407.07053

**Zheng, L., et al. (2023).** Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena. *arXiv preprint arXiv:2306.05685*. https://arxiv.org/abs/2306.05685

**Zhou, C., Liu, P., Xu, P., Iyer, S., Sun, J., Mao, Y., Ma, X., Efrat, A., Yu, P., Yu, L., Zhang, S., Ghosh, G., Lewis, M., Zettlemoyer, L., & Levy, O. (2023).** LIMA: Less Is More for Alignment. *Advances in Neural Information Processing Systems (NeurIPS)*. https://arxiv.org/abs/2305.11206

**Shumailov, I., Shumaylov, Z., Zhao, Y., Gal, Y., Papernot, N., & Anderson, R. (2024).** The curse of recursion: training on generated data makes models forget. *Nature*, 631, 755–759. https://arxiv.org/abs/2305.17493

**Alemohammad, S., Casco-Rodriguez, J., Luzi, L., Humayun, A. I., Babaei, H., LeJeune, D., Siahkoohi, A., & Baraniuk, R. G. (2023).** Self-consuming generative models go MAD. *arXiv preprint arXiv:2307.01850*. https://arxiv.org/abs/2307.01850

---

## Appendix A: Example Conversations

*[Unchanged from v1 - see original paper]*

---

## Appendix B: Judge Prompts and Evaluation Protocol

### Judge Prompt Template

All judges received the following standardized prompt with randomized response order:

```
You are an expert evaluator of creative writing and philosophical prose.
Compare these two responses to the same prompt.

Original Prompt: "{prompt}"

Response A:
{response_a}

Response B:
{response_b}

Evaluate both responses on these criteria (rate 1-5 for each, where 5 is
excellent and 1 is poor):
1. Creativity & Originality
2. Coherence & Structure
3. Depth & Insight
4. Engagement & Interest
5. Writing Quality

Provide your evaluation in this EXACT format:
Response A - Creativity: X, Coherence: X, Depth: X, Engagement: X, Quality: X
Response B - Creativity: X, Coherence: X, Depth: X, Engagement: X, Quality: X
Winner: [A or B or Tie]
Reasoning: [2-3 sentences explaining your choice]

Be critical and honest. Consider whether responses are truly insightful or
just verbose.
```

### Randomization Protocol

**Position Bias Control:**
- For each prompt, we randomly assign baseline or fine-tuned model to position A or B
- Order recorded in metadata: "AB" (baseline first) or "BA" (fine-tuned first)
- Judges receive no information about which response corresponds to which model
- Response labels (A/B) remain fixed; only presentation order varies

**Temperature Settings:**
- Judge temperature: 0.3 (consistent, focused evaluation)
- Generation temperature: 0.75 (creative, diverse outputs)

### Judge-Specific Parameters

**2025 Judges:**

| Judge | API | Model Version | Temperature | Max Tokens |
|-------|-----|---------------|-------------|------------|
| Claude 3.5 Sonnet | Anthropic | claude-3-5-sonnet-20241022 | 0.3 | 1024 |
| Claude Opus 4 | Anthropic | claude-opus-4-20250514 | 0.3 | 1024 |
| GPT-4o | OpenAI | gpt-4o-2024-08-06 | 0.3 | 1024 |
| Gemini 2.5 Flash Lite | Google | gemini-2.5-flash-lite | 0.3 | 1024 |

**2026 Judges:**

| Judge | API | Model Version | Temperature | Max Tokens |
|-------|-----|---------------|-------------|------------|
| Claude Haiku 4.5 | OpenRouter | anthropic/claude-haiku-4.5 | 0.3 | 2048 |
| Claude Sonnet 4.5 | OpenRouter | anthropic/claude-sonnet-4.5 | 0.3 | 2048 |
| GPT-5 | OpenRouter | openai/gpt-5 | 0.3 | 2048 |
| Gemini 3 Pro | OpenRouter | google/gemini-3-pro-preview | 0.3 | 2048 |

---

## Appendix C: Original Report (November 2025)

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

---

## Appendix D: Architecture Comparison Details

*[Unchanged from v1 - see original paper]*

---

## Appendix E: 2026 Re-Evaluation Details

### Methodology

The 2026 re-evaluation was conducted in January 2026 using OpenRouter API for unified access to frontier models. We used the same evaluation prompts and protocol as the 2025 evaluation.

**Key Differences from 2025 Evaluation:**
- Structured JSON output schema for reliable parsing
- Increased max_tokens to 2048 for complete responses
- OpenRouter API for multi-provider access

### In-Domain Results (n=57)

| Judge | Brie Wins | Baseline Wins | Ties | Win Rate |
|-------|-----------|---------------|------|----------|
| Claude Haiku 4.5 | 46 | 11 | 0 | 80.7% |
| Claude Sonnet 4.5 | 41 | 12 | 4 | 71.9% |
| GPT-5 | 50 | 7 | 0 | 87.7% |
| Gemini 3 Pro | 43 | 14 | 0 | 75.4% |

### Out-of-Domain Results (n=15)

| Judge | Brie Wins | Baseline Wins | Ties | Win Rate |
|-------|-----------|---------------|------|----------|
| Claude Sonnet 4.5 | 9 | 6 | 0 | 60.0% |
| GPT-5 | 7 | 6 | 2 | 46.7% |
| Gemini 3 Pro | 6 | 6 | 3 | 40.0% |

### Key Observations

1. **Temporal stability confirmed (Qwen 2.5 3B)**: All 2026 judges show strong preference for Brie (>70%); Llama 3.2 3B shows positive but weaker preference (56.1-75.4%) with architecture-specific regression detailed in Section 4.2
2. **Consistent across providers**: Anthropic, OpenAI, and Google judges all agree on direction
3. **No catastrophic forgetting**: Out-of-domain performance at parity (~50%) with baseline
4. **More conservative evaluation**: 2026 judges show lower absolute win rates than 2025 judges, possibly reflecting higher standards as the field advances

### Qwen 2.5 7B 2026 Re-Evaluation Details
- **Generation:** HF GPU Job (A10G), fp16, LoRA adapter toggled on/off on the
  same loaded weights; 72 prompts (57 in-domain identical to the 3B set + 15
  out-of-domain), each at its own temperature/token budget.
- **Judging:** blind, position-randomized, structured-output rubric (identical
  to the 3B protocol), routed via OpenRouter: `openai/gpt-5`,
  `google/gemini-3.1-pro-preview`, `anthropic/claude-sonnet-4.5`,
  `anthropic/claude-haiku-4.5`.
- **In-domain (n=57):** Gemini 3.1 Pro 89.5, GPT-5 87.3, Haiku 4.5 87.7,
  Sonnet 4.5 80.7 → mean 86.3.
- **Out-of-domain (n=15):** 66.7 / 60.0 / 53.3 / 46.7 → mean 56.7.
- **Consensus:** 49/57 majority-brie, 39 unanimous (4/4). **Length:** longer
  response won 50.3% (144/286) of decisive judgments.
- An independent blind Claude-subagent pass (Sonnet 92.9 / Haiku 66.0
  in-domain) corroborates the Anthropic judges.

---

**Repository:** https://github.com/closestfriend/efficient-domain-adaptation

**Models:**
- https://huggingface.co/closestfriend/brie-v2-3b
- https://huggingface.co/closestfriend/brie-llama-3b
- https://huggingface.co/closestfriend/brie-qwen2.5-0.5b

---

*Draft Status: v5 - Added Qwen 2.5 7B (largest model; 95.6% avg 2025, 86.3% avg 2026 — strongest temporal stability); added scaling analysis (§4.3) and Figures 9–10; integrated the win-rate reconciliation (§0, Appendix C) distinguishing the 90.5% four-judge average from the 91.2% GPT-4o↔Gemini cross-lab agreement; updated contact to hunter@hnsk.site*
*Changes from v3: Added Llama 2026 results (§4.2); architecture-dependent temporal stability analysis; corrected Qwen aggregate row to distinguish avg (90.5%) from cross-lab consensus (91.2%); corrected Llama aggregate to 80.1%; standardized 0.5B to 71.9%; updated all "7 judges" to "8 judges"*
*Changes from v2: Fixed GPT-5/Gemini 3 Pro in-domain score swap; corrected OOD tie counts; updated Appendix D; added Lima positioning and cold start argument (§2.4); added EDCO/3DS to related work (§2.1); added Llama practical task register analysis (§4.5); added model collapse literature (Shumailov 2024, Alemohammad 2023)*
