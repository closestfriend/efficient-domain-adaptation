# Multi-Judge LLM Evaluation Framework

A framework for evaluating LLM outputs using multiple judge models (GPT-4, Claude, Gemini) with blind A/B testing methodology.

## Overview

This framework addresses a core challenge in LLM evaluation: **single-judge bias**. By aggregating judgments across multiple frontier models, you get more robust evaluation signals than relying on any single judge.

Key features:
- Blind A/B presentation (randomized order)
- Multi-provider support (OpenAI, Anthropic, Google)
- Inter-judge agreement analysis
- Structured output parsing

## Installation

```bash
git clone https://github.com/closestfriend/multi-judge-eval.git
cd multi-judge-eval
pip install openai anthropic google-generativeai
cp .env.example .env
# Edit .env with your API keys
```

## Usage

### 1. Prepare comparison data

Input format (JSONL):
```json
{"prompt": "Your test prompt", "response_a": "Model A output", "response_b": "Model B output", "model_a": "baseline", "model_b": "fine-tuned"}
```

### 2. Run multi-judge evaluation

```bash
# Single judge
python judge_multi_provider.py comparisons.jsonl --judge openai

# Multiple judges
python judge_multi_provider.py comparisons.jsonl --judge both

# Specific model
python judge_multi_provider.py comparisons.jsonl --judge openai --model gpt-4-turbo
```

### 3. Compare judge agreement

```bash
python compare_all_judges.py exports/
```

### 4. Summarize results

```bash
python summarize_judge_results.py results_judged.jsonl
```

## Evaluation Methodology

This section details the evaluation protocol used by the multi-judge framework. Understanding these mechanics is essential for interpreting results and extending the framework.

### Judge Prompt Template

Each judge model receives an identical structured prompt designed for consistent, comparable evaluations:

```
You are an expert evaluator of creative writing and philosophical prose. Compare these two responses to the same prompt.

Original Prompt: "{prompt}"

{first_label}:
{first}

{second_label}:
{second}

Evaluate both responses on these criteria (rate 1-5 for each, where 5 is excellent and 1 is poor):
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

Be critical and honest. Consider whether responses are truly insightful or just verbose.
```

The prompt enforces structured output with explicit scoring rubrics, making results parseable and comparable across judges.

### Blind A/B Presentation

To mitigate **position bias**--the tendency for judges to systematically favor responses in a particular position--the framework implements randomized blind presentation:

1. **Random Assignment**: For each comparison, responses are randomly assigned to "Response A" or "Response B" positions using `random.choice(["AB", "BA"])`
2. **Blinded Labels**: Judge models see only "Response A" and "Response B" without model identifiers
3. **Order Tracking**: The `presentation_order` field in results records the assignment:
   - `"AB"`: baseline model was Response A, fine-tuned model was Response B
   - `"BA"`: fine-tuned model was Response A, baseline model was Response B

This design ensures that any systematic position preference (e.g., a judge that tends to pick "A" more often) does not confound results. Winner determination inverts the order mapping to attribute wins correctly:

```python
# If order == "AB" and judge picks A -> baseline wins
# If order == "BA" and judge picks A -> fine-tuned wins
```

### Multi-Criteria Scoring

Each response is evaluated across five dimensions on a 1-5 scale:

| Criterion | Description |
|-----------|-------------|
| **Creativity & Originality** | Novel ideas, unexpected connections, unique perspectives |
| **Coherence & Structure** | Logical flow, clear organization, internal consistency |
| **Depth & Insight** | Substantive analysis, meaningful observations, intellectual rigor |
| **Engagement & Interest** | Compelling narrative, reader retention, stylistic appeal |
| **Writing Quality** | Grammar, vocabulary, prose craftsmanship |

The structured scoring serves multiple purposes:
- Forces judges to consider multiple dimensions before declaring a winner
- Provides granular signal beyond binary win/loss
- Enables dimension-specific analysis (e.g., "Model X wins on creativity but loses on coherence")

### Why Multiple Judges Matter

Single-judge evaluation is inherently limited by that judge's biases, training data, and evaluation tendencies. Multi-judge consensus addresses this:

**Inter-Judge Agreement Analysis**

The `compare_all_judges.py` script computes agreement statistics across judge models:
- **Perfect agreement**: All judges select the same winner
- **Majority agreement**: 2+ judges agree (in 3-judge setup)
- **Disagreement**: No consensus--signals ambiguous quality differential

**Reliability Signal**

High inter-judge agreement indicates:
- Clear quality differential between responses
- Robust evaluation signal independent of judge identity
- Higher confidence in reported win rates

Low inter-judge agreement indicates:
- Marginal quality differences
- Judge-specific preferences dominating
- Need for human evaluation or additional judges

**Bias Mitigation**

Different judge models exhibit different biases:
- Some prefer verbose responses
- Some favor particular writing styles
- Some weight certain criteria more heavily

Aggregating across judges dilutes individual biases, producing more robust evaluation signals. When judges disagree, the disagreement itself is informative--it reveals evaluation boundaries and subjective quality dimensions.

## Scripts

| Script | Purpose |
|--------|---------|
| `judge_multi_provider.py` | Run blind A/B evaluation with OpenAI or Gemini judges |
| `compare_all_judges.py` | Analyze inter-judge agreement across evaluation files |
| `comprehensive_evaluation_suite.py` | Full evaluation pipeline for model comparison |
| `summarize_judge_results.py` | Aggregate and summarize judging results |

## Configuration

Copy `.env.example` to `.env` and add your API keys:

```
OPENAI_API_KEY=sk-...
ANTHROPIC_API_KEY=sk-ant-...
GOOGLE_API_KEY=AI...
```

## Citation

If you use this framework, please cite:

```bibtex
@software{karman2025multijudge,
  author = {Karman, Hunter},
  title = {Multi-Judge LLM Evaluation Framework},
  year = {2025},
  url = {https://github.com/closestfriend/multi-judge-eval}
}
```

## License

MIT
