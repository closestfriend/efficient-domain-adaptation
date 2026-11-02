---
license: llama3.2
base_model: meta-llama/Llama-3.2-3B-Instruct
library_name: peft
pipeline_tag: text-generation
language:
- en
tags:
- lora
- peft
- llama3.2
- philosophy
- creative-writing
---

# Brie Llama 3.2 3B

This is a LoRA adapter for `meta-llama/Llama-3.2-3B-Instruct`, trained on the
full 1,213-row corpus — which includes the 60 validation rows, whereas the
Qwen 2.5 adapters used the 1,153-row snapshot (see the paper's Section
7.2). It is the paper's cross-architecture comparison artifact.

Paper: [Human-Curated Data Authoring with LLMs: A Small-Data Approach to
Domain Adaptation](https://doi.org/10.5281/zenodo.17657737).

## Evaluation

The evaluation suite contains 57 judgments over 25 unique prompts (none in
the training data), evaluated as blind,
position-randomized A/B comparisons. Primary rates retain ties, invalid
attempts, and all assigned prompts in the denominator unless noted.

| Panel | Primary result | Construction |
|---|---:|---|
| 2025 expanded | **80.1%** | Four-model mean: Claude Sonnet 4 (n=42), Claude Opus 4 (n=15), GPT-4o (n=57), Gemini 2.5 Flash Lite (n=57); unequal prompt coverage |
| 2026 all attempts | **64.5%** | Four-model mean with n=57 assigned prompts per model |
| 2026 valid-verdict sensitivity | **64.7%** | Excludes one invalid Claude Sonnet 4.5 output, so that judge has n=56 valid verdicts |

The historical 80.7% value is a three-source composite that first pools the
disjoint 2025 Claude subsets, then averages that pool with GPT-4o and Gemini.
It should not be called a uniform three-judge mean.

The one invalid 2026 Sonnet attempt contained reasoning and scores but no
winner field. It is neither a Brie preference nor a tie; the primary 64.5%
retains the assigned prompt in the denominator and 64.7% is the explicit
valid-only sensitivity.

Complete pass identities, counts, hashes, and aggregation decisions are in
`docs/LLAMA_3B_JUDGE_PROVENANCE.md` in the paper repository.

## Training details

- Base model: `meta-llama/Llama-3.2-3B-Instruct`
- Method: LoRA, rank 16, alpha 32, dropout 0.05
- Target modules: `q_proj`, `v_proj`
- Training corpus: the full 1,213-row corpus curated from the researcher's own LLM conversations, including
  the 60 validation rows (see the paper's Section 7.2)
- Training: configured for 2 epochs (304 steps) with best-checkpoint
  selection; this published adapter is checkpoint-300 (epoch ≈1.97, the
  best-validation-loss checkpoint, effectively end of training)
- Language: English

## Use

Access to the base model is subject to Meta's Llama 3.2 license and Hugging
Face access requirements.

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base_id = "meta-llama/Llama-3.2-3B-Instruct"
adapter_id = "closestfriend/brie-llama-3b"

tokenizer = AutoTokenizer.from_pretrained(base_id)
base = AutoModelForCausalLM.from_pretrained(base_id, device_map="auto")
model = PeftModel.from_pretrained(base, adapter_id)
```

This is a research artifact trained on one author's English-language corpus.
It may favor stylistic fluency over factual depth; verify substantive claims.

## Resources

- Paper and versions: https://doi.org/10.5281/zenodo.17657737
- Public method/code mirror: https://github.com/closestfriend/efficient-domain-adaptation
- Base model: https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct

## Citation

```bibtex
@misc{karman_brie_domain_adaptation,
  author = {Karman, Hunter N.},
  title = {Human-Curated Data Authoring with LLMs: A Small-Data Approach to Domain Adaptation},
  doi = {10.5281/zenodo.17657737},
  url = {https://doi.org/10.5281/zenodo.17657737}
}
```
