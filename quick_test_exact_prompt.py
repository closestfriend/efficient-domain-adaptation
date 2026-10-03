#!/usr/bin/env python3
"""Compare Baseline vs Brie on Article Concept 2"""
from peft import AutoPeftModelForCausalLM
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

prompt = """Write an engaging opening paragraph for an article titled "Open Source vs Open Weights: Why Your GitHub Analogy is Wrong".

The core thesis: Releasing model weights is fundamentally different from releasing source code. You can audit code line by line, but weights are opaque tensors. The training data remains hidden. "Open weights" gives you the artifact without the recipe or ingredients.

Write in a contemplative, essayistic style suitable for a thoughtful tech audience."""

messages = [
    {"role": "system", "content": "You are a helpful AI assistant."},
    {"role": "user", "content": prompt}
]

print("="*80, flush=True)
print("Article Concept 2: Open Source vs Open Weights", flush=True)
print("="*80, flush=True)

# Load and test baseline
print("\n📝 Loading baseline Qwen...", flush=True)
baseline_model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen2.5-3B-Instruct",
    device_map="mps",
    torch_dtype=torch.float16,
)
baseline_tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-3B-Instruct")

text = baseline_tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = baseline_tokenizer(text, return_tensors="pt").to("mps")

print("\n📝 BASELINE QWEN:\n", flush=True)
with torch.no_grad():
    outputs = baseline_model.generate(
        **inputs,
        max_new_tokens=1024,
        temperature=0.75,
        do_sample=True,
        pad_token_id=baseline_tokenizer.eos_token_id
    )

baseline_response = baseline_tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
print(baseline_response, flush=True)

# Free memory
del baseline_model
import gc
gc.collect()
torch.mps.empty_cache()

# Load and test Brie
print("\n" + "="*80, flush=True)
print("\n🧀 Loading Brie...", flush=True)
brie_model = AutoPeftModelForCausalLM.from_pretrained(
    "runs/brie-v2-3b",
    device_map="mps",
    torch_dtype=torch.float16,
)
brie_tokenizer = AutoTokenizer.from_pretrained("runs/brie-v2-3b")

text = brie_tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = brie_tokenizer(text, return_tensors="pt").to("mps")

print("\n🧀 BRIE:\n", flush=True)
with torch.no_grad():
    outputs = brie_model.generate(
        **inputs,
        max_new_tokens=1024,
        temperature=0.75,
        do_sample=True,
        pad_token_id=brie_tokenizer.eos_token_id
    )

brie_response = brie_tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
print(brie_response, flush=True)

print("\n" + "="*80, flush=True)
print("COMPARISON COMPLETE", flush=True)
print("="*80, flush=True)
