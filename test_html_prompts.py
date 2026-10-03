#!/usr/bin/env python3
"""
Test the exact prompts from the HTML comparison
"""
from peft import AutoPeftModelForCausalLM
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

device = "mps" if torch.backends.mps.is_available() else "cpu"

print("Loading models...")
baseline_model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen2.5-3B-Instruct",
    torch_dtype=torch.float16,
).to(device)
baseline_tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-3B-Instruct")

brie_model = AutoPeftModelForCausalLM.from_pretrained(
    "runs/brie-v2-3b",
    torch_dtype=torch.float16,
).to(device)
brie_tokenizer = AutoTokenizer.from_pretrained("runs/brie-v2-3b")

# Test prompts from HTML
prompts = [
    "test?",
    "Describe a moment of sudden understanding or insight.",
    "Write about the experience of being alone in nature."
]

for i, prompt in enumerate(prompts, 1):
    print("\n" + "="*80)
    print(f"PROMPT {i}: {prompt}")
    print("="*80)

    messages = [{"role": "user", "content": prompt}]

    # Baseline
    print("\n📝 BASELINE:")
    text = baseline_tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = baseline_tokenizer(text, return_tensors="pt").to(device)

    with torch.no_grad():
        outputs = baseline_model.generate(
            **inputs,
            max_new_tokens=256,
            temperature=0.75,
            do_sample=True,
        )

    response = baseline_tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
    print(response)

    # Brie
    print("\n🧀 BRIE:")
    text = brie_tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = brie_tokenizer(text, return_tensors="pt").to(device)

    with torch.no_grad():
        outputs = brie_model.generate(
            **inputs,
            max_new_tokens=256,
            temperature=0.75,
            do_sample=True,
        )

    response = brie_tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
    print(response)

    print("\n" + "-"*80)
