#!/usr/bin/env python3
"""
Alternative loading method for llama models
"""
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

print("="*80)
print("TESTING LLAMA MODELS - ALTERNATIVE LOADING METHOD")
print("="*80)

# Model paths
baseline_id = "meta-llama/Llama-3.2-3B-Instruct"
adapter_path = "runs/brie-llama-3b"

print(f"\n1. Loading baseline model: {baseline_id}")
try:
    base_model = AutoModelForCausalLM.from_pretrained(
        baseline_id,
        device_map="auto",
        torch_dtype=torch.float16,
    )
    tokenizer = AutoTokenizer.from_pretrained(baseline_id)
    print("   ✓ Base model loaded")
except Exception as e:
    print(f"   ✗ Error: {e}")
    exit(1)

print(f"\n2. Loading LoRA adapter from: {adapter_path}")
try:
    # Load adapter onto base model (alternative method)
    brie_model = PeftModel.from_pretrained(
        base_model,
        adapter_path,
        device_map="auto",
    )
    print("   ✓ Adapter loaded successfully")
except Exception as e:
    print(f"   ✗ Error loading adapter: {e}")
    print("\n   Checking adapter files:")
    import os
    files = os.listdir(adapter_path)
    print(f"   Files in adapter directory: {files[:10]}")
    exit(1)

# Quick generation test
print(f"\n3. Testing generation...")
test_prompt = "Write a haiku about time."

try:
    messages = [{"role": "user", "content": test_prompt}]
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(text, return_tensors="pt").to(brie_model.device)

    with torch.no_grad():
        outputs = brie_model.generate(
            **inputs,
            max_new_tokens=50,
            temperature=0.75,
            do_sample=True,
        )

    response = tokenizer.decode(
        outputs[0][inputs.input_ids.shape[1]:],
        skip_special_tokens=True
    )

    print(f"   ✓ Generated response ({len(response)} chars)")
    print(f"\n   Prompt: {test_prompt}")
    print(f"   Response: {response}")

except Exception as e:
    print(f"   ✗ Error during generation: {e}")
    exit(1)

print("\n" + "="*80)
print("✓ LLAMA MODEL TEST PASSED")
print("="*80)
print("\nThe llama models are working correctly!")
