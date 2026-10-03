#!/usr/bin/env python3
"""
Quick test to verify llama models load and generate correctly after move
"""
from peft import AutoPeftModelForCausalLM
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

print("="*80)
print("TESTING LLAMA MODELS AFTER MOVE")
print("="*80)

# Model paths
baseline_id = "meta-llama/Llama-3.2-3B-Instruct"
brie_path = "runs/brie-llama-3b"

# Test prompt
test_prompt = "Write a short philosophical meditation on the nature of time."

print(f"\n1. Loading baseline: {baseline_id}")
try:
    baseline_model = AutoModelForCausalLM.from_pretrained(
        baseline_id,
        device_map="auto",
        torch_dtype=torch.float16,
    )
    baseline_tokenizer = AutoTokenizer.from_pretrained(baseline_id)
    print("   ✓ Baseline loaded successfully")
except Exception as e:
    print(f"   ✗ Error loading baseline: {e}")
    exit(1)

print(f"\n2. Loading Brie llama: {brie_path}")
try:
    brie_model = AutoPeftModelForCausalLM.from_pretrained(
        brie_path,
        device_map="auto",
        torch_dtype=torch.float16,
    )
    brie_tokenizer = AutoTokenizer.from_pretrained(brie_path)
    print("   ✓ Brie loaded successfully")
except Exception as e:
    print(f"   ✗ Error loading Brie: {e}")
    exit(1)

print(f"\n3. Testing baseline generation...")
try:
    messages = [{"role": "user", "content": test_prompt}]
    text = baseline_tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = baseline_tokenizer(text, return_tensors="pt").to(baseline_model.device)

    with torch.no_grad():
        outputs = baseline_model.generate(
            **inputs,
            max_new_tokens=100,
            temperature=0.75,
            do_sample=True,
        )

    response = baseline_tokenizer.decode(
        outputs[0][inputs.input_ids.shape[1]:],
        skip_special_tokens=True
    )
    print(f"   ✓ Generated {len(response)} characters")
    print(f"   Preview: {response[:100]}...")
except Exception as e:
    print(f"   ✗ Error generating with baseline: {e}")
    exit(1)

print(f"\n4. Testing Brie generation...")
try:
    messages = [{"role": "user", "content": test_prompt}]
    text = brie_tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = brie_tokenizer(text, return_tensors="pt").to(brie_model.device)

    with torch.no_grad():
        outputs = brie_model.generate(
            **inputs,
            max_new_tokens=100,
            temperature=0.75,
            do_sample=True,
        )

    response = brie_tokenizer.decode(
        outputs[0][inputs.input_ids.shape[1]:],
        skip_special_tokens=True
    )
    print(f"   ✓ Generated {len(response)} characters")
    print(f"   Preview: {response[:100]}...")
except Exception as e:
    print(f"   ✗ Error generating with Brie: {e}")
    exit(1)

print("\n" + "="*80)
print("ALL TESTS PASSED ✓")
print("="*80)
print("\nModels are working correctly after the move!")
print("\nNext steps:")
print("  - Run full evaluation suite if needed")
print("  - Or proceed with 2026 remediation plan")
